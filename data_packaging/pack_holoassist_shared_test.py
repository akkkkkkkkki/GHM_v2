"""Convert frozen shared native windows to GenHand H5, without old H5 matching."""
from pathlib import Path
import json
import os

import h5py
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.prepare_holoassist_shared_test import (
    SCHEMA, WINDOW, atomic_json, read_json, inputs, action_key, overlap_rows,
)


def validate_text_cache(handle):
    # recompute_h5_text_embeds removes the stale flag after a successful write.
    # Require matching prompt provenance as well as a finite embedding array.
    if bool(handle.attrs.get("text_embeds_stale", False)) or "text_embeds" not in handle:
        raise ValueError(f"Text embeddings pending: {handle.filename}")
    metadata = json.loads(handle.attrs.get("text_embed_metadata", "{}"))
    texts = handle["text_options"].asstr()[:].tolist()
    if (metadata.get("source_kind") != "recomputed_from_h5_text_options" or
            metadata.get("source_texts") != texts):
        raise ValueError(f"Text embedding provenance does not match prompts: {handle.filename}")
    if handle["text_embeds"].shape != (1, 77, 1024) or not np.isfinite(handle["text_embeds"][:]).all():
        raise ValueError(f"Invalid text embeddings: {handle.filename}")


def released_arrays(native, row, mano):
    import torch
    from dataset.holoassist import _canonical_joints, _build_clip_arrays, HOLO_TO_OPENCV

    theta = np.asarray(native["thetas"], dtype=np.float32).reshape(WINDOW, 48)
    beta = np.asarray(native["betas"], dtype=np.float32).reshape(WINDOW, 10)
    target = np.asarray(native["joints_cam"], dtype=np.float32).reshape(WINDOW, 21, 3)
    with torch.no_grad():
        decoded = mano(torch.from_numpy(theta), torch.from_numpy(beta))
        local = _canonical_joints(decoded.joints, decoded.verts).numpy()
    transl = target[:, 0] - local[:, 0]
    decoded_c = local + transl[:, None]
    error = float(np.linalg.norm(decoded_c - target, axis=-1).max())
    if error > 3e-4:
        raise ValueError(f"Released GT / MANO convention mismatch: {error:.8f} m")
    prepared = {(i, "right"): {
        "pose": theta[i, 3:], "shape": beta[i], "global_orient_c": theta[i, :3],
        "transl_c": transl[i], "joints_c": decoded_c[i],
        "wrist_delta": transl[i] - native["cam_t"].reshape(WINDOW, 3)[i],
    } for i in range(WINDOW)}
    transforms = np.asarray(native["rel_c2c"], dtype=np.float32)
    # _build_clip_arrays consumes Holo-axis camera-to-world transforms. Here
    # the world is the released first camera, not an independently estimated SLAM world.
    poses = np.linalg.inv(transforms) @ HOLO_TO_OPENCV
    times = np.asarray(native["source_frame_indices"], dtype=np.float64) / row["fps"]
    record = {"length": WINDOW, "pose_start_row": 0, "source_fps": row["fps"],
              "target_fps": row["fps"], "join_key": row["condition_id"]}
    arrays = _build_clip_arrays(
        record, prepared_hamer=prepared, mano_layers={"right": mano},
        K=native["K_fullimg"], pose_times=times, pose_timestamps=times,
        pose_matrices=poses,
    )
    arrays["source_frames"] = np.asarray(native["source_frame_indices"], dtype=np.int64)
    arrays["pose_rows"] = np.full(WINDOW, -1, dtype=np.int64)  # no Pose_sync row lookup
    if not arrays["hand_valid_mask"][:, 1].all():
        raise ValueError("Invalid released right-hand/camera frames")
    released_c0 = native["joints_ref"].reshape(WINDOW, 21, 3)
    camera_error = float(np.linalg.norm(arrays["joints_3d_w"][:, 1] - released_c0, axis=-1).max())
    if camera_error > 3e-4:
        raise ValueError(f"Released camera convention mismatch: {camera_error:.8f} m")
    return arrays, error, camera_error


def pack_record(args, row, mano):
    from dataset.holoassist import (
        _align_da3_scene, _decode_video_frame_rgb, write_package, validate_package,
    )

    output = args.output_root / "staging/holoassist/val" / f"seq_{row['seq_id']}.h5"
    native_path = Path(row["native_npz"])
    with np.load(native_path, allow_pickle=False) as data:
        native = {k: data[k] for k in data.files}
    arrays, error, camera_error = released_arrays(native, row, mano)
    image_size = row["image_width"], row["image_height"]
    first_img = _decode_video_frame_rgb(Path(row["video_path"]), int(native["source_frame_indices"][0]))
    if first_img.shape[:2] != image_size[::-1]:
        raise ValueError("Decoded RGB size differs from intrinsics")
    depth_path = args.output_root / "depth" / row["depth_rel_path"]
    if not depth_path.is_file():
        raise FileNotFoundError(f"First-frame DA3 depth required: {depth_path}")
    xyzmap, K_depth, alignment = _align_da3_scene(
        depth_path, K_fullimg=native["K_fullimg"], image_size=image_size,
        first_joints=arrays["joints_3d_c"][0], first_joint_valid=arrays["joint_valid_mask"][0],
        min_valid_joints=3, outlier_threshold=0.3,
    )
    uv = np.rint(row["contact_pixel"]).astype(int)
    if not (0 <= uv[0] < image_size[0] and 0 <= uv[1] < image_size[1]):
        raise ValueError("Rounded contact pixel outside RGB")
    xy = np.rint(uv * np.array([xyzmap.shape[1] / image_size[0], xyzmap.shape[0] / image_size[1]])).astype(int)
    xy = np.clip(xy, [0, 0], [xyzmap.shape[1] - 1, xyzmap.shape[0] - 1])
    point = xyzmap[xy[1], xy[0]]
    depth_gap = abs(float(point[2] - native["contact_centroid"][2]))
    if not np.isfinite(point).all() or point[2] <= 0 or depth_gap > 0.20:
        raise ValueError(f"Invalid contact/scene geometry: depth gap {depth_gap:.5f} m")
    ratio = uv / np.asarray(image_size, dtype=np.float32)
    prompt = f"{row['caption']} <{ratio[0]:.6f},{ratio[1]:.6f}>"
    record = {"seq_idx": row["seq_id"], "join_key": f"holoassist_shared_test_{row['seq_id']}",
              "split": "val", "caption": prompt, "length": WINDOW,
              "source_fps": row["fps"], "target_fps": row["fps"],
              "first_source_frame": row["source_frame_indices"][0], "trimmed_prefix_frames": 0,
              "all_frames_have_any_hand": True, "video_name": row["video_name"],
              "event_id": row["source_event_index"], "source_event_index": row["source_event_index"],
              "fine_start_seconds": row["source_frame_indices"][0] / row["fps"],
              "fine_end_seconds": row["source_frame_indices"][-1] / row["fps"],
              "verb": row["verb"], "noun": row["noun"], "source_hand_field": "right",
              "action_correctness": "Correct Action"}
    sources = {"hamer_path": row["contact_file"], "video_path": row["video_path"],
               "pose_sync_path": "not_used_released_rel_c2c", "intrinsics_path": row["intrinsics_path"],
               "video_timing_path": "not_used_native_source_frame_indices"}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.staging")
    try:
        write_package(temporary, record=record, arrays=arrays, K_fullimg=native["K_fullimg"],
                      image_size=image_size, first_img=first_img, xyzmap=xyzmap, K_depth=K_depth,
                      alignment_info=alignment,
                      image_paths=[f"{row['video_path']}#frame={i:06d}" for i in row["source_frame_indices"]],
                      source_paths=sources, max_beta_norm=None)
        with h5py.File(temporary, "r+") as h:
            h.attrs.update({"shared_test_schema": SCHEMA, "world_frame": "first_camera_C0",
                            "world_frame_is_physical": False,
                            "gt_source": row["gt_source"], "gt_left_hand_available": False,
                            "latentact_global_id": row["seq_id"], "latentact_split": "tasks/test",
                            "latentact_contact_file": row["contact_file"],
                            "latentact_contact_index": row["contact_index"],
                            "latentact_window_start": 0, "latentact_window_steps": WINDOW,
                            "holoassist_source_video_group": row["source_video_group"],
                            "holoassist_source_action_group": row["source_action_group"],
                            "latentact_contact_range": [row["contact_start"], row["contact_end"]],
                            "text_embeds_stale": True})
            h["text_option_coord_state"][0] = "with_coord"
            h.create_dataset("contact_pixel", data=uv.astype(np.int32))
            h.create_dataset("contact_ratio", data=ratio.astype(np.float32))
            h.create_dataset("object_coord_ratio", data=ratio.astype(np.float32))
            h.create_dataset("contact_object_point_m", data=point.astype(np.float32))
            h.create_dataset("latentact_contact_centroid_m", data=native["contact_centroid"])
            h.create_dataset("released_joints_c", data=native["joints_cam"].reshape(WINDOW, 21, 3))
            h["meta"].attrs["camera_source"] = "released_rel_c2c_no_pose_sync_lookup"
            h["meta"].attrs["native_gt_max_conversion_error_m"] = error
            h["meta"].attrs["native_gt_max_camera_error_m"] = camera_error
        validate_package(temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {**row, "h5": str(output), "source_h5": str(output), "split": "val",
            "genhand_text": prompt, "contact_pixel": uv.tolist(), "contact_ratio": ratio.tolist(),
            "object_point_3d": point.tolist(), "contact_object_depth_difference_m": depth_gap,
            "latentact_window_start": 0, "latentact_window_stop": WINDOW,
            "contact_range": [row["contact_start"], row["contact_end"]],
            "exact_h5_in_checkpoint_training_view": False, "staging_status": "text_pending"}


def pack(args):
    import torch
    from manotorch.manolayer import ManoLayer
    from dataset.holoassist import HoloAssistError

    torch.set_num_threads(2)
    source = read_json(args.output_root / "selected_native.json")
    selected = source["records"][:args.limit] if args.limit else source["records"]
    previous_path = args.output_root / "packed.json"
    previous = read_json(previous_path) if previous_path.exists() else {"records": [], "rejected": []}
    ready = {r["seq_id"]: r for r in previous["records"]}
    rejected = {r["seq_id"]: r for r in previous["rejected"]}
    pending = []
    mano = ManoLayer(mano_assets_root=str(args.mano_root), side="right", use_pca=False,
                     flat_hand_mean=True).eval()
    for number, row in enumerate(selected, 1):
        gid = row["seq_id"]
        if gid in ready and Path(ready[gid]["h5"]).is_file():
            continue
        if gid in rejected:
            continue
        if not (args.output_root / "depth" / row["depth_rel_path"]).is_file():
            pending.append(gid)
            continue
        try:
            ready[gid] = pack_record(args, row, mano)
        except (ValueError, HoloAssistError) as error:
            rejected[gid] = {"seq_id": gid, "reason": str(error)}
        atomic_json(previous_path, {"schema": SCHEMA, "records": list(ready.values()),
                                   "rejected": list(rejected.values())})
        print(f"[pack {number}/{len(selected)}] ready={len(ready)} rejected={len(rejected)}", flush=True)
    atomic_json(args.output_root / "pack_status.json", {
        "selected": len(source["records"]), "packed": len(ready), "rejected": len(rejected),
        "missing_depth_selected_this_run": pending, "limited_smoke_test": args.limit is not None})
    if pending and args.limit is None:
        raise RuntimeError(f"{len(pending)} first-frame depth maps remain; run the DA3 stage")


def validate(args):
    from dataset.holoassist import validate_package

    selected = read_json(args.output_root / "selected_native.json")
    packed = read_json(args.output_root / "packed.json")
    expected_ids = {r["seq_id"] for r in selected["records"]}
    ready_ids = {r["seq_id"] for r in packed["records"]}
    rejected_ids = {r["seq_id"] for r in packed["rejected"]}
    if ready_ids & rejected_ids or (ready_ids | rejected_ids) != expected_ids:
        raise ValueError("Every selected record must be packed or have an explicit data-quality rejection")
    _, train, by_video, _, _, _, fingerprints = inputs(args)
    if read_json(args.output_root / "provenance.json")["inputs_sha256"] != fingerprints:
        raise ValueError("Source/training manifests changed after selection")
    train_keys = {action_key(r) for r in train}
    for row in packed["records"]:
        if action_key(row) in train_keys or overlap_rows(row, by_video):
            raise ValueError(f"Training overlap: {row['seq_id']}")
        validate_package(Path(row["h5"]))
        with h5py.File(row["h5"], "r") as h:
            if h.attrs.get("shared_test_schema") != SCHEMA:
                raise ValueError("Wrong shared-test schema")
            if not np.array_equal(h["meta/source_frame_indices"][:], row["source_frame_indices"]):
                raise ValueError("Native shared frame indices changed")
            validate_text_cache(h)
            if not h["mask/hand_valid_mask"][:, 1].all() or h["mask/hand_valid_mask"][:, 0].any():
                raise ValueError("Right-only released GT masks changed")
        row["staging_status"] = "ready"
    if not packed["records"]:
        raise ValueError("No valid shared-test packages")
    for suffix, records in (("", packed["records"]),
                            ("_seen_video", [r for r in packed["records"] if r["genhand_train_video_overlap"]]),
                            ("_unseen_video", [r for r in packed["records"] if not r["genhand_train_video_overlap"]])):
        manifest = {**selected, "records": records, "status": "ready", "dataset": "holoassist",
                    "latentact_setting": "tasks", "latentact_split": "test",
                    "staging_root": str(args.output_root / "staging"),
                    "window_steps": WINDOW, "window_sampling": "one action-start window per released test record",
                    "require_latentact_official_camera_filter": True,
                    "selected_count": len(records), "selected_video_group_count": len({r['video_name'] for r in records}),
                    "selected_action_group_count": len({r['source_action_group'] for r in records}),
                    "conditioning_requirement": "same frame-0 RGB/text/contact; no GT initial MANO or future wrist; verify runner separately",
                    "ground_truth_note": "released HaMeR right-hand pseudo-GT; left hand masked; C0 world",
                    "checkpoint_training_manifest": selected["training_manifest"]}
        atomic_json(args.output_root / f"tasks_test{suffix}.json", manifest)
    summary = read_json(args.output_root / "summary.json")
    summary.update({"materialized_h5": len(packed["records"]), "status": "ready",
                    "geometry_rejected": len(packed["rejected"]),
                    "final_seen_video_records": sum(r["genhand_train_video_overlap"] for r in packed["records"]),
                    "final_unseen_video_records": sum(not r["genhand_train_video_overlap"] for r in packed["records"])})
    atomic_json(args.output_root / "summary.json", summary)
    print(f"[validated] {len(packed['records'])} shared windows; train action/frame overlap=0", flush=True)
