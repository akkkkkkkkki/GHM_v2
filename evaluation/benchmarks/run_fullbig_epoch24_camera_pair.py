"""Pinned 520750-step GT/ViPE common70 inference and frozen-mask native C0 scoring.

No training or camera-to-world projection of predicted camera joints. Baselines
are reused only on the bit-identical timestamp-corrected reference masks.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_consistency_infill_common70 import checkpoint_step
from script.eval_metrics.run_fullbig450k_all333_world import read, require, sha, signature, write

BASE = ROOT.parent
SHARED = BASE / "outputs/shared_detector_eval"
RUN = BASE / "outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017"
CKPT = RUN / "checkpoints/epoch24-val_loss_total0.0392.ckpt"
CONFIG = RUN / "resolved_config.yaml"
REFERENCE = SHARED / "common70_world_matched_timestamp_fixed_official_v7_450k/report.json"
SOURCE_MANIFEST = SHARED / "fullbig450k_vipe_common70_official_v7/run_manifest.json"
DEFAULT_OUTPUT = SHARED / "fullbig_epoch24_step520750_gt_vipe_common70_native_world_20260924_v2"
METHODS = ("ghm_gt", "ghm_vipe")
SCOPES = ("both", "left", "right")
STEP = 520750
SEED = 20260626
GT_SCHEMA = "hot3d_original_beta_corrected_left_shapedirs_v1"


def compose_pinned():
    from script.eval_metrics import direct_regression as direct
    from omegaconf import OmegaConf
    args = argparse.Namespace(ckpt_path=CKPT, exp=None,
        scene_local_repo_path=str(direct.DEFAULT_DINOV2_REPO_PATH),
        scene_local_checkpoint_path=str(direct.DEFAULT_DINOV2_CKPT_PATH),
        text_local_pretrained_path=str(direct.DEFAULT_T5_SNAPSHOT_PATH),
        text_cache_dir=str(direct.DEFAULT_HF_CACHE_DIR), text_local_files_only=True)
    cfg = direct.compose_config(args)
    require(Path(args.resolved_config_path).resolve() == CONFIG.resolve(), "Wrong resolved config")
    require(OmegaConf.select(cfg, "model.model_cfg.disable_kp2d_in_reconstruction") is True,
            "kp2d must remain disabled")
    require(OmegaConf.select(cfg, "model.model_cfg.full_image_condition.enabled") is False,
            "Unexpected full-image frontend")
    require(OmegaConf.select(cfg, "model.pipeline.endecoder.encode_type")
            == "cam0_prev_go_abs_transl", "Unexpected C0 representation")
    return cfg


def prepare(dry_run=False):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from script.eval_metrics.direct_regression import direct_inference_code_fingerprint
    require(checkpoint_step(CKPT) == STEP, "Checkpoint is not exactly epoch24 / step520750")
    cfg = compose_pinned()
    ref, old = read(REFERENCE), read(SOURCE_MANIFEST)
    seqs = ref["seqs"]
    require(len(seqs) == len(set(seqs)) == 70 and seqs == old["seqs"], "common70 mismatch")
    detector, vipe = Path(old["source_run"]), Path(old["vipe_root"])
    inputs = []
    for row in ref["per_seq"]:
        seq = row["seq"]
        sample = detector / f"seq_{seq}/inputs/detector/sample.pt"
        camera = vipe / f"seq_{seq}/vipe.npz"
        gt = BASE / f"gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test/seq_{seq}.h5"
        geometry = SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt"
        mask = Path(row["mask_path"])
        require(sha(mask) == row["mask_sha256"], f"Frozen mask changed: {seq}")
        with np.load(camera, allow_pickle=False) as f:
            require(f["c2w"].shape == (row["frames"], 4, 4) and np.isfinite(f["c2w"]).all(),
                    f"Invalid ViPE trajectory: {seq}")
        for p in (sample, camera, gt, geometry, mask):
            inputs.append(signature(p))
    code = [Path(__file__), ROOT / "script/eval_metrics/c0_rollout_metrics.py",
            ROOT / "script/eval_metrics/model_metrics.py", ROOT / "script/eval_metrics/cam_metrics.py",
            ROOT / "script/eval_metrics/h5_sample.py", ROOT / "script/eval_metrics/rescore_common70_world_matched.py",
            ROOT / "script/eval_metrics/make_camera_source_w_report.py",
            ROOT / "script/eval_metrics/run_fullbig450k_all333_world.py",
            ROOT / "script/eval_metrics/run_consistency_infill_common70.py"]
    print(f"Preflight: checkpoint step {STEP}, 70 clips, 140 paired predictions", flush=True)
    return dict(schema="fullbig_epoch24_camera_pair_v1", step=STEP, seed=SEED, seqs=seqs,
        checkpoint=signature(CKPT, content=not dry_run), config=signature(CONFIG),
        effective_config=OmegaConf.to_container(cfg, resolve=True), detector_root=str(detector),
        vipe_root=str(vipe), reference=signature(REFERENCE), input_manifest=signature(SOURCE_MANIFEST),
        inputs=inputs, code=[signature(p) for p in code],
        inference_code_fingerprint=direct_inference_code_fingerprint(),
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        kp2d_disabled=True, inference_mode="reconstruction_regression_direct",
        prediction_uses_time_varying_gt_extrinsics=False,
        camera_inputs={"ghm_gt": "sample GT trajectory", "ghm_vipe": "vipe_c2w_inverse"})


def verify_manifest(manifest):
    from script.eval_metrics.direct_regression import direct_inference_code_fingerprint
    require(checkpoint_step(CKPT) == STEP, "Checkpoint step changed")
    require(signature(CKPT, content=False) == {k: v for k, v in manifest["checkpoint"].items()
                                             if k != "sha256"}, "Checkpoint changed")
    require(signature(CONFIG) == manifest["config"], "Config changed")
    require(signature(REFERENCE) == manifest["reference"], "Baseline report changed")
    require(direct_inference_code_fingerprint() == manifest["inference_code_fingerprint"],
            "Inference code changed")
    for source in manifest["code"]:
        require(signature(source["path"]) == source, f"Code changed: {source['path']}")


def validate_meta(meta, method, seq, manifest):
    require(Path(meta["checkpoint_path"]).resolve() == CKPT.resolve(), "Wrong prediction checkpoint")
    require(meta["mode"] == "reconstruction_regression_direct", "Wrong inference mode")
    require(meta["inference_code_fingerprint"] == manifest["inference_code_fingerprint"], "Stale code")
    expected = Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector/sample.pt"
    require(Path(meta["source_sample_path"]).resolve() == expected.resolve(), "Wrong detector input")
    override = meta.get("camera_trajectory_override")
    if method == "ghm_gt":
        require(override is None, "GT condition unexpectedly has a camera override")
    else:
        require(method == "ghm_vipe" and isinstance(override, dict), "Missing ViPE override")
        require(override.get("source") == "vipe_c2w_inverse", "Wrong camera override")
        require(Path(override["path"]).resolve() ==
                (Path(manifest["vipe_root"]) / f"seq_{seq}/vipe.npz").resolve(), "Wrong ViPE file")


def verify_prediction(directory, method, seq, manifest, manifest_hash):
    marker = read(directory / "paired_complete.json")
    require(marker["manifest_sha256"] == manifest_hash and marker["method"] == method
            and marker["seq"] == seq, "Prediction completion marker mismatch")
    require(signature(directory / "predict_output.pt") == marker["prediction"], "Prediction changed")
    require(signature(directory / "regression_direct_meta.json") == marker["metadata"], "Metadata changed")
    validate_meta(read(directory / "regression_direct_meta.json"), method, seq, manifest)
    return marker


def guard_kp2d_scope(apply_scope):
    # The final effective per-modality mask is a local variable in
    # create_condition_mask, NOT batch.condition_mask['has_2d_mask'].
    # Reconstruction scope gating returns all-false before later AND-only dropout.
    def checked(*args, **kwargs):
        mask = apply_scope(*args, **kwargs)
        require(not bool(mask.any()), "kp2d unexpectedly active")
        return mask
    return checked


def worker(args):
    import numpy as np
    import torch
    from script.eval_metrics import direct_regression as direct
    manifest = read(args.output_root / "run_manifest.json")
    verify_manifest(manifest)
    manifest_hash = sha(args.output_root / "run_manifest.json")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model, incompatible = direct.instantiate_model(compose_pinned(), CKPT, torch.device("cuda"))
    write(args.output_root / f"runtime/worker_{args.shard}.json", dict(
        torch=torch.__version__, cuda=torch.version.cuda, python=sys.version,
        gpu=torch.cuda.get_device_name(), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        checkpoint_load_incompatible_keys=incompatible))
    # Assert actual inference scope gating, not pre-model input availability.
    model._apply_kp2d_input_scope = guard_kp2d_scope(model._apply_kp2d_input_scope)
    source_sigs = {x["path"]: x for x in manifest["inputs"]}
    for seq in manifest["seqs"][args.shard::args.shards]:
        data = Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector"
        camera = Path(manifest["vipe_root"]) / f"seq_{seq}/vipe.npz"
        for source in (data / "sample.pt", camera):
            require(signature(source) == source_sigs[str(source)], "Inference input changed")
        for method in METHODS:
            directory = args.output_root / "predictions" / method / f"seq_{seq}"
            if (directory / "paired_complete.json").exists():
                verify_prediction(directory, method, seq, manifest, manifest_hash)
                continue
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            direct.run_one(model, data, directory, torch.device("cuda"), None, CKPT,
                           camera_c2w_path=camera if method == "ghm_vipe" else None)
            validate_meta(read(directory / "regression_direct_meta.json"), method, seq, manifest)
            write(directory / "paired_complete.json", dict(manifest_sha256=manifest_hash,
                seq=seq, method=method, prediction=signature(directory / "predict_output.pt"),
                metadata=signature(directory / "regression_direct_meta.json")))
        print(f"PAIRED COMPLETE seq_{seq}", flush=True)
    verify_manifest(manifest)


def score_all(output):
    import numpy as np
    import torch
    from script.eval_metrics.c0_rollout_metrics import camera_points_to_c0, prediction_rollout_features
    from script.eval_metrics.cam_metrics import canonicalize_mano21_joints
    from script.eval_metrics.model_metrics import _get_mano_endecoder, valid_hand_mask
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.rescore_common70_world_matched import score
    from script.eval_metrics.make_camera_source_w_report import aggregate_rows
    require(not (output / "report.json").exists(), "Preserve the completed report")
    manifest = read(output / "run_manifest.json")
    verify_manifest(manifest)
    for source in manifest["inputs"]:
        require(signature(source["path"]) == source, f"Input changed: {source['path']}")
    manifest_hash = sha(output / "run_manifest.json")
    ref = read(REFERENCE)
    torch.set_num_threads(1)
    enc = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
    rows = []
    for prior in ref["per_seq"]:
        seq = prior["seq"]
        with np.load(prior["mask_path"]) as f:
            common = torch.from_numpy(f["common_valid"].copy()).bool()
            protocol = torch.from_numpy(f["protocol_valid"].copy()).bool()
        gt_path = BASE / f"gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test/seq_{seq}.h5"
        sample = load_eval_sample(gt_path)
        geometry = torch.load(SHARED / f"hot3d333_official_v7/official_gt_geometry/seq_{seq}.pt",
                              map_location="cpu", weights_only=False)
        require(geometry["schema"] == GT_SCHEMA and geometry["source_h5"] == str(gt_path)
                and geometry["source_mtime_ns"] == gt_path.stat().st_mtime_ns, "Stale official GT")
        data = torch.load(Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector/sample.pt",
                          map_location="cpu", weights_only=False)
        extr = torch.as_tensor(sample["T_w2c_raw"]).float()
        require(torch.allclose(torch.as_tensor(data["T_w2c_raw"]).float(), extr, atol=1e-6, rtol=1e-6),
                "GT camera input differs from official target camera")
        mask = valid_hand_mask(sample, torch.as_tensor(data["bbx_xys"]).float(), len(extr))
        require(torch.equal(mask, protocol) and not bool((common & ~mask).any()), "Protocol changed")
        gt = camera_points_to_c0(geometry["joints"].float()[None], extr[None])[0]
        row = dict(seq=seq, original={}, matched={}, feature_sources={}, predictions={},
                   crosses_slam_chunk=prior["crosses_slam_chunk"],
                   common_hand_frames=int(common.sum()), requested_hand_frames=int(protocol.sum()),
                   baseline_source=str(REFERENCE), mask_source=prior["mask_path"])
        for method in METHODS:
            directory = output / "predictions" / method / f"seq_{seq}"
            row["predictions"][method] = verify_prediction(directory, method, seq, manifest, manifest_hash)
            pred = torch.load(directory / "predict_output.pt", map_location="cpu", weights_only=False)
            features, sources = prediction_rollout_features(pred, {}, torch.device("cpu"), "pred")
            require("transl_c0" in features, "Expected direct predicted C0 translation")
            with torch.inference_mode():
                geom = enc.mano_forward(hand_pose=features["hand_pose"], betas=features["betas"],
                    global_orient=features["global_orient_c0"], transl=features["transl_c0"])
            points = canonicalize_mano21_joints(geom["joints"][0], geom["verts"][0]).cpu()
            require(points.shape == gt.shape and bool(torch.isfinite(points[protocol]).all()),
                    "Incomplete/nonfinite prediction; do not silently shrink frozen masks")
            row["feature_sources"][method] = sources
            row["original"][method] = score(points, gt, protocol)
            row["matched"][method] = score(points, gt, common)
        for method in ("handflow", "hawor"):
            row["matched"][method] = prior["matched"][method]
            for scope in SCOPES:
                n = int(common.sum()) if scope == "both" else int(common[:, SCOPES.index(scope)-1].sum())
                v = row["matched"][method][scope]
                require(v["w_valid_hand_frames"] == v["wa_valid_hand_frames"] == n, "Baseline support differs")
        (output / "masks").mkdir(exist_ok=True)
        mp = output / f"masks/seq_{seq}.npz"
        np.savez_compressed(mp, protocol_valid=protocol.numpy(), common_valid=common.numpy())
        row["mask_path"], row["mask_sha256"] = str(mp), sha(mp)
        write(output / f"per_seq/seq_{seq}.json", row)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"Scored {len(rows)}/70", flush=True)
    aggregate = lambda field, methods: {s: {m: aggregate_rows([r[field][m][s] for r in rows])
                                           for m in methods} for s in SCOPES}
    matched = aggregate("matched", (*METHODS, "handflow", "hawor"))
    result = dict(schema="fullbig_epoch24_camera_pair_scores_v1", checkpoint=manifest["checkpoint"],
        step=STEP, seqs=manifest["seqs"], completed_sequences=len(rows), units="mm",
        gt_geometry_schema=GT_SCHEMA, prediction_uses_time_varying_gt_extrinsics=False,
        original=aggregate("original", METHODS), matched=matched, per_seq=rows,
        coverage_of_protocol=ref["matched_hand_frames"] / ref["requested_hand_frames"],
        requested_hand_frames=ref["requested_hand_frames"], matched_hand_frames=ref["matched_hand_frames"],
        manifest=signature(output / "run_manifest.json"), baseline_reference=manifest["reference"],
        hawor_score_policy=ref["hawor_score_policy"], unresolved=ref["unresolved"])
    lines = ["# Full-big epoch24 / step520750: paired GT vs ViPE, common70", "",
        "Official-v7; regression inference; kp2d disabled; direct predicted native C0 MANO decode.",
        "Same checkpoint and detector inputs, only camera motion input differs. This is NOT step520000.",
        "Frozen four-method mask, timestamp-corrected HaWoR. No GT-extrinsic projection of predictions.", "",
        "| Method | Both W | Both WA | Left W | Left WA | Right W | Right WA |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for m in (*METHODS, "hawor", "handflow"):
        values = [f"{matched[s][m][k]:.4f}" for s in SCOPES for k in ("w_mpjpe_mm", "wa_mpjpe_mm")]
        lines.append("| " + m + " | " + " | ".join(values) + " |")
    lines += ["", "Units: mm; lower is better. Both/Left/Right matched hand-frames: 16914/7658/9256.",
        "W fits Sim(3) on the first two valid frames per sequence/hand; WA fits all valid frames.",
        "Aggregates use valid hand-frame weighting, not equal sequence weighting.",
        "Original support scores and all per-sequence scores are in report.json.",
        "HaWoR: " + ref["hawor_score_policy"], "Retained caveat: " + ref["unresolved"],
        f"Checkpoint: `{CKPT}`", f"Config: `{CONFIG}`", f"Baseline/masks reference: `{REFERENCE}`",
        "", "Exploratory evaluation; no manuscript changes or inference about held-out model selection."]
    verify_manifest(manifest)
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    write(output / "report.json", result)
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu-ids", default="0")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    require(args.output_root.parent == SHARED.resolve(), "Keep output in shared_detector_eval, not source storage")
    if args.worker:
        worker(args)
        return
    if args.dry_run:
        prepare(dry_run=True)
        print("Dry run passed; no inference or output writes.")
        return
    args.output_root.mkdir(exist_ok=True)
    lock = (args.output_root / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not (args.output_root / "report.json").exists(), "Completed report already exists")
    mp = args.output_root / "run_manifest.json"
    if mp.exists():
        verify_manifest(read(mp))
    else:
        require(not args.score_only, "No inference manifest to score")
        require(set(p.name for p in args.output_root.iterdir()) == {".run.lock"}, "Unknown existing output")
        write(mp, prepare())
    if not args.score_only:
        ids = args.gpu_ids.split(",")
        require(all(g.isdigit() for g in ids) and len(ids) == len(set(ids)), "Invalid GPU IDs")
        (args.output_root / "logs").mkdir(exist_ok=True)
        processes = []
        try:
            for i, gpu in enumerate(ids):
                command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output-root",
                           str(args.output_root), "--shard", str(i), "--shards", str(len(ids))]
                with (args.output_root / f"logs/worker_{i}.log").open("a") as log:
                    processes.append(subprocess.Popen(command, cwd=ROOT,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log, stderr=subprocess.STDOUT))
            for proc in processes:
                require(proc.wait() == 0, "Inference failed; inspect worker logs; identical-provenance resume supported")
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    score_all(args.output_root)


if __name__ == "__main__":
    main()
