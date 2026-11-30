#!/usr/bin/env python3
"""Pinned full-big 450K paired GT/ViPE inference and explicit-manifest world scoring.

No training, checkpoint fallback, old-model prediction reuse, or paper edits.
Run from gen_hand; --dry-run is read-only. Resume only identical provenance.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT.parent
SHARED = BASE / "outputs/shared_detector_eval"
RUN = BASE / "outputs/runs/0917_xperience_holoassist_full_big_no_latentact_20260917_171017"
CHECKPOINT = RUN / "checkpoints/eval_keep/official_v7_best3/step00450000.ckpt"
CONFIG = RUN / "resolved_config.yaml"
DETECTOR = SHARED / ("eval_out/shared_detector_runs/"
    "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702"
    "__step00320000_ego_rand333_seed20260626__shared_detector__hamer_gt_rescale_1p3333333__hot3d_unfiltered/hot3d/test")
VIPE = BASE / "outputs/handflow_hot3d_all333_shared_ours_yolo"
GT = BASE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test"
GT_CACHE = SHARED / "hot3d333_official_v7/official_gt_geometry"
SELECTION = SHARED / "hot3d333_official_v7/ours_all333.json"
HAWOR_SOURCE = SHARED / "hot3d333_official_v7/hawor_all333.json"
HAWOR_PREDICTIONS = SHARED / "hot3d333_vipe_mlp8_step350_vs_hawor_slam/hawor_camera_predictions"
SLAM = BASE / "outputs/hawor_hot3d_all333_native_slam"
VIDEO = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export")
COMMON70 = SHARED / "common70_world_matched_timestamp_fixed_official_v7_450k/report.json"
DEFAULT_OUTPUT = SHARED / "fullbig450k_all333_native_world_official_v7"
SEED = 20260626


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(path, content=True):
    path = Path(path)
    stat = path.stat()
    result = dict(path=str(path), resolved_path=str(path.resolve()),
                  size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if content:
        result["sha256"] = sha(path)
    return result


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def selected_seqs(path):
    values = read(path)["seqs"]
    seqs = [str(s) for s in values]
    require(len(seqs) == len(set(seqs)) == 333 and all(re.fullmatch(r"\d+", s) for s in seqs),
            "Expected 333 unique explicit sequence IDs; no range/glob selection")
    return seqs


def compose_pinned():
    from script.eval_metrics import direct_regression as direct
    from omegaconf import OmegaConf
    a = argparse.Namespace(ckpt_path=CHECKPOINT, exp=None,
        scene_local_repo_path=str(direct.DEFAULT_DINOV2_REPO_PATH),
        scene_local_checkpoint_path=str(direct.DEFAULT_DINOV2_CKPT_PATH),
        text_local_pretrained_path=str(direct.DEFAULT_T5_SNAPSHOT_PATH),
        text_cache_dir=str(direct.DEFAULT_HF_CACHE_DIR), text_local_files_only=True)
    cfg = direct.compose_config(a)
    require(Path(a.resolved_config_path).resolve() == CONFIG.resolve(), "Wrong resolved config")
    require(OmegaConf.select(cfg, "model.model_cfg.disable_kp2d_in_reconstruction") is True,
            "Reconstruction kp2d input must stay disabled")
    require(OmegaConf.select(cfg, "model.model_cfg.full_image_condition.enabled") is False,
            "Unexpected full-image frontend")
    require("cam0_prev_go_abs_transl" in OmegaConf.to_yaml(cfg), "Wrong representation")
    return cfg


def preflight(args):
    import numpy as np
    import torch
    import h5py
    from script.eval_metrics.direct_regression import direct_inference_code_fingerprint
    seqs = selected_seqs(args.seq_manifest)
    cfg = compose_pinned()
    from omegaconf import OmegaConf
    hawor = {str(r["seq"]): r for r in read(HAWOR_SOURCE)["per_seq"]}
    require(set(seqs) == set(hawor), "HaWoR/333 manifest mismatch")
    reference = read(COMMON70)
    require(len(reference["seqs"]) == 70 and set(reference["seqs"]).issubset(seqs), "Missing common70")
    files = [CHECKPOINT, CONFIG, args.seq_manifest, HAWOR_SOURCE, COMMON70]
    staging = None
    if args.detector_root != DETECTOR:
        staging_path = args.detector_root / "input_copy_manifest.json"
        staging = read(staging_path)
        require(staging["seqs"] == seqs and staging["original_detector_root"] == str(DETECTOR),
                "Relocated inputs must retain an exact original-source manifest")
        files.append(staging_path)
        staged_rows = {r["seq"]: r for r in staging["files"]}
    recordings = set()
    for index, seq in enumerate(seqs, 1):
        sample = args.detector_root / f"seq_{seq}/inputs/detector/sample.pt"
        if staging is not None:
            require(sha(sample) == staged_rows[seq]["source"]["sha256"], f"seq_{seq}: staged input changed")
        vipe = VIPE / f"seq_{seq}/vipe.npz"
        gt = GT / f"seq_{seq}.h5"
        geometry = GT_CACHE / f"seq_{seq}.pt"
        hp = HAWOR_PREDICTIONS / f"seq_{seq}/predict_output.pt"
        files.extend((sample, vipe, gt, geometry, hp, Path(hawor[seq]["bbox_h5_path"])))
        for path in files[-6:]:
            require(path.is_file(), f"Missing prerequisite: {path}")
        data = torch.load(sample, map_location="cpu", weights_only=False)
        boxes = torch.as_tensor(data["bbx_xys"])
        require(boxes.ndim == 3 and boxes.shape[1:] == (2, 3), f"seq_{seq}: bbox shape")
        n = len(boxes)
        require(len(data["meta"]["raw_timestamp_ns"]) == n, f"seq_{seq}: timestamp length")
        with h5py.File(gt) as f:
            require(len(f["T_w2c_raw"]) == n, f"seq_{seq}: GT length")
            require(torch.allclose(torch.as_tensor(data["T_w2c_raw"]).float(),
                                   torch.from_numpy(f["T_w2c_raw"][:]).float(), atol=1e-6, rtol=1e-6),
                    f"seq_{seq}: detector sample GT camera differs from official-v7")
            recordings.add(str(f["meta"].attrs["hot3d_sequence_id"]))
        with np.load(vipe, allow_pickle=False) as f:
            require(f["c2w"].shape == (n, 4, 4) and np.isfinite(f["c2w"]).all(), f"seq_{seq}: ViPE invalid")
        if index % 25 == 0:
            print(f"Preflight input checks: {index}/{len(seqs)}", flush=True)
    # Full-video and SLAM are required only by CPU HaWoR scoring, not GHM inference.
    camera_files = []
    for recording in sorted(recordings):
        directory = args.video_root / recording
        for name in ("tt_list.pkl", "head_pose.pkl", "ego_extrinsics.pkl"):
            require((directory / name).is_file(), f"Missing HaWoR camera source: {directory / name}")
            camera_files.append(directory / name)
        paths = sorted((SLAM / recording).rglob("hawor_slam_w_scale_*.npz"))
        require(paths, f"Missing SLAM caches: {recording}")
        camera_files.extend(paths)
    files.extend(camera_files)
    for row in reference["per_seq"]:
        p = Path(row["mask_path"])
        require(sha(p) == row["mask_sha256"], f"Frozen mask changed: {p}")
        files.append(p)
    code = [Path(__file__), ROOT / "script/eval_metrics/score_fullbig450k_all333_world.py",
            ROOT / "script/eval_metrics/eval_hawor_common70_native_slam.py",
            ROOT / "script/eval_metrics/hawor_camera_timestamps.py",
            ROOT / "script/eval_metrics/c0_rollout_metrics.py",
            ROOT / "script/eval_metrics/model_metrics.py", ROOT / "script/eval_metrics/cam_metrics.py",
            ROOT / "script/eval_metrics/h5_sample.py", ROOT / "script/eval_metrics/rescore_hot3d333_official_v7.py"]
    code.extend(ROOT / f["path"] for f in direct_inference_code_fingerprint()["files"])
    code = list(dict.fromkeys(code))
    print(f"Validated {len(seqs)} paired inputs; hashing sources...", flush=True)
    return dict(schema="fullbig450k_all333_world_run_v1", seqs=seqs, seed=SEED,
                checkpoint=signature(CHECKPOINT), config=signature(CONFIG),
                effective_config=OmegaConf.to_container(cfg, resolve=True),
                kp2d_disabled=True, inference_mode="reconstruction_regression_direct",
                prediction_uses_time_varying_gt_extrinsics=False,
                camera_inputs={"ghm_gt": "sample GT trajectory", "ghm_vipe": "vipe_c2w_inverse"},
                detector_root=str(args.detector_root), original_detector_root=str(DETECTOR),
                input_relocation=staging, vipe_root=str(VIPE), gt_root=str(GT),
                gt_cache_root=str(GT_CACHE), seq_manifest=str(args.seq_manifest),
                video_root=str(args.video_root), inference_code_fingerprint=direct_inference_code_fingerprint(),
                code=[signature(p) for p in code], inputs=[signature(p) for p in dict.fromkeys(files)],
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())


def worker(args):
    import torch
    from script.eval_metrics import direct_regression as direct
    manifest = read(args.output_root / "run_manifest.json")
    require(manifest["checkpoint"] == signature(CHECKPOINT), "Checkpoint changed")
    require(manifest["config"] == signature(CONFIG), "Config changed")
    require(manifest["inference_code_fingerprint"] == direct.direct_inference_code_fingerprint(), "Inference code changed")
    cfg = compose_pinned()
    torch.manual_seed(SEED)
    model, incompatible = direct.instantiate_model(cfg, CHECKPOINT, torch.device("cuda"))
    write(args.output_root / "runtime" / f"worker_{args.shard_id}.json",
          dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(), visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
               checkpoint_load_incompatible_keys=incompatible,
               run_manifest_sha256=sha(args.output_root / "run_manifest.json")))
    for seq in manifest["seqs"][args.shard_id::args.num_shards]:
        data = Path(manifest["detector_root"]) / f"seq_{seq}/inputs/detector"
        for method in ("ghm_gt", "ghm_vipe"):
            output = args.output_root / "predictions" / method / f"seq_{seq}"
            marker = output / "paired_run_completed.json"
            contract = dict(run_manifest_sha256=sha(args.output_root / "run_manifest.json"), seq=seq,
                            method=method, seed=SEED, source=signature(data / "sample.pt"),
                            camera=signature(VIPE / f"seq_{seq}/vipe.npz") if method == "ghm_vipe" else None)
            if marker.exists():
                cached = read(marker)
                require(cached["contract"] == contract, f"Stale paired prediction {output}")
                require(cached["prediction"] == signature(output / "predict_output.pt"), f"Modified prediction {output}")
                continue
            # Same random state per clip and condition; the only changed condition is camera motion.
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            direct.run_one(model, data, output, torch.device("cuda"), None, CHECKPOINT,
                           camera_c2w_path=VIPE / f"seq_{seq}/vipe.npz" if method == "ghm_vipe" else None)
            write(marker, dict(contract=contract, prediction=signature(output / "predict_output.pt")))
        print(f"PAIRED_COMPLETE seq_{seq}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-manifest", type=Path, default=SELECTION)
    parser.add_argument("--detector-root", type=Path, default=DETECTOR,
                        help="Original input root or byte-identical snapshot with input_copy_manifest.json")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--video-root", type=Path, default=VIDEO)
    parser.add_argument("--gpu-ids", default="0,1,2,3,5,6,7")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    if args.worker:
        worker(args)
        return
    ids = args.gpu_ids.split(",")
    require(len(set(ids)) == len(ids) and all(re.fullmatch(r"\d+", g) for g in ids), "Invalid GPU IDs")
    require(not args.output_root.exists() or args.resume, "Output exists; use --resume only for identical provenance")
    manifest = preflight(args)
    if args.dry_run:
        print("PREFLIGHT PASSED; no outputs written", flush=True)
        return
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock = (args.output_root / ".run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = args.output_root / "run_manifest.json"
    if path.exists():
        require(read(path) == manifest, "Provenance changed; use a new output directory")
    else:
        require(not any(p.name != ".run.lock" for p in args.output_root.iterdir()), "Unmanaged output directory")
        write(path, manifest)
    if (args.output_root / "report.json").exists():
        print("Completed report already exists; preserving it.")
        return
    logs = args.output_root / "logs"
    logs.mkdir(exist_ok=True)
    processes = []
    def start(name, command, gpu=None):
        with (logs / f"{name}.log").open("a") as f:
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            p = subprocess.Popen(command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        processes.append((name, p))
    try:
        if not args.score_only:
            for i, gpu in enumerate(ids):
                start(f"inference_gpu{gpu}", [sys.executable, str(Path(__file__)), "--worker",
                    "--output-root", str(args.output_root), "--shard-id", str(i), "--num-shards", str(len(ids))], gpu)
        hawor_report = args.output_root / "hawor/report.json"
        if not hawor_report.exists():
            geometry_root = args.output_root / "hawor/world_geometry"
            # Preserve a partial prior export by choosing a new attempt directory.
            index = 1
            while geometry_root.exists():
                geometry_root = args.output_root / f"hawor/world_geometry_attempt{index}"
                index += 1
            start("hawor_timestamp", [sys.executable, "script/eval_metrics/eval_hawor_common70_native_slam.py",
                "--source-report", str(HAWOR_SOURCE), "--prediction-root", str(HAWOR_PREDICTIONS),
                "--seq-manifest", str(args.seq_manifest), "--timestamp-sample-root", str(args.detector_root),
                "--video-root", str(args.video_root), "--slam-root", str(SLAM), "--device", "cpu",
                "--output-json", str(hawor_report), "--geometry-output-root", str(geometry_root)])
        failed = []
        for name, p in processes:
            if p.wait() != 0:
                failed.append(name)
        require(not failed, f"Stages failed: {failed}; inspect {logs}. Completed predictions preserved.")
        with (logs / "score.log").open("a") as f:
            subprocess.run([sys.executable, "script/eval_metrics/score_fullbig450k_all333_world.py",
                            "--output-root", str(args.output_root)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    finally:
        for _, p in processes:
            if p.poll() is None:
                p.terminate()
        for _, p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    print(f"DONE: {args.output_root / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
