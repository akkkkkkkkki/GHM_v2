#!/usr/bin/env python3
"""Evaluate the paper's full-big 450K checkpoint with ViPE camera inputs.

Reuses the GT-condition evaluation's detector inputs, never its predictions.
World scores must come from the separate direct-C0 official-v7 scorer.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
RUN_NAME = "0917_xperience_holoassist_full_big_no_latentact_20260917_171017"
RUN = BASE / "outputs/runs" / RUN_NAME
AUDIT = ROOT / "ccfa-workfiles/common70_official_native_c0_audit"
SHARED = BASE / "outputs/shared_detector_eval"


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def signature(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", default="0", help="Physical GPU IDs, e.g. 0,1,2,3")
    parser.add_argument("--output-root", type=Path, default=SHARED / "fullbig450k_vipe_common70_official_v7")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths; no GPU or output writes")
    parser.add_argument("--score-only", action="store_true", help="Require all 70 existing ViPE predictions")
    args = parser.parse_args()
    gpu_ids = [value.strip() for value in args.gpu_ids.split(",")]
    require(all(re.fullmatch(r"\d+", value) for value in gpu_ids)
            and len(set(gpu_ids)) == len(gpu_ids), "GPU IDs must be distinct integers")
    # Never use last.ckpt: the training run may have advanced beyond 450K.
    candidates = [RUN / "checkpoints" / folder / "step00450000.ckpt"
                  for folder in ("eval_keep/official_v7_best3", "eval_keep/best3", "recovery")]
    checkpoint = next((p for p in candidates if p.is_file()), None)
    require(checkpoint is not None, "450K checkpoint missing; restore it, do not substitute last.ckpt")
    config = RUN / "resolved_config.yaml"
    config_text = config.read_text()
    require(re.search(r"(?m)^\s+disable_kp2d_in_reconstruction:\s+true\s*$", config_text),
            "Expected kp2d-disabled model config")
    require("cam0_prev_go_abs_transl" in config_text, "Unexpected motion representation")
    require(re.search(r"(?m)^\s+full_image_condition:\s*\n\s+enabled:\s+false\s*$", config_text),
            "Standalone direct runner requires this checkpoint's disabled full-image frontend")
    gt_camera_path = RUN / "auto_eval/official_v7/step_450000/ours_common70.json"
    gt_native_path = AUDIT / "review_auto_eval/auto_eval/official_v7/step_450000/native_world_common70.json"
    reference = read_json(gt_camera_path)
    gt_native = read_json(gt_native_path)
    seqs = [str(s) for s in reference["seqs"]]
    require(len(seqs) == len(set(seqs)) == 70 and reference["completed_sequences"] == 70,
            "Expected complete common70 GT-condition reference")
    require(reference["gt_geometry_schema"] == "hot3d_original_beta_corrected_left_shapedirs_v1",
            "GT reference is not official-v7")
    source_run = SHARED / "eval_out/shared_detector_runs" / f"{RUN_NAME}__step00450000__hot3d_common70/hot3d/test"
    vipe_root = BASE / "outputs/handflow_hot3d_common70_shared_ours_yolo"
    v7_root = BASE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test"
    gt_cache = SHARED / "hot3d333_official_v7/official_gt_geometry"
    require({p.name.removeprefix("seq_") for p in vipe_root.glob("seq_*") if p.is_dir()} == set(seqs),
            "ViPE common70 manifest differs from GT-condition reference")
    inputs = [source_run / f"seq_{s}/inputs/detector" for s in seqs]
    for seq, data_dir in zip(seqs, inputs):
        for path in (data_dir / "sample.pt", vipe_root / f"seq_{seq}/vipe.npz",
                     vipe_root / f"seq_{seq}/handflow.npz", v7_root / f"seq_{seq}.h5"):
            require(path.is_file(), f"Missing prerequisite: {path}")
    output = args.output_root.expanduser().resolve()
    require(not output.is_relative_to(RUN) and not output.is_relative_to(source_run)
            and not output.is_relative_to(AUDIT), "Use a separate output directory, not training/reference storage")
    predictions = output / "predictions"
    scores = output / "official_v7"
    camera_path = scores / "ours_common70.json"
    native_path = scores / "native_world_common70.json"
    manifest = dict(checkpoint=signature(checkpoint), config=signature(config), step=450000,
                    camera_input="vipe_c2w_inverse", kp2d_disabled=True, seqs=seqs,
                    source_run=str(source_run), vipe_root=str(vipe_root),
                    gt_camera_reference=str(gt_camera_path), gt_native_reference=str(gt_native_path),
                    prediction_uses_time_varying_gt_extrinsics=False,
                    inputs=[signature(d / "sample.pt") for d in inputs],
                    vipe_inputs=[signature(vipe_root / f"seq_{s}/vipe.npz") for s in seqs])
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        require(read_json(manifest_path) == manifest,
                "Existing output has different provenance; choose a fresh --output-root")
    elif output.exists():
        require(not any(output.iterdir()), "Refusing nonempty output without this task's manifest")
    jobs = []
    for index, gpu in enumerate(gpu_ids):
        shard = inputs[index::len(gpu_ids)]
        if not shard:
            continue
        command = [sys.executable, "script/eval_metrics/direct_regression.py",
                   "--ckpt-path", str(checkpoint), "--out-root", str(predictions),
                   "--vipe-c2w-root", str(vipe_root), "--device", "cuda", "--seed", "20260626"]
        for data_dir in shard:
            command.extend(["--data-dir", str(data_dir)])
        jobs.append((gpu, command))
    print(f"Checkpoint: {checkpoint}\n70 clips; ViPE camera input; kp2d disabled.\nOutput: {output}", flush=True)
    print(f"GPU shards: {[(gpu, len(inputs[i::len(gpu_ids)])) for i, (gpu, _) in enumerate(jobs)]}", flush=True)
    if args.dry_run:
        print("Preflight passed. No inference, training, or output writes performed.")
        return
    output.mkdir(parents=True, exist_ok=True)
    output_lock = (output / ".run.lock").open("a")
    try:
        fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"Another evaluation is using {output}") from error
    (output / "logs").mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.score_only:
        # Re-run all predictions on invocation; do not silently reuse stale GT/ViPE outputs.
        processes = []
        try:
            for gpu, command in jobs:
                log = (output / "logs" / f"inference_gpu{gpu}.log").open("w")
                try:
                    proc = subprocess.Popen(command, cwd=ROOT,
                                            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                                            stdout=log, stderr=subprocess.STDOUT)
                finally:
                    log.close()
                processes.append(proc)
            for proc in processes:
                require(proc.wait() == 0, f"Inference failed; inspect {output / 'logs'}")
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
    # Fail closed if cached outputs actually used GT camera inputs or another checkpoint.
    for seq in seqs:
        directory = predictions / f"seq_{seq}"
        require((directory / "predict_output.pt").is_file(), f"Missing prediction: {directory}")
        meta = read_json(directory / "regression_direct_meta.json")
        override = meta.get("camera_trajectory_override") or {}
        require(override.get("source") == "vipe_c2w_inverse"
                and Path(override.get("path", "")).resolve() == (vipe_root / f"seq_{seq}/vipe.npz").resolve()
                and Path(meta["checkpoint_path"]).resolve() == checkpoint.resolve(),
                f"seq_{seq}: incorrect camera input or checkpoint")
    commands = [
        [sys.executable, "script/eval_metrics/rescore_hot3d333_official_v7.py",
         "--selection", "common70", "--method", "ours", "--device", "cpu",
         "--run-root", str(source_run), "--ours-prediction-root", str(predictions),
         "--v7-root", str(v7_root), "--common70-root", str(vipe_root),
         "--gt-cache-root", str(gt_cache), "--output-root", str(scores), "--force"],
        [sys.executable, "script/eval_metrics/rescore_common70_native_official_v7.py",
         "--official-report", str(camera_path), "--run-root", str(source_run),
         "--handflow-root", str(vipe_root), "--gt-cache-root", str(gt_cache),
         "--output", str(native_path), "--force"],
    ]
    for name, command in zip(("camera", "native_c0"), commands):
        print(f"Rescoring {name} against official-v7...", flush=True)
        with (output / "logs" / f"rescore_{name}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    camera, native = read_json(camera_path), read_json(native_path)
    require(camera["seqs"] == reference["seqs"] == native["seqs"] == gt_native["seqs"], "Sequence mismatch")
    require(native["completed_sequences"] == 70
            and native["prediction_uses_time_varying_gt_extrinsics"] is False, "Invalid native report")
    for old, new in zip(reference["per_seq"], camera["per_seq"]):
        for scope in (None, "left", "right"):
            a, b = (old, new) if scope is None else (old["per_hand"][scope], new["per_hand"][scope])
            require(a["protocol_valid_hand_frames"] == b["protocol_valid_hand_frames"],
                    f"seq_{old['seq']}: detector/GT support changed")
    lines = ["# Full-big 450K: GT versus ViPE camera input, official-v7 common70", "",
             "Same checkpoint; kp2d disabled. W/WA use direct C0, NOT GT-projected camera joints.", "",
             "| Input | Hand | Cam MPJPE | PA-MPJPE | Direct C0 W | Direct C0 WA | Frames |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for scope in ("both", "left", "right"):
        for label, cam, world in (("GT", reference, gt_native), ("ViPE", camera, native)):
            c = cam["aggregate"] if scope == "both" else cam["per_hand"][scope]
            w = world["scopes"][scope]["ours_native_c0"]
            expected = {"both": 17569, "left": 7903, "right": 9666}[scope]
            require(w["w_valid_hand_frames"] == w["wa_valid_hand_frames"] == expected, "Support mismatch")
            lines.append(f"| {label} | {scope} | {c['mpjpe_abs_mm']:.2f} | {c['pa_mpjpe_mm']:.2f} | "
                         f"{w['w_mpjpe_mm']:.2f} | {w['wa_mpjpe_mm']:.2f} | {expected} |")
    lines.extend(["", f"Checkpoint: `{checkpoint}`", f"GT camera report: `{gt_camera_path}`",
                  f"GT native report: `{gt_native_path}`", f"ViPE camera report: `{camera_path}`",
                  f"ViPE native report: `{native_path}`", "",
                  "Historical GT inference is reused; this script does not rerun it under today's code.",
                  "Camera reports' unprefixed W/WA are diagnostic GT projections and must not enter the paper."])
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
