#!/usr/bin/env python3
"""Rescore the fixed 440k consistency pair and write a paper-facing results MD.

Usage: bash script/0922_rescore_consistency_440k_official_v7.sh [run|dry-run|summary]
Defaults to CPU. Both camera and native-world passes use ours_detector caches.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
RUNS = {
    "without_consistency": "0917_xperience_holoassist_lr_warmup_no_c0ci_consistency_20260917_134206",
    "with_consistency": "0912_xperience_holoassist_lr_warmup4k_min5e5_20260912_105019",
}
GT_SCHEMA = "hot3d_original_beta_corrected_left_shapedirs_v1"
METRICS = (
    ("mpjpe_abs_mm", "Camera MPJPE (mm)"),
    ("pa_mpjpe_mm", "PA-MPJPE (mm)"),
    ("w_mpjpe_mm", "Native W-MPJPE (mm)"),
    ("wa_mpjpe_mm", "Native WA-MPJPE (mm)"),
    ("cam_accel_error_mps2", "Camera accel. error (m/s²)"),
)


def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run_root(label):
    return (BASE / "outputs/shared_detector_eval/eval_out/shared_detector_runs"
            / f"{RUNS[label]}__step00440000__hot3d_common70/hot3d/test")


def preflight(args):
    seqs = sorted((p.name[4:] for p in args.common70_root.glob("seq_*") if p.is_dir()), key=int)
    if len(seqs) != 70:
        raise ValueError(f"Expected 70 selected sequences, found {len(seqs)}")
    if len(list(args.v7_root.glob("seq_*.h5"))) != 333:
        raise ValueError("Expected 333 official-v7 GT packages")
    required = [ROOT / "assets/mano_v1_2"]
    for seq in seqs:
        required += [args.v7_root / f"seq_{seq}.h5",
                     args.handflow_root / f"seq_{seq}/handflow.npz",
                     args.handflow_root / f"seq_{seq}/vipe.npz"]
        for label in RUNS:
            required += [run_root(label) / f"seq_{seq}/inputs/detector/sample.pt",
                         run_root(label) / f"seq_{seq}/predictions/ours_detector/predict_output.pt",
                         run_root(label) / f"seq_{seq}/predictions/ours_detector/regression_direct_meta.json"]
    for name in RUNS.values():
        required += [BASE / "outputs/runs" / name / "resolved_config.yaml",
                     BASE / "outputs/runs" / name / "training_provenance.json"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    for seq in seqs:
        frame_ids = []
        for label, name in RUNS.items():
            meta = read(run_root(label) / f"seq_{seq}/predictions/ours_detector/regression_direct_meta.json")
            checkpoint = Path(meta["checkpoint_path"])
            if (checkpoint.name != "step00440000.ckpt" or name not in checkpoint.parts
                    or meta.get("mode") != "reconstruction_regression_direct"):
                raise ValueError(f"{label}/seq_{seq}: unexpected checkpoint or inference mode")
            frame_ids.append(meta["sample_meta"]["raw_frame_ids"])
        if frame_ids[0] != frame_ids[1]:
            raise ValueError(f"seq_{seq}: frame selections differ")
    print("Preflight: 70/70 cached predictions and detector samples for both 440k runs.", flush=True)
    return seqs


def validate_masks_and_configs(args, seqs):
    """Executed only by run: verify exact masks, without loading any model."""
    import torch
    import yaml
    sys.path.insert(0, str(ROOT))
    from script.eval_metrics.h5_sample import load_eval_sample
    from script.eval_metrics.model_metrics import valid_hand_mask

    configs = {}
    provenance = {}
    for label, name in RUNS.items():
        path = BASE / "outputs/runs" / name / "resolved_config.yaml"
        cfg = yaml.safe_load(path.read_text())
        weights = cfg["model"]["pipeline"]["args"]["weights"]
        for key in ("go_c0_to_ci_consistency", "transl_c0_to_ci_consistency"):
            expected = 0.0 if label == "without_consistency" else 0.0833333333
            if not math.isclose(weights[key], expected, abs_tol=1e-10):
                raise ValueError(f"Unexpected {label} loss weight: {key}")
        if not math.isclose(weights["global_orient_c0_rollout_chordal"], 0.0083333333):
            raise ValueError("Expected the separate GO rollout loss to remain enabled")
        mc = cfg["model"]["model_cfg"]
        if mc["camera_condition_mode"] != "relative_c0_pose" or not mc["disable_kp2d_in_reconstruction"]:
            raise ValueError("Unexpected camera/kp2d condition configuration")
        configs[label] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "consistency_weights": {k: weights[k] for k in
                              ("go_c0_to_ci_consistency", "transl_c0_to_ci_consistency",
                               "global_orient_c0_rollout_chordal")}}
        pp = path.parent / "training_provenance.json"
        provenance[label] = {"path": str(pp), "code_digest": read(pp)["training_code_fingerprint"]["digest"]}
    masks = {}
    for seq in seqs:
        gt = load_eval_sample(args.v7_root / f"seq_{seq}.h5")
        length = int(gt["length"])
        pair = []
        for label in RUNS:
            sample = torch.load(run_root(label) / f"seq_{seq}/inputs/detector/sample.pt",
                                map_location="cpu", weights_only=False)
            bbox = torch.as_tensor(sample["bbx_xys"])
            if bbox.shape != (length, 2, 3):
                raise ValueError(f"seq_{seq}: incomplete or unexpected detector sample")
            pair.append(valid_hand_mask(gt, bbox, length))
            del sample
        if not torch.equal(*pair):
            raise ValueError(f"seq_{seq}: detector/GT masks differ between runs")
        masks[seq] = {"frames": length, "valid_hand_frames": int(pair[0].sum()),
                      "sha256": hashlib.sha256(pair[0].numpy().tobytes()).hexdigest()}
    if sum(m["valid_hand_frames"] for m in masks.values()) != 17569:
        raise ValueError("Expected 17,569 protocol-valid hand frames")
    return {"seqs": seqs, "masks": masks, "configs": configs, "training_provenance": provenance}


def commands(args, label):
    dest = args.output_root / label
    camera = [sys.executable, str(ROOT / "script/eval_metrics/rescore_hot3d333_official_v7.py"),
              "--selection", "common70", "--method", "ours", "--device", args.device,
              "--v7-root", str(args.v7_root), "--common70-root", str(args.common70_root),
              "--gt-cache-root", str(args.gt_cache_root), "--run-root", str(run_root(label)),
              "--ours-cache-name", "ours_detector", "--output-root", str(dest), "--force"]
    native = [sys.executable, str(ROOT / "script/eval_metrics/rescore_common70_native_official_v7.py"),
              "--official-report", str(dest / "ours_common70.json"),
              "--run-root", str(run_root(label)), "--handflow-root", str(args.handflow_root),
              "--gt-cache-root", str(args.gt_cache_root), "--output", str(dest / "native_world_common70.json"),
              "--force"]
    return camera, native


def summarize(args):
    audit = read(args.output_root / "input_audit.json")
    results, sources = {}, {}
    for label in RUNS:
        cp = args.output_root / label / "ours_common70.json"
        np = args.output_root / label / "native_world_common70.json"
        camera, native = read(cp), read(np)
        if (camera.get("gt_geometry_schema") != GT_SCHEMA or native.get("gt_geometry_schema") != GT_SCHEMA
                or camera.get("selection") != "common70" or camera.get("method") != "ours"
                or camera.get("expected_sequences") != 70 or camera.get("completed_sequences") != 70
                or native.get("completed_sequences") != 70
                or camera.get("seqs") != audit["seqs"] or native.get("seqs") != audit["seqs"]
                or native.get("schema") != "common70_official_v7_native_world_v1"
                or native.get("metric_target") != "hot3d_official_v7_joints"
                or native.get("prediction_uses_time_varying_gt_extrinsics") is not False):
            raise ValueError(f"{label}: incomplete, mismatched or non-native official-v7 report")
        cr = {str(r["seq"]): r for r in camera["per_seq"]}
        nr = {str(r["seq"]): r for r in native["per_seq"]}
        if len(camera["per_seq"]) != 70 or len(native["per_seq"]) != 70 or set(cr) != set(audit["seqs"]) or set(nr) != set(cr):
            raise ValueError(f"{label}: per-sequence coverage differs")
        for seq in audit["seqs"]:
            c, n, mask = cr[seq], nr[seq], audit["masks"][seq]
            pred = run_root(label) / f"seq_{seq}/predictions/ours_detector/predict_output.pt"
            gt = args.v7_root / f"seq_{seq}.h5"
            if any(Path(r["prediction"]).resolve() != pred.resolve() or Path(r["gt_h5"]).resolve() != gt.resolve()
                   or r["frames"] != mask["frames"] for r in (c, n)):
                raise ValueError(f"{label}/seq_{seq}: prediction, GT or length mismatch")
            count = mask["valid_hand_frames"]
            if c["protocol_valid_hand_frames"] != count or c["valid_hand_frames"] != count or n["valid_hand_frames"] != count:
                raise ValueError(f"{label}/seq_{seq}: missing predictions or mask mismatch")
        scopes = {}
        for hand in ("both", "left", "right"):
            c = camera["aggregate"] if hand == "both" else camera["per_hand"][hand]
            n = native["scopes"][hand]["ours_native_c0"]
            for k in ("valid_hand_frames", "w_valid_hand_frames", "wa_valid_hand_frames"):
                if n[k] != c["valid_hand_frames"]:
                    raise ValueError(f"{label}/{hand}: native metric coverage mismatch")
            values = {k: float(n[k] if k in ("w_mpjpe_mm", "wa_mpjpe_mm") else c[k]) for k, _ in METRICS}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f"{label}/{hand}: non-finite metric")
            scopes[hand] = dict(values, valid_hand_frames=c["valid_hand_frames"])
        if scopes["both"]["valid_hand_frames"] != 17569:
            raise ValueError("Incomplete aggregate coverage")
        results[label] = scopes
        sources[label] = {"camera": str(cp), "native_world": str(np)}
    for hand in ("both", "left", "right"):
        if results["with_consistency"][hand]["valid_hand_frames"] != results["without_consistency"][hand]["valid_hand_frames"]:
            raise ValueError(f"Unmatched {hand} coverage")
    wo, wi = (results[label]["both"] for label in RUNS)
    gains = {k: {"absolute": wo[k] - wi[k], "percent": 100 * (wo[k] - wi[k]) / wo[k] if wo[k] else None}
             for k, _ in METRICS}
    payload = dict(schema="consistency_440k_official_v7_common70_v1", step=440000,
                   generated_utc=datetime.now(timezone.utc).isoformat(), runs=RUNS, sources=sources,
                   protocol_audit=audit, results=results, gains=gains)
    lines = ["# Consistency ablation at 440k — HOT3D common-70 official-v7", "",
             "## 可用于论文的结果", "",
             "两组固定为 440,000 training steps，使用相同的 70 条序列、official-v7 GT 和逐帧一致的 shared detector mask。",
             "两组均覆盖 17,569 个有效 hand frames。下面所有误差越低越好，空间误差单位为 mm。", ""]
    for hand in ("both", "left", "right"):
        lines += [f"### {hand}", "", "| Setting | " + " | ".join(title for _, title in METRICS) + " |",
                  "|---|" + "---:|" * len(METRICS)]
        for label, title in (("without_consistency", "w/o consistency"), ("with_consistency", "w/ consistency")):
            lines.append("| " + title + " | " + " | ".join(f"{results[label][hand][k]:.2f}" for k, _ in METRICS) + " |")
        lines.append("")
    lines += ["## 结果解读（both hands）", ""]
    for k, title in METRICS:
        direction = "下降" if wi[k] < wo[k] else "上升" if wi[k] > wo[k] else "不变"
        pct = gains[k]["percent"]
        relative = f"（{abs(pct):.2f}%）" if pct is not None else ""
        lines.append(f"- {title}: {wo[k]:.4f} → {wi[k]:.4f}，{direction} {abs(wo[k]-wi[k]):.4f}{relative}。")
    if all(gains[k]["absolute"] > 0 for k in ("w_mpjpe_mm", "wa_mpjpe_mm")):
        lines += ["", "两项 native world 指标均改善，支持该配置下 cross-representation consistency 改善直接输出的世界轨迹精度。"]
    else:
        lines += ["", "两项 native world 指标没有同时改善，不能概括为世界轨迹指标全面提升。"]
    lines += ["", "相机姿态和加速度指标应按各自方向描述；不要把世界轨迹收益扩展为所有指标、更平滑或多 seed 显著提升。", "",
              "## 评测与训练口径", "",
              "- 消融关闭旋转与平移两项 C0-to-Ci consistency，权重从 0.0833333333 改为 0；GO rollout temporal loss 保持 0.0083333333。",
              "- 推理使用既有 regression 缓存，kp2d 关闭，模型输入保留 GT camera condition（relative_c0_pose）。本次不训练、不重新推理。",
              "- Camera 与 native world 均读取同一 ours_detector/predict_output.pt；评估 mask 逐帧核对一致，并检查完整预测覆盖。",
              "- 世界预测直接解码预测的 C0 旋转和平移，使用预测 anchor；GT 外参仅构建世界 GT，不用于把 camera 预测投影成世界预测。",
              "- W 按每只手每条序列的前两个有效帧拟合 Sim(3)，WA 使用全部有效帧；总体按对应有效 hand-frame 数加权。",
              "- 相机重评分原始 JSON 内的投影 W/WA 仅为诊断。本表只使用 native_world_common70.json 的 scopes.*.ours_native_c0。",
              "- 本结果替代此前 historical refit GT 数字，不能混用两个 GT 版本。",
              "- 每个变体只有一个训练运行。训练配置主体匹配，但 training_provenance 的部分代码指纹不同；未经代码路径复核，不能声称训练代码完全相同。", "",
              "## 数字与配置来源", ""]
    for label, name in RUNS.items():
        lines += [f"### {label}", "", f"- Run: `{name}`", f"- Step: `440000`",
                  f"- Camera report: `{sources[label]['camera']}`",
                  f"- Native-world report: `{sources[label]['native_world']}`",
                  f"- Resolved config: `{audit['configs'][label]['path']}`",
                  f"- Training provenance: `{audit['training_provenance'][label]['path']}`", ""]
    write_json(args.output_root / "summary.json", payload)
    md = args.output_root / "summary.md"
    tmp = md.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(md)
    print(f"Paper-facing summary: {md}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("run", "dry-run", "summary"), default="run")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-root", type=Path, default=BASE / "outputs/reconstruction_training_ablation/consistency_440k_official_v7_common70")
    parser.add_argument("--v7-root", type=Path, default=BASE / "gen_hand_offline_data/gen_hand/mano_hand_transl_v7/hot3d/test")
    parser.add_argument("--common70-root", type=Path, default=BASE / "outputs/handflow_hot3d_common70")
    parser.add_argument("--handflow-root", type=Path, default=BASE / "outputs/handflow_hot3d_common70_shared_ours_yolo")
    parser.add_argument("--gt-cache-root", type=Path, default=BASE / "outputs/shared_detector_eval/hot3d333_official_v7/official_gt_geometry")
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().resolve())
    if args.action == "summary":
        summarize(args)
        return
    seqs = preflight(args)
    if args.action == "dry-run":
        for label in RUNS:
            for command in commands(args, label):
                print(shlex.join(command))
        print(f"Will write: {args.output_root / 'summary.md'}")
        return
    # Remove a previous summary before rescoring, so failures cannot leave a
    # stale paper-facing result that looks like the new run succeeded.
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name in ("summary.md", "summary.json"):
        (args.output_root / name).unlink(missing_ok=True)
    audit = validate_masks_and_configs(args, seqs)
    write_json(args.output_root / "input_audit.json", audit)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for label in RUNS:
        for stage, command in zip(("camera", "native_world"), commands(args, label)):
            log = args.output_root / f"{label}_{stage}.log"
            print(f"Rescoring {label}/{stage}; log: {log}", flush=True)
            with log.open("w") as stream:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    summarize(args)


if __name__ == "__main__":
    main()
