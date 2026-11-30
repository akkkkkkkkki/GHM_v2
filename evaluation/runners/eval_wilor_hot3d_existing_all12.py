from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.wilor_hot3d_sample import (  # noqa: E402
    DEFAULT_HOT3D_IMAGE_ROOT,
    DEFAULT_WILOR_ROOT,
    evaluate,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    has_current_global_metric_schema,
)


DEFAULT_EVAL_ROOT = (
    ROOT_DIR
    / "eval_out/hot3d/test/cam0_vel_mix_ego_loss_gate_go_c_20260626_131135__last_ego_rand12_seed20260626"
)
DEFAULT_SEQS = ("46", "63", "65", "80", "99", "109", "132", "199", "208", "254", "341", "346")
METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "root_transl_l2_mm",
    "fullcam_t_vs_gt_root_l2_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def weighted_average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    valid_total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in rows)
    for key in METRIC_KEYS:
        numerator = 0.0
        denominator = 0
        weight_key = (
            "w_valid_hand_frames"
            if key == "w_mpjpe_mm"
            else "wa_valid_hand_frames"
            if key == "wa_mpjpe_mm"
            else "valid_hand_frames"
        )
        for row in rows:
            value = row.get(key)
            valid = int(row.get(weight_key, 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        aggregate[key] = numerator / denominator if denominator else None
    aggregate["valid_hand_frames"] = valid_total
    aggregate["w_valid_hand_frames"] = sum(
        int(row.get("w_valid_hand_frames", 0) or 0) for row in rows
    )
    aggregate["wa_valid_hand_frames"] = sum(
        int(row.get("wa_valid_hand_frames", 0) or 0) for row in rows
    )
    return aggregate


def sample_path_for_seq(eval_root: Path, seq: str, sample_name: str) -> Path:
    return eval_root / f"seq_{seq}" / ".work" / sample_name / "sample.pt"


def fallback_flat_report(out_json: Path, seq: str) -> Path | None:
    candidate = out_json.parents[1] / f"wilor_hot3d_existing_ours_seq{seq}_both.json"
    return candidate if candidate.is_file() else None


def evaluate_seq(args: argparse.Namespace, seq: str) -> dict[str, Any]:
    out_json = args.output_dir / f"seq_{seq}_{args.hand}.json"
    cached_metrics = load_json(out_json) if args.reuse_existing and out_json.is_file() else None
    fallback = fallback_flat_report(out_json, seq) if args.reuse_existing else None
    fallback_metrics = load_json(fallback) if fallback is not None else None
    if cached_metrics is not None and has_current_global_metric_schema(cached_metrics):
        metrics = cached_metrics
    elif fallback_metrics is not None and has_current_global_metric_schema(fallback_metrics):
        metrics = fallback_metrics
        save_json(out_json, metrics)
    else:
        sample_path = sample_path_for_seq(args.eval_root, seq, args.sample_name)
        if not sample_path.is_file():
            raise FileNotFoundError(sample_path)
        metrics = evaluate(
            argparse.Namespace(
                sample_path=sample_path,
                out_json=None,
                out_prediction=None,
                image_root=args.image_root,
                wilor_root=args.wilor_root,
                checkpoint=args.checkpoint,
                mano_assets_root=args.mano_assets_root,
                manotorch_site_packages=args.manotorch_site_packages,
                device=args.device,
                hand=args.hand,
                batch_size=args.batch_size,
                rescale_factor=args.rescale_factor,
                camera_mode=args.camera_mode,
                max_frames=args.max_frames,
                fast=args.fast,
                dataset="hot3d",
                fps=None,
                eval_world=True,
            )
        )
        save_json(out_json, metrics)
    metrics = dict(metrics)
    metrics["seq"] = seq
    metrics["metrics_json"] = str(out_json)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate WiLoR on the existing HOT3D all12 sample.pt set.")
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--seq", action="append", help="Seq id to run. Defaults to the HaWoR all12 set.")
    parser.add_argument("--sample-name", default="regression_direct")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "reports/wilor_hot3d_existing_ours_all12")
    parser.add_argument("--out-json", type=Path, default=ROOT_DIR / "reports/wilor_hot3d_existing_ours_all12_both.json")
    parser.add_argument("--image-root", type=Path, default=DEFAULT_HOT3D_IMAGE_ROOT)
    parser.add_argument("--wilor-root", type=Path, default=DEFAULT_WILOR_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WILOR_ROOT / "pretrained_models" / "wilor_final.ckpt")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--manotorch-site-packages", default=os.environ.get("MANOTORCH_SITE_PACKAGES"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hand", choices=["right", "left", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument("--camera-mode", choices=["true-k", "wilor-demo"], default="true-k")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seqs = tuple(args.seq) if args.seq else DEFAULT_SEQS
    rows: list[dict[str, Any]] = []
    for index, seq in enumerate(seqs, start=1):
        print(f"[{index}/{len(seqs)}] evaluating seq_{seq}", flush=True)
        metrics = evaluate_seq(args, seq)
        rows.append(metrics)
        print(
            f"[{index}/{len(seqs)}] seq_{seq} mpvpe={metrics.get('mpvpe_abs_mm')} "
            f"valid={metrics.get('valid_hand_frames')}",
            flush=True,
        )

    report = {
        "kind": "wilor-both-on-existing-ours-hot3d-samples",
        "eval_root": str(args.eval_root.resolve()),
        "output_dir": str(args.output_dir),
        "seqs": list(seqs),
        "num_seqs": len(seqs),
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "world_metric_coordinate_frame": PSEUDO_WORLD_COORDINATE_FRAME,
        "world_alignment_transform": "Sim(3)",
        "metric_keys": list(METRIC_KEYS),
        "aggregate": weighted_average(rows),
        "per_seq": rows,
        "note": (
            "WiLoR inference uses our sample.pt data: sample['bbx_xys'], raw HOT3D processed images, "
            "and metrics selected by sample['mask']['hand_valid_mask']. W/WA use fixed "
            "c0 pseudo-world with one independent sequence-wide Sim(3) per hand: W fits "
            "each hand's first two valid frames and WA fits all valid frames for that hand."
        ),
    }
    save_json(args.out_json, report)
    print(json.dumps(report["aggregate"], indent=2, sort_keys=True), flush=True)
    print(args.out_json, flush=True)


if __name__ == "__main__":
    main()
