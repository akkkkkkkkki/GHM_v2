from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    diagnose as diagnose_model_prediction,
    has_current_global_metric_schema,
)
from script.eval_metrics.hamer_tokenout import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    evaluate as evaluate_hamer_tokenout,
)
from script.eval_metrics.hamer_cached_crops import get_rescale_factor  # noqa: E402
from script.eval_metrics.cam_metrics import (  # noqa: E402
    CAM_METRIC_KEYS,
    has_current_cam_metric_schema,
    resolve_eval_fps,
)


WORLD_METRIC_KEYS = ("w_mpjpe_mm", "wa_mpjpe_mm")
JOINT_ONLY_METRIC_KEYS = (
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    *CAM_METRIC_KEYS,
)


MODEL_METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    *CAM_METRIC_KEYS,
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "pred_transl_l2_mm",
    "oracle_gt_pred_cam_mpjpe_abs_mm",
    "oracle_gt_pred_cam_mpjpe_root_relative_mm",
    "oracle_pred_cam_gt_pose_mpjpe_abs_mm",
)

HAMER_TOKENOUT_METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    *CAM_METRIC_KEYS,
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "root_transl_l2_mm",
    "fullcam_t_vs_gt_root_l2_mm",
)


def seq_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    if name.startswith("seq_"):
        value = name.removeprefix("seq_")
        if value.isdigit():
            return int(value), name
    return 10**12, name


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected {path} to contain a JSON object.")
    return payload


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def find_seq_dirs(eval_root: Path, seqs: list[str] | None) -> list[Path]:
    if seqs:
        seq_dirs = [eval_root / f"seq_{seq.removeprefix('seq_')}" for seq in seqs]
    else:
        seq_dirs = sorted(eval_root.glob("seq_*"), key=seq_sort_key)
    missing = [path for path in seq_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing seq dirs: {[str(path) for path in missing]}")
    if not seq_dirs:
        raise FileNotFoundError(f"No seq_* dirs under {eval_root}")
    return seq_dirs


def weighted_average(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float | None]:
    valid_total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in rows)
    accel_total = sum(int(row.get("valid_accel_triplets", 0) or 0) for row in rows)
    rte_total = sum(int(row.get("valid_rte_frames", 0) or 0) for row in rows)
    aggregate: dict[str, float | None] = {}
    for key in keys:
        numerator = 0.0
        denominator = 0
        if key == "cam_accel_error_mps2":
            weight_key = "valid_accel_triplets"
        elif key == "cam_rte_percent":
            weight_key = "valid_rte_frames"
        elif key == "w_mpjpe_mm":
            weight_key = "w_valid_hand_frames"
        elif key == "wa_mpjpe_mm":
            weight_key = "wa_valid_hand_frames"
        else:
            weight_key = "valid_hand_frames"
        for row in rows:
            value = row.get(key)
            valid = int(row.get(weight_key, 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        aggregate[key] = numerator / denominator if denominator else None
    aggregate["valid_hand_frames"] = float(valid_total)
    aggregate["valid_accel_triplets"] = float(accel_total)
    aggregate["valid_rte_frames"] = float(rte_total)
    aggregate["w_valid_hand_frames"] = float(
        sum(int(row.get("w_valid_hand_frames", 0) or 0) for row in rows)
    )
    aggregate["wa_valid_hand_frames"] = float(
        sum(int(row.get("wa_valid_hand_frames", 0) or 0) for row in rows)
    )
    return aggregate


def evaluate_model_rows(args: argparse.Namespace, seq_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for seq_dir in seq_dirs:
        data_dir = seq_dir / ".work" / args.prediction_name
        metrics = diagnose_model_prediction(
            argparse.Namespace(
                data_dir=data_dir,
                sample=None,
                prediction=None,
                out_json=None,
                device=args.device,
                mano_assets_root=args.mano_assets_root,
                dataset=getattr(args, "dataset", None),
                fps=getattr(args, "fps", None),
                eval_world=getattr(args, "eval_world", False),
            )
        )
        metrics["seq"] = seq_dir.name.removeprefix("seq_")
        metrics["data_dir"] = str(data_dir)
        rows.append(metrics)
    return rows


def evaluate_hamer_rows(args: argparse.Namespace, seq_dirs: list[Path]) -> list[dict[str, Any]]:
    rows = []
    rescale_factor, resolved_dataset = get_rescale_factor(args.eval_root, args.dataset, args.rescale_factor)
    args.resolved_dataset = resolved_dataset
    args.resolved_rescale_factor = rescale_factor
    _, expected_fps, _ = resolve_eval_fps(
        resolved_dataset,
        getattr(args, "fps", None),
        args.eval_root,
    )
    for seq_dir in seq_dirs:
        out_json = seq_dir / ".work" / args.hamer_output_name / "metrics.json"
        cached_metrics = load_json(out_json) if args.reuse_existing and out_json.is_file() else None
        cache_is_current = (
            cached_metrics is not None
            and has_current_cam_metric_schema(cached_metrics, expected_fps)
            and (
                not getattr(args, "eval_world", False)
                or has_current_global_metric_schema(cached_metrics)
            )
        )
        if cache_is_current:
            metrics = cached_metrics
        else:
            sample_path = seq_dir / ".work" / args.sample_name / "sample.pt"
            metrics = evaluate_hamer_tokenout(
                argparse.Namespace(
                    sample_path=sample_path,
                    out_json=out_json,
                    hamer_root=args.hamer_root,
                    checkpoint=args.hamer_checkpoint,
                    mano_assets_root=args.mano_assets_root,
                    device=args.device,
                    batch_size=args.batch_size,
                    rescale_factor=rescale_factor,
                    dataset=resolved_dataset,
                    fps=getattr(args, "fps", None),
                    eval_world=getattr(args, "eval_world", False),
                )
            )
            save_json(out_json, metrics)
        metrics["seq"] = seq_dir.name.removeprefix("seq_")
        metrics["metrics_json"] = str(out_json)
        rows.append(metrics)
    return rows


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    eval_root = args.eval_root.resolve()
    seq_dirs = find_seq_dirs(eval_root, args.seq)
    if args.kind == "model":
        rows = evaluate_model_rows(args, seq_dirs)
        base_metric_keys = (
            JOINT_ONLY_METRIC_KEYS
            if str(getattr(args, "dataset", "")).lower() == "egodex"
            else MODEL_METRIC_KEYS
        )
        metric_keys = tuple(
            key
            for key in base_metric_keys
            if getattr(args, "eval_world", False) or key not in WORLD_METRIC_KEYS
        )
        source_name = args.prediction_name
    elif args.kind == "hamer-tokenout":
        rows = evaluate_hamer_rows(args, seq_dirs)
        base_metric_keys = (
            JOINT_ONLY_METRIC_KEYS
            if str(getattr(args, "resolved_dataset", "")).lower() == "egodex"
            else HAMER_TOKENOUT_METRIC_KEYS
        )
        metric_keys = tuple(
            key
            for key in base_metric_keys
            if getattr(args, "eval_world", False) or key not in WORLD_METRIC_KEYS
        )
        source_name = args.hamer_output_name
    else:
        raise ValueError(f"Unsupported kind: {args.kind}")

    aggregate = weighted_average(rows, metric_keys)
    aggregate["valid_hand_frames"] = int(aggregate["valid_hand_frames"] or 0)
    aggregate["valid_accel_triplets"] = int(aggregate["valid_accel_triplets"] or 0)
    aggregate["valid_rte_frames"] = int(aggregate["valid_rte_frames"] or 0)
    aggregate["w_valid_hand_frames"] = int(aggregate["w_valid_hand_frames"] or 0)
    aggregate["wa_valid_hand_frames"] = int(aggregate["wa_valid_hand_frames"] or 0)
    fps_values = {float(row["eval_fps"]) for row in rows if row.get("eval_fps") is not None}
    report_fps = next(iter(fps_values)) if len(fps_values) == 1 else None
    fps_sources = {str(row["eval_fps_source"]) for row in rows if row.get("eval_fps_source") is not None}
    report_fps_source = next(iter(fps_sources)) if len(fps_sources) == 1 else None
    joint_definitions = {str(row["joint_definition"]) for row in rows if row.get("joint_definition") is not None}
    report_joint_definition = next(iter(joint_definitions)) if len(joint_definitions) == 1 else None
    aggregate["eval_fps"] = report_fps

    return {
        "kind": args.kind,
        "eval_root": str(eval_root),
        "source_name": source_name,
        "seqs": [path.name.removeprefix("seq_") for path in seq_dirs],
        "num_seqs": len(seq_dirs),
        "world_alignment_schema": (
            PSEUDO_WORLD_ALIGNMENT_SCHEMA
            if getattr(args, "eval_world", False)
            else None
        ),
        "world_metric_coordinate_frame": (
            PSEUDO_WORLD_COORDINATE_FRAME
            if getattr(args, "eval_world", False)
            else None
        ),
        "world_alignment_transform": (
            "Sim(3)" if getattr(args, "eval_world", False) else None
        ),
        "metric_keys": list(metric_keys),
        "aggregate": aggregate,
        "per_seq": rows,
        "hamer_dataset": getattr(args, "resolved_dataset", None),
        "hamer_rescale_factor": getattr(args, "resolved_rescale_factor", None),
        "eval_world": bool(getattr(args, "eval_world", False)),
        "eval_fps": report_fps,
        "eval_fps_source": report_fps_source,
        "joint_definition": report_joint_definition,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate reconstruction/regression metrics or HaMeR tokenout metrics over eval_out seq dirs.",
    )
    parser.add_argument("--eval-root", type=Path, required=True, help="Path like eval_out/taco/test/<run>.")
    parser.add_argument("--kind", choices=["model", "hamer-tokenout"], required=True)
    parser.add_argument("--seq", action="append", help="Optional seq id, e.g. --seq 0 --seq 9. Defaults to all seq_*.")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")

    parser.add_argument(
        "--prediction-name",
        default="reconstruction",
        help="For --kind model, read .work/<prediction-name>.",
    )

    parser.add_argument(
        "--sample-name",
        default="reconstruction",
        help="For HaMeR tokenout, read cached f_imgseq from .work/<sample-name>/sample.pt.",
    )
    parser.add_argument(
        "--hamer-output-name",
        default="hamer_tokenout",
        help="For HaMeR tokenout, write/read .work/<hamer-output-name>/metrics.json.",
    )
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--hamer-checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dataset", default="auto", help="Dataset name for HaMeR crop scaling; defaults to infer from eval-root.")
    parser.add_argument("--fps", type=float, help="Override the dataset FPS used by acceleration error.")
    parser.add_argument(
        "--eval-world",
        action="store_true",
        help="Also compute c0 pseudo-world HaWoR W/WA-MPJPE with Sim(3).",
    )
    parser.add_argument("--rescale-factor", type=float, default=None)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="For HaMeR tokenout, reuse existing per-seq metrics JSON instead of recomputing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out_json is not None:
        save_json(args.out_json, report)


if __name__ == "__main__":
    main()
