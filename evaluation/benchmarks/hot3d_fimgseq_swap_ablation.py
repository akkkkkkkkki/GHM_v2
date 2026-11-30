from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import h5py
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.aggregate import (  # noqa: E402
    MODEL_METRIC_KEYS,
    build_report,
    save_json,
)
from script.eval_metrics.direct_regression import (  # noqa: E402
    DEFAULT_DINOV2_CKPT_PATH,
    DEFAULT_DINOV2_REPO_PATH,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_T5_SNAPSHOT_PATH,
    instantiate_model,
    resolve_device,
    run_one as run_direct_regression_one,
)
from script.eval_metrics.materialize_reconstruction_samples import (  # noqa: E402
    materialize_one,
)
from demo.common import compose_config  # noqa: E402


DEFAULT_RUN_NAME = (
    "cam0_vel_120h5_reconstruction_4_20260701_145852"
    "__epoch174_fimgseq_swap"
)
DEFAULT_ORIGINAL_REPORT = (
    ROOT_DIR
    / "reports"
    / (
        "cam0_vel_120h5_reconstruction_4_20260701_145852"
        "__epoch174_ego_rand12_seed20260626_hot3d_test_ours.json"
    )
)
DEFAULT_ORIGINAL_EVAL_ROOT = (
    ROOT_DIR
    / "eval_out"
    / "hot3d"
    / "test"
    / (
        "cam0_vel_120h5_reconstruction_4_20260701_145852"
        "__epoch174_ego_rand12_seed20260626"
    )
)
DEFAULT_CKPT_PATH = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/runs/"
    "cam0_vel_120h5_reconstruction_4_20260701_145852/checkpoints/"
    "epoch174-val_loss_total48.8480.ckpt"
)
DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"
)
DEFAULT_TMP_H5_ROOT = Path("/tmp/hot3d_fimgseq_swap_eval/h5root")
DEFAULT_EVAL_ROOT = ROOT_DIR / "eval_out" / "hot3d" / "test" / DEFAULT_RUN_NAME
DEFAULT_REPORT_PREFIX = ROOT_DIR / "reports" / "hot3d_fimgseq_swap_epoch174"

SUMMARY_METRICS = (
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "pred_transl_l2_mm",
)
PER_HAND_METRICS = (
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "pred_transl_l2_mm",
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def normalize_seq(seq: str | int) -> str:
    return str(seq).removeprefix("seq_")


def seq_sort_key(seq: str) -> tuple[int, str]:
    value = normalize_seq(seq)
    return (int(value), value) if value.isdigit() else (10**12, value)


def select_seqs(report: dict[str, Any], explicit: list[str] | None, limit: int | None) -> list[str]:
    if explicit:
        seqs = [normalize_seq(seq) for seq in explicit]
    elif report.get("seqs"):
        seqs = [normalize_seq(seq) for seq in report["seqs"]]
    else:
        seqs = [normalize_seq(row["seq"]) for row in report.get("per_seq", [])]
    seqs = sorted(dict.fromkeys(seqs), key=seq_sort_key)
    if limit is not None:
        seqs = seqs[:limit]
    if not seqs:
        raise ValueError("No Hot3D seqs selected.")
    return seqs


def source_h5_path(seq: str, original_eval_root: Path, source_root: Path) -> Path:
    manifest_path = original_eval_root / f"seq_{seq}" / "manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        h5_value = manifest.get("h5_path")
        if h5_value:
            path = Path(h5_value)
            if path.is_file():
                return path
    path = source_root / "hot3d" / "test" / f"seq_{seq}.h5"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def copy_with_f_imgseq_swap(src: Path, dst: Path, overwrite: bool) -> dict[str, Any]:
    if dst.exists() and not overwrite:
        with h5py.File(dst, "r") as f:
            data = f["f_imgseq"]
            return {
                "src": str(src),
                "dst": str(dst),
                "shape": list(data.shape),
                "dtype": str(data.dtype),
                "reused": True,
            }

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    with h5py.File(dst, "r+") as f:
        if "f_imgseq" not in f:
            raise KeyError(f"{src} does not contain f_imgseq")
        data = f["f_imgseq"]
        if data.ndim != 3 or int(data.shape[1]) != 2:
            raise ValueError(f"Expected f_imgseq shape (T,2,C), got {data.shape} in {src}")
        original = data[:]
        swapped = original[:, [1, 0], :]
        data[...] = swapped
        f.attrs["debug_f_imgseq_lr_swapped"] = True
    return {
        "src": str(src),
        "dst": str(dst),
        "shape": list(swapped.shape),
        "dtype": str(swapped.dtype),
        "reused": False,
    }


def materialize_swapped_samples(args: argparse.Namespace, seqs: list[str]) -> list[Path]:
    materialize_args = argparse.Namespace(
        ckpt_path=args.ckpt_path,
        packages_root=args.tmp_h5_root,
        out_root=args.eval_root.parents[2],
        text=None,
        seed=args.seed,
        config_name=args.config_name,
        exp=args.exp,
    )
    data_dirs = []
    for seq in seqs:
        data_dirs.append(materialize_one(materialize_args, "hot3d", "test", seq, args.eval_root.name))
    return data_dirs


def run_direct_regression(args: argparse.Namespace, data_dirs: list[Path]) -> None:
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    model_args = argparse.Namespace(
        ckpt_path=args.ckpt_path,
        exp=args.exp,
        scene_local_repo_path=str(DEFAULT_DINOV2_REPO_PATH),
        scene_local_checkpoint_path=str(DEFAULT_DINOV2_CKPT_PATH),
        text_local_pretrained_path=str(DEFAULT_T5_SNAPSHOT_PATH),
        text_cache_dir=str(DEFAULT_HF_CACHE_DIR),
        text_local_files_only=True,
    )
    cfg = compose_config(model_args)
    model, _ = instantiate_model(cfg, args.ckpt_path, device)

    for data_dir in data_dirs:
        out_dir = data_dir.parent / "regression_direct"
        run_direct_regression_one(model, data_dir, out_dir, device, text=None)


def aggregate_model_metrics(args: argparse.Namespace, seqs: list[str]) -> dict[str, Any]:
    report_args = argparse.Namespace(
        eval_root=args.eval_root,
        kind="model",
        seq=seqs,
        out_json=None,
        device=args.metrics_device,
        mano_assets_root=args.mano_assets_root,
        prediction_name="regression_direct",
        sample_name="reconstruction",
        hamer_output_name="hamer_tokenout",
        hamer_root=None,
        hamer_checkpoint=None,
        batch_size=512,
        dataset="auto",
        rescale_factor=None,
        reuse_existing=False,
    )
    return build_report(report_args)


def rows_by_seq(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {normalize_seq(row["seq"]): row for row in report.get("per_seq", [])}


def weighted_average(rows: list[dict[str, Any]], metrics: tuple[str, ...]) -> dict[str, float | None]:
    total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in rows)
    out: dict[str, float | None] = {"valid_hand_frames": float(total)}
    for metric in metrics:
        numerator = 0.0
        denominator = 0
        for row in rows:
            value = row.get(metric)
            valid = int(row.get("valid_hand_frames", 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        out[metric] = numerator / denominator if denominator else None
    return out


def per_hand_aggregate(report: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    out = {}
    for hand in ("left", "right"):
        hand_rows = []
        for row in report.get("per_seq", []):
            hand_metrics = dict(row.get("per_hand", {}).get(hand, {}))
            hand_metrics["seq"] = row.get("seq")
            hand_rows.append(hand_metrics)
        aggregate = weighted_average(hand_rows, PER_HAND_METRICS)
        aggregate["valid_hand_frames"] = int(aggregate["valid_hand_frames"] or 0)
        out[hand] = aggregate
    return out


def delta_dict(before: dict[str, Any], after: dict[str, Any], metrics: tuple[str, ...]) -> dict[str, float | None]:
    out = {}
    for metric in metrics:
        if before.get(metric) is None or after.get(metric) is None:
            out[metric] = None
        else:
            out[metric] = float(after[metric]) - float(before[metric])
    return out


def build_comparison(original: dict[str, Any], swapped: dict[str, Any], seqs: list[str]) -> dict[str, Any]:
    original_by_seq = rows_by_seq(original)
    swapped_by_seq = rows_by_seq(swapped)
    original_rows = [original_by_seq[seq] for seq in seqs]
    swapped_rows = [swapped_by_seq[seq] for seq in seqs]
    original_subset = {
        "aggregate": weighted_average(original_rows, SUMMARY_METRICS),
        "per_seq": original_rows,
    }
    swapped_subset = {
        "aggregate": weighted_average(swapped_rows, SUMMARY_METRICS),
        "per_seq": swapped_rows,
    }
    original_hand = per_hand_aggregate(original_subset)
    swapped_hand = per_hand_aggregate(swapped_subset)

    per_seq = []
    for seq in seqs:
        original_row = original_by_seq[seq]
        swapped_row = swapped_by_seq[seq]
        seq_row = {
            "seq": seq,
            "overall": {
                "original": {metric: original_row.get(metric) for metric in SUMMARY_METRICS},
                "swapped": {metric: swapped_row.get(metric) for metric in SUMMARY_METRICS},
                "delta": delta_dict(original_row, swapped_row, SUMMARY_METRICS),
            },
            "per_hand": {},
        }
        for hand in ("left", "right"):
            orig_hand_row = original_row.get("per_hand", {}).get(hand, {})
            swap_hand_row = swapped_row.get("per_hand", {}).get(hand, {})
            seq_row["per_hand"][hand] = {
                "original": {metric: orig_hand_row.get(metric) for metric in PER_HAND_METRICS},
                "swapped": {metric: swap_hand_row.get(metric) for metric in PER_HAND_METRICS},
                "delta": delta_dict(orig_hand_row, swap_hand_row, PER_HAND_METRICS),
                "valid_hand_frames": {
                    "original": orig_hand_row.get("valid_hand_frames"),
                    "swapped": swap_hand_row.get("valid_hand_frames"),
                },
            }
        per_seq.append(seq_row)

    return {
        "seqs": seqs,
        "overall": {
            "original": {metric: original_subset["aggregate"].get(metric) for metric in SUMMARY_METRICS},
            "swapped": {metric: swapped_subset["aggregate"].get(metric) for metric in SUMMARY_METRICS},
            "delta": delta_dict(original_subset["aggregate"], swapped_subset["aggregate"], SUMMARY_METRICS),
        },
        "per_hand": {
            hand: {
                "original": original_hand[hand],
                "swapped": swapped_hand[hand],
                "delta": delta_dict(original_hand[hand], swapped_hand[hand], PER_HAND_METRICS),
            }
            for hand in ("left", "right")
        },
        "per_seq": per_seq,
    }


def fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def metric_table_rows(before: dict[str, Any], after: dict[str, Any], delta: dict[str, Any]) -> list[str]:
    rows = []
    for metric in SUMMARY_METRICS:
        rows.append(
            "| "
            + " | ".join(
                [
                    metric,
                    fmt(before.get(metric)),
                    fmt(after.get(metric)),
                    fmt(delta.get(metric)),
                ]
            )
            + " |"
        )
    return rows


def write_markdown(path: Path, comparison: dict[str, Any], swapped_report_path: Path, csv_path: Path) -> None:
    lines = [
        "# Hot3D f_imgseq Left/Right Swap Ablation",
        "",
        f"- Swapped report: `{swapped_report_path}`",
        f"- Per-seq CSV: `{csv_path}`",
        f"- Seqs: {', '.join(comparison['seqs'])}",
        "",
        "## Overall",
        "",
        "| metric | original | f_imgseq swapped | swapped - original |",
        "|---|---:|---:|---:|",
        *metric_table_rows(
            comparison["overall"]["original"],
            comparison["overall"]["swapped"],
            comparison["overall"]["delta"],
        ),
        "",
        "## Per Hand Aggregate",
        "",
        "| hand | metric | original | f_imgseq swapped | swapped - original |",
        "|---|---|---:|---:|---:|",
    ]
    for hand in ("left", "right"):
        for metric in PER_HAND_METRICS:
            block = comparison["per_hand"][hand]
            lines.append(
                "| "
                + " | ".join(
                    [
                        hand,
                        metric,
                        fmt(block["original"].get(metric)),
                        fmt(block["swapped"].get(metric)),
                        fmt(block["delta"].get(metric)),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Per Seq Root MPJPE",
            "",
            "| seq | left orig | left swap | left delta | right orig | right swap | right delta |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparison["per_seq"]:
        left = row["per_hand"]["left"]
        right = row["per_hand"]["right"]
        metric = "mpjpe_root_relative_mm"
        lines.append(
            "| "
            + " | ".join(
                [
                    row["seq"],
                    fmt(left["original"].get(metric)),
                    fmt(left["swapped"].get(metric)),
                    fmt(left["delta"].get(metric)),
                    fmt(right["original"].get(metric)),
                    fmt(right["swapped"].get(metric)),
                    fmt(right["delta"].get(metric)),
                ]
            )
            + " |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, comparison: dict[str, Any]) -> None:
    fieldnames = [
        "seq",
        "hand",
        "valid_original",
        "valid_swapped",
    ]
    for metric in PER_HAND_METRICS:
        fieldnames.extend([f"{metric}_original", f"{metric}_swapped", f"{metric}_delta"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seq_row in comparison["per_seq"]:
            for hand in ("left", "right"):
                block = seq_row["per_hand"][hand]
                row = {
                    "seq": seq_row["seq"],
                    "hand": hand,
                    "valid_original": block["valid_hand_frames"]["original"],
                    "valid_swapped": block["valid_hand_frames"]["swapped"],
                }
                for metric in PER_HAND_METRICS:
                    row[f"{metric}_original"] = block["original"].get(metric)
                    row[f"{metric}_swapped"] = block["swapped"].get(metric)
                    row[f"{metric}_delta"] = block["delta"].get(metric)
                writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Hot3D f_imgseq left/right swap ablation.")
    parser.add_argument("--original-report", type=Path, default=DEFAULT_ORIGINAL_REPORT)
    parser.add_argument("--original-eval-root", type=Path, default=DEFAULT_ORIGINAL_EVAL_ROOT)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--tmp-h5-root", type=Path, default=DEFAULT_TMP_H5_ROOT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--report-prefix", type=Path, default=DEFAULT_REPORT_PREFIX)
    parser.add_argument("--seq", action="append", help="Seq id to run. Defaults to original report seqs.")
    parser.add_argument("--limit", type=int, help="Run only first N selected seqs.")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--metrics-device", default="cpu")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--exp", default="")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-direct-regression", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.original_report = args.original_report.resolve()
    args.original_eval_root = args.original_eval_root.resolve()
    args.ckpt_path = args.ckpt_path.resolve()
    args.source_root = args.source_root.resolve()
    args.tmp_h5_root = args.tmp_h5_root.resolve()
    args.eval_root = args.eval_root.resolve()
    args.report_prefix = args.report_prefix.resolve()

    original = load_json(args.original_report)
    seqs = select_seqs(original, args.seq, args.limit)

    swap_records = []
    for seq in seqs:
        src = source_h5_path(seq, args.original_eval_root, args.source_root)
        dst = args.tmp_h5_root / "hot3d" / "test" / f"seq_{seq}.h5"
        record = copy_with_f_imgseq_swap(src, dst, args.overwrite)
        record["seq"] = seq
        swap_records.append(record)
        print(f"[swap-h5] seq_{seq}: {record['shape']} -> {dst}", flush=True)

    data_dirs = materialize_swapped_samples(args, seqs)

    if not args.skip_direct_regression:
        run_direct_regression(args, data_dirs)

    swapped = aggregate_model_metrics(args, seqs)
    swapped_report_path = args.report_prefix.with_suffix(".swapped_report.json")
    save_json(swapped_report_path, swapped)

    comparison = build_comparison(original, swapped, seqs)
    comparison["original_report"] = str(args.original_report)
    comparison["original_eval_root"] = str(args.original_eval_root)
    comparison["swapped_eval_root"] = str(args.eval_root)
    comparison["swapped_report"] = str(swapped_report_path)
    comparison["swap_records"] = swap_records

    comparison_json_path = args.report_prefix.with_suffix(".comparison.json")
    csv_path = args.report_prefix.with_suffix(".per_seq_per_hand.csv")
    md_path = args.report_prefix.with_suffix(".md")
    save_json(comparison_json_path, comparison)
    write_csv(csv_path, comparison)
    write_markdown(md_path, comparison, swapped_report_path, csv_path)

    print(f"[done] swapped_report={swapped_report_path}", flush=True)
    print(f"[done] comparison_json={comparison_json_path}", flush=True)
    print(f"[done] markdown={md_path}", flush=True)
    print(f"[done] csv={csv_path}", flush=True)


if __name__ == "__main__":
    main()
