from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


METRICS = (
    ("abs", "mpjpe_abs_mm"),
    ("root", "mpjpe_root_relative_mm"),
    ("PA", "pa_mpjpe_mm"),
    ("W (c0)", "w_mpjpe_mm"),
    ("WA (c0)", "wa_mpjpe_mm"),
    ("Cam RTE (%)", "cam_rte_percent"),
    ("Accel", "cam_accel_error_mps2"),
    ("PA-AUC", "pa_joint_auc_0_50"),
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def fmt(value: Any, key: str | None = None) -> str:
    if value is None:
        return "-"
    del key
    return f"{float(value):.2f}"


def report_metric(aggregate: dict[str, Any], key: str) -> Any:
    return aggregate.get(key)


def parse_row(raw: str) -> tuple[str, str, Path, Path]:
    parts = raw.split(":")
    if len(parts) != 4:
        raise ValueError("Expected --row DATASET:SPLIT:OURS_JSON:HAMER_JSON")
    dataset, split, ours, hamer = parts
    return dataset, split, Path(ours), Path(hamer)


def build_row(dataset: str, split: str, ours_path: Path, hamer_path: Path) -> dict[str, Any]:
    ours = load_json(ours_path)
    hamer = load_json(hamer_path)
    ours_agg = ours["aggregate"]
    hamer_agg = hamer["aggregate"]
    return {
        "dataset": dataset,
        "split": split,
        "seqs": ours.get("seqs", []),
        "valid_hand_frames": {
            "ours": int(ours_agg.get("valid_hand_frames", 0) or 0),
            "hamer": int(hamer_agg.get("valid_hand_frames", 0) or 0),
        },
        "ours_json": str(ours_path),
        "hamer_json": str(hamer_path),
        "ours_source": ours.get("source_name"),
        "hamer_source": hamer.get("source_name"),
        "hamer_rescale_factor": hamer.get("hamer_rescale_factor"),
        "metrics": build_metric_comparison(ours_agg, hamer_agg),
    }


def build_metric_comparison(
    ours_agg: dict[str, Any],
    hamer_agg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    metrics: dict[str, dict[str, Any]] = {}
    for label, key in METRICS:
        ours_value = report_metric(ours_agg, key)
        hamer_value = report_metric(hamer_agg, key)
        metrics[label] = {
            "ours": ours_value,
            "hamer": hamer_value,
            "delta_ours_minus_hamer": (
                float(ours_value) - float(hamer_value)
                if ours_value is not None and hamer_value is not None
                else None
            ),
        }
    return metrics


def build_markdown(payload: dict[str, Any]) -> str:
    metric_headers = " | ".join(
        cell
        for label, _ in METRICS
        for cell in (f"ours {label}", f"HaMeR {label}")
    )
    lines = [
        f"# {payload['title']}",
        "",
        f"- run: `{payload['run']}`",
        f"- ckpt: `{payload['ckpt']}`",
        f"- sampling: `{payload['sampling']}`",
        "- abs/root/PA use moving-camera coordinates; W/WA (GT-ext C0) are evaluator-side diagnostics that transform prediction and GT from every Ct to fixed C0 with time-varying GT camera extrinsics, then fit one sequence-wide Sim(3) per hand (W: first two valid frames, WA: all valid frames); they are not native-C0/world predictions",
        "- acceleration uses valid triplets, Cam RTE valid trajectory frames, and other metrics valid hand frames",
        "",
        f"| dataset | split | seqs | valid | {metric_headers} |",
        "|---|---:|---|---:|" + "---:|" * (2 * len(METRICS)),
    ]
    for row in payload["rows"]:
        metrics = row["metrics"]
        seqs = ",".join(str(seq) for seq in row["seqs"])
        valid = row["valid_hand_frames"]["ours"]
        values = " | ".join(
            value
            for label, key in METRICS
            for value in (fmt(metrics[label]["ours"], key), fmt(metrics[label]["hamer"], key))
        )
        lines.append(f"| {row['dataset']} | {row['split']} | `{seqs}` | {valid} | {values} |")
    lines.extend(
        [
            "",
            "## Sources",
            "",
        ]
    )
    for row in payload["rows"]:
        lines.append(
            f"- {row['dataset']}/{row['split']}: ours `{row['ours_json']}`, "
            f"HaMeR `{row['hamer_json']}`, HaMeR rescale `{row['hamer_rescale_factor']}`"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a wide comparison table from aggregate eval JSON files.")
    parser.add_argument("--row", action="append", required=True, help="DATASET:SPLIT:OURS_JSON:HAMER_JSON")
    parser.add_argument("--title", default="Eval Comparison")
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--sampling", required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = {
        "title": args.title,
        "run": args.run,
        "ckpt": args.ckpt,
        "sampling": args.sampling,
        "rows": [build_row(*parse_row(raw)) for raw in args.row],
    }
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(build_markdown(payload), encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.out_md)


if __name__ == "__main__":
    main()
