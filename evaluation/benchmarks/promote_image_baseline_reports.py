from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DATASETS = (
    ("taco", "test"),
    ("oakink2clip", "val"),
    ("arctic", "train"),
    ("h2o", "test"),
    ("hot3d", "test"),
    ("hot3d", "train"),
)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def weighted_average(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    valid_total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in rows)
    aggregate: dict[str, Any] = {"valid_hand_frames": valid_total}
    for key in keys:
        numerator = 0.0
        denominator = 0
        for row in rows:
            value = row.get(key)
            valid = int(row.get("valid_hand_frames", 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        aggregate[key] = numerator / denominator if denominator else None
    return aggregate


def promote_one(
    reports_dir: Path,
    source_prefix: str,
    selection_prefix: str,
    output_prefix: str,
    dataset: str,
    split: str,
    baseline: str,
) -> Path:
    source_path = reports_dir / f"{source_prefix}_{dataset}_{split}_{baseline}_image_baseline.json"
    selection_path = reports_dir / f"{selection_prefix}_{dataset}_{split}_ours.json"
    output_path = reports_dir / f"{output_prefix}_{dataset}_{split}_{baseline}_image_baseline.json"
    source = load_json(source_path)
    selection = load_json(selection_path)
    selected_seqs = [str(seq).removeprefix("seq_") for seq in selection.get("seqs", [])]
    if not selected_seqs:
        raise ValueError(f"No seqs in selection report: {selection_path}")
    per_seq = source.get("per_seq")
    if not isinstance(per_seq, list):
        raise ValueError(f"No per_seq rows in source report: {source_path}")
    rows_by_seq = {
        str(row.get("seq", "")).removeprefix("seq_"): row
        for row in per_seq
        if isinstance(row, dict)
    }
    missing = [seq for seq in selected_seqs if seq not in rows_by_seq]
    if missing:
        raise ValueError(f"{source_path} is missing selected seqs: {missing}")
    selected_rows = [rows_by_seq[seq] for seq in selected_seqs]
    metric_keys = [str(key) for key in source.get("metric_keys", [])]
    if not metric_keys:
        raise ValueError(f"No metric_keys in source report: {source_path}")

    promoted = dict(source)
    promoted.update(
        {
            "eval_root": selection.get("eval_root", source.get("eval_root")),
            "seqs": selected_seqs,
            "num_seqs": len(selected_seqs),
            "aggregate": weighted_average(selected_rows, metric_keys),
            "per_seq": selected_rows,
            "baseline_tag": output_prefix,
            "derived_from_report": str(source_path.resolve()),
            "selection_report": str(selection_path.resolve()),
            "note": (
                f"{source.get('note', '')} Promoted into a checkpoint-independent baseline namespace; "
                "sequence selection follows selection_report."
            ).strip(),
        }
    )
    output_path.write_text(json.dumps(promoted, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote cached image-baseline reports into a checkpoint-independent report namespace."
    )
    parser.add_argument("--source-prefix", required=True)
    parser.add_argument("--selection-prefix", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = args.reports_dir.resolve()
    for dataset, split in DEFAULT_DATASETS:
        for baseline in ("hawor", "wilor"):
            path = promote_one(
                reports_dir,
                args.source_prefix,
                args.selection_prefix,
                args.output_prefix,
                dataset,
                split,
                baseline,
            )
            print(path)


if __name__ == "__main__":
    main()
