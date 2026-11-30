#!/usr/bin/env python3
"""Create an all333 native-C0 source report from direct-regression caches."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def numeric_seq(path: Path) -> int:
    return int(path.name.removeprefix("seq_"))


def sha256_paths(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        stat = path.stat()
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    source_run = args.source_run.expanduser().resolve()
    prediction_root = args.prediction_root.expanduser().resolve()
    samples = sorted(source_run.glob("seq_*/inputs/detector/sample.pt"), key=lambda p: numeric_seq(p.parents[2]))
    if len(samples) != 333:
        raise ValueError(f"Expected 333 detector samples under {source_run}, found {len(samples)}")
    rows = []
    sources = []
    for sample in samples:
        seq = str(numeric_seq(sample.parents[2]))
        prediction = prediction_root / f"seq_{seq}" / "predict_output.pt"
        cached_sample = prediction.parent / "sample.pt"
        if not prediction.is_file() or not cached_sample.is_file():
            raise FileNotFoundError(f"seq_{seq}: missing direct-regression cache under {prediction.parent}")
        rows.append({"seq": seq, "prediction": str(prediction), "sample": str(cached_sample)})
        sources.extend((sample, prediction, cached_sample))
    seqs = [row["seq"] for row in rows]
    payload = {
        "schema": "ours_hot3d_all333_native_c0_v1",
        "selection": "all333",
        "selection_sha256": sha256_paths(sources),
        "seqs": seqs,
        "prediction_route": "direct regression cache with ViPE camera-condition input",
        "shared_yolo": {"protocol_mask": "shared_hawor_yolo_detector", "per_seq": rows},
        "all_gt_valid": {"protocol_mask": "shared_hawor_yolo_detector", "per_seq": rows},
    }
    output = args.output_json.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
