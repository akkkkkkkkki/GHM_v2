#!/usr/bin/env python3
"""Rank historical auto-eval predictions against official HOT3D v7 GT."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


HAND_WEIGHTS = {"left": 0.25, "right": 0.25, "both": 0.5}
METRICS = (
    "mpjpe_abs_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    "cam_accel_error_mps2",
)
STEP_RE = re.compile(r"step_(\d+)$")


def scope(report: dict[str, Any], hand: str) -> dict[str, Any]:
    return report["aggregate"] if hand == "both" else report["per_hand"][hand]


def score(report: dict[str, Any], reference: dict[str, Any]) -> float:
    total = 0.0
    weight_total = 0.0
    for hand, hand_weight in HAND_WEIGHTS.items():
        current = scope(report, hand)
        target = scope(reference, hand)
        for metric in METRICS:
            value = float(current[metric])
            denominator = float(target[metric])
            if not math.isfinite(value) or not math.isfinite(denominator) or denominator <= 0:
                raise ValueError(f"Invalid {hand}/{metric}: {value}/{denominator}")
            weight = hand_weight / len(METRICS)
            total += weight * math.log(max(value, 1e-12) / denominator)
            weight_total += weight
    return math.exp(total / weight_total)


def checkpoint_steps(run_dir: Path) -> set[int]:
    result = set()
    for path in run_dir.rglob("*.ckpt"):
        matches = re.findall(r"(?:step)?(\d{5,8})", path.stem)
        if matches:
            result.add(int(matches[-1]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore-root", type=Path, required=True)
    parser.add_argument("--handflow-report", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.handflow_report.read_text())
    available = checkpoint_steps(args.run_dir)
    rows = []
    for path in sorted(args.rescore_root.glob("step_*/ours_common70.json")):
        match = STEP_RE.search(path.parent.name)
        if match is None:
            continue
        step = int(match.group(1))
        report = json.loads(path.read_text())
        rows.append(
            {
                "step": step,
                "score": score(report, reference),
                "checkpoint_available_by_step_filename": step in available,
                "report": str(path),
                "both": {key: scope(report, "both").get(key) for key in METRICS},
                "left": {key: scope(report, "left").get(key) for key in METRICS},
                "right": {key: scope(report, "right").get(key) for key in METRICS},
            }
        )
    rows.sort(key=lambda row: (row["score"], -row["step"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    payload = {
        "schema": "auto-eval-official-v7-common70-ranking-v1",
        "lower_is_better": True,
        "score_definition": (
            "same hand/metric weighted geometric Ours-to-HandFlow ratio as best_keeper; "
            "official-v7 common70 camera MPJPE, PA, C0 W/WA, and acceleration"
        ),
        "evaluated_steps": len(rows),
        "top3": rows[:3],
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"evaluated={len(rows)}")
    for row in rows[:10]:
        print(
            f"rank={row['rank']} step={row['step']} score={row['score']:.6f} "
            f"checkpoint={row['checkpoint_available_by_step_filename']}"
        )
    print(args.out)


if __name__ == "__main__":
    main()
