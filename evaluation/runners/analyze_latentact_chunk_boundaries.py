#!/usr/bin/env python3
"""Measure wrist discontinuities at direct LatentAct chunk boundaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hand_eval.generation.adapters import ManoDecoder, load_entry, load_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mano-assets-root", type=Path, default=Path("assets/mano_v1_2"))
    return parser.parse_args()


def resample(value: np.ndarray, frames: int) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if len(value) == frames:
        return value.copy()
    source = np.linspace(0.0, 1.0, len(value))
    target = np.linspace(0.0, 1.0, frames)
    flat = value.reshape(len(value), -1)
    result = np.stack([np.interp(target, source, flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return result.reshape((frames, *value.shape[1:]))


def step_summary(wrist: np.ndarray, boundaries: list[int]) -> dict[str, float]:
    steps = np.linalg.norm(np.diff(wrist, axis=0), axis=1) * 1000.0
    boundary_indices = np.asarray([value - 1 for value in boundaries], dtype=np.int64)
    boundary = steps[boundary_indices]
    keep = np.ones(len(steps), dtype=bool)
    keep[boundary_indices] = False
    interior = steps[keep]
    return {
        "boundary_jump_mm_mean": float(boundary.mean()),
        "boundary_jump_mm_max": float(boundary.max()),
        "interior_step_mm_mean": float(interior.mean()),
        "interior_step_mm_median": float(np.median(interior)),
        "boundary_to_interior_mean_ratio": float(boundary.mean() / max(interior.mean(), 1e-12)),
    }


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(path)
    return value


def main() -> int:
    args = parse_args()
    args.manifest = args.manifest.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = load_manifest(args.manifest)
    by_condition: dict[str, dict[str, Any]] = {}
    for entry in entries:
        by_condition.setdefault(entry.condition_id, {})[entry.method] = entry
    decoder = ManoDecoder(args.mano_assets_root.expanduser().resolve())
    rows: list[dict[str, Any]] = []
    out_of_grid_windows = 0
    total_windows = 0
    for condition_id, methods in sorted(by_condition.items()):
        latent_entry = methods["latentact_chunk_concat"]
        genhand_entry = methods["genhand"]
        latent, ground_truth = load_entry(latent_entry, decoder)
        genhand, _ = load_entry(genhand_entry, decoder, ground_truth_override=ground_truth)
        metadata_path = Path(
            str(latent_entry.options.get("metadata_path", latent_entry.prediction_path.with_name("metadata.json")))
        ).expanduser().resolve()
        metadata = read_json(metadata_path)
        segments = np.asarray(
            np.load(metadata_path.with_name("target_segments.npy")), dtype=np.int64
        )
        boundaries = segments[1:, 0].tolist()
        frames = latent.num_frames
        trajectories = {
            "genhand": resample(genhand.wrist_m[:, 1], frames),
            "latentact_chunk_concat": latent.wrist_m[:, 1],
            "ground_truth": resample(ground_truth.wrist_m[:, 1], frames),
        }
        row: dict[str, Any] = {
            "condition_id": condition_id,
            "native_frames": frames,
            "boundary_count": len(boundaries),
            "boundaries": json.dumps(boundaries),
            "fallback_count": len(metadata.get("fallback_windows", [])),
        }
        ranges = metadata.get("range_metadata", [])
        total_windows += len(ranges)
        current_out = 0
        for item in ranges:
            normalized = np.asarray(item.get("normalized_contact", []), dtype=np.float64)
            current_out += int(
                normalized.shape == (3,)
                and (np.any(normalized < 0.0) or np.any(normalized > 1.0))
            )
        out_of_grid_windows += current_out
        row["out_of_grid_window_count"] = current_out
        for method, trajectory in trajectories.items():
            for key, value in step_summary(trajectory, boundaries).items():
                row[f"{method}_{key}"] = value
        rows.append(row)

    csv_path = args.output_dir / "chunk_boundary_per_condition.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    aggregate: dict[str, Any] = {
        "condition_count": len(rows),
        "window_count": total_windows,
        "out_of_grid_window_count": out_of_grid_windows,
        "fallback_tail_window_count": int(sum(row["fallback_count"] for row in rows)),
    }
    for method in ("genhand", "latentact_chunk_concat", "ground_truth"):
        for key in (
            "boundary_jump_mm_mean",
            "boundary_jump_mm_max",
            "interior_step_mm_mean",
            "interior_step_mm_median",
            "boundary_to_interior_mean_ratio",
        ):
            aggregate[f"{method}_{key}_condition_mean"] = float(
                np.mean([row[f"{method}_{key}"] for row in rows])
            )
    json_path = args.output_dir / "chunk_boundary_summary.json"
    json_path.write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Per condition: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
