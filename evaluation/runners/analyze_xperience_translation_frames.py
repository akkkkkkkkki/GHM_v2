#!/usr/bin/env python3
"""Frame-weighted absolute and delta translation audit for packaged Xperience."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_ROOT = Path("/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience")
SPACES = ("camera", "world")
QUANTILES = np.asarray([0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
RELATIVE_THRESHOLDS_M = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
STEP_THRESHOLDS_M = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1)


def _empty_counts(thresholds: tuple[float, ...]) -> dict[float, int]:
    return {threshold: 0 for threshold in thresholds}


def analyze_chunk(paths: list[str], stride: int) -> dict[str, Any]:
    samples = {
        space: {"absolute_xyz": [], "absolute_norm": [], "relative_norm": [], "step_norm": []}
        for space in SPACES
    }
    counts = {
        space: {
            "valid_hand_frames": 0,
            "adjacent_valid_pairs": 0,
            "relative_total": 0,
            "relative_ge": _empty_counts(RELATIVE_THRESHOLDS_M),
            "step_total": 0,
            "step_ge": _empty_counts(STEP_THRESHOLDS_M),
        }
        for space in SPACES
    }
    failures: list[dict[str, str]] = []
    for path_text in paths:
        try:
            with h5py.File(path_text, "r") as h5_file:
                seq_idx = int(
                    h5_file.attrs.get(
                        "seq_idx",
                        h5_file.attrs.get("join_key", Path(path_text).stem.removeprefix("seq_")),
                    )
                )
                valid = np.asarray(h5_file["mask/hand_valid_mask"], dtype=np.bool_)
                translations = {
                    "camera": np.asarray(h5_file["mano_params_c/transl"], dtype=np.float32),
                    "world": np.asarray(h5_file["mano_params_w/transl"], dtype=np.float32),
                }
            for hand_index in range(2):
                frame_indices = np.flatnonzero(valid[:, hand_index])
                if not frame_indices.size:
                    continue
                # Hash-like phase avoids the short-action bias of always sampling frame zero.
                phase = (seq_idx * 17 + hand_index * 7) % stride
                selected = (frame_indices + phase) % stride == 0
                for space in SPACES:
                    values = translations[space][frame_indices, hand_index].astype(np.float64)
                    if not np.isfinite(values).all():
                        raise ValueError(f"non-finite {space} transl")
                    relative = np.linalg.norm(values - values[0], axis=1)
                    counts[space]["valid_hand_frames"] += int(values.shape[0])
                    counts[space]["relative_total"] += int(relative.size)
                    for threshold in RELATIVE_THRESHOLDS_M:
                        counts[space]["relative_ge"][threshold] += int(
                            np.count_nonzero(relative >= threshold)
                        )
                    if np.any(selected):
                        sampled = values[selected]
                        samples[space]["absolute_xyz"].append(sampled.astype(np.float32))
                        samples[space]["absolute_norm"].append(
                            np.linalg.norm(sampled, axis=1).astype(np.float32)
                        )
                        samples[space]["relative_norm"].append(relative[selected].astype(np.float32))

                    adjacent = np.diff(frame_indices) == 1
                    if not np.any(adjacent):
                        continue
                    steps = np.linalg.norm(np.diff(values, axis=0)[adjacent], axis=1)
                    step_frames = frame_indices[1:][adjacent]
                    counts[space]["adjacent_valid_pairs"] += int(steps.size)
                    counts[space]["step_total"] += int(steps.size)
                    for threshold in STEP_THRESHOLDS_M:
                        counts[space]["step_ge"][threshold] += int(
                            np.count_nonzero(steps >= threshold)
                        )
                    step_selected = (step_frames + phase) % stride == 0
                    if np.any(step_selected):
                        samples[space]["step_norm"].append(steps[step_selected].astype(np.float32))
        except Exception as exc:
            failures.append({"path": path_text, "error": repr(exc)})

    packed: dict[str, Any] = {"counts": counts, "failures": failures, "samples": {}}
    for space in SPACES:
        packed["samples"][space] = {}
        for name, chunks in samples[space].items():
            shape = (0, 3) if name == "absolute_xyz" else (0,)
            packed["samples"][space][name] = (
                np.concatenate(chunks, axis=0) if chunks else np.empty(shape, dtype=np.float32)
            )
    return packed


def summarize(array: np.ndarray, scale: float, unit: str) -> dict[str, Any]:
    values = np.asarray(array, dtype=np.float64) * scale
    quantiles = np.percentile(values, QUANTILES)
    return {
        "sample_count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "unit": unit,
        "quantiles": {
            f"p{int(q):02d}": float(value)
            for q, value in zip(QUANTILES, quantiles, strict=True)
        },
    }


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--chunks", type=int, default=64)
    parser.add_argument("--sample-stride", type=int, default=16)
    parser.add_argument("--exact-length", type=int, default=None)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    output = (
        args.output.expanduser().resolve()
        if args.output
        else root / "manifests/xperience_translation_frame_audit.json"
    )
    manifest = root / "manifests/xperience_actions.jsonl"
    if args.exact_length is not None and manifest.exists():
        paths = []
        with manifest.open("r", encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if int(item["length"]) == args.exact_length:
                    paths.append(root / item["output_relpath"])
    else:
        paths = sorted((root / "main").glob("*/*.h5"), key=lambda p: int(p.stem[4:]))
        if args.exact_length is not None:
            selected = []
            for path in paths:
                with h5py.File(path, "r") as h5_file:
                    if int(h5_file.attrs["length"]) == args.exact_length:
                        selected.append(path)
            paths = selected
    chunks = [list(map(str, paths[index :: args.chunks])) for index in range(args.chunks)]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        partials = list(executor.map(analyze_chunk, chunks, [args.sample_stride] * len(chunks)))

    report: dict[str, Any] = {
        "schema_version": "xperience_translation_frame_audit_v1",
        "root": str(root),
        "actions": len(paths),
        "sample_stride": args.sample_stride,
        "sampling_note": "Deterministic ~1/N frame sample; exact threshold counts over all valid frames/pairs",
        "weighting_note": "Frame weighted over packaged action clips, including overlap between clips",
        "failures": sum((partial["failures"] for partial in partials), []),
        "spaces": {},
    }
    for space in SPACES:
        count = {
            key: sum(int(partial["counts"][space][key]) for partial in partials)
            for key in ("valid_hand_frames", "adjacent_valid_pairs", "relative_total", "step_total")
        }
        relative_ge = {
            threshold: sum(
                int(partial["counts"][space]["relative_ge"][threshold])
                for partial in partials
            )
            for threshold in RELATIVE_THRESHOLDS_M
        }
        step_ge = {
            threshold: sum(
                int(partial["counts"][space]["step_ge"][threshold])
                for partial in partials
            )
            for threshold in STEP_THRESHOLDS_M
        }
        data = {
            name: np.concatenate([partial["samples"][space][name] for partial in partials])
            for name in ("absolute_xyz", "absolute_norm", "relative_norm", "step_norm")
        }
        report["spaces"][space] = {
            **count,
            "absolute_x_cm": summarize(data["absolute_xyz"][:, 0], 100.0, "cm"),
            "absolute_y_cm": summarize(data["absolute_xyz"][:, 1], 100.0, "cm"),
            "absolute_z_cm": summarize(data["absolute_xyz"][:, 2], 100.0, "cm"),
            "absolute_norm_cm": summarize(data["absolute_norm"], 100.0, "cm"),
            "relative_to_action_first_cm": summarize(data["relative_norm"], 100.0, "cm"),
            "adjacent_step_mm": summarize(data["step_norm"], 1000.0, "mm/frame"),
            "relative_thresholds": {
                f"ge_{threshold * 100:g}_cm": {
                    "count": relative_ge[threshold],
                    "fraction": relative_ge[threshold] / count["relative_total"],
                }
                for threshold in RELATIVE_THRESHOLDS_M
            },
            "step_thresholds": {
                f"ge_{threshold * 1000:g}_mm": {
                    "count": step_ge[threshold],
                    "fraction": step_ge[threshold] / count["step_total"],
                }
                for threshold in STEP_THRESHOLDS_M
            },
        }
    atomic_json(output, report)
    print(f"actions={len(paths)} failures={len(report['failures'])} report={output}")
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
