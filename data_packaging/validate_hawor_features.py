from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def _natural_pt_key(path: Path) -> tuple[int, int | str]:
    stem = path.stem
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def _as_int(value: Any) -> int:
    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())
    return int(value)


def _scan_split(input_dir: Path | None, output_dir: Path, max_examples: int) -> dict[str, Any]:
    expected = {path.name for path in input_dir.glob("*.pt")} if input_dir is not None else set()
    outputs = sorted(output_dir.glob("*.pt"), key=_natural_pt_key)
    actual = {path.name for path in outputs}

    report: dict[str, Any] = {
        "input_dir": str(input_dir) if input_dir is not None else None,
        "output_dir": str(output_dir),
        "expected_count": len(expected) if input_dir is not None else None,
        "actual_count": len(actual),
        "missing_outputs": sorted(expected - actual)[:max_examples] if input_dir is not None else [],
        "extra_outputs": sorted(actual - expected)[:max_examples] if input_dir is not None else [],
        "load_errors": [],
        "small_files_lt_100k": [],
        "missing_keys": [],
        "bad_shapes": [],
        "nonfinite": [],
        "all_zero_sequences": [],
        "shape_counts": Counter(),
        "length_counts": Counter(),
        "dtype_counts": Counter(),
        "total_missing_images": 0,
        "total_unreadable_images": 0,
        "files_with_image_warnings": [],
    }
    zero_rows: list[tuple[int, int, int, int, str]] = []

    for path in outputs:
        size = path.stat().st_size
        if size < 100_000:
            report["small_files_lt_100k"].append({"file": path.name, "size": size})
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            report["load_errors"].append(
                {
                    "file": path.name,
                    "size": size,
                    "error": type(exc).__name__,
                    "message": str(exc)[:240],
                }
            )
            continue

        required = {"f_imgseq", "bbx_xys", "length", "meta", "hawor_meta"}
        missing_keys = sorted(required - set(data.keys()))
        if missing_keys:
            report["missing_keys"].append({"file": path.name, "missing": missing_keys})
            continue

        f_imgseq = data["f_imgseq"]
        if not torch.is_tensor(f_imgseq):
            f_imgseq = torch.as_tensor(f_imgseq)
        length = _as_int(data["length"])
        shape = tuple(f_imgseq.shape)
        report["shape_counts"][str(shape)] += 1
        report["length_counts"][str(length)] += 1
        report["dtype_counts"][str(f_imgseq.dtype)] += 1

        if shape != (length, 2, 1024):
            report["bad_shapes"].append({"file": path.name, "shape": shape, "length": length})
            continue
        if not torch.isfinite(f_imgseq).all().item():
            report["nonfinite"].append(path.name)

        abs_per_hand = f_imgseq.abs().sum(dim=-1)
        zero_hand = abs_per_hand == 0
        left_zero = int(zero_hand[:, 0].sum().item())
        right_zero = int(zero_hand[:, 1].sum().item())
        both_zero = int((zero_hand[:, 0] & zero_hand[:, 1]).sum().item())
        if float(f_imgseq.abs().sum().item()) == 0.0:
            report["all_zero_sequences"].append(path.name)
        zero_rows.append((left_zero + right_zero, left_zero, right_zero, both_zero, path.name))

        missing_images = 0
        unreadable_images = 0
        hawor_meta = data.get("hawor_meta", {})
        per_hand = hawor_meta.get("per_hand", {}) if isinstance(hawor_meta, dict) else {}
        if isinstance(per_hand, dict):
            for stats in per_hand.values():
                if isinstance(stats, dict):
                    missing_images += int(stats.get("missing_images", 0))
                    unreadable_images += int(stats.get("unreadable_images", 0))
        report["total_missing_images"] += missing_images
        report["total_unreadable_images"] += unreadable_images
        if missing_images or unreadable_images:
            report["files_with_image_warnings"].append(
                {"file": path.name, "missing": missing_images, "unreadable": unreadable_images}
            )

    zero_rows.sort(reverse=True)
    report["zero_hand_top"] = [
        {
            "file": name,
            "zero_hand_total": total,
            "left_zero": left_zero,
            "right_zero": right_zero,
            "both_zero_frames": both_zero,
        }
        for total, left_zero, right_zero, both_zero, name in zero_rows[:max_examples]
    ]

    for key in ("shape_counts", "length_counts", "dtype_counts"):
        report[key] = dict(report[key])
    for key in (
        "load_errors",
        "small_files_lt_100k",
        "missing_keys",
        "bad_shapes",
        "nonfinite",
        "all_zero_sequences",
        "files_with_image_warnings",
    ):
        report[f"num_{key}"] = len(report[key])
        report[key] = report[key][:max_examples]
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate HaWoR f_imgseq .pt outputs.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--max-examples", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = {}
    for split in args.splits:
        output_dir = args.root / "hot3dclip" / split / "bbx"
        input_dir = args.input_root / split if args.input_root is not None else None
        report[split] = _scan_split(input_dir, output_dir, args.max_examples)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
