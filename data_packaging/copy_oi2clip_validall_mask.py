#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import h5py
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "This script requires h5py. Run it in an environment that has h5py, "
        "for example: conda run -n genmo python script/copy_oi2clip_validall_mask.py"
    ) from exc


DEFAULT_SOURCE_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/oakink2clip"
)
DEFAULT_OUTPUT_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/oakink2clip_validall"
)
DEFAULT_REPORT = Path("reports/oi2clip_validall_mask_report.json")

BAD_BBOX_REL_PATHS = {
    "train/seq_813.h5",
    "train/seq_2619.h5",
    "train/seq_2508.h5",
    "train/seq_2411.h5",
    "train/seq_1060.h5",
    "train/seq_3058.h5",
    "train/seq_3072.h5",
    "train/seq_2825.h5",
    "train/seq_1125.h5",
    "val/seq_409.h5",
    "train/seq_1609.h5",
    "train/seq_3057.h5",
}


@dataclass
class FilePlan:
    rel_path: str
    source: str
    output: str
    frames: int
    hand_frames: int
    valid_before: int
    valid_after_expected: int
    invalid_before: int
    is_two_hand: bool
    is_bad_bbox_file: bool
    patch_mask: bool
    reason: str


@dataclass
class FileResult:
    rel_path: str
    status: str
    reason: str
    source: str
    output: str
    bytes_copied: int = 0
    patched: bool = False
    valid_before: int = 0
    valid_after_expected: int = 0
    hand_frames: int = 0
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy OAKINK2CLIP HDF5 files to a sibling directory and set "
            "mask/hand_valid_mask to all True for trusted dual-hand files."
        )
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--split", choices=("train", "val"), action="append", help="Split(s) to process. Default: train and val.")
    parser.add_argument("--max-files", type=int, default=None, help="Process only the first N files after sorting, for testing.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and print the plan without writing files.")
    parser.add_argument(
        "--copy-mode",
        choices=("reflink-auto", "copy"),
        default="reflink-auto",
        help="Use cp --reflink=auto when possible, or shutil.copy2.",
    )
    return parser.parse_args()


def scalar_length(h5_file: h5py.File) -> int:
    if "length" in h5_file:
        return int(np.asarray(h5_file["length"][()]).item())
    if "length" in h5_file.attrs:
        return int(h5_file.attrs["length"])
    return int(h5_file["mano_params_c"]["pose"].shape[0])


def read_hand_mask(h5_file: h5py.File, frames: int) -> np.ndarray:
    if "mask" not in h5_file or "hand_valid_mask" not in h5_file["mask"]:
        raise KeyError("missing mask/hand_valid_mask")
    mask = np.asarray(h5_file["mask"]["hand_valid_mask"][...], dtype=bool)
    if mask.shape != (frames, 2):
        raise ValueError(f"expected hand_valid_mask shape {(frames, 2)}, got {mask.shape}")
    return mask


def collect_h5_files(source_dir: Path, splits: list[str], max_files: int | None) -> list[Path]:
    paths: list[Path] = []
    for split in splits:
        split_dir = source_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_dir}")
        paths.extend(sorted(split_dir.glob("*.h5")))
    if max_files is not None:
        paths = paths[: max(0, max_files)]
    if not paths:
        raise FileNotFoundError(f"No .h5 files found under {source_dir}")
    return paths


def build_file_plan(source_path: Path, source_dir: Path, output_dir: Path) -> FilePlan:
    rel_path = source_path.relative_to(source_dir).as_posix()
    output_path = output_dir / rel_path
    with h5py.File(source_path, "r") as h5_file:
        frames = scalar_length(h5_file)
        mask = read_hand_mask(h5_file, frames)

    valid_before = int(mask.sum())
    hand_frames = int(mask.size)
    is_two_hand = bool((mask.sum(axis=0) > 0).all())
    is_bad = rel_path in BAD_BBOX_REL_PATHS
    patch_mask = is_two_hand and not is_bad
    if patch_mask:
        reason = "trusted_two_hand"
        valid_after = hand_frames
    elif is_bad:
        reason = "bad_bbox_file_keep_original_mask"
        valid_after = valid_before
    elif not is_two_hand:
        reason = "not_two_hand_keep_original_mask"
        valid_after = valid_before
    else:
        reason = "keep_original_mask"
        valid_after = valid_before

    return FilePlan(
        rel_path=rel_path,
        source=str(source_path),
        output=str(output_path),
        frames=frames,
        hand_frames=hand_frames,
        valid_before=valid_before,
        valid_after_expected=valid_after,
        invalid_before=hand_frames - valid_before,
        is_two_hand=is_two_hand,
        is_bad_bbox_file=is_bad,
        patch_mask=patch_mask,
        reason=reason,
    )


def copy_file(source: Path, temp_output: Path, copy_mode: str) -> int:
    temp_output.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "reflink-auto":
        try:
            subprocess.run(
                ["cp", "--reflink=auto", "--preserve=mode,timestamps", str(source), str(temp_output)],
                check=True,
            )
            return source.stat().st_size
        except (FileNotFoundError, subprocess.CalledProcessError):
            if temp_output.exists():
                temp_output.unlink()
    shutil.copy2(source, temp_output)
    return source.stat().st_size


def patch_hand_mask_all_true(h5_path: Path, frames: int) -> None:
    with h5py.File(h5_path, "r+") as h5_file:
        mask_ds = h5_file["mask"]["hand_valid_mask"]
        if mask_ds.shape != (frames, 2):
            raise ValueError(f"expected destination hand_valid_mask shape {(frames, 2)}, got {mask_ds.shape}")
        mask_ds[...] = np.ones((frames, 2), dtype=bool)


def materialize_one(plan: FilePlan, overwrite: bool, copy_mode: str, dry_run: bool) -> FileResult:
    source = Path(plan.source)
    output = Path(plan.output)
    if dry_run:
        return FileResult(
            rel_path=plan.rel_path,
            status="dry_run_patch" if plan.patch_mask else "dry_run_copy_only",
            reason=plan.reason,
            source=plan.source,
            output=plan.output,
            patched=plan.patch_mask,
            valid_before=plan.valid_before,
            valid_after_expected=plan.valid_after_expected,
            hand_frames=plan.hand_frames,
        )

    if output.exists() and not overwrite:
        return FileResult(
            rel_path=plan.rel_path,
            status="skipped_existing",
            reason=plan.reason,
            source=plan.source,
            output=plan.output,
            patched=False,
            valid_before=plan.valid_before,
            valid_after_expected=plan.valid_after_expected,
            hand_frames=plan.hand_frames,
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    if temp_output.exists():
        temp_output.unlink()

    try:
        bytes_copied = copy_file(source, temp_output, copy_mode)
        if plan.patch_mask:
            patch_hand_mask_all_true(temp_output, plan.frames)
        os.replace(temp_output, output)
        return FileResult(
            rel_path=plan.rel_path,
            status="copied_patched" if plan.patch_mask else "copied_unmodified",
            reason=plan.reason,
            source=plan.source,
            output=plan.output,
            bytes_copied=bytes_copied,
            patched=plan.patch_mask,
            valid_before=plan.valid_before,
            valid_after_expected=plan.valid_after_expected,
            hand_frames=plan.hand_frames,
        )
    except Exception as exc:
        if temp_output.exists():
            temp_output.unlink()
        return FileResult(
            rel_path=plan.rel_path,
            status="error",
            reason=plan.reason,
            source=plan.source,
            output=plan.output,
            patched=False,
            valid_before=plan.valid_before,
            valid_after_expected=plan.valid_after_expected,
            hand_frames=plan.hand_frames,
            error=repr(exc),
        )


def summarize(plans: list[FilePlan], results: list[FileResult], args: argparse.Namespace) -> dict[str, Any]:
    plan_counts = Counter()
    result_counts = Counter(result.status for result in results)
    for plan in plans:
        plan_counts["files"] += 1
        plan_counts["hand_frames"] += plan.hand_frames
        plan_counts["valid_before"] += plan.valid_before
        plan_counts["valid_after_expected"] += plan.valid_after_expected
        plan_counts["invalid_before"] += plan.invalid_before
        if plan.is_two_hand:
            plan_counts["two_hand_files"] += 1
        if plan.is_bad_bbox_file:
            plan_counts["bad_bbox_files"] += 1
        if plan.patch_mask:
            plan_counts["patch_candidates"] += 1
            plan_counts["patch_candidate_hand_frames"] += plan.hand_frames
            plan_counts["patch_candidate_valid_before"] += plan.valid_before
            plan_counts["patch_candidate_valid_after"] += plan.valid_after_expected

    bytes_copied = sum(result.bytes_copied for result in results)
    errors = [asdict(result) for result in results if result.status == "error"]
    return {
        "source_dir": str(args.source_dir),
        "output_dir": str(args.output_dir),
        "dry_run": bool(args.dry_run),
        "overwrite": bool(args.overwrite),
        "copy_mode": args.copy_mode,
        "splits": args.split or ["train", "val"],
        "max_files": args.max_files,
        "bad_bbox_rel_paths": sorted(BAD_BBOX_REL_PATHS),
        "plan_counts": dict(plan_counts),
        "result_counts": dict(result_counts),
        "bytes_copied": bytes_copied,
        "errors": errors,
    }


def write_report(report_path: Path, summary: dict[str, Any], plans: list[FilePlan], results: list[FileResult]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "plans": [asdict(plan) for plan in plans],
        "results": [asdict(result) for result in results],
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def print_summary(summary: dict[str, Any], report_path: Path) -> None:
    plan_counts = summary["plan_counts"]
    result_counts = summary["result_counts"]
    print(f"Source: {summary['source_dir']}")
    print(f"Output: {summary['output_dir']}")
    print(f"Dry run: {summary['dry_run']}")
    print(f"Files planned: {plan_counts.get('files', 0)}")
    print(f"Two-hand files: {plan_counts.get('two_hand_files', 0)}")
    print(f"Bad bbox files kept unchanged: {plan_counts.get('bad_bbox_files', 0)}")
    print(f"Mask patch candidates: {plan_counts.get('patch_candidates', 0)}")
    print(
        "Patch-candidate valid hand-frames: "
        f"{plan_counts.get('patch_candidate_valid_before', 0)} -> "
        f"{plan_counts.get('patch_candidate_valid_after', 0)}"
    )
    print(f"Result counts: {dict(result_counts)}")
    print(f"Report: {report_path}")


def main() -> int:
    args = parse_args()
    args.source_dir = args.source_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    splits = args.split or ["train", "val"]

    if args.output_dir == args.source_dir:
        raise SystemExit("--output-dir must be different from --source-dir")

    source_paths = collect_h5_files(args.source_dir, splits, args.max_files)
    plans = [build_file_plan(path, args.source_dir, args.output_dir) for path in source_paths]
    results = [materialize_one(plan, args.overwrite, args.copy_mode, args.dry_run) for plan in plans]
    summary = summarize(plans, results, args)
    write_report(args.report, summary, plans, results)
    print_summary(summary, args.report)

    if summary["errors"]:
        print(f"Errors: {len(summary['errors'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
