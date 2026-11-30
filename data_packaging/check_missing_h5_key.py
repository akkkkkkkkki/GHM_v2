#!/usr/bin/env python3
"""Find HDF5 files that do not contain a required root-level key."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_DIR = Path(
    "/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/"
    "assemble_hdf5/dexycb/test"
)


def import_h5py() -> Any:
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit(
            "This script requires h5py in the active Python environment."
        ) from exc
    return h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check which .h5/.hdf5 files are missing a root-level HDF5 key."
    )
    parser.add_argument(
        "target_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_DIR,
        help=f"Directory to scan. Defaults to {DEFAULT_DIR}",
    )
    parser.add_argument(
        "--key",
        default="f_imgseq",
        help="Root-level HDF5 key to check. Defaults to f_imgseq.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan subdirectories recursively.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/missing_f_imgseq_files.txt"),
        help="Text output path for files missing the key.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("/tmp/missing_f_imgseq_files.json"),
        help="JSON output path with missing/unreadable file details.",
    )
    return parser.parse_args()


def iter_h5_files(target_dir: Path, recursive: bool) -> list[Path]:
    patterns = ("*.h5", "*.hdf5")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(target_dir.rglob(pattern) if recursive else target_dir.glob(pattern))
    return sorted(files)


def main() -> int:
    args = parse_args()
    target_dir = args.target_dir.expanduser()

    if not target_dir.is_dir():
        raise SystemExit(f"Target directory does not exist: {target_dir}")

    h5py = import_h5py()
    h5_files = iter_h5_files(target_dir, args.recursive)

    missing: list[str] = []
    unreadable: list[dict[str, str]] = []

    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, "r") as h5_file:
                if args.key not in h5_file:
                    missing.append(str(h5_path))
        except Exception as exc:
            unreadable.append({"path": str(h5_path), "error": str(exc)})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text("\n".join(missing) + ("\n" if missing else ""))
    args.json_output.write_text(
        json.dumps(
            {
                "target_dir": str(target_dir),
                "key": args.key,
                "recursive": args.recursive,
                "checked": len(h5_files),
                "missing_count": len(missing),
                "unreadable_count": len(unreadable),
                "missing": missing,
                "unreadable": unreadable,
            },
            indent=2,
        )
        + "\n"
    )

    print(f"Checked {len(h5_files)} HDF5 files in {target_dir}")
    print(f"Missing key '{args.key}': {len(missing)}")
    print(f"Unreadable files: {len(unreadable)}")
    print(f"Missing-file list: {args.output}")
    print(f"JSON report: {args.json_output}")
    for path in missing:
        print(path)

    return 1 if missing or unreadable else 0


if __name__ == "__main__":
    raise SystemExit(main())
