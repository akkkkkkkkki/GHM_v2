from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


DEFAULT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/egodex/train"
)


@dataclass
class PatchResult:
    status: str
    detail: str = ""


def sequence_length(h5_file: h5py.File) -> int | None:
    if "f_imgseq" in h5_file:
        return int(h5_file["f_imgseq"].shape[0])
    if "T_w2c" in h5_file:
        return int(h5_file["T_w2c"].shape[0])
    if "length" in h5_file.attrs:
        return int(h5_file.attrs["length"])
    return None


def patch_file(path: Path, *, apply: bool) -> PatchResult:
    mode = "r+" if apply else "r"
    with h5py.File(path, mode) as h5_file:
        if "f_imgseq" not in h5_file:
            return PatchResult("skip_no_hamer")

        length = sequence_length(h5_file)
        if length is None:
            return PatchResult("skip_no_length")

        f_imgseq = h5_file["f_imgseq"]
        if int(f_imgseq.shape[0]) != length:
            return PatchResult(
                "skip_length_mismatch",
                f"f_imgseq={f_imgseq.shape[0]} length={length}",
            )

        desired = np.ones(length, dtype=np.bool_)
        mask_group = h5_file.get("mask")
        if mask_group is None:
            if not apply:
                return PatchResult("would_create_mask")
            mask_group = h5_file.create_group("mask")

        if "has_img_mask" not in mask_group:
            if not apply:
                return PatchResult("would_create")
            mask_group.create_dataset("has_img_mask", data=desired, dtype=np.bool_)
            return PatchResult("created")

        dataset = mask_group["has_img_mask"]
        current = np.asarray(dataset[...], dtype=np.bool_)
        if current.shape == desired.shape and bool(current.all()):
            return PatchResult("already_true")

        if not apply:
            return PatchResult(
                "would_update",
                f"shape={current.shape} true={int(current.sum())}/{current.size}",
            )

        if current.shape == desired.shape:
            dataset[...] = desired
        else:
            del mask_group["has_img_mask"]
            mask_group.create_dataset("has_img_mask", data=desired, dtype=np.bool_)
        return PatchResult("updated")


def iter_h5_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(root.glob("*.h5"), key=lambda path: path.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Set EgoDex mask/has_img_mask to true when an HDF5 package contains "
            "HaMeR f_imgseq features."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--apply", action="store_true", help="write changes")
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    files = iter_h5_files(args.root.expanduser())
    if args.max_files is not None:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No .h5 files found under {args.root}")

    counts: dict[str, int] = {}
    examples: dict[str, tuple[Path, str]] = {}
    for index, path in enumerate(files, 1):
        result = patch_file(path, apply=args.apply)
        counts[result.status] = counts.get(result.status, 0) + 1
        examples.setdefault(result.status, (path, result.detail))
        if index % 1000 == 0:
            print(f"[progress] {index}/{len(files)}", flush=True)

    action = "applied" if args.apply else "dry-run"
    print(f"[{action}] root={args.root} files={len(files)}")
    for status in sorted(counts):
        path, detail = examples[status]
        suffix = f" ({detail})" if detail else ""
        print(f"{status}: {counts[status]} example={path.name}{suffix}")


if __name__ == "__main__":
    main()
