#!/usr/bin/env python3
"""Patch OI2Clip validall translations for hands promoted from invalid.

The original wrist-to-MANO-translation conversion preserved invalid hand
entries as wrist/root positions.  The validall copy later promoted some of
those entries to valid by changing only mask/hand_valid_mask.  This script
uses the original non-validall directory as the source of the old wrist
values and patches only the promoted entries in the validall directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FULL_SOURCE_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/oakink2clip"
)
DEFAULT_FULL_VALIDALL_DIR = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5/oakink2clip_validall"
)


@dataclass
class FileReport:
    rel_path: str
    status: str
    frames: int = 0
    source_valid: int = 0
    validall_valid: int = 0
    promoted_hand_frames: int = 0
    changed_hand_frames_c: int = 0
    changed_hand_frames_w: int = 0
    max_abs_change_c: float = 0.0
    max_abs_change_w: float = 0.0
    old_valid_max_abs_diff_c: float = 0.0
    old_valid_max_abs_diff_w: float = 0.0
    error: str | None = None


class RunningStats:
    def __init__(self) -> None:
        self.values: list[np.ndarray] = []

    def add(self, value: np.ndarray) -> None:
        value = np.asarray(value, dtype=np.float64).reshape(-1)
        if value.size:
            self.values.append(value)

    def summary(self) -> dict[str, Any]:
        if not self.values:
            return {"count": 0}
        value = np.concatenate(self.values)
        return {
            "count": int(value.size),
            "mean": float(value.mean()),
            "p50": float(np.percentile(value, 50)),
            "p95": float(np.percentile(value, 95)),
            "p99": float(np.percentile(value, 99)),
            "max": float(value.max()),
            "over_5cm": int((value > 0.05).sum()),
            "over_8cm": int((value > 0.08).sum()),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch OI2Clip validall promoted invalid hand translations.",
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_FULL_SOURCE_DIR)
    parser.add_argument("--validall-dir", type=Path, default=DEFAULT_FULL_VALIDALL_DIR)
    parser.add_argument("--report", type=Path, default=Path("reports/oi2clip_validall_transl_patch_report.json"))
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT_DIR / "assets/mano_v1_2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", action="append", choices=("train", "val", "test"))
    parser.add_argument("--rel-path", action="append", help="Specific relative H5 path such as train/seq_1001.h5.")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--apply", action="store_true", help="Write patched translations in-place.")
    parser.add_argument("--dry-run", action="store_true", help="Force read-only mode. This is the default.")
    parser.add_argument("--atol", type=float, default=1e-7, help="Tolerance for current-vs-target equality.")
    return parser.parse_args()


def collect_files(source_dir: Path, validall_dir: Path, args: argparse.Namespace) -> list[Path]:
    if args.rel_path:
        paths = [source_dir / rel for rel in args.rel_path]
    else:
        splits = args.split or ["train", "val"]
        paths = []
        for split in splits:
            paths.extend(sorted((source_dir / split).glob("*.h5")))

    if args.max_files is not None:
        paths = paths[: max(0, args.max_files)]
    if not paths:
        raise FileNotFoundError(f"No source H5 files found under {source_dir}")

    missing = [path for path in paths if not (validall_dir / path.relative_to(source_dir)).exists()]
    if missing:
        first = missing[0].relative_to(source_dir)
        raise FileNotFoundError(f"Missing matching validall file for {first}")
    return paths


def read_mask(h5_file: h5py.File, frames: int) -> np.ndarray:
    mask = np.asarray(h5_file["mask"]["hand_valid_mask"][...], dtype=bool)
    if mask.shape != (frames, 2):
        raise ValueError(f"Expected hand_valid_mask shape {(frames, 2)}, got {mask.shape}")
    return mask


def read_mano_group(h5_file: h5py.File, group_name: str, device: torch.device) -> dict[str, torch.Tensor]:
    group = h5_file[group_name]
    return {
        "pose": torch.as_tensor(group["pose"][...], dtype=torch.float32, device=device),
        "shape": torch.as_tensor(group["shape"][...], dtype=torch.float32, device=device),
        "global_orient": torch.as_tensor(group["global_orient"][...], dtype=torch.float32, device=device),
        "transl": torch.as_tensor(group["transl"][...], dtype=torch.float32, device=device),
    }


def mano_root_offsets(
    params: dict[str, torch.Tensor],
    left_layer: ManoLayer,
    right_layer: ManoLayer,
) -> torch.Tensor:
    frames = params["pose"].shape[0]
    offsets = torch.empty(frames, 2, 3, dtype=torch.float32, device=params["pose"].device)
    for hand_idx, layer in enumerate((left_layer, right_layer)):
        theta = torch.cat([params["global_orient"][:, hand_idx], params["pose"][:, hand_idx]], dim=-1)
        output = layer(theta, params["shape"][:, hand_idx])
        offsets[:, hand_idx] = output.joints[:, 0]
    return offsets


def transition_jumps(transl: np.ndarray, source_mask: np.ndarray) -> dict[str, np.ndarray]:
    buckets = {"vv": [], "ii": [], "transition": []}
    for hand_idx in range(2):
        diff = np.linalg.norm(np.diff(transl[:, hand_idx], axis=0), axis=-1)
        before = source_mask[:-1, hand_idx]
        after = source_mask[1:, hand_idx]
        buckets["vv"].append(diff[before & after])
        buckets["ii"].append(diff[(~before) & (~after)])
        buckets["transition"].append(diff[before ^ after])
    return {
        key: np.concatenate([value for value in values if value.size])
        if any(value.size for value in values)
        else np.empty((0,), dtype=np.float32)
        for key, values in buckets.items()
    }


def max_abs(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.max(np.abs(values)))


def process_one(
    source_path: Path,
    source_dir: Path,
    validall_dir: Path,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
    device: torch.device,
    apply: bool,
    atol: float,
    stats: dict[str, RunningStats],
) -> FileReport:
    rel_path = source_path.relative_to(source_dir).as_posix()
    validall_path = validall_dir / rel_path

    try:
        with h5py.File(source_path, "r") as source_h5, h5py.File(validall_path, "r" if not apply else "r+") as validall_h5:
            frames = int(source_h5["mano_params_w"]["transl"].shape[0])
            source_mask = read_mask(source_h5, frames)
            validall_mask = read_mask(validall_h5, frames)
            if validall_mask.shape != source_mask.shape:
                raise ValueError(f"Mask shape mismatch: source={source_mask.shape}, validall={validall_mask.shape}")

            promoted = validall_mask & ~source_mask
            source_valid = int(source_mask.sum())
            validall_valid = int(validall_mask.sum())
            promoted_count = int(promoted.sum())

            current_c = np.asarray(validall_h5["mano_params_c"]["transl"][...], dtype=np.float32)
            current_w = np.asarray(validall_h5["mano_params_w"]["transl"][...], dtype=np.float32)

            for key, values in transition_jumps(current_w, source_mask).items():
                stats[f"current_w_{key}"].add(values)

            if promoted_count == 0:
                return FileReport(
                    rel_path=rel_path,
                    status="no_promoted_frames",
                    frames=frames,
                    source_valid=source_valid,
                    validall_valid=validall_valid,
                )

            source_c = read_mano_group(source_h5, "mano_params_c", device)
            source_w = read_mano_group(source_h5, "mano_params_w", device)
            with torch.no_grad():
                root_c = mano_root_offsets(source_c, left_layer, right_layer).cpu().numpy()
                root_w = mano_root_offsets(source_w, left_layer, right_layer).cpu().numpy()

            source_transl_c = source_c["transl"].detach().cpu().numpy()
            source_transl_w = source_w["transl"].detach().cpu().numpy()
            target_c = current_c.copy()
            target_w = current_w.copy()
            target_c[promoted] = source_transl_c[promoted] - root_c[promoted]
            target_w[promoted] = source_transl_w[promoted] - root_w[promoted]

            diff_c = target_c - current_c
            diff_w = target_w - current_w
            promoted_change_c = np.linalg.norm(diff_c[promoted], axis=-1)
            promoted_change_w = np.linalg.norm(diff_w[promoted], axis=-1)
            stats["patch_change_c"].add(promoted_change_c)
            stats["patch_change_w"].add(promoted_change_w)
            stats["root_offset_c"].add(np.linalg.norm(root_c[promoted], axis=-1))
            stats["root_offset_w"].add(np.linalg.norm(root_w[promoted], axis=-1))
            for key, values in transition_jumps(target_w, source_mask).items():
                stats[f"target_w_{key}"].add(values)

            old_valid = source_mask
            old_valid_max_diff_c = max_abs(current_c[old_valid] - source_transl_c[old_valid])
            old_valid_max_diff_w = max_abs(current_w[old_valid] - source_transl_w[old_valid])
            changed_c = int((np.linalg.norm(diff_c, axis=-1) > atol)[promoted].sum())
            changed_w = int((np.linalg.norm(diff_w, axis=-1) > atol)[promoted].sum())
            status = "would_patch" if (changed_c or changed_w) else "already_patched"

            if apply and (changed_c or changed_w):
                validall_h5["mano_params_c"]["transl"][...] = target_c.astype(np.float32)
                validall_h5["mano_params_w"]["transl"][...] = target_w.astype(np.float32)
                status = "patched"

            return FileReport(
                rel_path=rel_path,
                status=status,
                frames=frames,
                source_valid=source_valid,
                validall_valid=validall_valid,
                promoted_hand_frames=promoted_count,
                changed_hand_frames_c=changed_c,
                changed_hand_frames_w=changed_w,
                max_abs_change_c=max_abs(diff_c[promoted]),
                max_abs_change_w=max_abs(diff_w[promoted]),
                old_valid_max_abs_diff_c=old_valid_max_diff_c,
                old_valid_max_abs_diff_w=old_valid_max_diff_w,
            )
    except Exception as exc:
        return FileReport(rel_path=rel_path, status="error", error=f"{type(exc).__name__}: {exc}")


def summarize(
    args: argparse.Namespace,
    reports: list[FileReport],
    stats: dict[str, RunningStats],
) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for report in reports:
        counts[report.status] = counts.get(report.status, 0) + 1

    return {
        "source_dir": str(args.source_dir),
        "validall_dir": str(args.validall_dir),
        "apply": bool(args.apply and not args.dry_run),
        "files": len(reports),
        "status_counts": counts,
        "source_valid_hand_frames": sum(report.source_valid for report in reports),
        "validall_valid_hand_frames": sum(report.validall_valid for report in reports),
        "promoted_hand_frames": sum(report.promoted_hand_frames for report in reports),
        "changed_hand_frames_c": sum(report.changed_hand_frames_c for report in reports),
        "changed_hand_frames_w": sum(report.changed_hand_frames_w for report in reports),
        "max_abs_change_c": max((report.max_abs_change_c for report in reports), default=0.0),
        "max_abs_change_w": max((report.max_abs_change_w for report in reports), default=0.0),
        "max_old_valid_diff_c": max((report.old_valid_max_abs_diff_c for report in reports), default=0.0),
        "max_old_valid_diff_w": max((report.old_valid_max_abs_diff_w for report in reports), default=0.0),
        "stats": {key: value.summary() for key, value in stats.items()},
        "errors": [asdict(report) for report in reports if report.status == "error"],
    }


def print_summary(summary: dict[str, Any], report_path: Path) -> None:
    print(f"Source: {summary['source_dir']}")
    print(f"Validall: {summary['validall_dir']}")
    print(f"Apply: {summary['apply']}")
    print(f"Files: {summary['files']}")
    print(f"Status counts: {summary['status_counts']}")
    print(f"Promoted hand-frames: {summary['promoted_hand_frames']}")
    print(f"Changed hand-frames c/w: {summary['changed_hand_frames_c']} / {summary['changed_hand_frames_w']}")
    print(f"Max old-valid diff c/w: {summary['max_old_valid_diff_c']:.9g} / {summary['max_old_valid_diff_w']:.9g}")
    current_transition = summary["stats"].get("current_w_transition", {})
    target_transition = summary["stats"].get("target_w_transition", {})
    print(f"Current transition jump median: {current_transition.get('p50', 0.0):.6f} m")
    print(f"Target transition jump median: {target_transition.get('p50', 0.0):.6f} m")
    print(f"Report: {report_path}")


def main() -> int:
    args = parse_args()
    args.source_dir = args.source_dir.expanduser().resolve()
    args.validall_dir = args.validall_dir.expanduser().resolve()
    args.report = args.report.expanduser()
    apply = bool(args.apply and not args.dry_run)

    if args.source_dir == args.validall_dir:
        raise SystemExit("--source-dir and --validall-dir must be different")
    if not args.source_dir.is_dir():
        raise SystemExit(f"Missing source dir: {args.source_dir}")
    if not args.validall_dir.is_dir():
        raise SystemExit(f"Missing validall dir: {args.validall_dir}")

    source_files = collect_files(args.source_dir, args.validall_dir, args)
    device = torch.device(args.device)
    left_layer = ManoLayer(side="left", mano_assets_root=str(args.mano_assets_root)).to(device)
    right_layer = ManoLayer(side="right", mano_assets_root=str(args.mano_assets_root)).to(device)

    stats = {
        "current_w_vv": RunningStats(),
        "current_w_ii": RunningStats(),
        "current_w_transition": RunningStats(),
        "target_w_vv": RunningStats(),
        "target_w_ii": RunningStats(),
        "target_w_transition": RunningStats(),
        "patch_change_c": RunningStats(),
        "patch_change_w": RunningStats(),
        "root_offset_c": RunningStats(),
        "root_offset_w": RunningStats(),
    }

    reports: list[FileReport] = []
    for index, source_path in enumerate(source_files, start=1):
        report = process_one(
            source_path=source_path,
            source_dir=args.source_dir,
            validall_dir=args.validall_dir,
            left_layer=left_layer,
            right_layer=right_layer,
            device=device,
            apply=apply,
            atol=args.atol,
            stats=stats,
        )
        reports.append(report)
        if index % 100 == 0 or report.status == "error":
            print(f"[{index}/{len(source_files)}] {report.status}: {report.rel_path}")

    summary = summarize(args, reports, stats)
    payload = {"summary": summary, "files": [asdict(report) for report in reports]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_summary(summary, args.report)

    if summary["errors"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
