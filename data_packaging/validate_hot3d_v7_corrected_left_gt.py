from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.build_hot3d_v7_corrected_left_gt import (
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SOURCE_ROOT,
    GT_CONVENTION,
    SCHEMA,
    corrected_left_geometry,
)
from script.fit_hot3d_left_shape_basis import DEFAULT_MANO_ROOT, make_layers
from script.rebuild_hot3d_v6_left_beta_refit import project, tight_bboxes


DEFAULT_REPORT = ROOT / "reports/hot3d_v7_corrected_left_gt/package_validation.json"
CHANGED_DATASETS = {
    "bbx_tight_xys",
    "bbx_xys",
    "kp2d",
    "mask/has_bbx_mask",
}


def dataset_names(h5_file: h5py.File) -> list[str]:
    names: list[str] = []

    def collect(name: str, item: h5py.Dataset | h5py.Group) -> None:
        if isinstance(item, h5py.Dataset):
            names.append(name)

    h5_file.visititems(collect)
    return sorted(names)


def array_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape:
        return False
    if left.dtype.kind in "fc" and right.dtype.kind in "fc":
        return np.array_equal(left, right, equal_nan=True)
    return np.array_equal(left, right)


def record_failure(
    failures: list[dict[str, str]], split: str, filename: str, check: str
) -> None:
    failures.append({"split": split, "file": filename, "check": check})


def validate_pair(
    source_path: Path,
    output_path: Path,
    *,
    split: str,
    corrected_left,
    failures: list[dict[str, str]],
) -> dict[str, int]:
    filename = source_path.name
    counts = {"files": 1, "valid_left_frames": 0, "files_without_left": 0}
    try:
        source = h5py.File(source_path, "r")
        output = h5py.File(output_path, "r")
    except OSError as error:
        record_failure(failures, split, filename, f"open: {error}")
        return counts

    with source, output:
        names = dataset_names(source)
        if names != dataset_names(output):
            record_failure(failures, split, filename, "dataset key set differs")
            return counts
        for name in names:
            left, right = source[name], output[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                record_failure(failures, split, filename, f"{name}: schema differs")
            if (
                left.compression != right.compression
                or left.compression_opts != right.compression_opts
                or left.chunks != right.chunks
            ):
                record_failure(failures, split, filename, f"{name}: storage layout differs")

        expected_attrs = {
            "dataset_schema_version": "genhand_ego_v7",
            "hot3d_v7_schema": SCHEMA,
            "hot3d_left_gt_convention": GT_CONVENTION,
            "hot3d_v7_source_h5": str(source_path.resolve()),
            "hot3d_v7_complete": True,
        }
        for name, expected in expected_attrs.items():
            if output.attrs.get(name) != expected:
                record_failure(failures, split, filename, f"attribute {name} differs")

        valid = np.asarray(source["mask/hand_valid_mask"][:, 0], dtype=bool)
        invalid = ~valid
        indices = np.flatnonzero(valid)
        counts["valid_left_frames"] = int(indices.size)
        counts["files_without_left"] = int(indices.size == 0)

        for name in names:
            source_value = np.asarray(source[name])
            output_value = np.asarray(output[name])
            if name not in CHANGED_DATASETS:
                if not array_equal(source_value, output_value):
                    record_failure(failures, split, filename, f"{name}: unexpected change")
                continue
            if source_value.ndim >= 2 and source_value.shape[1] == 2:
                if not array_equal(source_value[:, 1], output_value[:, 1]):
                    record_failure(failures, split, filename, f"{name}: right hand changed")
                if not array_equal(source_value[invalid, 0], output_value[invalid, 0]):
                    record_failure(
                        failures, split, filename, f"{name}: invalid-left frames changed"
                    )

        if not indices.size:
            return counts

        group = source["mano_params_c"]
        global_orient = torch.from_numpy(
            np.asarray(group["global_orient"][indices, 0], dtype=np.float32)
        )
        hand_pose = torch.from_numpy(
            np.asarray(group["pose"][indices, 0], dtype=np.float32)
        )
        betas = torch.from_numpy(
            np.asarray(group["shape"][indices, 0], dtype=np.float32)
        )
        transl = torch.from_numpy(
            np.asarray(group["transl"][indices, 0], dtype=np.float32)
        )
        with torch.no_grad():
            _, joints = corrected_left_geometry(
                corrected_left,
                global_orient,
                hand_pose,
                betas,
            )
            joints = joints + transl[:, None]
        expected_kp2d = project(
            joints.cpu().numpy(), np.asarray(source["K_fullimg"], dtype=np.float32)
        )
        actual_kp2d = np.asarray(output["kp2d"][indices, 0, :, :2])
        if not np.allclose(actual_kp2d, expected_kp2d, rtol=0.0, atol=2e-4):
            record_failure(failures, split, filename, "kp2d differs from corrected projection")

        tight, bbox_valid = tight_bboxes(expected_kp2d)
        model = tight.copy()
        model[:, 2] *= np.float32(1.5)
        if not np.allclose(
            np.asarray(output["bbx_tight_xys"][indices, 0]),
            tight,
            rtol=0.0,
            atol=2e-4,
        ):
            record_failure(failures, split, filename, "tight bbox inconsistent")
        if not np.allclose(
            np.asarray(output["bbx_xys"][indices, 0]),
            model,
            rtol=0.0,
            atol=2e-4,
        ):
            record_failure(failures, split, filename, "model bbox inconsistent")
        if not np.array_equal(
            np.asarray(output["mask/has_bbx_mask"][indices, 0], dtype=bool),
            bbox_valid,
        ):
            record_failure(failures, split, filename, "bbox mask inconsistent")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["test"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    _, corrected_left = make_layers(args.mano_root)
    failures: list[dict[str, str]] = []
    split_summaries: dict[str, Any] = {}
    totals = {"files": 0, "valid_left_frames": 0, "files_without_left": 0}
    for split in args.splits:
        sources = sorted((args.source_root / split).glob("seq_*.h5"))
        if args.limit is not None:
            sources = sources[: args.limit]
        outputs = {path.name for path in (args.output_root / split).glob("seq_*.h5")}
        for source_path in sources:
            if source_path.name not in outputs:
                record_failure(failures, split, source_path.name, "missing output")
        split_counts = {"files": 0, "valid_left_frames": 0, "files_without_left": 0}
        for index, source_path in enumerate(sources, start=1):
            output_path = args.output_root / split / source_path.name
            if not output_path.exists():
                continue
            counts = validate_pair(
                source_path,
                output_path,
                split=split,
                corrected_left=corrected_left,
                failures=failures,
            )
            for name, value in counts.items():
                split_counts[name] += value
            if index % 100 == 0 or index == len(sources):
                print(
                    f"[validate-hot3d-v7] {split} {index}/{len(sources)} "
                    f"failures={len(failures)}",
                    flush=True,
                )
        split_summaries[split] = split_counts
        for name, value in split_counts.items():
            totals[name] += value

    temporary_files = sorted(str(path) for path in args.output_root.rglob(".*.tmp-*"))
    for path in temporary_files:
        record_failure(failures, "", path, "stale temporary file")
    payload = {
        "schema": "hot3d_v7_corrected_left_gt_validation_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "source_root": str(args.source_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "gt_convention": GT_CONVENTION,
        "splits": split_summaries,
        "totals": totals,
        "failure_count": len(failures),
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[validate-hot3d-v7] wrote {args.report}")
    if failures:
        raise SystemExit(f"Validation failed with {len(failures)} failures")


if __name__ == "__main__":
    main()
