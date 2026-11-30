from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/hot3d"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit/hot3d"
)
DEFAULT_MAPPING = ROOT / "reports/hot3d_left_beta_refit/beta_mapping.json"
DEFAULT_REPORT = (
    ROOT / "reports/hot3d_left_beta_refit/package_validation.json"
)
SCHEMA = "hot3d_left_beta_corrected_to_legacy_v1"
CHANGED_DATASETS = {
    "bbx_tight_xys",
    "bbx_xys",
    "kp2d",
    "mano_params_c/shape",
    "mano_params_c/transl",
    "mano_params_w/shape",
    "mano_params_w/transl",
    "mask/has_bbx_mask",
}


def beta_key(beta: np.ndarray) -> str:
    rounded = np.round(np.asarray(beta, dtype=np.float32), 6)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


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


def expected_bboxes(kp2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(kp2d).all(axis=(-1, -2))
    mins = np.where(np.isfinite(kp2d), kp2d, np.inf).min(axis=1)
    maxs = np.where(np.isfinite(kp2d), kp2d, -np.inf).max(axis=1)
    sizes = np.max(maxs - mins, axis=-1)
    valid = finite & np.isfinite(sizes) & (sizes > 1e-4)
    tight = np.zeros((kp2d.shape[0], 3), dtype=np.float32)
    tight[:, :2] = (mins + maxs) * 0.5
    tight[:, 2] = sizes
    tight[~valid] = 0.0
    model = tight.copy()
    model[:, 2] *= np.float32(1.5)
    return tight, model, valid


def load_mapping(path: Path, beta_field: str) -> tuple[dict[str, np.ndarray], str]:
    raw = path.read_bytes()
    payload = json.loads(raw)
    mapping = {
        result["shape_key"]: np.asarray(result[beta_field], dtype=np.float32)
        for result in payload["results"]
    }
    return mapping, hashlib.sha256(raw).hexdigest()


def record_failure(
    failures: list[dict[str, str]],
    split: str,
    filename: str,
    check: str,
) -> None:
    failures.append({"split": split, "file": filename, "check": check})


def validate_pair(
    source_path: Path,
    output_path: Path,
    *,
    split: str,
    mapping: dict[str, np.ndarray],
    mapping_sha256: str,
    beta_field: str,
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
        source_names = dataset_names(source)
        output_names = dataset_names(output)
        if source_names != output_names:
            record_failure(failures, split, filename, "dataset key set differs")
            return counts

        for name in source_names:
            left = source[name]
            right = output[name]
            if left.shape != right.shape or left.dtype != right.dtype:
                record_failure(failures, split, filename, f"{name}: schema differs")
            if (
                left.compression != right.compression
                or left.compression_opts != right.compression_opts
                or left.chunks != right.chunks
            ):
                record_failure(failures, split, filename, f"{name}: storage layout differs")

        expected_attrs = {
            "hot3d_left_beta_refit_schema": SCHEMA,
            "hot3d_left_beta_refit_beta_field": beta_field,
            "hot3d_left_beta_refit_mapping_sha256": mapping_sha256,
            "hot3d_left_beta_refit_complete": True,
        }
        for name, expected in expected_attrs.items():
            if output.attrs.get(name) != expected:
                record_failure(failures, split, filename, f"attribute {name} differs")

        valid = np.asarray(source["mask/hand_valid_mask"][:, 0], dtype=bool)
        invalid = ~valid
        counts["valid_left_frames"] = int(valid.sum())
        if not valid.any():
            counts["files_without_left"] = 1

        for name in source_names:
            if name not in CHANGED_DATASETS:
                if not array_equal(np.asarray(source[name]), np.asarray(output[name])):
                    record_failure(failures, split, filename, f"{name}: unexpected change")

        for name in CHANGED_DATASETS:
            source_value = np.asarray(source[name])
            output_value = np.asarray(output[name])
            if source_value.ndim >= 2 and source_value.shape[1] == 2:
                if not array_equal(source_value[:, 1], output_value[:, 1]):
                    record_failure(failures, split, filename, f"{name}: right hand changed")
                if not array_equal(source_value[invalid, 0], output_value[invalid, 0]):
                    record_failure(
                        failures, split, filename, f"{name}: invalid-left frames changed"
                    )

        if not valid.any():
            for name in CHANGED_DATASETS:
                if not array_equal(np.asarray(source[name]), np.asarray(output[name])):
                    record_failure(
                        failures, split, filename, f"{name}: no-left file changed"
                    )
            return counts

        indices = np.flatnonzero(valid)
        original_beta = np.asarray(source["mano_params_w/shape"][indices[0], 0])
        key = beta_key(original_beta)
        if key not in mapping:
            record_failure(failures, split, filename, f"unknown shape key {key}")
            return counts
        fitted_beta = mapping[key]
        if output.attrs.get("hot3d_left_beta_refit_shape_key") != key:
            record_failure(failures, split, filename, "shape-key attribute differs")
        for coord in ("w", "c"):
            actual = np.asarray(output[f"mano_params_{coord}/shape"][indices, 0])
            if not np.allclose(actual, fitted_beta[None], rtol=0.0, atol=1e-6):
                record_failure(
                    failures, split, filename, f"mano_params_{coord}/shape: wrong beta"
                )
            transl = np.asarray(output[f"mano_params_{coord}/transl"][indices, 0])
            if not np.isfinite(transl).all():
                record_failure(
                    failures, split, filename, f"mano_params_{coord}/transl: non-finite"
                )

        kp2d = np.asarray(output["kp2d"][indices, 0, :, :2])
        if not np.isfinite(kp2d).all():
            record_failure(failures, split, filename, "kp2d: non-finite")
        tight, model, bbox_valid = expected_bboxes(kp2d)
        if not np.allclose(
            np.asarray(output["bbx_tight_xys"][indices, 0]),
            tight,
            rtol=0.0,
            atol=2e-4,
        ):
            record_failure(failures, split, filename, "tight bbox inconsistent with kp2d")
        if not np.allclose(
            np.asarray(output["bbx_xys"][indices, 0]),
            model,
            rtol=0.0,
            atol=2e-4,
        ):
            record_failure(failures, split, filename, "model bbox inconsistent with kp2d")
        if not np.array_equal(
            np.asarray(output["mask/has_bbx_mask"][indices, 0], dtype=bool),
            bbox_valid,
        ):
            record_failure(failures, split, filename, "bbox mask inconsistent with kp2d")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["test"])
    parser.add_argument("--beta-field", default="linear_initial_beta")
    args = parser.parse_args()

    mapping, mapping_sha256 = load_mapping(args.mapping, args.beta_field)
    failures: list[dict[str, str]] = []
    split_summaries: dict[str, Any] = {}
    totals = {"files": 0, "valid_left_frames": 0, "files_without_left": 0}
    for split in args.splits:
        sources = sorted((args.source_root / split).glob("seq_*.h5"))
        outputs = sorted((args.output_root / split).glob("seq_*.h5"))
        source_names = {path.name for path in sources}
        output_names = {path.name for path in outputs}
        missing = sorted(source_names - output_names)
        extra = sorted(output_names - source_names)
        for filename in missing:
            record_failure(failures, split, filename, "missing output")
        for filename in extra:
            record_failure(failures, split, filename, "extra output")

        split_counts = {"files": 0, "valid_left_frames": 0, "files_without_left": 0}
        for index, source_path in enumerate(sources, start=1):
            output_path = args.output_root / split / source_path.name
            if not output_path.exists():
                continue
            counts = validate_pair(
                source_path,
                output_path,
                split=split,
                mapping=mapping,
                mapping_sha256=mapping_sha256,
                beta_field=args.beta_field,
                failures=failures,
            )
            for name, value in counts.items():
                split_counts[name] += value
            if index % 100 == 0 or index == len(sources):
                print(
                    f"[validate-hot3d-refit] {split} {index}/{len(sources)} "
                    f"failures={len(failures)}",
                    flush=True,
                )
        split_summaries[split] = split_counts
        for name, value in split_counts.items():
            totals[name] += value

    temporary_files = sorted(
        str(path) for path in args.output_root.rglob(".*.tmp-*")
    )
    if temporary_files:
        failures.extend(
            {"split": "", "file": path, "check": "stale temporary file"}
            for path in temporary_files
        )
    payload = {
        "schema": "hot3d_left_beta_refit_validation_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passed": not failures,
        "source_root": str(args.source_root.resolve()),
        "output_root": str(args.output_root.resolve()),
        "mapping_sha256": mapping_sha256,
        "beta_field": args.beta_field,
        "splits": split_summaries,
        "totals": totals,
        "failure_count": len(failures),
        "failures": failures,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[validate-hot3d-refit] wrote {args.report}")
    if failures:
        raise SystemExit(f"Validation failed with {len(failures)} failures")


if __name__ == "__main__":
    main()
