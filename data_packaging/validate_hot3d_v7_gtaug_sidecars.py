#!/usr/bin/env python3
"""Validate complete HOT3D v7 GT-Aug visual-sidecar coverage.

This is intentionally metadata-only: it checks every source/sidecar HDF5 file,
the temporal shapes, and that each GT-Aug sidecar points at the matching v7 bbox
package, without reading the large feature tensors into memory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py


DEFAULT_V7_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7"
)
DEFAULT_SIDECAR_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "hamer_gtaug_h5_hot3d_v7"
)


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _source_inventory(data_dir: Path) -> tuple[dict[str, dict[str, Any]], list[str]]:
    inventory: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    source_files = sorted(data_dir.glob("*.h5"))
    if not source_files:
        raise RuntimeError(f"No HOT3D v7 source HDF5 files found in {data_dir}")

    for path in source_files:
        try:
            with h5py.File(path, "r") as h5_file:
                if not bool(h5_file.attrs.get("hot3d_v7_complete", False)):
                    raise ValueError("hot3d_v7_complete is not true")
                join_key = _decode(h5_file.attrs["join_key"])
                length = int(h5_file.attrs["length"])
        except Exception as exc:  # Report the whole inventory in one pass.
            failures.append(f"{path.name}: {exc}")
            continue

        if join_key in inventory:
            failures.append(
                f"duplicate source join_key={join_key}: "
                f"{inventory[join_key]['path']} and {path}"
            )
            continue
        inventory[join_key] = {"path": path.resolve(), "length": length}
    return inventory, failures


def _validate_sidecar_file(path: Path) -> tuple[str | None, dict[str, Any], list[str]]:
    failures: list[str] = []
    metadata: dict[str, Any] = {}
    cache_key: str | None = None
    try:
        with h5py.File(path, "r") as h5_file:
            cache_key = _decode(h5_file.attrs["cache_key"])
            length = int(h5_file.attrs["length"])
            metadata = {
                "length": length,
                "gt_bbox_source_h5": Path(
                    _decode(h5_file.attrs["gt_bbox_source_h5"])
                ).resolve(),
            }
            if _decode(h5_file.attrs.get("status", "")) != "complete":
                failures.append("status is not complete")
            if _decode(h5_file.attrs.get("visual_frontend_mode", "")) != "gt_aug":
                failures.append("visual_frontend_mode is not gt_aug")

            expected_shapes = {
                "f_imgseq": (length, 2, 1024),
                "bbx_xys": (length, 2, 3),
                "mask/has_bbx_mask": (length, 2),
                "mask/has_f_imgseq_mask": (length, 2),
            }
            for name, expected_shape in expected_shapes.items():
                if name not in h5_file:
                    failures.append(f"missing dataset {name}")
                    continue
                actual_shape = tuple(h5_file[name].shape)
                if actual_shape != expected_shape:
                    failures.append(
                        f"{name} shape={actual_shape}, expected={expected_shape}"
                    )
    except Exception as exc:
        failures.append(str(exc))
    return cache_key, metadata, failures


def validate_sidecars(data_dir: Path, sidecar_dir: Path) -> dict[str, Any]:
    data_dir = data_dir.expanduser().resolve()
    sidecar_dir = sidecar_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise RuntimeError(f"HOT3D v7 data directory does not exist: {data_dir}")
    if not sidecar_dir.is_dir():
        raise RuntimeError(f"GT-Aug sidecar directory does not exist: {sidecar_dir}")

    sources, source_failures = _source_inventory(data_dir)
    sidecars: dict[str, dict[str, Any]] = {}
    invalid: list[dict[str, Any]] = []
    duplicate_keys: list[str] = []

    for path in sorted(sidecar_dir.glob("*.h5")):
        cache_key, metadata, failures = _validate_sidecar_file(path)
        if cache_key is None:
            invalid.append({"path": str(path), "failures": failures})
            continue
        if cache_key in sidecars:
            duplicate_keys.append(cache_key)
            failures.append(f"duplicate cache_key={cache_key}")

        source = sources.get(cache_key)
        if source is None:
            failures.append(f"cache_key={cache_key} has no matching v7 source")
        else:
            if metadata.get("length") != source["length"]:
                failures.append(
                    f"length={metadata.get('length')}, expected={source['length']}"
                )
            recorded_source = metadata.get("gt_bbox_source_h5")
            # Offline bundles preserve the source-build absolute path in HDF5
            # metadata. Accept a relocated root when the matched source filename
            # is unchanged; cache_key already selects the source inventory entry.
            if (
                recorded_source != source["path"]
                and (
                    recorded_source is None
                    or recorded_source.name != source["path"].name
                )
            ):
                failures.append(
                    "gt_bbox_source_h5 does not point at the matching v7 package: "
                    f"{recorded_source} != {source['path']}"
                )

        sidecars[cache_key] = {"path": path.resolve(), "valid": not failures}
        if failures:
            invalid.append(
                {"cache_key": cache_key, "path": str(path), "failures": failures}
            )

    valid_keys = {
        key for key, item in sidecars.items() if item["valid"] and key in sources
    }
    missing_keys = sorted(set(sources) - set(sidecars))
    invalid_source_keys = sorted(
        key for key in sources if key in sidecars and not sidecars[key]["valid"]
    )
    passed = (
        not source_failures
        and not duplicate_keys
        and not invalid
        and len(valid_keys) == len(sources)
    )
    return {
        "schema": "hot3d_v7_gtaug_sidecar_validation_v1",
        "passed": passed,
        "data_dir": str(data_dir),
        "sidecar_dir": str(sidecar_dir),
        "source_count": len(sources),
        "sidecar_count": len(sidecars),
        "valid_count": len(valid_keys),
        "missing_count": len(missing_keys),
        "invalid_source_count": len(invalid_source_keys),
        "extra_count": len(set(sidecars) - set(sources)),
        "source_failures": source_failures,
        "duplicate_keys": sorted(set(duplicate_keys)),
        "missing_keys": missing_keys,
        "invalid_source_keys": invalid_source_keys,
        "invalid_sidecars": invalid,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Require one complete v7-bbox GT-Aug HaMeR sidecar for every HOT3D "
            "v7 sequence."
        )
    )
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--v7-root", type=Path, default=DEFAULT_V7_ROOT)
    parser.add_argument("--sidecar-root", type=Path, default=DEFAULT_SIDECAR_ROOT)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = validate_sidecars(
        args.v7_root / "hot3d" / args.split,
        args.sidecar_root / "hot3d" / args.split,
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        "HOT3D v7 GT-Aug sidecars: "
        f"valid={report['valid_count']}/{report['source_count']} "
        f"missing={report['missing_count']} "
        f"invalid={len(report['invalid_sidecars'])} "
        f"extra={report['extra_count']}"
    )
    if report["missing_keys"]:
        print("First missing keys: " + ", ".join(report["missing_keys"][:20]))
    if report["invalid_sidecars"]:
        for item in report["invalid_sidecars"][:10]:
            print(f"Invalid {item['path']}: {'; '.join(item['failures'])}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
