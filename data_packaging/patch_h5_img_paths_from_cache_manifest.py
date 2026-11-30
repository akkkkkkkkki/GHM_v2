from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np


DEFAULT_CACHE_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/add_img")
DEFAULT_CACHE_MANIFEST = DEFAULT_CACHE_ROOT / "cache_manifest.jsonl"
DEFAULT_REPORT = DEFAULT_CACHE_ROOT / "patch_h5_img_paths_report.json"
DEFAULT_MANIFEST_H5_ROOT = Path("/inspire/dataset/mano-hand/v5")
DEFAULT_TARGET_H5_ROOT = Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/ego")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid jsonl: {exc}") from exc


def iter_h5_groups(path: Path, max_groups: int = 0) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    current_h5: str | None = None
    rows: list[dict[str, Any]] = []
    groups = 0
    for row in iter_jsonl(path):
        h5_path = str(row["h5_path"])
        if rows and h5_path != current_h5:
            yield str(current_h5), rows
            groups += 1
            if max_groups and groups >= max_groups:
                return
            rows = []
        current_h5 = h5_path
        rows.append(row)
    if rows and (not max_groups or groups < max_groups):
        yield str(current_h5), rows


def _decode_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if hasattr(value, "tolist"):
        return _decode_attr(value.tolist())
    return value


def resolve_target_h5_path(
    manifest_h5_path: str,
    *,
    manifest_h5_root: Path | None,
    target_h5_root: Path | None,
) -> Path:
    source_path = Path(manifest_h5_path)
    if target_h5_root is None:
        return source_path
    if manifest_h5_root is not None:
        try:
            rel_path = source_path.relative_to(manifest_h5_root)
            return target_h5_root / rel_path
        except ValueError:
            pass
    if len(source_path.parts) >= 3:
        return target_h5_root / source_path.parts[-3] / source_path.parts[-2] / source_path.parts[-1]
    return target_h5_root / source_path.name


def parse_dataset_aliases(values: list[str] | None) -> dict[str, list[str]]:
    aliases: dict[str, list[str]] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"invalid dataset alias {value!r}; expected SRC=DST[,DST...]")
        src, dsts = value.split("=", 1)
        src = src.strip()
        if not src:
            raise ValueError(f"invalid dataset alias {value!r}; empty source dataset")
        parsed_dsts = [dst.strip() for dst in dsts.split(",") if dst.strip()]
        if not parsed_dsts:
            raise ValueError(f"invalid dataset alias {value!r}; empty target dataset")
        aliases.setdefault(src, []).extend(parsed_dsts)
    return aliases


def resolve_target_h5_paths(
    manifest_h5_path: str,
    *,
    manifest_h5_root: Path | None,
    target_h5_root: Path | None,
    dataset_aliases: dict[str, list[str]],
) -> list[Path]:
    paths = [
        resolve_target_h5_path(
            manifest_h5_path,
            manifest_h5_root=manifest_h5_root,
            target_h5_root=target_h5_root,
        )
    ]
    if not dataset_aliases or target_h5_root is None:
        return paths

    source_path = Path(manifest_h5_path)
    rel_parts: tuple[str, ...] | None = None
    if manifest_h5_root is not None:
        try:
            rel_parts = source_path.relative_to(manifest_h5_root).parts
        except ValueError:
            rel_parts = None
    if rel_parts is None and len(source_path.parts) >= 3:
        rel_parts = source_path.parts[-3:]
    if not rel_parts:
        return paths

    dataset = rel_parts[0]
    for alias in dataset_aliases.get(dataset, []):
        paths.append(target_h5_root.joinpath(alias, *rel_parts[1:]))

    deduped: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            deduped.append(path)
            seen.add(key)
    return deduped


def write_img_paths(
    h5_path: Path,
    rows: list[dict[str, Any]],
    *,
    manifest_path: Path,
    allow_missing: bool,
    overwrite: bool,
    dry_run: bool,
    update_has_img_mask: bool,
) -> dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda row: int(row["frame_idx"]))
    frame_indices = [int(row["frame_idx"]) for row in rows_sorted]
    img_paths = [str(row.get("cache_path", "")) if bool(row.get("cache_exists", False)) else "" for row in rows_sorted]
    missing = [row for row, path in zip(rows_sorted, img_paths) if not path or not Path(path).exists()]

    with h5py.File(h5_path, "r" if dry_run else "r+") as h5:
        if "kp2d" not in h5:
            raise KeyError(f"missing kp2d in {h5_path}")
        length = int(h5["kp2d"].shape[0])
        expected = list(range(length))
        if frame_indices != expected:
            raise ValueError(
                f"frame_idx mismatch for {h5_path}: got {len(frame_indices)} rows, "
                f"length={length}, first_last={frame_indices[:3]}...{frame_indices[-3:]}"
            )
        if missing and not allow_missing:
            first = missing[0]
            raise FileNotFoundError(
                f"{h5_path}: {len(missing)} missing cache images; "
                f"first frame_idx={first.get('frame_idx')} cache_path={first.get('cache_path')}"
            )

        if dry_run:
            return {
                "h5_path": str(h5_path),
                "manifest_h5_path": str(rows_sorted[0].get("h5_path", "")) if rows_sorted else "",
                "length": length,
                "missing": len(missing),
                "status": "dry_run",
            }

        if "meta" not in h5:
            h5.create_group("meta")
        meta = h5["meta"]

        if "img_paths" in meta:
            if not overwrite:
                return {
                    "h5_path": str(h5_path),
                    "manifest_h5_path": str(rows_sorted[0].get("h5_path", "")) if rows_sorted else "",
                    "length": length,
                    "missing": len(missing),
                    "status": "skipped_existing",
                }
            del meta["img_paths"]

        dtype = h5py.string_dtype(encoding="utf-8")
        meta.create_dataset("img_paths", data=np.asarray(img_paths, dtype=object), dtype=dtype)
        meta.attrs["img_path_source_manifest"] = str(manifest_path)
        meta.attrs["img_path_format"] = "cache_png"
        meta.attrs["img_path_missing_count"] = int(len(missing))
        meta.attrs["img_path_all_present"] = bool(len(missing) == 0)

        if update_has_img_mask:
            has_img = np.asarray([bool(path) for path in img_paths], dtype=np.bool_)
            if "mask" not in h5:
                h5.create_group("mask")
            mask = h5["mask"]
            if "has_img_mask" in mask:
                if mask["has_img_mask"].shape != has_img.shape:
                    del mask["has_img_mask"]
                    mask.create_dataset("has_img_mask", data=has_img)
                else:
                    mask["has_img_mask"][...] = has_img
            else:
                mask.create_dataset("has_img_mask", data=has_img)

        return {
            "h5_path": str(h5_path),
            "manifest_h5_path": str(rows_sorted[0].get("h5_path", "")) if rows_sorted else "",
            "length": length,
            "missing": len(missing),
            "status": "written",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch packed h5 files with meta/img_paths from a cache manifest.")
    parser.add_argument("--cache-manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--manifest-h5-root", type=Path, default=DEFAULT_MANIFEST_H5_ROOT)
    parser.add_argument("--target-h5-root", type=Path, default=DEFAULT_TARGET_H5_ROOT)
    parser.add_argument("--no-h5-root-remap", action="store_true")
    parser.add_argument(
        "--target-dataset-alias",
        action="append",
        default=[],
        help="Also patch target dataset aliases for manifest datasets, e.g. oakink2clip=oakink2clip_validall.",
    )
    parser.add_argument("--fail-on-missing-h5", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-update-has-img-mask", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--max-groups", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    processed = 0
    processed_targets = 0
    manifest_h5_root = None if args.no_h5_root_remap else args.manifest_h5_root
    target_h5_root = None if args.no_h5_root_remap else args.target_h5_root
    dataset_aliases = parse_dataset_aliases(args.target_dataset_alias)

    for h5_path_str, rows in iter_h5_groups(args.cache_manifest, args.max_groups):
        processed += 1
        target_h5_paths = resolve_target_h5_paths(
            h5_path_str,
            manifest_h5_root=manifest_h5_root,
            target_h5_root=target_h5_root,
            dataset_aliases=dataset_aliases,
        )
        for target_h5_path in target_h5_paths:
            processed_targets += 1
            if not target_h5_path.exists() and not args.fail_on_missing_h5:
                result = {
                    "h5_path": str(target_h5_path),
                    "manifest_h5_path": h5_path_str,
                    "length": len(rows),
                    "missing": 0,
                    "status": "skipped_missing_h5",
                }
                results.append(result)
                counts[result["status"]] = counts.get(result["status"], 0) + 1
                continue
            try:
                result = write_img_paths(
                    target_h5_path,
                    rows,
                    manifest_path=args.cache_manifest,
                    allow_missing=args.allow_missing,
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                    update_has_img_mask=not args.no_update_has_img_mask,
                )
                results.append(result)
                counts[result["status"]] = counts.get(result["status"], 0) + 1
            except Exception as exc:
                error = {
                    "manifest_h5_path": h5_path_str,
                    "target_h5_path": str(target_h5_path),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(error)
                counts["error"] = counts.get("error", 0) + 1
                if not args.continue_on_error:
                    break
        if errors and not args.continue_on_error:
            break

        if args.progress_every > 0 and processed % args.progress_every == 0:
            print(f"[progress] groups={processed} counts={counts} errors={len(errors)}")

    report = {
        "cache_manifest": str(args.cache_manifest),
        "dry_run": bool(args.dry_run),
        "allow_missing": bool(args.allow_missing),
        "overwrite": bool(args.overwrite),
        "update_has_img_mask": not args.no_update_has_img_mask,
        "skip_missing_h5": not args.fail_on_missing_h5,
        "manifest_h5_root": str(manifest_h5_root) if manifest_h5_root is not None else None,
        "target_h5_root": str(target_h5_root) if target_h5_root is not None else None,
        "dataset_aliases": dataset_aliases,
        "processed_groups": processed,
        "processed_targets": processed_targets,
        "counts": counts,
        "missing_groups": sum(1 for item in results if int(item.get("missing", 0)) > 0),
        "missing_frames": int(sum(int(item.get("missing", 0)) for item in results)),
        "errors": errors,
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"processed_groups={processed} processed_targets={processed_targets} counts={counts} errors={len(errors)}")
    print(f"missing_groups={report['missing_groups']} missing_frames={report['missing_frames']}")
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
