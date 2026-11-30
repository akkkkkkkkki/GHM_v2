from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path(
    "/inspire/hdd/project/robot-body/yanglixin-p-yanglixin/qiuyang/gen_hand/conf/experiment/mixed.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find package files that contain a top-level key such as imgseq."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Experiment yaml containing data.train_data_dirs and/or data.val_data_dirs.",
    )
    parser.add_argument("--key", type=str, default="imgseq", help="Top-level key to search for.")
    parser.add_argument(
        "--split",
        choices=("all", "train", "val"),
        default="all",
        help="Which configured data dirs to scan.",
    )
    parser.add_argument("--workers", type=int, default=16, help="Number of parallel file readers.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max files per source dir, useful for quick smoke checks.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the full report as JSON.",
    )
    return parser.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(path)
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except Exception:
        pass

    try:
        import yaml

        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data or {}
    except Exception as exc:
        raise RuntimeError(
            "Failed to parse yaml. Install omegaconf/PyYAML or run from the training env."
        ) from exc


def _as_path_list(value: Any) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(item) for item in value]


def resolve_sources(config_path: Path, split: str) -> list[tuple[str, Path]]:
    cfg = _load_yaml(config_path)
    data_cfg = cfg.get("data") or {}

    sources: list[tuple[str, Path]] = []
    if split in {"all", "train"}:
        sources.extend(("train", path) for path in _as_path_list(data_cfg.get("train_data_dirs")))
    if split in {"all", "val"}:
        sources.extend(("val", path) for path in _as_path_list(data_cfg.get("val_data_dirs")))
    return sources


def iter_package_files(source_dir: Path, limit: int | None) -> list[Path]:
    files = sorted(source_dir.glob("*.h5"))
    if not files:
        files = sorted(source_dir.glob("*.pt"))
    if limit is not None:
        files = files[:limit]
    return files


def infer_dataset_name(source_dir: Path) -> str:
    if source_dir.name in {"train", "val", "test"}:
        return source_dir.parent.name
    return source_dir.name


def check_file(path: Path, key: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "has_key": False,
        "shape": None,
        "dtype": None,
        "error": None,
    }
    try:
        if path.suffix == ".h5":
            import h5py

            with h5py.File(path, "r") as f:
                if key in f:
                    result["has_key"] = True
                    value = f[key]
                    result["shape"] = list(value.shape) if hasattr(value, "shape") else None
                    result["dtype"] = str(value.dtype) if hasattr(value, "dtype") else None
        elif path.suffix == ".pt":
            import torch

            sample = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(sample, dict) and key in sample:
                value = sample[key]
                result["has_key"] = True
                result["shape"] = list(value.shape) if hasattr(value, "shape") else None
                result["dtype"] = str(getattr(value, "dtype", type(value).__name__))
        else:
            result["error"] = f"unsupported suffix: {path.suffix}"
    except Exception as exc:
        result["error"] = repr(exc)
    return result


def scan_source(split: str, source_dir: Path, key: str, workers: int, limit: int | None) -> dict[str, Any]:
    files = iter_package_files(source_dir, limit)
    hits: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        future_map = {executor.submit(check_file, path, key): path for path in files}
        for future in as_completed(future_map):
            row = future.result()
            if row["error"] is not None:
                errors.append(row)
            elif row["has_key"]:
                hits.append(row)

    hits.sort(key=lambda row: row["path"])
    errors.sort(key=lambda row: row["path"])
    return {
        "split": split,
        "dataset": infer_dataset_name(source_dir),
        "source_dir": str(source_dir),
        "num_files": len(files),
        "num_hits": len(hits),
        "num_errors": len(errors),
        "hits": hits,
        "errors": errors,
    }


def main() -> None:
    args = parse_args()
    sources = resolve_sources(args.config, args.split)
    if not sources:
        raise SystemExit(f"No data dirs found in {args.config} for split={args.split}")

    report = {
        "config": str(args.config),
        "key": args.key,
        "split": args.split,
        "sources": [],
    }

    total_files = 0
    total_hits = 0
    total_errors = 0
    for split, source_dir in sources:
        print(f"Scanning [{split}/{infer_dataset_name(source_dir)}] {source_dir}", flush=True)
        source_report = scan_source(split, source_dir, args.key, args.workers, args.limit)
        report["sources"].append(source_report)
        total_files += int(source_report["num_files"])
        total_hits += int(source_report["num_hits"])
        total_errors += int(source_report["num_errors"])

        print(
            f"[{split}/{source_report['dataset']}] "
            f"files={source_report['num_files']} "
            f"hits={source_report['num_hits']} "
            f"errors={source_report['num_errors']} "
            f"dir={source_dir}"
        )
        for hit in source_report["hits"]:
            shape = hit["shape"] if hit["shape"] is not None else "?"
            dtype = hit["dtype"] if hit["dtype"] is not None else "?"
            print(f"  HAS {args.key}: {hit['path']} shape={shape} dtype={dtype}")
        for error in source_report["errors"][:10]:
            print(f"  ERROR: {error['path']} {error['error']}")
        if len(source_report["errors"]) > 10:
            print(f"  ... {len(source_report['errors']) - 10} more errors")

    print(f"TOTAL files={total_files} hits={total_hits} errors={total_errors}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote JSON report: {args.json_out}")


if __name__ == "__main__":
    main()
