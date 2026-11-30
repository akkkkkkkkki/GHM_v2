#!/usr/bin/env python3
"""Preflight the coordinate sidecar through the real sliding-window loader."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import SlidingWindowHandDataset, parse_caption_coord_ratio
from script.prepare_sliding_coords import DEFAULT_OUTPUT_ROOT, SOURCE_SPECS


COORD_RE = re.compile(r"<\s*[-+0-9.eE]+\s*,\s*[-+0-9.eE]+\s*>")
LENGTH_CACHE_ROOT = ROOT_DIR / ".cache" / "sequence_lengths"
LOADER_DATASET_NAMES = {
    "oakink2clip": "text120_ego_oakink2clip",
    "taco": "text120_ego_taco",
    "hoi4d": "text120_ego_hoi4d",
    "arctic": "text120_ego_arctic",
    "hot3d": "text120_ego_hot3d_hamer_v4",
}


def length_manifest_for(dataset_name: str) -> Path | None:
    cache_name = (
        "text120_ego_hot3d_hamer_v4_train.jsonl"
        if dataset_name == "hot3d"
        else f"text120_ego_{dataset_name}_train.jsonl"
    )
    path = LENGTH_CACHE_ROOT / cache_name
    return path if path.is_file() else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--text-root",
        type=Path,
        default=None,
        help=(
            "Optional rewritten-text/T5 sidecar. When supplied, preflight "
            "aligned_coord_text instead of the geometry-only semantic mode."
        ),
    )
    parser.add_argument("--baseline-config", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--samples-per-dataset", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected = set(args.datasets or [spec.name for spec in SOURCE_SPECS])
    report: dict[str, object] = {
        "schema": "genhand-sliding-coordinate-loader-preflight-v1",
        "root": str(args.root),
        "text_root": str(args.text_root) if args.text_root else None,
        "baseline_config": str(args.baseline_config) if args.baseline_config else None,
        "datasets": {},
        "ok": True,
    }
    for spec in SOURCE_SPECS:
        if spec.name not in selected:
            continue
        started = time.time()
        source_report: dict[str, object] = {
            "data_root": str(spec.h5_root),
            "loader_dataset_name": LOADER_DATASET_NAMES.get(
                spec.name, f"text120_ego_{spec.name}"
            ),
            "samples": [],
            "errors": [],
        }
        try:
            dataset = SlidingWindowHandDataset(
                data_dir=spec.h5_root,
                mode="train",
                # Exercise the same prefixed source names used by
                # train_minimal; SlidingCoordinateStore must canonicalize
                # these to the sidecar's source directory.
                dataset_name=str(source_report["loader_dataset_name"]),
                window_size=120,
                stride=10,
                include_short=True,
                sequence_length_manifest=length_manifest_for(spec.name),
                # The preflight targets coordinate/frame plumbing.  Some
                # staged sources do not have a length-matched visual sidecar;
                # use the loader's zero visual placeholder so this check does
                # not rebuild or override the experiment's Hamer policy.
                online_hamer_enabled=True,
                online_image_paths_required=False,
                text_stripped_prob=0.5,
                consistent_text_per_source=True,
                coordinate_sidecar_root=args.root,
                coordinate_sidecar_missing_policy="disable_coord",
                coordinate_text_mode=(
                    "aligned_coord_text"
                    if args.text_root is not None
                    else "semantic_plus_coord_token"
                ),
                coordinate_text_sidecar_root=args.text_root,
                coordinate_text_sidecar_missing_policy="disable_coord",
            )
            source_report["num_packages"] = len(dataset.files)
            source_report["num_windows"] = len(dataset)
            count = min(max(0, int(args.samples_per_dataset)), len(dataset))
            if count:
                positions = torch.linspace(0, len(dataset) - 1, count).long().tolist()
            else:
                positions = []
            for position in positions:
                sample = dataset[int(position)]
                caption = str(sample.get("caption", ""))
                text_sidecar_status = str(
                    sample.get("coordinate_text_sidecar_status", "")
                )
                if args.text_root is None and COORD_RE.search(caption):
                    raise RuntimeError(
                        f"stale numeric caption at window={position}: {caption[:160]!r}"
                    )
                ratio = sample.get("coord_ratio")
                mask = sample.get("coord_mask")
                if not torch.is_tensor(ratio) or not torch.is_tensor(mask):
                    raise RuntimeError(f"missing coordinate tensors at window={position}")
                if ratio.ndim != 2 or ratio.shape[-1] != 2:
                    raise RuntimeError(f"invalid coord shape at window={position}: {tuple(ratio.shape)}")
                if tuple(mask.shape) != (ratio.shape[0],):
                    raise RuntimeError(f"invalid coord mask at window={position}: {tuple(mask.shape)}")
                if args.text_root is not None:
                    if "text_embeds" in sample:
                        raise RuntimeError(
                            f"unreleased source text embeddings at window={position}"
                        )
                    text_embed = sample.get("text_embed")
                    if not torch.is_tensor(text_embed) or tuple(text_embed.shape) != (77, 1024):
                        raise RuntimeError(
                            f"invalid selected text embedding at window={position}: "
                            f"{getattr(text_embed, 'shape', None)}"
                        )
                    if text_sidecar_status == "aligned_with_coord":
                        caption_coords = parse_caption_coord_ratio(caption)
                        active_coords = ratio[mask.to(dtype=torch.bool)]
                        if caption_coords.shape[0] == 0 or active_coords.shape[0] == 0:
                            raise RuntimeError(
                                f"aligned sample has no active coordinate at window={position}"
                            )
                        distances = torch.cdist(caption_coords, active_coords)
                        if bool((distances.min(dim=1).values > 8.0e-5).any()):
                            raise RuntimeError(
                                f"caption/token coordinate mismatch at window={position}: "
                                f"caption={caption_coords.tolist()} token={active_coords.tolist()}"
                            )
                    else:
                        if COORD_RE.search(caption):
                            raise RuntimeError(
                                f"fallback retained numeric caption at window={position}: "
                                f"status={text_sidecar_status} caption={caption[:160]!r}"
                            )
                        if bool(sample.get("has_coord", False)) or bool(mask.any()):
                            raise RuntimeError(
                                f"fallback retained active coordinate at window={position}: "
                                f"status={text_sidecar_status}"
                            )
                sample_meta = sample.get("meta", {})
                window_start = int(sample_meta.get("window_start", 0)) if isinstance(sample_meta, dict) else 0
                sidecar_status = str(sample.get("coordinate_sidecar_status", "missing"))
                source_report["samples"].append(
                    {
                        "index": int(position),
                        "window_start": window_start,
                        "source_file": str(sample.get("source_file", "")),
                        "caption": caption,
                        "has_coord": bool(sample.get("has_coord", False)),
                        "coord_shape": list(ratio.shape),
                        "valid_count": int(mask.to(dtype=torch.bool).sum().item()),
                        "sidecar_status": sidecar_status,
                        "text_sidecar_status": text_sidecar_status,
                    }
                )
        except Exception as exc:  # noqa: BLE001 - report all source failures.
            source_report["errors"] = [f"{type(exc).__name__}: {exc}"]
            report["ok"] = False
        source_report["elapsed_seconds"] = round(time.time() - started, 3)
        report["datasets"][spec.name] = source_report
        print(
            f"[preflight] {spec.name}: windows={source_report.get('num_windows')} "
            f"samples={len(source_report.get('samples', []))} "
            f"errors={len(source_report.get('errors', []))}",
            flush=True,
        )
    report_root = args.text_root if args.text_root is not None else args.root
    output = report_root / "reports" / "loader_preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[preflight] wrote {output} ok={report['ok']}", flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
