#!/usr/bin/env python3
"""Run depth-only DA3 inference for an ARCTIC staging manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.infer_holoassist_da3 import (
    atomic_save_depth,
    choose_device,
    import_depth_only_da3,
    valid_existing_depth,
)


DEFAULT_DA3_REPO = Path("/inspire/hdd/project/robot-dna/ky26130/Depth-Anything-3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--da3-repo", type=Path, default=DEFAULT_DA3_REPO)
    parser.add_argument("--model", type=Path, default=DEFAULT_DA3_REPO / "checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--process-res", type=int, default=504)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_samples(args: argparse.Namespace) -> list[dict]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output_root = args.output_root.resolve()
    samples = []
    for index, item in enumerate(manifest.get("files", [])):
        if index % args.num_shards != args.shard_id:
            continue
        output_path = Path(item["depth"]).resolve()
        if output_root != output_path and output_root not in output_path.parents:
            raise ValueError(f"Depth path escapes output root: {output_path}")
        fx, fy, cx, cy = (float(value) for value in item["cam_in"])
        samples.append(
            {
                "image_path": Path(item["rgb"]),
                "output_path": output_path,
                "K": np.asarray(
                    [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                ),
                "sequence_id": str(item["sequence_id"]),
            }
        )
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("No ARCTIC DA3 samples selected")
    return samples


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main() -> int:
    args = parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard-id must satisfy 0 <= id < --num-shards")
    samples = load_samples(args)
    if args.dry_run:
        for sample in samples[:10]:
            image = read_rgb(sample["image_path"])
            print(
                f"{sample['sequence_id']} image={image.shape} "
                f"-> {sample['output_path']}"
            )
        return 0

    pending = [s for s in samples if not valid_existing_depth(s["output_path"])]
    print(f"assigned={len(samples)} existing={len(samples)-len(pending)} pending={len(pending)}")
    if not pending:
        return 0

    import torch

    DepthAnything3 = import_depth_only_da3(args.da3_repo.resolve() / "src")
    device = choose_device(args.device, torch, args.shard_id)
    model = DepthAnything3.from_pretrained(
        str(args.model.resolve()), local_files_only=True
    ).to(device)
    model.eval()
    started = time.perf_counter()
    failures = []
    saved = 0
    for index, sample in enumerate(pending, 1):
        try:
            image = read_rgb(sample["image_path"])
            with torch.inference_mode():
                prediction = model.inference(
                    image=[image],
                    intrinsics=sample["K"][None],
                    process_res=args.process_res,
                    process_res_method="upper_bound_resize",
                )
            depth = np.asarray(prediction.depth[0], dtype=np.float32)
            if depth.ndim != 2 or not np.isfinite(depth).all() or not (depth > 0).any():
                raise ValueError(f"invalid depth {depth.shape}/{depth.dtype}")
            atomic_save_depth(sample["output_path"], depth)
            saved += 1
        except Exception as exc:
            failures.append(
                {"sequence_id": sample["sequence_id"], "error": repr(exc)}
            )
        print(
            f"[{index}/{len(pending)}] saved={saved} failed={len(failures)} "
            f"elapsed={time.perf_counter()-started:.1f}s",
            flush=True,
        )
    report = {
        "manifest": str(args.manifest.resolve()),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "assigned": len(samples),
        "saved": saved,
        "failures": failures,
    }
    manifest_name = args.manifest.stem
    report_path = args.output_root / (
        f"_arctic_da3_{manifest_name}_shard_{args.shard_id:03d}_of_{args.num_shards:03d}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
