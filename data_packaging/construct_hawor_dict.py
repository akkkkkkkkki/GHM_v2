from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.construct_dict import (  # noqa: E402
    DATASET_CHOICES,
    get_manifest_path,
    get_prepared_input_dir,
    load_imgseq_from_paths,
    normalize_dataset_name,
    shard_items,
    validate_shard_args,
)
from script.hawor_encode_imgseq import (  # noqa: E402
    DEFAULT_HAWOR_CHECKPOINT,
    DEFAULT_HAWOR_ROOT,
    build_hawor_runtime,
    encode_seq_from_bbx_paths,
)
from dataset.hand_dataset import load_data  # noqa: E402


DEFAULT_PACKAGE_ROOT = Path("/inspire/dataset/mano-hand/v5")


def get_hawor_output_dir(dataset_name: str, split: str) -> Path:
    return (
        Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/hawor")
        / dataset_name
        / split
        / "bbx"
    )


def get_package_input_dir(dataset_name: str, split: str, package_root: Path = DEFAULT_PACKAGE_ROOT) -> Path:
    package_dataset_name = "hot3d" if dataset_name == "hot3dclip" else dataset_name
    return Path(package_root) / package_dataset_name / split


def _image_dataset_name_candidates(dataset_name: str) -> list[str]:
    candidates = [dataset_name]
    if dataset_name == "hot3dclip":
        candidates.append("hot3d")
    return candidates


def _first_existing_image(image_paths: list[str]) -> Path:
    for image_path in image_paths:
        path = Path(str(image_path))
        if path.is_file():
            return path
    raise FileNotFoundError(f"No readable image path found. First path: {image_paths[0] if image_paths else '<empty>'}")


def infer_intrinsics_from_package(
    package: dict[str, Any],
    img_focal_override: float | None,
    img_center_override: list[float] | None,
) -> tuple[float, list[float], str]:
    if img_focal_override is not None and img_center_override is not None:
        return float(img_focal_override), [float(img_center_override[0]), float(img_center_override[1])], "cli"

    for key in ("K_fullimg", "K", "intrinsics"):
        if key not in package:
            continue
        K = torch.as_tensor(package[key], dtype=torch.float32)
        if K.ndim == 3:
            K = K[0]
        if K.ndim == 2 and K.shape[0] >= 2 and K.shape[1] >= 3:
            focal = img_focal_override if img_focal_override is not None else float(K[0, 0].item())
            center = (
                [float(img_center_override[0]), float(img_center_override[1])]
                if img_center_override is not None
                else [float(K[0, 2].item()), float(K[1, 2].item())]
            )
            return float(focal), center, key

    image_path = _first_existing_image(package["image_paths"])
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Failed to read image for intrinsics inference: {image_path}")
    height, width = img.shape[:2]
    focal = img_focal_override if img_focal_override is not None else float((height * height + width * width) ** 0.5)
    center = (
        [float(img_center_override[0]), float(img_center_override[1])]
        if img_center_override is not None
        else [width * 0.5, height * 0.5]
    )
    return float(focal), center, "image_size"


def _sequence_name_from_package(data_path: Path, package: dict[str, Any]) -> str:
    if data_path.stem:
        return data_path.stem
    meta = package.get("meta", {})
    if isinstance(meta, dict) and "seq_idx" in meta:
        return f"seq_{int(meta['seq_idx'])}"
    raise KeyError(f"Cannot infer sequence name for package: {data_path}")


def _resolve_add_img_sequence_dir(
    image_root: Path,
    dataset_name: str,
    split: str,
    seq_name: str,
) -> Path:
    root = Path(image_root)
    candidates = []
    for image_dataset_name in _image_dataset_name_candidates(dataset_name):
        candidates.append(root / image_dataset_name / split / seq_name)
    candidates.extend([
        root / split / seq_name,
        root / seq_name,
        root,
    ])
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.png")):
            return candidate
    raise FileNotFoundError(
        "Could not find cached images for "
        f"dataset={dataset_name}, split={split}, seq={seq_name} under image_root={image_root}"
    )


def image_paths_from_add_img_cache(
    package: dict[str, Any],
    data_path: Path,
    image_root: Path,
    dataset_name: str,
    split: str,
) -> list[str]:
    seq_name = _sequence_name_from_package(data_path, package)
    seq_dir = _resolve_add_img_sequence_dir(image_root, dataset_name, split, seq_name)
    length = int(package["length"])
    image_paths = [seq_dir / f"{frame_idx:06d}.png" for frame_idx in range(length)]
    if all(path.is_file() for path in image_paths):
        return [str(path) for path in image_paths]

    sorted_images = sorted(seq_dir.glob("*.png"))
    if len(sorted_images) == length:
        return [str(path) for path in sorted_images]

    missing = [str(path) for path in image_paths if not path.is_file()]
    preview = ", ".join(missing[:3])
    raise FileNotFoundError(
        f"Image cache length/path mismatch for {data_path}: expected {length} pngs in {seq_dir}, "
        f"found {len(sorted_images)}. Missing examples: {preview}"
    )


def parse_img_center(value: str | None) -> list[float] | None:
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--img-center must be formatted as 'cx,cy'")
    return [float(parts[0]), float(parts[1])]


def _print_image_quality_summary(hawor_meta: dict[str, Any], prefix: str = "  ") -> None:
    per_hand = hawor_meta.get("per_hand", {})
    if not isinstance(per_hand, dict):
        return
    parts = []
    for hand_name, stats in per_hand.items():
        if not isinstance(stats, dict):
            continue
        missing = int(stats.get("missing_images", 0))
        unreadable = int(stats.get("unreadable_images", 0))
        if missing or unreadable:
            parts.append(f"{hand_name}: missing={missing}, unreadable={unreadable}")
    if parts:
        print(f"{prefix}Image warnings: " + "; ".join(parts), flush=True)


def encode_prepared_cache(args: argparse.Namespace) -> None:
    dataset_name = normalize_dataset_name(args.dataset)
    in_dir = Path(args.input_dir) if args.input_dir else get_prepared_input_dir(dataset_name, args.split)
    if not in_dir.exists():
        raise RuntimeError(f"Prepared input directory not found: {in_dir}")

    pt_files = sorted(in_dir.glob("*.pt"))
    if not pt_files:
        raise RuntimeError(f"No prepared .pt files found in {in_dir}")

    sharded_files = shard_items(pt_files, args.num_shards, args.shard_id)
    if not sharded_files:
        raise RuntimeError(
            f"No prepared_cache files assigned to shard {args.shard_id}/{args.num_shards} for dataset {dataset_name}"
        )
    if not args.all and args.index >= len(sharded_files):
        raise ValueError(f"Index {args.index} out of range [0, {len(sharded_files)-1}] for selected shard")

    files_to_process = sharded_files if args.all else [sharded_files[args.index]]
    out_dir = Path(args.output_dir) if args.output_dir else get_hawor_output_dir(dataset_name, args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_hawor_runtime(
        checkpoint=args.checkpoint,
        hawor_root=args.hawor_root,
        device=args.device,
    )

    print(f"Using HaWoR checkpoint: {runtime['checkpoint']}", flush=True)
    print(f"Using input directory: {in_dir}", flush=True)
    print(f"Using output directory: {out_dir}", flush=True)
    print(
        f"Using shard {args.shard_id}/{args.num_shards} with {len(files_to_process)} item(s)",
        flush=True,
    )

    manifest = []
    for i, data_path in enumerate(files_to_process):
        print(f"\n[{i+1}/{len(files_to_process)}] Encoding {data_path.name}...", flush=True)
        out_path = out_dir / data_path.name
        if out_path.exists() and not args.overwrite:
            print(f"  Skip existing {out_path}", flush=True)
            manifest.append({"name": data_path.stem, "path": str(out_path), "status": "skipped"})
            continue

        package = torch.load(data_path, map_location="cpu", weights_only=False)
        img_focal, img_center, intrinsics_source = infer_intrinsics_from_package(
            package,
            img_focal_override=args.img_focal,
            img_center_override=args.img_center,
        )

        feats_seq, hawor_meta = encode_seq_from_bbx_paths(
            image_paths=package["image_paths"],
            bbx_xys=torch.as_tensor(package["bbx_xys"], dtype=torch.float32),
            img_focal=img_focal,
            img_center=img_center,
            runtime=runtime,
            min_chunk_len=args.min_chunk_len,
            dilate=args.dilate,
        )
        hawor_meta["intrinsics_source"] = intrinsics_source

        clip_data = {
            "meta": package["meta"],
            "length": package["length"],
            "bbx_xys": package["bbx_xys"],
            "image_paths": package["image_paths"],
            "dataset_idxs": package.get("dataset_idxs", []),
            "cache_key": package.get("cache_key", data_path.stem),
            "f_imgseq": feats_seq.detach().cpu(),
            "hawor_meta": hawor_meta,
        }
        if isinstance(clip_data.get("length"), int):
            clip_data["length"] = torch.tensor(clip_data["length"])
        if args.keep_imgseq:
            clip_data["imgseq"] = load_imgseq_from_paths(package["image_paths"])

        torch.save(clip_data, out_path)
        feat_shape = tuple(clip_data["f_imgseq"].shape)
        print(f"  Saved {out_path} with f_imgseq shape {feat_shape}", flush=True)
        _print_image_quality_summary(hawor_meta)
        manifest.append({"name": data_path.stem, "path": str(out_path), "status": "saved"})

    manifest_path = get_manifest_path(out_dir, args.num_shards, args.shard_id)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nEncode done. Output directory: {out_dir}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


def encode_package_cache(args: argparse.Namespace) -> None:
    dataset_name = normalize_dataset_name(args.dataset)
    in_dir = (
        Path(args.input_dir)
        if args.input_dir
        else get_package_input_dir(dataset_name, args.split, args.package_root)
    )
    if not in_dir.exists():
        raise RuntimeError(f"Package input directory not found: {in_dir}")
    if args.image_root is None:
        raise RuntimeError("--image-root is required when --input-kind packages")

    h5_files = sorted(in_dir.glob("*.h5"))
    if not h5_files:
        raise RuntimeError(f"No package .h5 files found in {in_dir}")

    sharded_files = shard_items(h5_files, args.num_shards, args.shard_id)
    if not sharded_files:
        raise RuntimeError(
            f"No package files assigned to shard {args.shard_id}/{args.num_shards} for dataset {dataset_name}"
        )
    if not args.all and args.index >= len(sharded_files):
        raise ValueError(f"Index {args.index} out of range [0, {len(sharded_files)-1}] for selected shard")

    files_to_process = sharded_files if args.all else [sharded_files[args.index]]
    out_dir = Path(args.output_dir) if args.output_dir else get_hawor_output_dir(dataset_name, args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_hawor_runtime(
        checkpoint=args.checkpoint,
        hawor_root=args.hawor_root,
        device=args.device,
    )

    print(f"Using HaWoR checkpoint: {runtime['checkpoint']}", flush=True)
    print(f"Using package directory: {in_dir}", flush=True)
    print(f"Using image root: {args.image_root}", flush=True)
    print(f"Using output directory: {out_dir}", flush=True)
    print(
        f"Using shard {args.shard_id}/{args.num_shards} with {len(files_to_process)} item(s)",
        flush=True,
    )

    manifest = []
    for i, data_path in enumerate(files_to_process):
        print(f"\n[{i+1}/{len(files_to_process)}] Encoding {data_path.name}...", flush=True)
        out_path = out_dir / f"{data_path.stem}.pt"
        if out_path.exists() and not args.overwrite:
            print(f"  Skip existing {out_path}", flush=True)
            manifest.append({"name": data_path.stem, "path": str(out_path), "status": "skipped"})
            continue

        package = load_data(data_path)
        image_paths = image_paths_from_add_img_cache(
            package=package,
            data_path=data_path,
            image_root=args.image_root,
            dataset_name=dataset_name,
            split=args.split,
        )
        package["image_paths"] = image_paths
        img_focal, img_center, intrinsics_source = infer_intrinsics_from_package(
            package,
            img_focal_override=args.img_focal,
            img_center_override=args.img_center,
        )

        feats_seq, hawor_meta = encode_seq_from_bbx_paths(
            image_paths=image_paths,
            bbx_xys=torch.as_tensor(package["bbx_xys"], dtype=torch.float32),
            img_focal=img_focal,
            img_center=img_center,
            runtime=runtime,
            min_chunk_len=args.min_chunk_len,
            dilate=args.dilate,
        )
        hawor_meta["intrinsics_source"] = intrinsics_source
        hawor_meta["package_path"] = str(data_path)
        hawor_meta["image_root"] = str(Path(args.image_root).resolve())

        clip_data = {
            "meta": package.get("meta", {}),
            "length": int(package["length"]),
            "bbx_xys": package["bbx_xys"],
            "K_fullimg": package.get("K_fullimg"),
            "image_paths": image_paths,
            "source_file": str(data_path),
            "cache_key": data_path.stem,
            "f_imgseq": feats_seq.detach().cpu(),
            "hawor_meta": hawor_meta,
        }
        if args.keep_imgseq:
            clip_data["imgseq"] = load_imgseq_from_paths(image_paths)

        torch.save(clip_data, out_path)
        feat_shape = tuple(clip_data["f_imgseq"].shape)
        print(f"  Saved {out_path} with f_imgseq shape {feat_shape}", flush=True)
        _print_image_quality_summary(hawor_meta)
        manifest.append({"name": data_path.stem, "path": str(out_path), "status": "saved"})

    manifest_path = get_manifest_path(out_dir, args.num_shards, args.shard_id)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nEncode done. Output directory: {out_dir}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)


def infer_input_kind(args: argparse.Namespace) -> str:
    if args.input_kind != "auto":
        return args.input_kind
    if args.input_dir is not None:
        input_dir = Path(args.input_dir)
        if any(input_dir.glob("*.h5")):
            return "packages"
        if any(input_dir.glob("*.pt")):
            return "prepared"
    if args.image_root is not None:
        return "packages"
    return "prepared"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode prepared hand-image cache with HaWoR token_out features.")
    parser.add_argument("--dataset", type=str, default="hot3d", choices=DATASET_CHOICES)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-imgseq", action="store_true")
    parser.add_argument("--input-kind", choices=("auto", "prepared", "packages"), default="auto")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE_ROOT)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Root of cached frame images, e.g. /.../add_img or /.../add_img/hot3d/test.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_HAWOR_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--img-focal", type=float, default=None)
    parser.add_argument("--img-center", type=parse_img_center, default=None, help="Override full-image center as 'cx,cy'.")
    parser.add_argument("--min-chunk-len", type=int, default=1)
    parser.add_argument("--dilate", type=float, default=1.2)
    args = parser.parse_args()
    validate_shard_args(args.num_shards, args.shard_id)
    if args.min_chunk_len < 1:
        raise ValueError("--min-chunk-len must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    input_kind = infer_input_kind(args)
    if input_kind == "packages":
        encode_package_cache(args)
    else:
        encode_prepared_cache(args)


if __name__ == "__main__":
    main()
