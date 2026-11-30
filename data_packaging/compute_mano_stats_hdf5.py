#!/usr/bin/env python3
"""Compute MANO latent mean/std from assembled HDF5 files.
对qz上的跑出来的h5再计算一次mean和std。当时debug的时候以为是这个出了问题

This is the HDF5 equivalent of script/compute_mano_stats.py. It reads the
minimal fields needed for MANOEnDecoder's pre-normalization latent:

    mano_params_c/{pose,shape,global_orient,transl}
    mano_params_w/{pose,shape,global_orient,transl}
    R_c2gv
    T_w2c_raw
    mask/hand_valid_mask (optional)

Use this after patching HDF5 train data in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.mano_endecoder import (
    CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE,
    CAM0_ENCODE_TYPES,
    CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE,
    CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE,
    CAM0_REL_C0_VEL_ENCODE_TYPE,
    MANOEnDecoder,
)


DEFAULT_FULL_ROOTS = [
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5"),
]
DEFAULT_EGO_ROOTS = [
    Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"),
]
DEFAULT_ROOTS = DEFAULT_FULL_ROOTS
ROOT_PRESETS = {
    "full": DEFAULT_FULL_ROOTS,
    "ego": DEFAULT_EGO_ROOTS,
    "both": DEFAULT_FULL_ROOTS + DEFAULT_EGO_ROOTS,
}
DEFAULT_DATASETS = None
PACKAGE_SPLIT_NAMES = {"train", "val", "test"}
H5_SUFFIXES = {".h5", ".hdf5"}
MANO_PARAM_KEYS = ("pose", "shape", "global_orient", "transl")


@dataclass
class RunningStats:
    dim: int

    def __post_init__(self) -> None:
        self.count = torch.zeros(self.dim, dtype=torch.long)
        self.sum = torch.zeros(self.dim, dtype=torch.float64)
        self.sum_sq = torch.zeros(self.dim, dtype=torch.float64)
        self.num_files = 0
        self.num_sequences = 0
        self.num_frames = 0
        self.skipped_files = 0
        self.skipped_no_mano = 0
        self.error_examples: list[dict[str, str]] = []

    def update_block(self, values: torch.Tensor, start: int, end: int) -> None:
        if values.numel() == 0:
            return
        values = values.detach().to(device="cpu", dtype=torch.float64)
        self.count[start:end] += values.shape[0]
        self.sum[start:end] += values.sum(dim=0)
        self.sum_sq[start:end] += values.square().sum(dim=0)

    def finalize(self) -> dict[str, torch.Tensor | int | list[Any]]:
        valid_mask = self.count > 0
        zero_dims = (~valid_mask).nonzero(as_tuple=False).flatten().tolist()

        mean = torch.zeros(self.dim, dtype=torch.float64)
        std = torch.ones(self.dim, dtype=torch.float64)

        if valid_mask.any():
            count_f = self.count[valid_mask].to(dtype=torch.float64)
            mean_valid = self.sum[valid_mask] / count_f
            var_valid = self.sum_sq[valid_mask] / count_f - mean_valid.square()
            var_valid = torch.clamp(var_valid, min=0.0)
            std_valid = torch.sqrt(var_valid)
            mean[valid_mask] = mean_valid
            std[valid_mask] = std_valid

        return {
            "mean": mean.to(dtype=torch.float32),
            "std": std.to(dtype=torch.float32),
            "count": self.count.clone(),
            "num_files": self.num_files,
            "num_sequences": self.num_sequences,
            "num_frames": self.num_frames,
            "skipped_files": self.skipped_files,
            "skipped_no_mano": self.skipped_no_mano,
            "zero_count_dims": zero_dims,
            "valid_dim_mask": valid_mask.clone(),
            "error_examples": list(self.error_examples),
        }


def import_h5py():
    try:
        import hdf5plugin  # noqa: F401
    except ImportError:
        pass

    try:
        import h5py
    except ImportError as exc:
        raise ImportError("compute_mano_stats_hdf5.py requires h5py in the active environment.") from exc
    return h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute MANO latent mean/std from HDF5 train files.")
    parser.add_argument(
        "--preset",
        choices=sorted(ROOT_PRESETS),
        default="full",
        help=(
            "Root preset used when --root/--roots/--data-dir are not set. "
            "full=mano_hand_transl_v5, ego=ego, both=full+ego."
        ),
    )
    parser.add_argument("--root", type=Path, default=None, help="Single root containing dataset/split HDF5 directories.")
    parser.add_argument(
        "--roots",
        type=Path,
        nargs="+",
        default=None,
        help="One or more roots containing dataset/split HDF5 directories. Overrides --preset.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Direct HDF5 directory/file for one dataset. If set, --datasets must contain one name.",
    )
    parser.add_argument(
        "--dataset-dir",
        dest="dataset_dirs",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help=(
            "Explicit named dataset directory. May be repeated to compute one "
            "set of statistics from datasets stored under different roots."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Dataset subdirectories to include. Omit to auto-discover existing dataset directories under each root.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=sorted(PACKAGE_SPLIT_NAMES),
        help="Split subdirectory to scan. Use train for final training stats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output statistics path. Supports .json and .pt. "
            "Defaults to ./tmp/mano_latent_stats_<encode_type>.json for --preset full, "
            "or ./tmp/mano_latent_stats_<encode_type>_<preset>.json otherwise."
        ),
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional per-dataset file limit. 0 means all files.")
    parser.add_argument("--device", default="cpu", help='Torch device for feature computation, e.g. "cpu".')
    parser.add_argument("--encode-type", default="cam0_vel", help="MANOEnDecoder encode_type to compute stats for.")
    parser.add_argument("--verbose", action="store_true", help="Print progress while scanning files.")
    parser.add_argument("--skip-errors", action="store_true", help="Skip files that cannot be loaded or processed.")
    parser.add_argument(
        "--include-no-mano",
        action="store_true",
        help="Include files with mask/has_mano=False. By default these files are skipped.",
    )
    return parser.parse_args()


def read_tensor(group: Any, key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if key not in group:
        raise KeyError(f"Missing HDF5 dataset: {group.name}/{key}")
    return torch.as_tensor(group[key][...], dtype=dtype)


def read_has_mano(path: Path) -> bool | None:
    h5py = import_h5py()
    with h5py.File(path, "r") as h5_file:
        mask_group = h5_file.get("mask")
        if mask_group is None or "has_mano" not in mask_group:
            return None
        has_mano_value = torch.as_tensor(mask_group["has_mano"][...], dtype=torch.bool)
        return bool(has_mano_value.all().item())


def load_h5_sample(path: Path, device: torch.device) -> dict[str, Any]:
    h5py = import_h5py()
    with h5py.File(path, "r") as h5_file:
        sample: dict[str, Any] = {
            "mano_params_c": {},
            "mano_params_w": {},
            "mask": {},
        }

        for mano_key in ("mano_params_c", "mano_params_w"):
            if mano_key not in h5_file:
                raise KeyError(f"Missing HDF5 group: {mano_key}")
            group = h5_file[mano_key]
            for param_key in MANO_PARAM_KEYS:
                sample[mano_key][param_key] = read_tensor(group, param_key).to(device)

        sample["R_c2gv"] = read_tensor(h5_file, "R_c2gv").to(device)
        sample["T_w2c_raw"] = read_tensor(h5_file, "T_w2c_raw").to(device)

        mask_group = h5_file.get("mask")
        if mask_group is not None and "hand_valid_mask" in mask_group:
            sample["mask"]["hand_valid_mask"] = torch.as_tensor(
                mask_group["hand_valid_mask"][...],
                dtype=torch.bool,
                device=device,
            )
        if mask_group is not None and "has_mano" in mask_group:
            has_mano_value = torch.as_tensor(mask_group["has_mano"][...], dtype=torch.bool)
            sample["mask"]["has_mano"] = bool(has_mano_value.all().item())

    return sample


def ensure_sequence_dims(sample: dict[str, Any]) -> dict[str, Any]:
    def maybe_unsqueeze(x: Any) -> Any:
        if torch.is_tensor(x):
            return x.unsqueeze(0)
        if isinstance(x, dict):
            return {k: maybe_unsqueeze(v) for k, v in x.items()}
        return x

    return {
        "mano_params_c": maybe_unsqueeze(sample["mano_params_c"]),
        "mano_params_w": maybe_unsqueeze(sample["mano_params_w"]),
        "R_c2gv": maybe_unsqueeze(sample["R_c2gv"]),
        "T_w2c_raw": maybe_unsqueeze(sample["T_w2c_raw"]),
    }


def encode_raw_latent(encoder: MANOEnDecoder, sample: dict[str, Any]) -> torch.Tensor:
    inputs = ensure_sequence_dims(sample)
    bsz, seqlen = inputs["mano_params_c"]["pose"].shape[:2]
    if bsz != 1:
        raise RuntimeError(f"Expected batch size 1 after wrapping sample, got {bsz}")
    return encoder.encode(inputs, normalize=False).squeeze(0)


def get_hand_valid_mask(sample: dict[str, Any], seqlen: int, device: torch.device) -> torch.Tensor:
    mask = sample.get("mask", {}).get("hand_valid_mask")
    if mask is None:
        return torch.ones(seqlen, 2, dtype=torch.bool, device=device)

    if not torch.is_tensor(mask):
        raise TypeError("mask.hand_valid_mask must be a tensor when present")
    mask = mask.to(device=device, dtype=torch.bool)
    if mask.ndim != 2 or tuple(mask.shape) != (seqlen, 2):
        raise RuntimeError(f"Expected hand_valid_mask shape {(seqlen, 2)}, got {tuple(mask.shape)}")
    return mask


def iter_h5_files(dataset_dir: Path, split: str, limit: int) -> list[Path]:
    if dataset_dir.is_file():
        files = [dataset_dir] if dataset_dir.suffix.lower() in H5_SUFFIXES else []
    else:
        split_dir = dataset_dir / split
        target_dir = split_dir if split_dir.is_dir() else dataset_dir
        files = sorted(path for path in target_dir.glob("*") if path.suffix.lower() in H5_SUFFIXES)

    if limit > 0:
        return files[:limit]
    return files


def summarize_dataset(
    dataset_name: str,
    dataset_dir: Path,
    encoder: MANOEnDecoder,
    device: torch.device,
    split: str,
    limit: int,
    verbose: bool,
    skip_errors: bool,
    skip_no_mano: bool,
) -> RunningStats:
    files = iter_h5_files(dataset_dir, split, limit)
    if not files:
        raise RuntimeError(f"No HDF5 files found in {dataset_dir}")

    stats = RunningStats(dim=encoder.motion_dim_total)

    for idx, path in enumerate(files, start=1):
        try:
            if skip_no_mano and read_has_mano(path) is False:
                stats.skipped_no_mano += 1
                if verbose and (idx == 1 or idx % 200 == 0 or idx == len(files)):
                    print(
                        f"[{dataset_name}] {idx}/{len(files)} files, "
                        f"frames={stats.num_frames}, "
                        f"skipped_no_mano={stats.skipped_no_mano}"
                    )
                continue

            sample = load_h5_sample(path, device=device)
            if skip_no_mano and sample.get("mask", {}).get("has_mano") is False:
                stats.skipped_no_mano += 1
                if verbose and (idx == 1 or idx % 200 == 0 or idx == len(files)):
                    print(
                        f"[{dataset_name}] {idx}/{len(files)} files, "
                        f"frames={stats.num_frames}, "
                        f"skipped_no_mano={stats.skipped_no_mano}"
                    )
                continue

            latent = encode_raw_latent(encoder, sample)
            if latent.ndim != 2 or latent.shape[1] != encoder.motion_dim_total:
                raise RuntimeError(f"Unexpected latent shape {tuple(latent.shape)}")

            seqlen = latent.shape[0]
            hand_valid_mask = get_hand_valid_mask(sample, seqlen=seqlen, device=latent.device)

            for hand_idx in range(2):
                hand_offset = hand_idx * encoder.motion_dim_per_hand
                current_valid = hand_valid_mask[:, hand_idx]
                for feature_name, feature_indices in encoder.indices_per_hand.items():
                    feature_valid = current_valid
                    previous_delta_features = set()
                    if encoder.encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
                        previous_delta_features = {
                            "delta_global_orient_prev_r6d",
                            "transl_delta_prev_local",
                        }
                    elif (
                        encoder.encode_type
                        == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE
                    ):
                        previous_delta_features = {
                            "delta_global_orient_prev_r6d"
                        }
                    if feature_name in previous_delta_features:
                        feature_valid = current_valid.clone()
                        feature_valid[1:] &= current_valid[:-1]

                    local_start = int(feature_indices[0].item())
                    local_end = int(feature_indices[-1].item()) + 1
                    global_start = hand_offset + local_start
                    global_end = hand_offset + local_end
                    values = latent[:, global_start:global_end][feature_valid]
                    stats.update_block(values, global_start, global_end)
            stats.num_files += 1
            stats.num_sequences += 1
            stats.num_frames += seqlen
        except Exception as exc:
            stats.skipped_files += 1
            if len(stats.error_examples) < 20:
                stats.error_examples.append({"path": str(path), "error": repr(exc)})
            if not skip_errors:
                raise RuntimeError(f"Failed to process {path}: {exc}") from exc
            print(f"Warning: skipped {path} due to error: {exc}")
            continue

        if verbose and (idx == 1 or idx % 200 == 0 or idx == len(files)):
            print(
                f"[{dataset_name}] {idx}/{len(files)} files, "
                f"frames={stats.num_frames}, "
                f"left_valid={int(stats.count[0].item())}, "
                f"right_valid={int(stats.count[encoder.motion_dim_per_hand].item())}"
            )

    if stats.num_files == 0 and stats.skipped_no_mano == 0:
        raise RuntimeError(f"No valid HDF5 files were processed in {dataset_dir}")

    return stats


def merge_stats(stats_list: list[RunningStats], dim: int) -> RunningStats:
    merged = RunningStats(dim=dim)
    for stats in stats_list:
        merged.count += stats.count
        merged.sum += stats.sum
        merged.sum_sq += stats.sum_sq
        merged.num_files += stats.num_files
        merged.num_sequences += stats.num_sequences
        merged.num_frames += stats.num_frames
        merged.skipped_files += stats.skipped_files
        merged.skipped_no_mano += stats.skipped_no_mano
        merged.error_examples.extend(stats.error_examples[: max(0, 20 - len(merged.error_examples))])
    return merged


def to_jsonable(value: Any) -> Any:
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def save_output(output: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8") as f:
            json.dump(to_jsonable(output), f, ensure_ascii=False, indent=2)
        return
    torch.save(output, path)


def _has_h5_files(path: Path, split: str) -> bool:
    target_dir = path / split if (path / split).is_dir() else path
    if not target_dir.is_dir():
        return False
    return any(child.suffix.lower() in H5_SUFFIXES for child in target_dir.iterdir())


def resolve_roots(args: argparse.Namespace) -> list[Path]:
    if args.data_dir is not None or args.dataset_dirs is not None:
        return []
    if args.roots is not None:
        return [root.expanduser() for root in args.roots]
    if args.root is not None:
        return [args.root.expanduser()]
    return [root.expanduser() for root in ROOT_PRESETS[args.preset]]


def resolve_output_path(args: argparse.Namespace) -> Path:
    if args.output is not None:
        return args.output
    if args.preset == "full" and args.encode_type in CAM0_ENCODE_TYPES:
        return Path(f"./tmp/mano_latent_stats_{args.encode_type}.json")
    suffix = args.preset
    if (
        args.root is not None
        or args.roots is not None
        or args.data_dir is not None
        or args.dataset_dirs is not None
    ):
        suffix = "custom"
    return Path(f"./tmp/mano_latent_stats_{args.encode_type}_{suffix}.json")


def feature_metadata_for_encode_type(encode_type: str) -> dict[str, str]:
    if encode_type in CAM0_ENCODE_TYPES:
        if encode_type == CAM0_REL_C0_VEL_ENCODE_TYPE:
            root_orientation_name = "delta_global_orient_c0_r6d"
            translation_name = "transl_vel_c0"
        elif encode_type == CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE:
            root_orientation_name = "delta_global_orient_prev_r6d"
            translation_name = "transl_delta_prev_local"
        elif encode_type == CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE:
            root_orientation_name = "delta_global_orient_prev_r6d"
            translation_name = "transl_c0"
        elif encode_type == CAM0_ABS_GO_ABS_TRANSL_ENCODE_TYPE:
            root_orientation_name = "global_orient_c0_r6d"
            translation_name = "transl_c0"
        else:
            root_orientation_name = "global_orient_c0_r6d"
            translation_name = "transl_vel_c0"
        return {
            "translation_feature_name": translation_name,
            "root_orientation_feature_name": root_orientation_name,
            "aux_orientation_feature_name": "global_orient_c_r6d",
        }
    return {
        "translation_feature_name": "local_transl_vel",
        "root_orientation_feature_name": "global_orient_gv_r6d",
        "aux_orientation_feature_name": "global_orient_r6d",
    }


def discover_dataset_names(root: Path, split: str) -> list[str]:
    if not root.is_dir():
        return []
    names = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and _has_h5_files(child, split):
            names.append(child.name)
    return names


def resolve_dataset_dirs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.dataset_dirs is not None:
        if args.data_dir is not None or args.root is not None or args.roots is not None:
            raise RuntimeError(
                "--dataset-dir cannot be combined with --data-dir, --root, or --roots"
            )
        resolved = []
        seen = set()
        for value in args.dataset_dirs:
            if "=" not in value:
                raise RuntimeError(
                    f"Invalid --dataset-dir {value!r}; expected NAME=PATH"
                )
            name, raw_path = value.split("=", 1)
            name = name.strip()
            if not name or not raw_path.strip():
                raise RuntimeError(
                    f"Invalid --dataset-dir {value!r}; expected NAME=PATH"
                )
            if name in seen:
                raise RuntimeError(f"Duplicate --dataset-dir name: {name}")
            seen.add(name)
            resolved.append((name, Path(raw_path).expanduser()))
        return resolved

    if args.data_dir is not None:
        if args.datasets is None or len(args.datasets) != 1:
            raise RuntimeError("--data-dir expects exactly one dataset name in --datasets")
        return [(args.datasets[0], args.data_dir.expanduser())]

    resolved: list[tuple[str, Path]] = []
    for root in resolve_roots(args):
        if args.datasets is None:
            dataset_names = discover_dataset_names(root, args.split)
        else:
            dataset_names = list(args.datasets)
        for dataset_name in dataset_names:
            dataset_dir = root / dataset_name
            if not dataset_dir.exists():
                continue
            label = f"{root.name}/{dataset_name}"
            resolved.append((label, dataset_dir))
    return resolved


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_path = resolve_output_path(args)

    encoder = MANOEnDecoder(clip_std=False, encode_type=args.encode_type).to(device)
    encoder.eval()
    feature_meta = feature_metadata_for_encode_type(args.encode_type)

    output: dict[str, Any] = {
        "meta": {
            "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "preset": args.preset,
            "root": str(args.root) if args.root is not None else None,
            "roots": [str(root) for root in resolve_roots(args)],
            "data_dir": str(args.data_dir) if args.data_dir is not None else None,
            "dataset_dirs": list(args.dataset_dirs) if args.dataset_dirs is not None else None,
            "datasets": list(args.datasets) if args.datasets is not None else None,
            "split": args.split,
            "limit": args.limit,
            "device": str(device),
            "source_format": "hdf5",
            "encode_type": args.encode_type,
            **feature_meta,
            "motion_dim_total": encoder.motion_dim_total,
            "motion_dim_per_hand": encoder.motion_dim_per_hand,
            "feature_dims_per_hand": dict(encoder.FEATURE_DIMS_PER_HAND),
            "left_hand_slice": [0, encoder.motion_dim_per_hand],
            "right_hand_slice": [encoder.motion_dim_per_hand, encoder.motion_dim_total],
            "uses_hand_valid_mask": True,
            "previous_delta_requires_previous_hand_valid": (
                args.encode_type
                in {
                    CAM0_PREV_LOCAL_DELTA_ENCODE_TYPE,
                    CAM0_PREV_GO_ABS_TRANSL_ENCODE_TYPE,
                }
            ),
            "skips_no_mano": not args.include_no_mano,
        }
    }

    dataset_stats: list[RunningStats] = []
    dataset_dirs = resolve_dataset_dirs(args)
    if not dataset_dirs:
        raise RuntimeError("No HDF5 dataset directories were resolved.")

    for dataset_name, dataset_dir in dataset_dirs:
        if not dataset_dir.exists():
            raise RuntimeError(f"Dataset directory/file does not exist: {dataset_dir}")

        print(f"Scanning {dataset_name}: {dataset_dir}")
        stats = summarize_dataset(
            dataset_name=dataset_name,
            dataset_dir=dataset_dir,
            encoder=encoder,
            device=device,
            split=args.split,
            limit=args.limit,
            verbose=args.verbose,
            skip_errors=args.skip_errors,
            skip_no_mano=not args.include_no_mano,
        )
        finalized = stats.finalize()
        output[dataset_name] = finalized
        dataset_stats.append(stats)

        left_count = int(finalized["count"][0].item())
        right_count = int(finalized["count"][encoder.motion_dim_per_hand].item())
        zero_dims = len(finalized["zero_count_dims"])
        print(
            f"Finished {dataset_name}: files={finalized['num_files']}, "
            f"frames={finalized['num_frames']}, "
            f"left_valid={left_count}, right_valid={right_count}, "
            f"skipped={finalized['skipped_files']}, "
            f"skipped_no_mano={finalized['skipped_no_mano']}, "
            f"zero_dims={zero_dims}"
        )

    global_stats = merge_stats(dataset_stats, dim=encoder.motion_dim_total).finalize()
    output["global"] = global_stats
    save_output(output, output_path)

    print(f"Saved statistics to {output_path}")
    print(
        "Global summary: "
        f"files={global_stats['num_files']}, "
        f"frames={global_stats['num_frames']}, "
        f"left_valid={int(global_stats['count'][0].item())}, "
        f"right_valid={int(global_stats['count'][encoder.motion_dim_per_hand].item())}, "
        f"skipped={global_stats['skipped_files']}, "
        f"skipped_no_mano={global_stats['skipped_no_mano']}, "
        f"zero_dims={len(global_stats['zero_count_dims'])}"
    )


if __name__ == "__main__":
    main()
