#!/usr/bin/env python3
"""Compute pred_cam mean/std from HDF5 assembly files.

The statistics target is the ground-truth crop-camera parameter used by the
training `transl_c_loss`, reconstructed with
`model.mano_endecoder.MANOEnDecoder.get_a_pred_cam()`.

Output:
- one 6-dim stats entry per dataset
- one 6-dim global stats entry across all selected datasets

The first 3 dims are the left hand `[s, tx, ty]`, the last 3 dims are the
right hand `[s, tx, ty]`.

Valid samples follow the training loss semantics:
- `mask.hand_valid_mask`
- positive bbox scale `bbx_xys[..., 2] > 0`
- `torch.nan_to_num(...)` applied before masking

Supports both PT packages (legacy) and HDF5 assembly files (default).
Use --source hdf5 to read from HDF5.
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

try:
    import h5py
except ImportError:
    h5py = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.mano_endecoder import MANOEnDecoder


DEFAULT_ROOT = Path("/mnt/archive/users/qiuyang/gen_hand/packages")
DEFAULT_HDF5_ROOT = Path("/inspire/qb-ilm/project/robot-body/public/qiuyang/gen_hand/assemble_hdf5")
DEFAULT_DATASETS = ["hoi4d", "dexycb", "hot3d", "oakink1", "oakink2clip", "taco"]
DEFAULT_JOINT_ROOT_DATASETS = ["egodex"]
PACKAGE_SPLIT_NAMES = {"train", "val", "test"}
PRED_CAM_DIM_PER_HAND = 3
PRED_CAM_DIM_TOTAL = 6


@dataclass
class RunningStats:
    """Streaming per-dimension statistics."""

    dim: int

    def __post_init__(self) -> None:
        self.count = torch.zeros(self.dim, dtype=torch.long)
        self.sum = torch.zeros(self.dim, dtype=torch.float64)
        self.sum_sq = torch.zeros(self.dim, dtype=torch.float64)
        self.num_files = 0
        self.num_sequences = 0
        self.num_frames = 0
        self.skipped_files = 0
        self.error_examples: list[dict[str, str]] = []

    def update_block(self, values: torch.Tensor, start: int, end: int) -> None:
        """Update a contiguous block of dims with shape (N, end-start)."""
        if values.numel() == 0:
            return

        values = values.to(dtype=torch.float64)
        self.count[start:end] += values.shape[0]
        self.sum[start:end] += values.sum(dim=0)
        self.sum_sq[start:end] += values.square().sum(dim=0)

    def finalize(self) -> dict[str, torch.Tensor | int]:
        valid_dim_mask = self.count > 0
        zero_dims = (~valid_dim_mask).nonzero(as_tuple=False).flatten().tolist()

        mean = torch.zeros(self.dim, dtype=torch.float64)
        std = torch.ones(self.dim, dtype=torch.float64)

        if valid_dim_mask.any():
            count_f = self.count[valid_dim_mask].to(dtype=torch.float64)
            mean_valid = self.sum[valid_dim_mask] / count_f
            var_valid = self.sum_sq[valid_dim_mask] / count_f - mean_valid.square()
            var_valid = torch.clamp(var_valid, min=0.0)
            std_valid = torch.sqrt(var_valid)
            mean[valid_dim_mask] = mean_valid
            std[valid_dim_mask] = std_valid

        return {
            "mean": mean.to(dtype=torch.float32),
            "std": std.to(dtype=torch.float32),
            "count": self.count.clone(),
            "num_files": self.num_files,
            "num_sequences": self.num_sequences,
            "num_frames": self.num_frames,
            "skipped_files": self.skipped_files,
            "zero_count_dims": zero_dims,
            "valid_dim_mask": valid_dim_mask.clone(),
            "error_examples": list(self.error_examples),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute pred_cam mean/std.")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root directory for PT packages (legacy). Use --source pt.",
    )
    parser.add_argument(
        "--hdf5-root",
        type=Path,
        default=DEFAULT_HDF5_ROOT,
        help="Root directory for HDF5 assembly files.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["pt", "hdf5"],
        default="hdf5",
        help="Source data format: 'pt' for packages, 'hdf5' for assembly (default).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_DATASETS,
        help="Dataset subdirectories to include.",
    )
    parser.add_argument(
        "--joint-root-datasets",
        nargs="*",
        default=DEFAULT_JOINT_ROOT_DATASETS,
        help=(
            "Datasets without real MANO translation. For these, compute pred_cam "
            "from joints_3d_c[..., joint_root_index, :] instead of mano_params_c/transl. "
            "Pass the option with no values to disable."
        ),
    )
    parser.add_argument(
        "--joint-root-index",
        type=int,
        default=0,
        help="Joint index used as the root translation for --joint-root-datasets.",
    )
    parser.add_argument(
        "--joint-root-min-z",
        type=float,
        default=0.05,
        help="Minimum positive root depth for --joint-root-datasets.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=sorted(PACKAGE_SPLIT_NAMES),
        help="Package split subdirectory to scan when present.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tmp/pred_cam_stats.json"),
        help="Output path for the saved statistics file. Supports .json and .pt.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional per-dataset file limit for debugging. 0 means all files.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device for target computation. Default: cpu.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print progress while scanning files.",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Skip PT files that cannot be loaded or processed.",
    )
    return parser.parse_args()


def iter_pt_files(dataset_dir: Path, split: str, limit: int) -> list[Path]:
    split_dir = dataset_dir / split
    target_dir = split_dir if split_dir.is_dir() else dataset_dir
    files = sorted(target_dir.glob("*.pt"))
    if limit > 0:
        return files[:limit]
    return files


def iter_h5_files(dataset_dir: Path, split: str, limit: int) -> list[Path]:
    split_dir = dataset_dir / split
    target_dir = split_dir if split_dir.is_dir() else dataset_dir
    files = sorted(target_dir.glob("*.h5"))
    if limit > 0:
        return files[:limit]
    return files


def get_hand_valid_mask(sample: dict[str, Any], seqlen: int, device: torch.device) -> torch.Tensor:
    mask = sample.get("mask", {}).get("hand_valid_mask")
    if mask is None:
        return torch.ones(seqlen, 2, dtype=torch.bool, device=device)

    if not torch.is_tensor(mask):
        raise TypeError("mask.hand_valid_mask must be a torch.Tensor when present")

    mask = mask.to(device=device, dtype=torch.bool)
    if mask.ndim != 2 or mask.shape != (seqlen, 2):
        raise RuntimeError(
            f"Expected hand_valid_mask shape {(seqlen, 2)}, got {tuple(mask.shape)}"
        )
    return mask


def compute_gt_pred_cam(encoder: MANOEnDecoder, sample: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Reconstruct GT pred_cam from one saved sequence package (PT format)."""
    transl = sample["mano_params_c"]["transl"]
    bbx_xys = sample["bbx_xys"]
    k_fullimg = sample["K_fullimg"]

    if not torch.is_tensor(transl) or not torch.is_tensor(bbx_xys) or not torch.is_tensor(k_fullimg):
        raise TypeError("Expected mano_params_c.transl, bbx_xys, and K_fullimg to be torch.Tensor")

    transl = transl.to(device=device)
    bbx_xys = bbx_xys.to(device=device)
    k_fullimg = k_fullimg.to(device=device)

    if transl.ndim != 3 or transl.shape[-2:] != (2, 3):
        raise RuntimeError(f"Expected transl shape (F, 2, 3), got {tuple(transl.shape)}")
    if bbx_xys.ndim != 3 or bbx_xys.shape[-2:] != (2, 3):
        raise RuntimeError(f"Expected bbx_xys shape (F, 2, 3), got {tuple(bbx_xys.shape)}")
    if k_fullimg.ndim not in {2, 3} or k_fullimg.shape[-2:] != (3, 3):
        raise RuntimeError(f"Expected K_fullimg shape (3, 3) or (F, 3, 3), got {tuple(k_fullimg.shape)}")

    pred_cam = encoder.get_a_pred_cam(
        transl.unsqueeze(0),
        bbx_xys.unsqueeze(0),
        k_fullimg.unsqueeze(0),
    ).squeeze(0)
    return torch.nan_to_num(pred_cam, nan=-1.0, posinf=-1.0, neginf=-1.0)


def compute_gt_pred_cam_from_h5(
    encoder: MANOEnDecoder,
    h5_path: Path,
    device: torch.device,
    use_joint_root: bool = False,
    joint_root_index: int = 0,
    joint_root_min_z: float = 0.05,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Reconstruct GT pred_cam from one HDF5 assembly file."""
    with h5py.File(h5_path, "r") as f:
        bbx_xys = torch.from_numpy(f["bbx_xys"][...]).float().to(device)
        K = torch.from_numpy(f["K_fullimg"][...]).float().to(device)
        if "mask" in f and "hand_valid_mask" in f["mask"]:
            mask = torch.from_numpy(f["mask"]["hand_valid_mask"][...]).bool().to(device)
        else:
            mask = torch.ones(bbx_xys.shape[:2], dtype=torch.bool, device=device)
        if use_joint_root:
            joints_3d_c = torch.from_numpy(f["joints_3d_c"][...]).float().to(device)
            if joints_3d_c.ndim != 4 or joints_3d_c.shape[1] != 2 or joints_3d_c.shape[-1] != 3:
                raise RuntimeError(f"Expected joints_3d_c shape (F, 2, J, 3), got {tuple(joints_3d_c.shape)}")
            if not (0 <= joint_root_index < joints_3d_c.shape[2]):
                raise RuntimeError(
                    f"joint_root_index={joint_root_index} out of range for joints_3d_c shape {tuple(joints_3d_c.shape)}"
                )
            transl = joints_3d_c[:, :, joint_root_index, :]
            root_valid_mask = transl[..., 2] > joint_root_min_z
        else:
            transl = torch.from_numpy(f["mano_params_c/transl"][...]).float().to(device)
            root_valid_mask = torch.ones(transl.shape[:2], dtype=torch.bool, device=device)

    seqlen = transl.shape[0]

    # Add batch dimension like the PT version does
    pred_cam = encoder.get_a_pred_cam(
        transl.unsqueeze(0),
        bbx_xys.unsqueeze(0),
        K.unsqueeze(0),
    ).squeeze(0)
    pred_cam = torch.nan_to_num(pred_cam, nan=-1.0, posinf=-1.0, neginf=-1.0)

    bbox_valid_mask = bbx_xys[..., 2] > 0
    finite_mask = torch.isfinite(pred_cam).all(dim=-1)
    valid_mask = mask & bbox_valid_mask & finite_mask & root_valid_mask

    return pred_cam, {
        "hand_valid_mask": mask,
        "bbx_xys": bbx_xys,
        "root_valid_mask": root_valid_mask,
        "valid_mask": valid_mask,
        "seqlen": seqlen,
    }


def get_training_valid_mask(
    sample: dict[str, Any],
    gt_pred_cam: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Match the valid-mask logic used by transl_c_loss."""
    if gt_pred_cam.ndim != 3 or gt_pred_cam.shape[-2:] != (2, 3):
        raise RuntimeError(f"Expected gt_pred_cam shape (F, 2, 3), got {tuple(gt_pred_cam.shape)}")

    seqlen = gt_pred_cam.shape[0]
    hand_valid_mask = get_hand_valid_mask(sample, seqlen=seqlen, device=device)

    bbx_xys = sample["bbx_xys"]
    if not torch.is_tensor(bbx_xys):
        raise TypeError("Expected bbx_xys to be a torch.Tensor")
    bbx_xys = bbx_xys.to(device=device)
    if bbx_xys.shape != (seqlen, 2, 3):
        raise RuntimeError(f"Expected bbx_xys shape {(seqlen, 2, 3)}, got {tuple(bbx_xys.shape)}")

    bbox_valid_mask = bbx_xys[..., 2] > 0
    finite_mask = torch.isfinite(gt_pred_cam).all(dim=-1)
    return hand_valid_mask & bbox_valid_mask & finite_mask


def summarize_dataset(
    dataset_name: str,
    dataset_dir: Path,
    encoder: MANOEnDecoder,
    device: torch.device,
    split: str,
    limit: int,
    verbose: bool,
    skip_errors: bool,
    source: str = "pt",
    use_joint_root: bool = False,
    joint_root_index: int = 0,
    joint_root_min_z: float = 0.05,
) -> RunningStats:
    if source == "hdf5":
        files = iter_h5_files(dataset_dir, split, limit)
    else:
        files = iter_pt_files(dataset_dir, split, limit)

    if not files:
        raise RuntimeError(f"No files found in {dataset_dir} (source={source})")

    stats = RunningStats(dim=PRED_CAM_DIM_TOTAL)

    for idx, path in enumerate(files, start=1):
        try:
            if source == "hdf5":
                gt_pred_cam, extra_info = compute_gt_pred_cam_from_h5(
                    encoder,
                    path,
                    device=device,
                    use_joint_root=use_joint_root,
                    joint_root_index=joint_root_index,
                    joint_root_min_z=joint_root_min_z,
                )
                valid_mask = extra_info["valid_mask"]
                seqlen = extra_info["seqlen"]
            else:
                sample = torch.load(path, map_location=device)
                gt_pred_cam = compute_gt_pred_cam(encoder, sample, device=device)
                valid_mask = get_training_valid_mask(sample, gt_pred_cam, device=device)
                seqlen = gt_pred_cam.shape[0]

            left = gt_pred_cam[:, 0, :][valid_mask[:, 0]]
            right = gt_pred_cam[:, 1, :][valid_mask[:, 1]]

            stats.update_block(left, 0, PRED_CAM_DIM_PER_HAND)
            stats.update_block(right, PRED_CAM_DIM_PER_HAND, PRED_CAM_DIM_TOTAL)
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
                f"right_valid={int(stats.count[PRED_CAM_DIM_PER_HAND].item())}"
            )

    if stats.num_files == 0:
        raise RuntimeError(f"No valid PT files were processed in {dataset_dir}")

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


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    # Determine data source and root directory
    if args.source == "hdf5":
        data_root = args.hdf5_root
        root_display = str(args.hdf5_root)
    else:
        data_root = args.root if args.root is not None else DEFAULT_ROOT
        root_display = str(data_root)

    encoder = MANOEnDecoder(clip_std=False).to(device)
    encoder.eval()

    output: dict[str, Any] = {
        "meta": {
            "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "root": root_display,
            "source": args.source,
            "datasets": list(args.datasets),
            "joint_root_datasets": list(args.joint_root_datasets),
            "joint_root_index": args.joint_root_index,
            "joint_root_min_z": args.joint_root_min_z,
            "split": args.split,
            "limit": args.limit,
            "device": str(device),
            "feature_dim_total": PRED_CAM_DIM_TOTAL,
            "feature_dim_per_hand": PRED_CAM_DIM_PER_HAND,
            "left_hand_slice": [0, PRED_CAM_DIM_PER_HAND],
            "right_hand_slice": [PRED_CAM_DIM_PER_HAND, PRED_CAM_DIM_TOTAL],
            "feature_order": [
                "left_s",
                "left_tx",
                "left_ty",
                "right_s",
                "right_tx",
                "right_ty",
            ],
            "uses_hand_valid_mask": True,
            "uses_bbox_positive_mask": True,
            "uses_nan_to_num": True,
            "uses_isfinite_mask_after_nan_to_num": True,
            "source_formula": "MANOEnDecoder.get_a_pred_cam",
        }
    }

    dataset_stats: list[RunningStats] = []
    joint_root_datasets = set(args.joint_root_datasets)
    for dataset_name in args.datasets:
        dataset_dir = data_root / dataset_name
        if not dataset_dir.is_dir():
            raise RuntimeError(f"Dataset directory does not exist: {dataset_dir}")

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
            source=args.source,
            use_joint_root=dataset_name in joint_root_datasets,
            joint_root_index=args.joint_root_index,
            joint_root_min_z=args.joint_root_min_z,
        )
        finalized = stats.finalize()
        output[dataset_name] = finalized
        dataset_stats.append(stats)

        left_count = int(finalized["count"][0].item())
        right_count = int(finalized["count"][PRED_CAM_DIM_PER_HAND].item())
        zero_dims = len(finalized["zero_count_dims"])
        print(
            f"Finished {dataset_name}: files={finalized['num_files']}, "
            f"frames={finalized['num_frames']}, "
            f"left_valid={left_count}, right_valid={right_count}, "
            f"skipped={finalized['skipped_files']}, zero_dims={zero_dims}"
        )

    global_stats = merge_stats(dataset_stats, dim=PRED_CAM_DIM_TOTAL).finalize()
    output["global"] = global_stats

    save_output(output, args.output)

    print(f"Saved statistics to {args.output}")
    print(
        "Global summary: "
        f"files={global_stats['num_files']}, "
        f"frames={global_stats['num_frames']}, "
        f"left_valid={int(global_stats['count'][0].item())}, "
        f"right_valid={int(global_stats['count'][PRED_CAM_DIM_PER_HAND].item())}, "
        f"skipped={global_stats['skipped_files']}, "
        f"zero_dims={len(global_stats['zero_count_dims'])}"
    )


if __name__ == "__main__":
    main()
