#!/usr/bin/env python3
"""
Test script for EgoDex depth alignment.

This script loads a single EgoDex sample, performs depth alignment,
and visualizes the results.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dataset.egodex import EgoDexDataset
from dataset.align_utils import visualize_joint_depth_alignment


def main():
    parser = argparse.ArgumentParser(description="Test EgoDex depth alignment")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/inspire/qb-ilm/project/robot-body/public/qiuyang/dataset/egodex-clips",
        help="Path to EgoDex data directory",
    )
    parser.add_argument(
        "--depth_root",
        type=str,
        default=None,
        help="Path to depth data root directory",
    )
    parser.add_argument(
        "--depth_source",
        type=str,
        default="da3",
        help="Depth source (da3, moge, etc.)",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Index of sequence to test",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./debug_output",
        help="Directory to save visualization outputs",
    )
    parser.add_argument(
        "--no_show",
        action="store_true",
        help="Don't show plots (only save)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("EgoDex Depth Alignment Test")
    print("=" * 80)
    print(f"Data directory: {args.data_dir}")
    print(f"Depth root: {args.depth_root}")
    print(f"Depth source: {args.depth_source}")
    print(f"Sequence index: {args.index}")
    print(f"Output directory: {output_dir}")
    print()

    # Create dataset with depth alignment enabled
    print("Creating EgoDexDataset...")
    dataset = EgoDexDataset(
        data_dir=args.data_dir,
        depth_source=args.depth_source,
        depth_root=args.depth_root,
        enable_depth_alignment=True,
        max_frames=None,  # Load all frames
    )

    print(f"Dataset size: {len(dataset)} sequences")
    print()

    if args.index >= len(dataset):
        print(f"Error: Index {args.index} out of range (dataset size: {len(dataset)})")
        return

    # Load sample
    print(f"Loading sequence {args.index}...")
    sample = dataset[args.index]

    print(f"Sequence info:")
    print(f"  Source file: {sample.get('source_file', 'N/A')}")
    print(f"  Length: {sample['length']} frames")
    print(f"  Meta: {sample.get('meta', {})}")
    print()

    # Check if depth alignment was performed
    if "xyzmap" not in sample:
        print("WARNING: No xyzmap found in sample!")
        print("Possible reasons:")
        print("  1. No camera intrinsics (K) found in HDF5")
        print("  2. No depth file found for frame 0")
        print("  3. Depth alignment failed")
        print()

        # Print available keys
        print("Available sample keys:")
        for key in sorted(sample.keys()):
            if torch.is_tensor(sample[key]):
                print(f"  {key}: {sample[key].shape}")
            else:
                print(f"  {key}: {type(sample[key])}")
        return

    # Get alignment info
    align_info = sample.get("depth_alignment_info", {})
    print("Depth alignment succeeded!")
    print(f"  Scale: {align_info.get('scale', 'N/A')}")
    print(f"  Valid joints: {align_info.get('num_valid_joints', 'N/A')}")
    print(f"  Mean error: {align_info.get('mean_error_mm', 'N/A'):.2f} mm")
    print(f"  Median error: {align_info.get('median_error_mm', 'N/A'):.2f} mm")
    print()

    # Get camera intrinsics
    K = sample["K_fullimg"]
    if torch.is_tensor(K):
        K = K.cpu().numpy()

    print("Camera intrinsics K:")
    print(K)
    print()
    if "K_depth" in sample:
        K_depth_sample = sample["K_depth"]
        if torch.is_tensor(K_depth_sample):
            K_depth_sample = K_depth_sample.cpu().numpy()
        print("Depth intrinsics K_depth from dataset sample:")
        print(K_depth_sample)
        print()
    if align_info:
        print("Depth intrinsics info:")
        for key in [
            "rgb_size",
            "depth_size",
            "intrinsics_scaled_to_depth",
            "scale_x",
            "scale_y",
        ]:
            if key in align_info:
                print(f"  {key}: {align_info[key]}")
        print()

    # Get joints for first frame
    joints_3d_c = sample["joints_3d_c"][0]  # (2, 21, 3)

    # Reconstruct metric and aligned depth for visualization
    # We need to reload the depth file since we only stored xyzmap
    depth_file_path = Path(sample["source_file"])
    depth_map = dataset.get_depth(depth_file_path)

    if depth_map is None:
        print("ERROR: Could not reload depth file for visualization")
        return

    # Perform alignment again to get intermediate results
    from dataset.align_utils import align_depth_to_joints, prepare_alignment_depth

    metric_depth, source_xyz_map = prepare_alignment_depth(depth_map, args.depth_source)
    K_depth, depth_intr_info = dataset.scale_intrinsics_to_depth(
        K,
        metric_depth.shape[:2],
        dataset.get_video_size(depth_file_path),
    )
    print("Depth intrinsics K_depth used for visualization:")
    print(K_depth)
    print("Depth intrinsics info used for visualization:")
    for key, value in depth_intr_info.items():
        print(f"  {key}: {value}")
    print()

    joints_3d_c_np = joints_3d_c.cpu().numpy()
    align_result = align_depth_to_joints(
        metric_depth=metric_depth,
        joints_3d_c=joints_3d_c_np,
        K=K_depth,
        H=metric_depth.shape[0],
        W=metric_depth.shape[1],
    )

    print("Alignment result:")
    print(f"  Success: {align_result['success']}")
    if not align_result["success"]:
        print(f"  Error: {align_result['error']}")
        return

    # Visualize
    print()
    print("Generating visualization...")
    save_path = output_dir / f"egodex_depth_align_seq{args.index:03d}.png"

    visualize_joint_depth_alignment(
        metric_depth=metric_depth,
        aligned_depth=align_result["aligned_depth"],
        joints_3d_c=joints_3d_c_np,
        K=K_depth,
        scale=align_result["scale"],
        save_path=str(save_path),
        show=not args.no_show,
        joint_errors=align_result.get("joint_errors"),
        num_valid_joints=align_result.get("num_valid_joints"),
    )

    print(f"Visualization saved to: {save_path}")
    print()
    print("=" * 80)
    print("Test completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
