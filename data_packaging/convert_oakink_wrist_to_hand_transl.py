"""Copy legacy OakInk HDF5 packages and convert wrist positions to MANO translation.

The source files are never modified. The converted contract is:

    joints = MANO(pose, shape, global_orient).joints + transl
    verts = MANO(pose, shape, global_orient).verts + transl

Legacy OakInk1 packages also contain a broadcast world global orientation.
For those files, global_orient_w is reconstructed from global_orient_c and
T_w2c_raw before computing the world-space MANO root offset.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_SOURCE_ROOT = Path("/inspire/dataset/mano-hand/v1")
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v1"
)
DATASETS = ("oakink1", "oakink2clip")
SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy legacy OakInk HDF5 files and convert wrist position to additive MANO transl.",
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def reconstruct_world_orient(global_orient_c: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    rotation_c = axis_angle_to_matrix(global_orient_c)
    rotation_c2w = t_w2c[:, :3, :3].transpose(-1, -2)
    rotation_w = torch.einsum("fij,fhjk->fhik", rotation_c2w, rotation_c)
    return matrix_to_axis_angle(rotation_w)


def mano_root_offsets(
    pose: torch.Tensor,
    shape: torch.Tensor,
    global_orient: torch.Tensor,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
) -> torch.Tensor:
    frames = pose.shape[0]
    offsets = torch.empty(frames, 2, 3, dtype=pose.dtype, device=pose.device)
    for hand_idx, layer in enumerate((left_layer, right_layer)):
        theta = torch.cat([global_orient[:, hand_idx], pose[:, hand_idx]], dim=-1)
        output = layer(theta, shape[:, hand_idx])
        offsets[:, hand_idx] = output.joints[:, 0]
    return offsets


def valid_hand_mask(h5_file: h5py.File, frames: int) -> np.ndarray:
    if "mask" in h5_file and "hand_valid_mask" in h5_file["mask"]:
        return np.asarray(h5_file["mask"]["hand_valid_mask"][...], dtype=bool)
    return np.ones((frames, 2), dtype=bool)


def convert_file(
    source_path: Path,
    output_path: Path,
    dataset: str,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
    device: torch.device,
    overwrite: bool,
) -> str:
    if output_path.exists():
        if not overwrite:
            return "skip"
        output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, output_path)

    try:
        with h5py.File(output_path, "r+") as h5_file:
            mano_c = h5_file["mano_params_c"]
            mano_w = h5_file["mano_params_w"]

            pose_c = torch.as_tensor(mano_c["pose"][...], device=device)
            shape_c = torch.as_tensor(mano_c["shape"][...], device=device)
            orient_c = torch.as_tensor(mano_c["global_orient"][...], device=device)
            wrist_c = torch.as_tensor(mano_c["transl"][...], device=device)

            pose_w = torch.as_tensor(mano_w["pose"][...], device=device)
            shape_w = torch.as_tensor(mano_w["shape"][...], device=device)
            orient_w = torch.as_tensor(mano_w["global_orient"][...], device=device)
            wrist_w = torch.as_tensor(mano_w["transl"][...], device=device)
            mask_np = valid_hand_mask(h5_file, pose_c.shape[0])
            mask = torch.as_tensor(mask_np, device=device)

            if dataset == "oakink1":
                if "T_w2c_raw" not in h5_file:
                    raise KeyError("OakInk1 conversion requires T_w2c_raw")
                t_w2c_raw = torch.as_tensor(h5_file["T_w2c_raw"][...], device=device)
                reconstructed_orient_w = reconstruct_world_orient(orient_c, t_w2c_raw)
                orient_w = torch.where(mask[..., None], reconstructed_orient_w, orient_w)

            with torch.no_grad():
                root_offset_c = mano_root_offsets(
                    pose_c,
                    shape_c,
                    orient_c,
                    left_layer,
                    right_layer,
                )
                root_offset_w = mano_root_offsets(
                    pose_w,
                    shape_w,
                    orient_w,
                    left_layer,
                    right_layer,
                )

            transl_c = wrist_c - root_offset_c
            transl_w = wrist_w - root_offset_w

            # Preserve padding exactly for absent hands.
            transl_c[~mask] = wrist_c[~mask]
            transl_w[~mask] = wrist_w[~mask]

            mano_c["transl"][...] = transl_c.cpu().numpy().astype(np.float32)
            mano_w["transl"][...] = transl_w.cpu().numpy().astype(np.float32)
            if dataset == "oakink1":
                mano_w["global_orient"][...] = orient_w.cpu().numpy().astype(np.float32)

            for group in (mano_c, mano_w):
                group.attrs["transl_semantics"] = "mano_additive"
            meta = h5_file.require_group("meta")
            meta.attrs["transl_semantics"] = "mano_additive"
            meta.attrs["transl_conversion"] = "legacy_oakink_wrist_minus_mano_joint0"
            h5_file.attrs["transl_semantics"] = "mano_additive"
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return "converted"


def main() -> None:
    args = parse_args()
    source_dir = args.source_root.expanduser() / args.dataset / args.split
    output_dir = args.output_root.expanduser() / args.dataset / args.split
    files = sorted(source_dir.glob("seq_*.h5"))
    if args.max_files is not None:
        files = files[: max(0, args.max_files)]
    if not files:
        raise FileNotFoundError(f"No HDF5 files found in {source_dir}")

    device = torch.device(args.device)
    left_layer = ManoLayer(side="left", mano_assets_root=str(ROOT_DIR / "assets/mano_v1_2")).to(device)
    right_layer = ManoLayer(side="right", mano_assets_root=str(ROOT_DIR / "assets/mano_v1_2")).to(device)

    counts = {"converted": 0, "skip": 0, "error": 0}
    for index, source_path in enumerate(files, start=1):
        output_path = output_dir / source_path.name
        try:
            status = convert_file(
                source_path,
                output_path,
                args.dataset,
                left_layer,
                right_layer,
                device,
                args.overwrite,
            )
            counts[status] += 1
            print(f"[{index}/{len(files)}] {status}: {output_path}")
        except Exception as exc:
            counts["error"] += 1
            print(f"[{index}/{len(files)}] error: {source_path}: {exc}", file=sys.stderr)

    print(
        f"done dataset={args.dataset} split={args.split} "
        f"converted={counts['converted']} skipped={counts['skip']} errors={counts['error']}"
    )
    if counts["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
