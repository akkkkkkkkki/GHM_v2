from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_SOURCE_ROOT = Path("/inspire/dataset/mano-hand/v2")
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_v2_hoi4d_transl_fixed"
)
SPLITS = ("train", "test", "val")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copy HOI4D v2 HDF5 packages and fix only mano_params_w/transl so "
            "MANO world geometry transformed by T_w2c_raw matches mano_params_c."
        )
    )
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--split",
        action="append",
        choices=SPLITS,
        default=None,
        help="Split to process. Can be passed multiple times. Defaults to train.",
    )
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT_DIR / "assets/mano_v1_2")
    parser.add_argument("--summary-name", default="fix_hoi4d_world_transl_summary.json")
    parser.add_argument(
        "--copy-mode",
        choices=("copy2", "reflink-auto"),
        default="copy2",
        help="Use Python copy2 or cp --reflink=auto before patching the output HDF5.",
    )
    parser.add_argument(
        "--bbox-scale-warn",
        type=float,
        default=1920.0,
        help="Only report frames whose valid-hand bbox scale exceeds this value; do not modify bbox.",
    )
    return parser.parse_args()


def load_array(group: h5py.Group, key: str) -> torch.Tensor:
    return torch.as_tensor(group[key][...], dtype=torch.float32)


def scalar_int(value: Any) -> int:
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def h5_length(h5_file: h5py.File) -> int:
    if "length" in h5_file:
        return scalar_int(h5_file["length"][()])
    if "length" in h5_file.attrs:
        return scalar_int(h5_file.attrs["length"])
    return int(h5_file["mano_params_c"]["pose"].shape[0])


def valid_hand_mask(h5_file: h5py.File, frames: int) -> np.ndarray:
    if "mask" in h5_file and "hand_valid_mask" in h5_file["mask"]:
        mask = np.asarray(h5_file["mask"]["hand_valid_mask"][...], dtype=bool)
        if mask.shape == (frames, 2):
            return mask
    return np.ones((frames, 2), dtype=bool)


def create_mano_layers(mano_assets_root: Path, device: torch.device) -> tuple[ManoLayer, ManoLayer]:
    kwargs = {
        "flat_hand_mean": True,
        "mano_assets_root": str(mano_assets_root),
        "use_pca": False,
        "ncomps": 45,
    }
    left_layer = ManoLayer(side="left", **kwargs).to(device)
    right_layer = ManoLayer(side="right", **kwargs).to(device)
    left_layer.eval()
    right_layer.eval()
    return left_layer, right_layer


def mano_joints(
    pose: torch.Tensor,
    shape: torch.Tensor,
    global_orient: torch.Tensor,
    transl: torch.Tensor,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
) -> torch.Tensor:
    joints = []
    for hand_idx, layer in enumerate((left_layer, right_layer)):
        theta = torch.cat([global_orient[:, hand_idx], pose[:, hand_idx]], dim=-1)
        output = layer(theta, shape[:, hand_idx])
        joints.append(output.joints + transl[:, hand_idx, None, :])
    return torch.stack(joints, dim=1)


def world_to_camera(points_w: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    rotation = t_w2c[:, :3, :3]
    translation = t_w2c[:, :3, 3]
    return torch.einsum("fij,fsnj->fsni", rotation, points_w) + translation[:, None, None, :]


def camera_to_world_roots(root_c: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    rotation_c2w = t_w2c[:, :3, :3].transpose(-1, -2)
    translation_w2c = t_w2c[:, :3, 3]
    return torch.einsum("fij,fsj->fsi", rotation_c2w, root_c - translation_w2c[:, None, :])


def summarize_l2(diff: torch.Tensor, mask: torch.Tensor) -> dict[str, float] | None:
    if mask.numel() == 0 or not bool(mask.any()):
        return None
    values = diff[mask]
    if values.numel() == 0:
        return None
    return {
        "mean": float(values.mean().item()),
        "median": float(values.median().item()),
        "max": float(values.max().item()),
    }


def format_metric(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{value:.6g}"


def bbox_report(h5_file: h5py.File, mask_np: np.ndarray, threshold: float) -> dict[str, Any] | None:
    if "bbx_xys" not in h5_file:
        return None
    scale = np.asarray(h5_file["bbx_xys"][..., 2], dtype=np.float32)
    valid_scale = scale[mask_np]
    if valid_scale.size == 0:
        return {
            "valid_count": 0,
            "max": None,
            "median": None,
            "over_threshold": 0,
        }
    return {
        "valid_count": int(valid_scale.size),
        "max": float(np.nanmax(valid_scale)),
        "median": float(np.nanmedian(valid_scale)),
        "over_threshold": int(np.count_nonzero(valid_scale > threshold)),
    }


def fix_transl(
    h5_file: h5py.File,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
    device: torch.device,
    bbox_scale_warn: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    frames = h5_length(h5_file)
    if "T_w2c_raw" not in h5_file:
        raise KeyError("HOI4D transl fix requires T_w2c_raw")

    mano_c = h5_file["mano_params_c"]
    mano_w = h5_file["mano_params_w"]

    pose_c = load_array(mano_c, "pose").to(device)
    shape_c = load_array(mano_c, "shape").to(device)
    orient_c = load_array(mano_c, "global_orient").to(device)
    transl_c = load_array(mano_c, "transl").to(device)

    pose_w = load_array(mano_w, "pose").to(device)
    shape_w = load_array(mano_w, "shape").to(device)
    orient_w = load_array(mano_w, "global_orient").to(device)
    transl_w_old = load_array(mano_w, "transl").to(device)

    t_w2c = torch.as_tensor(h5_file["T_w2c_raw"][...], dtype=torch.float32, device=device)
    mask_np = valid_hand_mask(h5_file, frames)
    mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

    with torch.no_grad():
        zero = torch.zeros_like(transl_c)
        joints_c_zero = mano_joints(pose_c, shape_c, orient_c, zero, left_layer, right_layer)
        joints_w_zero = mano_joints(pose_w, shape_w, orient_w, zero, left_layer, right_layer)

        root_c = transl_c + joints_c_zero[:, :, 0]
        root_w = camera_to_world_roots(root_c, t_w2c)
        transl_w_fixed = root_w - joints_w_zero[:, :, 0]
        transl_w_fixed = torch.where(mask[..., None], transl_w_fixed, transl_w_old)

        joints_c = joints_c_zero + transl_c[:, :, None, :]
        joints_w_old = joints_w_zero + transl_w_old[:, :, None, :]
        joints_w_fixed = joints_w_zero + transl_w_fixed[:, :, None, :]

        old_w2c = world_to_camera(joints_w_old, t_w2c)
        fixed_w2c = world_to_camera(joints_w_fixed, t_w2c)
        before_diff = torch.linalg.norm(joints_c - old_w2c, dim=-1)
        after_diff = torch.linalg.norm(joints_c - fixed_w2c, dim=-1)

        joint_mask = mask[:, :, None].expand_as(before_diff)
        report = {
            "frames": frames,
            "valid_hands": int(mask.sum().item()),
            "before_joint_l2": summarize_l2(before_diff, joint_mask),
            "after_joint_l2": summarize_l2(after_diff, joint_mask),
            "bbox_scale": bbox_report(h5_file, mask_np, bbox_scale_warn),
        }

    return transl_w_fixed.detach().cpu().numpy().astype(np.float32), report


def convert_file(
    source_path: Path,
    output_path: Path,
    left_layer: ManoLayer,
    right_layer: ManoLayer,
    device: torch.device,
    overwrite: bool,
    copy_mode: str,
    bbox_scale_warn: float,
) -> dict[str, Any]:
    if output_path.exists():
        if not overwrite:
            return {"status": "skip", "source": str(source_path), "output": str(output_path)}
        output_path.unlink()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "reflink-auto":
        subprocess.run(
            ["cp", "--reflink=auto", "--preserve=mode,timestamps", str(source_path), str(output_path)],
            check=True,
        )
    else:
        shutil.copy2(source_path, output_path)

    try:
        with h5py.File(output_path, "r+") as h5_file:
            transl_w_fixed, report = fix_transl(
                h5_file,
                left_layer,
                right_layer,
                device,
                bbox_scale_warn,
            )
            h5_file["mano_params_w"]["transl"][...] = transl_w_fixed
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    report.update({"status": "converted", "source": str(source_path), "output": str(output_path)})
    return report


def collect_files(source_root: Path, split: str, max_files: int | None) -> list[Path]:
    source_dir = source_root / "hoi4d" / split
    files = sorted(source_dir.glob("seq_*.h5"))
    if max_files is not None:
        files = files[: max(0, max_files)]
    if not files:
        raise FileNotFoundError(f"No HOI4D HDF5 files found in {source_dir}")
    return files


def main() -> None:
    args = parse_args()
    splits = args.split or ["train"]
    source_root = args.source_root.expanduser()
    output_root = args.output_root.expanduser()
    device = torch.device(args.device)
    left_layer, right_layer = create_mano_layers(args.mano_assets_root.expanduser(), device)

    reports: list[dict[str, Any]] = []
    counts = {"converted": 0, "skip": 0, "error": 0}

    for split in splits:
        files = collect_files(source_root, split, args.max_files)
        output_dir = output_root / "hoi4d" / split
        for index, source_path in enumerate(files, start=1):
            output_path = output_dir / source_path.name
            try:
                report = convert_file(
                    source_path,
                    output_path,
                    left_layer,
                    right_layer,
                    device,
                    args.overwrite,
                    args.copy_mode,
                    args.bbox_scale_warn,
                )
                counts[report["status"]] += 1
                reports.append(report)
                if report["status"] == "converted":
                    before = report["before_joint_l2"]["mean"] if report["before_joint_l2"] else None
                    after = report["after_joint_l2"]["mean"] if report["after_joint_l2"] else None
                    bbox = report.get("bbox_scale") or {}
                    bbox_bad = bbox.get("over_threshold", 0)
                    bbox_max = bbox.get("max")
                    print(
                        f"[{split} {index}/{len(files)}] converted {output_path} "
                        f"before_mean={format_metric(before)} after_mean={format_metric(after)} "
                        f"bbox_over={bbox_bad} bbox_max={format_metric(bbox_max)}",
                        flush=True,
                    )
                else:
                    print(f"[{split} {index}/{len(files)}] skip {output_path}", flush=True)
            except Exception as exc:
                counts["error"] += 1
                report = {
                    "status": "error",
                    "source": str(source_path),
                    "output": str(output_path),
                    "error": repr(exc),
                }
                reports.append(report)
                print(f"[{split} {index}/{len(files)}] error {source_path}: {exc}", file=sys.stderr, flush=True)

    summary = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "splits": splits,
        "bbox_scale_warn": args.bbox_scale_warn,
        "counts": counts,
        "reports": reports,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / args.summary_name
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote summary: {summary_path}", flush=True)
    if counts["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
