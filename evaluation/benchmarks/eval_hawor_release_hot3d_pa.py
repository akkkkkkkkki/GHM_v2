from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_HAWOR_ROOT = ROOT_DIR / "thirdparty/HaWoR"
DEFAULT_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export"
)
DEFAULT_OUTPUT_DIR = ROOT_DIR / "outputs/hawor_release_hot3d_pa"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce HaWoR's release HOT3D PA-MPJPE protocol: official "
            "GT-projected boxes, right hand only, and full continuous videos."
        )
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-chunk-len", type=int, default=16)
    parser.add_argument("--video", action="append")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Smoke-test limit applied independently to each selected video.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_model(checkpoint: Path, hawor_root: Path, device: torch.device):
    root = str(hawor_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR

    config_path = checkpoint.parent.parent / "model_config.yaml"
    cfg = get_config(str(config_path), update_cachedir=False)
    cfg.defrost()
    cfg.MANO.MODEL_PATH = str(hawor_root / "_DATA/data/mano")
    cfg.MANO.MEAN_PARAMS = str(hawor_root / "_DATA/data/mano_mean_params.npz")
    if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
        cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()
    model = HAWOR.load_from_checkpoint(str(checkpoint), strict=False, cfg=cfg)
    return model.to(device).eval()


def video_names(video_root: Path, selected: list[str] | None) -> list[str]:
    available = sorted(path.parent.name for path in video_root.glob("*/anno.pth"))
    if selected is None:
        return available
    missing = sorted(set(selected) - set(available))
    if missing:
        raise FileNotFoundError(f"Unknown HOT3D videos: {missing}")
    return list(dict.fromkeys(selected))


def evaluate_video(
    *,
    model,
    hawor_root: Path,
    video_root: Path,
    video: str,
    device: torch.device,
    min_chunk_len: int,
    max_frames: int | None,
) -> dict[str, object]:
    from hawor.utils.process import run_mano
    from hawor.utils.rotation import rotation_matrix_to_angle_axis
    from lib.eval_utils.eval_utils import (
        batch_compute_similarity_transform_torch,
        compute_jpe,
    )
    from lib.pipeline.tools import detect_track_gt, parse_chunks

    sequence_root = video_root / video
    image_paths = sorted((sequence_root / "extracted_images").glob("*.jpg"))
    if max_frames is not None:
        image_paths = image_paths[:max_frames]
    if not image_paths:
        raise FileNotFoundError(f"No extracted images for {video}")

    annotations = joblib.load(sequence_root / "anno.pth")
    world_rot = torch.stack([annotations["rot_l"], annotations["rot_r"]])
    mano_valid = torch.any(world_rot != 0, dim=-1).cpu().numpy()
    world_trans = torch.stack([annotations["trans_l"], annotations["trans_r"]])
    world_pose = torch.stack([annotations["pose_l"], annotations["pose_r"]])
    world_betas = torch.stack([annotations["betas_l"], annotations["betas_r"]])

    focal = float((sequence_root / "focal.txt").read_text().strip())
    first_image = cv2.imread(str(image_paths[0]))
    if first_image is None:
        raise FileNotFoundError(image_paths[0])
    image_center = [first_image.shape[0] / 2.0, first_image.shape[1] / 2.0]

    # This is the exact oracle-box routine used by the released HOT3D eval:
    # project GT MANO21, require >=2 joints inside, and expand xyxy by 20%.
    _, tracks = detect_track_gt(
        [str(path) for path in image_paths],
        str(sequence_root / "preprocess"),
        thresh=0.25,
        min_size=None,
        save_vos=False,
        video_root=str(video_root),
        video=video,
        img_focal=focal,
        test_video=False,
        dataset_type="hot3d",
        fix_shapedirs=True,
    )
    right_track = tracks.item()[1]
    detected = np.asarray([row["det"] for row in right_track], dtype=bool)
    valid = detected & mano_valid[1, : len(detected)]
    frame_indices = np.asarray([row["frame"] for row in right_track], dtype=np.int64)[valid]
    boxes = np.concatenate([row["det_box"] for row in right_track], axis=0)[valid]
    frame_chunks, box_chunks = parse_chunks(frame_indices, boxes, min_len=min_chunk_len)

    error_sum_mm = 0.0
    error_count = 0
    chunk_lengths: list[int] = []
    for frames, chunk_boxes in zip(frame_chunks, box_chunks):
        chunk_images = [str(image_paths[int(index)]) for index in frames]
        with torch.no_grad():
            results = model.inference(
                chunk_images,
                chunk_boxes,
                img_focal=focal,
                img_center=image_center,
                device=str(device),
                do_flip=False,
            )
            pred_root = rotation_matrix_to_angle_axis(results["pred_rotmat"][:, 0])
            pred_pose = rotation_matrix_to_angle_axis(results["pred_rotmat"][:, 1:])
            pred_geometry = run_mano(
                results["pred_trans"][None, :, 0],
                pred_root[None],
                pred_pose[None],
                betas=results["pred_shape"][None],
            )
            gt_geometry = run_mano(
                world_trans[1:2, frames],
                world_rot[1:2, frames],
                world_pose[1:2, frames],
                betas=world_betas[1:2, frames],
            )

        # PA is per frame and is invariant to the camera/world rigid transform,
        # so SLAM is intentionally unnecessary for reproducing this table column.
        pred_joints = pred_geometry["joints"][0].detach().cpu()
        gt_joints = gt_geometry["joints"][0].detach().cpu()
        aligned = batch_compute_similarity_transform_torch(pred_joints, gt_joints)
        errors_mm = compute_jpe(gt_joints, aligned) * 1000.0
        error_sum_mm += float(errors_mm.sum())
        error_count += int(errors_mm.size)
        chunk_lengths.append(int(len(frames)))

    return {
        "video": video,
        "image_frames": len(image_paths),
        "right_gt_valid_frames": int(mano_valid[1, : len(image_paths)].sum()),
        "right_projected_bbox_frames": int(valid.sum()),
        "evaluated_frames": error_count,
        "num_chunks": len(chunk_lengths),
        "chunk_lengths": chunk_lengths,
        "pa_error_sum_mm": error_sum_mm,
        "pa_mpjpe_mm": error_sum_mm / error_count if error_count else None,
        "protocol": "hawor_release_hot3d_right_gt_projected_bbox_pa_only_v1",
    }


def main() -> None:
    args = parse_args()
    hawor_root = args.hawor_root.expanduser().resolve()
    video_root = args.video_root.expanduser().resolve()
    checkpoint = (
        args.checkpoint.expanduser().resolve()
        if args.checkpoint is not None
        else hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
    )
    output_dir = args.output_dir.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not video_root.is_dir():
        raise FileNotFoundError(video_root)
    if args.min_chunk_len <= 0:
        raise ValueError("--min-chunk-len must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)

    videos = video_names(video_root, args.video)
    if args.max_videos is not None:
        videos = videos[: args.max_videos]
    if not videos:
        raise ValueError("No videos selected")

    device = torch.device(args.device)
    old_cwd = Path.cwd()
    os.chdir(hawor_root)
    try:
        model = load_model(checkpoint, hawor_root, device)
        rows: list[dict[str, object]] = []
        for index, video in enumerate(videos, start=1):
            output_path = output_dir / f"{video}.json"
            if output_path.is_file() and not args.force:
                row = json.loads(output_path.read_text(encoding="utf-8"))
                print(
                    f"[hawor-release-pa] reuse {index}/{len(videos)} {video}: "
                    f"{row.get('pa_mpjpe_mm')} mm",
                    flush=True,
                )
            else:
                print(
                    f"[hawor-release-pa] run {index}/{len(videos)} {video}",
                    flush=True,
                )
                row = evaluate_video(
                    model=model,
                    hawor_root=hawor_root,
                    video_root=video_root,
                    video=video,
                    device=device,
                    min_chunk_len=args.min_chunk_len,
                    max_frames=args.max_frames,
                )
                output_path.write_text(
                    json.dumps(row, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[hawor-release-pa] done {video}: "
                    f"PA={row['pa_mpjpe_mm']} mm frames={row['evaluated_frames']}",
                    flush=True,
                )
            rows.append(row)
    finally:
        os.chdir(old_cwd)

    total_sum = sum(float(row["pa_error_sum_mm"]) for row in rows)
    total_frames = sum(int(row["evaluated_frames"]) for row in rows)
    summary = {
        "checkpoint": str(checkpoint),
        "video_root": str(video_root),
        "video_count": len(rows),
        "evaluated_frames": total_frames,
        "pa_mpjpe_mm": total_sum / total_frames if total_frames else None,
        "paper_pa_mpjpe_mm": 4.79,
        "delta_from_paper_mm": (
            total_sum / total_frames - 4.79 if total_frames else None
        ),
        "protocol": "hawor_release_hot3d_right_gt_projected_bbox_pa_only_v1",
        "videos": rows,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"[hawor-release-pa] aggregate PA={summary['pa_mpjpe_mm']} mm "
        f"frames={total_frames} -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
