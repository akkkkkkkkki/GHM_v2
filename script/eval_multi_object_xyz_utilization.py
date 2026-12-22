"""Evaluate Multi-Object 3D XYZ (* K slots) Utilization & Counterfactual Controllability.

Given a trained `exp_multi_object_xyz_k_slots` checkpoint, tests on 2-object (`K >= 2`)
sequences (e.g. TACO / HOT3D):
  1. Dual-Object Reach Accuracy: Do generated hands reach BOTH `XYZ_A` and `XYZ_B` in `cam0`
     (compared against hiding `coord_xyz` via `has_coord=False`)?
  2. Counterfactual Swap (`XYZ_A <-> XYZ_B`): When `XYZ_A` and `XYZ_B` are swapped under the
     exact same noise seed, text, and scene, do the generated hand trajectories shift toward
     their swapped 3D targets?
  3. Counterfactual Single-Target Shift (`XYZ_B + delta`, `XYZ_A` fixed): Does shifting only
     Object B move the B-interacting hand significantly more than the A-interacting hand?
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.chdir(REPO_ROOT)

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from model.conditioning.target_extractor import resolve_multi_object_coord_xyz
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from training.config_loader import build_cfg, parse_args
from training.data_builder import build_hand_dataset, build_val_loader, resolve_train_sources


def move_to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


@torch.no_grad()
def predict_cam0_joints(model, base_batch, device, seed: int = 123, **overrides):
    import copy
    batch = copy.deepcopy(base_batch)
    batch["mode"] = "generation"
    for k, v in overrides.items():
        batch[k] = v
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    outs = model.predict(batch)
    endecoder = model.pipeline.endecoder
    pred_c0 = _get_pred_mano_params_in_first_raw_camera(batch, outs["decode_dict"], endecoder)
    geom_c0 = endecoder.mano_forward(**pred_c0)
    return geom_c0["joints"].float()  # (B, L, 2, 21, 3) in cam0 meters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to trained multi-XYZ checkpoint")
    ap.add_argument("--num-batches", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=4)
    cli = ap.parse_args()

    sys.argv = [
        "train_minimal.py",
        "--exp", "exp_multi_object_xyz_k_slots",
        "--no-load-llm",
        "--batch-size", str(cli.batch_size),
        "--num-workers", "0",
        "--devices", "1",
        "--batching-mode", "sequence",
    ]
    args = parse_args()
    cfg = build_cfg(args)
    cfg.val.batch_size = cli.batch_size
    args.val_batch_size = cli.batch_size
    args.num_workers = 0
    args.scene_resize_short_side = OmegaConf.select(cfg, "model.pipeline.scene_encoder.resize_short_side")
    args.scene_patch_size = OmegaConf.select(cfg, "model.pipeline.scene_encoder.patch_size", default=14)
    args.scene_xyz_valid_downsample = True
    args.scene_track_valid_hw = True
    args.keep_original_image_keys = False
    args.keep_original_xyzmap = False

    # Use TACO source (99.5% 2-object tool + target manipulation)
    taco_src = [s for s in resolve_train_sources(cfg) if "taco" in s.name][0]
    ds = build_hand_dataset(
        data_dir=taco_src.data_dir,
        dataset_name=taco_src.name,
        cfg=cfg,
        max_frames=taco_src.max_frames,
        min_frames=taco_src.min_frames,
        sequence_length_manifest=taco_src.sequence_length_manifest,
        random_tail_before_downsample=False,
        random_tail_epoch_sampling=taco_src.random_tail_epoch_sampling,
        text_stripped_prob=0.0,
        force_no_text=False,
        mask_scene_for_nonzero_window_start=False,
        drop_last_materialized_window=False,
        epoch_sample_rate=1.0,
        sliding_window=taco_src.sliding_window,
        external_imgseq_root=taco_src.external_imgseq_root,
        external_imgseq_mode=taco_src.external_imgseq_mode,
        external_imgseq_required=taco_src.external_imgseq_required,
        external_scene_root=taco_src.external_scene_root,
        external_scene_required=taco_src.external_scene_required,
        visual_condition=taco_src.visual_condition,
        coordinate_sidecar_root=taco_src.coordinate_sidecar_root,
        coordinate_sidecar_missing_policy="disable_coord",
        coordinate_text_mode=taco_src.coordinate_text_mode,
        coordinate_text_sidecar_root=taco_src.coordinate_text_sidecar_root,
        coordinate_text_sidecar_missing_policy="disable_coord",
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    loader = build_val_loader(ds, args)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = instantiate(cfg.model, optimizer=cfg.optimizer, scheduler=cfg.scheduler, _recursive_=False).to(device).eval()
    ckpt = torch.load(cli.ckpt, map_location="cpu", weights_only=False)
    model._pred_cam_checkpoint_path = cli.ckpt
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt

    dual_min_with_mm, dual_min_no_mm = [], []
    swap_traj_shift_mm = []
    shift_targetB_hand_mm, shift_otherA_hand_mm = [], []
    delta_vec = torch.tensor([0.12, 0.0, 0.0], device=device)  # +12 cm X shift on Object B only

    import itertools
    for raw_b in itertools.islice(loader, cli.num_batches):
        b = move_to_device(raw_b, device)
        xyz_map = b["scene_xyzmap"].permute(0, 3, 1, 2).contiguous()
        xyz_gt, valid_k = resolve_multi_object_coord_xyz(
            batch_size=b["coord_ratio"].shape[0],
            device=device,
            coord_ratio=b.get("coord_ratio"),
            coord_mask=b.get("coord_mask"),
            scene_xyz_resized=xyz_map,
            scene_valid_hw=b.get("scene_valid_hw"),
        )
        if xyz_gt.shape[1] < 2:
            continue
        both_ok = valid_k[:, 0] & valid_k[:, 1]
        if not both_ok.any():
            continue

        # 1. With multi-XYZ vs Without XYZ
        j_with = predict_cam0_joints(model, b, device, coord_xyz=xyz_gt, coord_xyz_mask=valid_k)
        j_no = predict_cam0_joints(model, b, device, has_coord=torch.zeros(xyz_gt.shape[0], dtype=torch.bool, device=device))

        # 2. Swap Object A <-> Object B
        xyz_swap = xyz_gt.clone()
        xyz_swap[:, [0, 1]] = xyz_swap[:, [1, 0]]
        j_swap = predict_cam0_joints(model, b, device, coord_xyz=xyz_swap, coord_xyz_mask=valid_k)

        # 3. Shift ONLY Object B by +12cm X, keep Object A fixed
        xyz_shiftB = xyz_gt.clone()
        xyz_shiftB[:, 1, :] = xyz_shiftB[:, 1, :] + delta_vec
        j_shiftB = predict_cam0_joints(model, b, device, coord_xyz=xyz_shiftB, coord_xyz_mask=valid_k)

        tips = [4, 8, 12, 16, 20]
        for idx in torch.where(both_ok)[0].tolist():
            pts_w = j_with[idx, :, :, tips, :]  # (L, 2, 5, 3)
            pts_n = j_no[idx, :, :, tips, :]
            objA, objB = xyz_gt[idx, 0], xyz_gt[idx, 1]

            # Worst-of-(ObjA, ObjB) minimum reach distance across sequence (tests BOTH objects reached!)
            dA_w = torch.linalg.norm(pts_w - objA, dim=-1).min().item() * 1000.0
            dB_w = torch.linalg.norm(pts_w - objB, dim=-1).min().item() * 1000.0
            dA_n = torch.linalg.norm(pts_n - objA, dim=-1).min().item() * 1000.0
            dB_n = torch.linalg.norm(pts_n - objB, dim=-1).min().item() * 1000.0
            dual_min_with_mm.append(max(dA_w, dB_w))
            dual_min_no_mm.append(max(dA_n, dB_n))

            swap_traj_shift_mm.append(
                torch.linalg.norm(j_swap[idx] - j_with[idx], dim=-1).mean().item() * 1000.0
            )

            # Identify which hand gets closer to Object B vs Object A in baseline
            d_h0_B = torch.linalg.norm(pts_w[:, 0] - objB, dim=-1).min().item()
            d_h1_B = torch.linalg.norm(pts_w[:, 1] - objB, dim=-1).min().item()
            hand_B = 0 if d_h0_B <= d_h1_B else 1
            hand_A = 1 - hand_B
            disp_B = torch.linalg.norm(j_shiftB[idx, :, hand_B] - j_with[idx, :, hand_B], dim=-1).mean().item() * 1000.0
            disp_A = torch.linalg.norm(j_shiftB[idx, :, hand_A] - j_with[idx, :, hand_A], dim=-1).mean().item() * 1000.0
            shift_targetB_hand_mm.append(disp_B)
            shift_otherA_hand_mm.append(disp_A)

    print("=" * 88)
    print(f"MULTI-OBJECT XYZ (* K) UTILIZATION REPORT (N={len(dual_min_with_mm)} 2-object sequences)")
    print("=" * 88)
    print(f"1. Dual-Object Worst-of-(A,B) Reach Error : With Multi-XYZ = {np.mean(dual_min_with_mm):.1f} mm  vs  No-XYZ = {np.mean(dual_min_no_mm):.1f} mm")
    print(f"   Dual-Object <10cm Simultaneous Hit Rate: With Multi-XYZ = {np.mean(np.array(dual_min_with_mm) < 100.0)*100:.1f}%  vs  No-XYZ = {np.mean(np.array(dual_min_no_mm) < 100.0)*100:.1f}%")
    print(f"2. Counterfactual Swap (XYZ_A <-> XYZ_B)  : Mean Trajectory Response = {np.mean(swap_traj_shift_mm):.1f} mm")
    print(f"3. Selective Single-Object Shift (+120mm on B, A fixed): Hand-B Shift = {np.mean(shift_targetB_hand_mm):.1f} mm  vs  Hand-A Shift = {np.mean(shift_otherA_hand_mm):.1f} mm")


if __name__ == "__main__":
    main()
