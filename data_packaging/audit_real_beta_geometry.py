from __future__ import annotations

import argparse
import copy
import glob
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer


TIP_JOINT_IDS = (4, 8, 12, 16, 20)
TIP_VERTEX_IDS = (744, 320, 443, 554, 671)
MIRROR = torch.tensor([-1.0, 1.0, 1.0])


def canonical_joints(output):
    joints = output.joints.clone()
    joints[:, list(TIP_JOINT_IDS)] = output.verts[:, list(TIP_VERTEX_IDS)]
    return joints


def summarize(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def compare(layer_l, layer_r, betas, poses, batch_size=512):
    all_v, all_j, sample_mean, sample_max = [], [], [], []
    for start in range(0, len(betas), batch_size):
        beta = torch.from_numpy(betas[start:start + batch_size]).float()
        pose_l = torch.from_numpy(poses[start:start + batch_size]).float()
        pose_r = pose_l.clone().reshape(-1, 16, 3)
        pose_r[..., 1:] *= -1
        pose_r = pose_r.reshape(-1, 48)
        with torch.no_grad():
            out_l = layer_l(pose_l, beta)
            out_r = layer_r(pose_r, beta)
        joints_l = canonical_joints(out_l)
        joints_r = canonical_joints(out_r)
        verts_l = (out_l.verts - joints_l[:, :1]) * MIRROR
        verts_r = out_r.verts - joints_r[:, :1]
        joints_l = (joints_l - joints_l[:, :1]) * MIRROR
        joints_r = joints_r - joints_r[:, :1]
        v_err = torch.linalg.vector_norm(verts_l - verts_r, dim=-1).numpy() * 1000.0
        j_err = torch.linalg.vector_norm(joints_l - joints_r, dim=-1).numpy() * 1000.0
        all_v.append(v_err.reshape(-1))
        all_j.append(j_err.reshape(-1))
        sample_mean.append(v_err.mean(axis=1))
        sample_max.append(v_err.max(axis=1))
    return {
        "vertex_mm": summarize(np.concatenate(all_v)),
        "joint_mm": summarize(np.concatenate(all_j)),
        "per_sample_vertex_mean_mm": summarize(np.concatenate(sample_mean)),
        "per_sample_vertex_max_mm": summarize(np.concatenate(sample_max)),
    }


def scan_dataset(root, max_pose_samples, seed):
    paths = sorted(glob.glob(str(root / "*.h5")))
    rng = np.random.default_rng(seed)
    unique, pose_candidates, beta_norms = {}, [], []
    valid_frames = nonconstant_beta_clips = 0
    for path_str in paths:
        with h5py.File(path_str, "r") as h5_file:
            valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
            idx = np.flatnonzero(valid)
            valid_frames += int(idx.size)
            if not idx.size:
                continue
            beta = np.asarray(h5_file["mano_params_w/shape"][:, 0], dtype=np.float32)[idx]
            clip_unique = np.unique(np.round(beta, 6), axis=0)
            nonconstant_beta_clips += int(len(clip_unique) != 1)
            for row in clip_unique:
                unique[row.tobytes()] = row.copy()
            beta_norms.extend(np.linalg.norm(beta, axis=1).tolist())
            frame_idx = int(idx[len(idx) // 2])
            shape = np.asarray(h5_file["mano_params_w/shape"][frame_idx, 0], dtype=np.float32)
            orient = np.asarray(h5_file["mano_params_w/global_orient"][frame_idx, 0], dtype=np.float32)
            hand_pose = np.asarray(h5_file["mano_params_w/pose"][frame_idx, 0], dtype=np.float32)
            pose_candidates.append((shape, np.concatenate([orient, hand_pose])))
    if len(pose_candidates) > max_pose_samples:
        chosen = np.sort(rng.choice(len(pose_candidates), max_pose_samples, replace=False))
        pose_candidates = [pose_candidates[i] for i in chosen]
    unique_beta = np.stack(list(unique.values())).astype(np.float32)
    pose_betas = np.stack([item[0] for item in pose_candidates]).astype(np.float32)
    poses = np.stack([item[1] for item in pose_candidates]).astype(np.float32)
    info = {
        "files": len(paths),
        "valid_left_frames": valid_frames,
        "unique_left_betas_rounded_1e-6": len(unique_beta),
        "clips_with_nonconstant_left_beta": nonconstant_beta_clips,
        "pose_samples": len(poses),
        "frame_weighted_beta_l2": summarize(beta_norms),
    }
    return info, unique_beta, pose_betas, poses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mano-root", type=Path, default=Path("assets/mano_v1_2"))
    parser.add_argument("--max-pose-samples", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("/tmp/real_beta_geometry.json"))
    args = parser.parse_args()
    left = ManoLayer(mano_assets_root=str(args.mano_root), side="left", use_pca=False, flat_hand_mean=True).eval()
    right = ManoLayer(mano_assets_root=str(args.mano_root), side="right", use_pca=False, flat_hand_mean=True).eval()
    fixed_left = copy.deepcopy(left)
    with torch.no_grad():
        fixed_left.th_shapedirs[:, 0, :] *= -1
    roots = {
        "taco_train": Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6/taco/train"),
        "oakink2_train": Path("/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6/oakink2clip/train"),
    }
    result = {"definition": {
        "legacy": "mirror(native left MANO(beta, pose)) vs right MANO(same beta, MRM pose), wrist-relative",
        "fixed_control": "same comparison after left shapedirs[:, x, :] *= -1",
        "units": "millimeters",
    }}
    for name, root in roots.items():
        info, unique_betas, pose_betas, poses = scan_dataset(root, args.max_pose_samples, seed=20260815)
        rest = np.zeros((len(unique_betas), 48), dtype=np.float32)
        result[name] = {
            "coverage": info,
            "unique_beta_rest_pose": {
                "legacy_same_beta": compare(left, right, unique_betas, rest),
                "fixed_left_control": compare(fixed_left, right, unique_betas, rest),
            },
            "one_real_pose_per_clip": {
                "legacy_same_beta": compare(left, right, pose_betas, poses),
                "fixed_left_control": compare(fixed_left, right, pose_betas, poses),
            },
        }
        print(name, json.dumps(result[name], indent=2), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
