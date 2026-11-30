from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from manotorch.manolayer import ManoLayer


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.diagnose_hot3d_left_shapedirs import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    TIP_JOINT_IDS,
    TIP_VERTEX_IDS,
)


DEFAULT_V6_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6/hot3d"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports/hot3d_left_beta_refit"


@dataclass
class ShapeGroup:
    key: str
    beta: np.ndarray
    poses: list[np.ndarray]
    sources: list[dict[str, Any]]
    valid_frames: int = 0


def beta_key(beta: np.ndarray) -> str:
    rounded = np.round(np.asarray(beta, dtype=np.float32), 6)
    return hashlib.sha256(rounded.tobytes()).hexdigest()[:16]


def numeric_sequence_key(path: Path) -> int:
    return int(path.stem.removeprefix("seq_"))


def canonical_joints(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    output = joints.clone()
    output[:, list(TIP_JOINT_IDS)] = verts[:, list(TIP_VERTEX_IDS)]
    return output


def make_layers(mano_root: Path) -> tuple[ManoLayer, ManoLayer]:
    legacy = ManoLayer(
        mano_assets_root=str(mano_root),
        side="left",
        use_pca=False,
        flat_hand_mean=True,
    ).eval()
    corrected = copy.deepcopy(legacy)
    with torch.no_grad():
        corrected.th_shapedirs[:, 0, :] *= -1
    return legacy, corrected


def collect_groups(v6_root: Path, frames_per_sequence: int) -> dict[str, ShapeGroup]:
    groups: dict[str, ShapeGroup] = {}
    for split in ("train", "test"):
        paths = sorted((v6_root / split).glob("seq_*.h5"), key=numeric_sequence_key)
        for path in paths:
            with h5py.File(path, "r") as h5_file:
                valid = np.asarray(h5_file["mask/hand_valid_mask"][:, 0], dtype=bool)
                shapes = np.asarray(h5_file["mano_params_w/shape"][:, 0], dtype=np.float32)
                nonzero = np.abs(shapes).sum(axis=-1) > 0
                indices = np.flatnonzero(valid & nonzero)
                if not indices.size:
                    continue
                beta = shapes[int(indices[0])]
                key = beta_key(beta)
                group = groups.setdefault(
                    key,
                    ShapeGroup(key=key, beta=beta, poses=[], sources=[]),
                )
                if not np.allclose(group.beta, beta, rtol=0.0, atol=2e-5):
                    raise RuntimeError(f"Shape hash collision for {key}")
                selected_positions = np.linspace(
                    0,
                    indices.size - 1,
                    min(frames_per_sequence, indices.size),
                    dtype=int,
                )
                selected_indices = indices[selected_positions]
                hand_poses = np.asarray(
                    h5_file["mano_params_w/pose"][selected_indices, 0],
                    dtype=np.float32,
                )
                group.poses.extend(hand_poses)
                group.sources.append(
                    {
                        "split": split,
                        "seq": numeric_sequence_key(path),
                        "path": str(path),
                        "selected_frames": selected_indices.astype(int).tolist(),
                    }
                )
                group.valid_frames += int(indices.size)
    return groups


def farthest_pose_subset(poses: list[np.ndarray], count: int) -> np.ndarray:
    values = np.asarray(poses, dtype=np.float32)
    if values.shape[0] <= count:
        return values
    selected = [int(np.argmax(np.linalg.norm(values, axis=1)))]
    min_distance = np.full(values.shape[0], np.inf, dtype=np.float64)
    for _ in range(1, count):
        distance = np.linalg.norm(values - values[selected[-1]], axis=1)
        min_distance = np.minimum(min_distance, distance)
        min_distance[selected] = -np.inf
        selected.append(int(np.argmax(min_distance)))
    return values[selected]


def linear_initial_beta(
    legacy: ManoLayer,
    corrected: ManoLayer,
    original_beta: np.ndarray,
) -> np.ndarray:
    source = legacy.th_shapedirs.detach().cpu().numpy().reshape(-1, 10)
    target_dirs = corrected.th_shapedirs.detach().cpu().numpy().reshape(-1, 10)
    target_displacement = target_dirs @ original_beta.astype(np.float32)
    beta, *_ = np.linalg.lstsq(source, target_displacement, rcond=None)
    return beta.astype(np.float32)


def geometry(
    layer: ManoLayer,
    hand_pose: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    full_pose = torch.cat(
        [
            torch.zeros(hand_pose.shape[0], 3, dtype=hand_pose.dtype, device=hand_pose.device),
            hand_pose,
        ],
        dim=-1,
    )
    beta_batch = beta.reshape(1, 10).expand(hand_pose.shape[0], -1)
    output = layer(full_pose, beta_batch)
    joints = canonical_joints(output.joints, output.verts)
    return output.verts, joints


def error_metrics(
    target_verts: torch.Tensor,
    target_joints: torch.Tensor,
    fit_verts: torch.Tensor,
    fit_joints: torch.Tensor,
) -> dict[str, float]:
    vertex_error = torch.linalg.norm(fit_verts - target_verts, dim=-1) * 1000.0
    joint_error = torch.linalg.norm(fit_joints - target_joints, dim=-1) * 1000.0
    tip_error = joint_error[:, list(TIP_JOINT_IDS)]
    wrist_error = joint_error[:, 0]
    return {
        "vertex_mean_mm": float(vertex_error.mean().item()),
        "vertex_p95_mm": float(torch.quantile(vertex_error.flatten(), 0.95).item()),
        "vertex_max_mm": float(vertex_error.max().item()),
        "joint_mean_mm": float(joint_error.mean().item()),
        "joint_p95_mm": float(torch.quantile(joint_error.flatten(), 0.95).item()),
        "joint_max_mm": float(joint_error.max().item()),
        "tip_mean_mm": float(tip_error.mean().item()),
        "tip_max_mm": float(tip_error.max().item()),
        "wrist_mean_mm": float(wrist_error.mean().item()),
        "wrist_max_mm": float(wrist_error.max().item()),
    }


def wrist_aligned_geometry(
    verts: torch.Tensor,
    joints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    wrist = joints[:, :1]
    return verts - wrist, joints - wrist


def fit_one(
    legacy: ManoLayer,
    corrected: ManoLayer,
    group: ShapeGroup,
    max_poses: int,
    adam_steps: int,
    lbfgs_steps: int,
) -> dict[str, Any]:
    poses_np = farthest_pose_subset(group.poses, max_poses)
    hand_pose = torch.from_numpy(poses_np).float()
    original_beta = torch.from_numpy(group.beta).float()
    initial_np = linear_initial_beta(legacy, corrected, group.beta)
    fitted_beta = torch.nn.Parameter(torch.from_numpy(initial_np).float())

    with torch.no_grad():
        target_verts, target_joints = geometry(corrected, hand_pose, original_beta)
        initial_verts, initial_joints = geometry(legacy, hand_pose, fitted_beta.detach())
        original_legacy_verts, original_legacy_joints = geometry(
            legacy,
            hand_pose,
            original_beta,
        )
        target_verts_rel, target_joints_rel = wrist_aligned_geometry(
            target_verts,
            target_joints,
        )
    initial_metrics = error_metrics(
        target_verts,
        target_joints,
        initial_verts,
        initial_joints,
    )
    unconverted_metrics = error_metrics(
        target_verts,
        target_joints,
        original_legacy_verts,
        original_legacy_joints,
    )

    def loss_fn() -> torch.Tensor:
        fit_verts, fit_joints = geometry(legacy, hand_pose, fitted_beta)
        fit_verts_rel, fit_joints_rel = wrist_aligned_geometry(fit_verts, fit_joints)
        vertex_loss = (
            (fit_verts_rel - target_verts_rel) * 1000.0
        ).square().sum(dim=-1).mean()
        joint_loss = (
            (fit_joints_rel - target_joints_rel) * 1000.0
        ).square().sum(dim=-1).mean()
        tip_loss = (
            (
                fit_joints_rel[:, list(TIP_JOINT_IDS)]
                - target_joints_rel[:, list(TIP_JOINT_IDS)]
            )
            * 1000.0
        ).square().sum(dim=-1).mean()
        beta_prior = fitted_beta.square().mean()
        return vertex_loss + 5.0 * joint_loss + 10.0 * tip_loss + 1e-3 * beta_prior

    optimizer = torch.optim.Adam([fitted_beta], lr=0.03)
    for _ in range(adam_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        optimizer.step()

    optimizer_lbfgs = torch.optim.LBFGS(
        [fitted_beta],
        lr=0.5,
        max_iter=lbfgs_steps,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer_lbfgs.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        return loss

    optimizer_lbfgs.step(closure)
    with torch.no_grad():
        fit_verts, fit_joints = geometry(legacy, hand_pose, fitted_beta)
        fit_verts_rel, fit_joints_rel = wrist_aligned_geometry(fit_verts, fit_joints)
        wrist_correction_mm = (
            torch.linalg.norm(target_joints[:, 0] - fit_joints[:, 0], dim=-1) * 1000.0
        )
    final_metrics_before_wrist_correction = error_metrics(
        target_verts, target_joints, fit_verts, fit_joints
    )
    final_metrics = error_metrics(
        target_verts_rel,
        target_joints_rel,
        fit_verts_rel,
        fit_joints_rel,
    )
    return {
        "shape_key": group.key,
        "original_beta": group.beta.astype(float).tolist(),
        "linear_initial_beta": initial_np.astype(float).tolist(),
        "fitted_beta": fitted_beta.detach().cpu().numpy().astype(float).tolist(),
        "pose_count": int(hand_pose.shape[0]),
        "source_sequences": len(group.sources),
        "valid_frames": group.valid_frames,
        "sources": group.sources,
        "unconverted_metrics": unconverted_metrics,
        "linear_initial_metrics": initial_metrics,
        "final_metrics_before_wrist_correction": final_metrics_before_wrist_correction,
        "final_metrics": final_metrics,
        "wrist_translation_correction_mm": {
            "mean": float(wrist_correction_mm.mean().item()),
            "max": float(wrist_correction_mm.max().item()),
        },
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    metric_names = list(rows[0]["final_metrics"])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "shape_key",
                "pose_count",
                "source_sequences",
                "valid_frames",
                *metric_names,
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "shape_key": row["shape_key"],
                    "pose_count": row["pose_count"],
                    "source_sequences": row["source_sequences"],
                    "valid_frames": row["valid_frames"],
                    **row["final_metrics"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-root", type=Path, default=DEFAULT_V6_ROOT)
    parser.add_argument("--mano-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--frames-per-sequence", type=int, default=3)
    parser.add_argument("--max-poses", type=int, default=64)
    parser.add_argument("--adam-steps", type=int, default=400)
    parser.add_argument("--lbfgs-steps", type=int, default=100)
    parser.add_argument("--shape-key", type=str, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(20260730)
    np.random.seed(20260730)
    legacy, corrected = make_layers(args.mano_root)
    groups = collect_groups(args.v6_root, args.frames_per_sequence)
    if args.shape_key is not None:
        groups = {args.shape_key: groups[args.shape_key]}
    print(f"[fit-hot3d-shape] groups={len(groups)}")

    results = []
    for index, group in enumerate(groups.values(), start=1):
        print(
            f"[fit-hot3d-shape] {index}/{len(groups)} key={group.key} "
            f"sequences={len(group.sources)} poses={len(group.poses)}",
            flush=True,
        )
        result = fit_one(
            legacy,
            corrected,
            group,
            args.max_poses,
            args.adam_steps,
            args.lbfgs_steps,
        )
        results.append(result)
        print(
            f"[fit-hot3d-shape] key={group.key} final={result['final_metrics']}",
            flush=True,
        )

    payload = {
        "schema": "hot3d_corrected_to_legacy_left_beta_v1",
        "source_root": str(args.v6_root.resolve()),
        "mano_root": str(args.mano_root.resolve()),
        "target_layer": "left MANO with th_shapedirs[:,0,:] *= -1",
        "fit_layer": "current legacy left MANO unchanged",
        "right_hand_policy": "unchanged",
        "results": results,
    }
    mapping_path = args.output_dir / "beta_mapping.json"
    mapping_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv(results, args.output_dir / "fit_metrics.csv")
    print(f"[fit-hot3d-shape] wrote {mapping_path}")


if __name__ == "__main__":
    main()
