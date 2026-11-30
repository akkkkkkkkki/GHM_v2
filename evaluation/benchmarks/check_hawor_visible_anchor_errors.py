from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
HAWOR_ROOT = ROOT.parent / "HaWoR"
MANIFEST = ROOT / "reports/hot3d_hawor_anchored_le30_manifest.json"
SOURCE_RUN = ROOT / "outputs/hot3d_hawor_missing_strict_eval/run"
BASE_ROOT = ROOT / "outputs/hawor_base_anchored"
sys.path.insert(0, str(ROOT))

from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    masked_mean_l2_mm,
    masked_pa_mpjpe_mm,
    root_relative,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    RawManoRuntime,
    load_json,
    load_pt,
)


def main() -> None:
    manifest = load_json(MANIFEST)
    runtime = RawManoRuntime(ROOT / "assets/mano_v1_2")
    selected: dict[str, dict[str, list[torch.Tensor]]] = {
        method: defaultdict(list)
        for method in ("hawor", "ours_matched_hawor_frames", "ours_all_available")
    }
    targets: dict[str, dict[str, list[torch.Tensor]]] = {
        method: defaultdict(list)
        for method in selected
    }

    for row in manifest["sequences"]:
        seq = str(row["seq"])
        source_dir = SOURCE_RUN / "hot3d/test" / f"seq_{seq}"
        sample_path = source_dir / "predictions/ours_infill_all/sample.pt"
        if not sample_path.is_file():
            sample_path = source_dir / "inputs/gt/sample.pt"
        sample = load_pt(sample_path)
        base = load_pt(BASE_ROOT / f"seq_{seq}/hawor_base_prediction.pt")
        valid = torch.as_tensor(base["valid"]).bool()
        length = valid.shape[0]
        t_w2c = torch.as_tensor(
            sample["T_w2c_raw"] if "T_w2c_raw" in sample else sample["T_w2c"]
        ).float()[:length]
        t_c2w = torch.linalg.inv(t_w2c)
        pred_joints_c = torch.as_tensor(base["pred_geom_c"]["joints"]).float()
        pred_verts_c = torch.as_tensor(base["pred_geom_c"]["verts"]).float()
        pred_joints = torch.einsum(
            "tij,thnj->thni", t_c2w[:, :3, :3], pred_joints_c
        ) + t_c2w[:, None, None, :3, 3]
        pred_verts = torch.einsum(
            "tij,thnj->thni", t_c2w[:, :3, :3], pred_verts_c
        ) + t_c2w[:, None, None, :3, 3]

        gt_joints = torch.empty_like(pred_joints)
        gt_verts = torch.empty_like(pred_verts)
        gt_params = sample["mano_params_w"]
        for side_index, side in enumerate(("left", "right")):
            joints, verts = runtime.geometry(
                side,
                torch.as_tensor(gt_params["global_orient"])[:length, side_index],
                torch.as_tensor(gt_params["pose"])[:length, side_index],
                torch.as_tensor(gt_params["shape"])[:length, side_index],
            )
            translation = torch.as_tensor(gt_params["transl"])[
                :length, side_index
            ]
            gt_joints[:, side_index] = joints + translation[:, None]
            gt_verts[:, side_index] = verts + translation[:, None]

        pred = canonicalize_mano21_joints(pred_joints, pred_verts)
        gt = canonicalize_mano21_joints(gt_joints, gt_verts)
        hawor_visible = (
            torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()[:length]
            & valid
            & ~torch.as_tensor(sample["strict_missing_mask"]).bool()[:length]
        )
        ours_visible = (
            torch.as_tensor(sample["mask"]["hand_valid_mask"]).bool()[:length]
            & ~torch.as_tensor(sample["strict_missing_mask"]).bool()[:length]
        )
        ours_output = load_pt(
            source_dir / "predictions/ours_infill_all/predict_output.pt"
        )
        ours_joints_c = torch.as_tensor(
            ours_output["pred_geom_c"]["joints"]
        ).float()
        ours_verts_c = torch.as_tensor(
            ours_output["pred_geom_c"]["verts"]
        ).float()
        ours_joints_w = torch.einsum(
            "tij,thnj->thni", t_c2w[:, :3, :3], ours_joints_c
        ) + t_c2w[:, None, None, :3, 3]
        ours_verts_w = torch.einsum(
            "tij,thnj->thni", t_c2w[:, :3, :3], ours_verts_c
        ) + t_c2w[:, None, None, :3, 3]
        ours_pred = canonicalize_mano21_joints(ours_joints_w, ours_verts_w)

        endpoint = torch.zeros_like(hawor_visible)
        near = torch.zeros_like(hawor_visible)
        window = torch.zeros_like(hawor_visible)
        valid_side_time_np = valid.numpy().T
        for segment in row["segments"]:
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            side = int(segment["side_index"])
            endpoint[int(segment["left_anchor"]), side] = True
            endpoint[int(segment["right_anchor"]), side] = True
            near[max(0, start - 15) : start, side] = True
            near[end : min(length, end + 15), side] = True

            common_before = np.flatnonzero(
                valid_side_time_np[:, :start].all(axis=0)
            )
            window_start = (
                int(common_before[-1])
                if len(common_before)
                else max(0, end - 119)
            )
            window_end = min(length, window_start + 120)
            if window_end <= int(segment["right_anchor"]):
                window_end = int(segment["right_anchor"]) + 1
                window_start = max(0, window_end - 120)
            window[window_start:window_end] = True

        method_specs = {
            "hawor": (pred, hawor_visible),
            "ours_matched_hawor_frames": (ours_pred, hawor_visible),
            "ours_all_available": (ours_pred, ours_visible),
        }
        for method, (method_pred, method_visible) in method_specs.items():
            for name, mask in {
                "all_base_visible": method_visible,
                "visible_in_infiller_windows": method_visible & window,
                "visible_within_15_frames_of_missing": method_visible & near,
                "immediate_missing_endpoints": method_visible & endpoint,
            }.items():
                selected[method][name].append(method_pred[mask])
                targets[method][name].append(gt[mask])

    result = {}
    for method in selected:
        result[method] = {}
        for name in selected[method]:
            pred = torch.cat(selected[method][name])[:, None]
            gt = torch.cat(targets[method][name])[:, None]
            mask = torch.ones((len(pred), 1), dtype=torch.bool)
            result[method][name] = {
                "hand_frames": len(pred),
                "absolute_mpjpe_mm": masked_mean_l2_mm(pred, gt, mask),
                "root_relative_mpjpe_mm": masked_mean_l2_mm(
                    root_relative(pred), root_relative(gt), mask
                ),
                "pa_mpjpe_mm": masked_pa_mpjpe_mm(pred, gt, mask),
            }

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
