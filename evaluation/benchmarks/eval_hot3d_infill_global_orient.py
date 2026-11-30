from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.eval_metrics.global_orient_probe import rotation_angle_deg  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    geom_from_params,
    load_mano_params,
    masked_mean_l2_mm,
    root_relative,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    DEFAULT_PROCESSED_ROOT,
    RawManoRuntime,
    load_json,
    load_pt,
    world_from_camera_matrix,
)
from script.eval_metrics.run_hawor_infiller_anchored import (  # noqa: E402
    raw_mano_parameters,
)


DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json"
DEFAULT_RUN_ROOT = ROOT_DIR / "outputs/hot3d_hawor_missing_strict_eval/run"
DEFAULT_GT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
)
DEFAULT_OUT_JSON = ROOT_DIR / "reports/hot3d_infill_global_orient_epoch179.json"
DEFAULT_OUT_MD = ROOT_DIR / "reports/hot3d_infill_global_orient_epoch179.md"
BINS = ("short_1_15", "medium_16_30", "combined_le30")
CASES = ("actual_pred_all", "gt_orient_pred_local", "pred_orient_gt_local")


def world_orient_to_rotated_camera(
    rot_w: torch.Tensor,
    gt_sample: dict[str, Any],
    processed_root: Path,
) -> torch.Tensor:
    """Match raw_sequence's per-frame world->camera and cw90 convention."""
    sequence_id = str(gt_sample["meta"]["sequence_id"])
    frame_manifest = load_json(processed_root / sequence_id / "frame_manifest.json")
    frames = frame_manifest["frames"]
    length = min(rot_w.shape[1], len(frames), int(gt_sample["length"]))
    r_w = axis_angle_to_matrix(rot_w[:, :length].float())
    result = torch.empty(length, 2, 3, dtype=torch.float32)
    r_rotate = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    for frame_offset, frame in enumerate(frames[:length]):
        t_world_from_camera = torch.from_numpy(
            world_from_camera_matrix(frame["T_world_from_camera"])
        )
        r_camera_from_world = torch.linalg.inv(t_world_from_camera)[:3, :3]
        if frame.get("rotation_applied", "cw90") == "cw90":
            r_camera_from_world = r_rotate @ r_camera_from_world
        r_c = torch.einsum(
            "ij,hjk->hik", r_camera_from_world, r_w[:, frame_offset]
        )
        result[frame_offset] = matrix_to_axis_angle(r_c)
    return result


def selected_masks(length: int, row: dict[str, Any]) -> dict[str, torch.Tensor]:
    masks = {name: torch.zeros(length, 2, dtype=torch.bool) for name in BINS}
    for segment in row["segments"]:
        start = int(segment["start"])
        end = min(int(segment["end_exclusive"]), length)
        side = int(segment["side_index"])
        if start >= end:
            continue
        bin_name = str(segment["bin"])
        masks[bin_name][start:end, side] = True
        masks["combined_le30"][start:end, side] = True
    return masks


def one_hand_mask(mask: torch.Tensor, hand_index: int | None) -> torch.Tensor:
    if hand_index is None:
        return mask
    result = torch.zeros_like(mask)
    result[:, hand_index] = mask[:, hand_index]
    return result


def weighted_mean(values: list[tuple[float, int]]) -> float | None:
    denominator = sum(count for _, count in values)
    if denominator == 0:
        return None
    return sum(value * count for value, count in values) / denominator


def format_value(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    combined = payload["aggregate"]["combined_le30"]
    lines = [
        "# HOT3D infill global-orientation attribution",
        "",
        (
            "Fixed anchored missing subset, Ours epoch179, refit GT. Root-relative "
            "MPJPE removes translation but retains global orientation. The GT-orient "
            "oracle replaces only predicted global orientation while preserving "
            "predicted hand pose and betas."
        ),
        "",
        "| Case | All RA-MPJPE | Left | Right |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "actual_pred_all": "Actual prediction",
        "gt_orient_pred_local": "GT orientation + predicted local",
        "pred_orient_gt_local": "Predicted orientation + GT local",
    }
    for case in CASES:
        values = combined["root_mpjpe_mm"][case]
        lines.append(
            f"| {labels[case]} | {format_value(values['all'])} | "
            f"{format_value(values['left'])} | {format_value(values['right'])} |"
        )
    lines.extend(
        [
            "",
            "| Orientation error | Mean | Median | P90 | Frames |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for hand in ("all", "left", "right"):
        values = combined["orientation_angle_deg"][hand]
        lines.append(
            f"| {hand} | {format_value(values['mean'])} | "
            f"{format_value(values['median'])} | {format_value(values['p90'])} | "
            f"{values['n']} |"
        )
    drop = combined["diagnosis"]["ra_drop_with_gt_orientation_mm"]
    fraction = combined["diagnosis"]["ra_error_removed_fraction"]
    lines.extend(
        [
            "",
            f"GT-orientation oracle RA reduction: {format_value(drop)} mm.",
            (
                "Fraction of actual root-relative error removed by replacing only "
                f"global orientation: {100.0 * fraction:.1f}%."
                if fraction is not None
                else "Fraction removed: N/A."
            ),
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--prediction-name", default="ours_infill_all")
    parser.add_argument("--gt-h5-root", type=Path, default=DEFAULT_GT_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    manifest = load_json(args.manifest)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    raw_runtime = RawManoRuntime(args.mano_assets_root)
    metric_accum: dict[str, dict[str, dict[str, list[tuple[float, int]]]]] = {
        bin_name: {
            case: {hand: [] for hand in ("all", "left", "right")}
            for case in CASES
        }
        for bin_name in BINS
    }
    angle_values: dict[str, dict[str, list[torch.Tensor]]] = {
        bin_name: {hand: [] for hand in ("all", "left", "right")}
        for bin_name in BINS
    }
    frame_counts = {bin_name: 0 for bin_name in BINS}

    for index, row in enumerate(manifest["sequences"], start=1):
        seq = str(row["seq"])
        prediction_path = (
            args.run_root
            / "hot3d/test"
            / f"seq_{seq}"
            / "predictions"
            / args.prediction_name
            / "predict_output.pt"
        )
        prediction = load_pt(prediction_path)
        decode = prediction["decode_dict"]
        gt_sample = load_eval_sample(
            args.gt_h5_root / "hot3d/test" / f"seq_{seq}.h5"
        )
        raw_params = raw_mano_parameters(gt_sample, args.processed_root, raw_runtime)

        pred_orient = torch.as_tensor(
            prediction["pred_mano_params_c"]["global_orient"]
        ).float()
        pred_pose = torch.as_tensor(decode["hand_pose"]).float()
        pred_betas = torch.as_tensor(decode["betas"]).float()
        gt_orient = world_orient_to_rotated_camera(
            torch.from_numpy(raw_params["rot"]), gt_sample, args.processed_root
        )
        gt_pose = torch.from_numpy(raw_params["hand_pose"]).permute(1, 0, 2).float()
        gt_betas = torch.from_numpy(raw_params["betas"]).permute(1, 0, 2).float()
        gt_exists = torch.from_numpy(raw_params["exists"]).permute(1, 0).bool()
        length = min(
            pred_orient.shape[0],
            pred_pose.shape[0],
            pred_betas.shape[0],
            gt_orient.shape[0],
            int(gt_sample["length"]),
        )

        def params(orient: torch.Tensor, pose: torch.Tensor, betas: torch.Tensor):
            return load_mano_params(
                {
                    "global_orient": orient[:length],
                    "hand_pose": pose[:length],
                    "betas": betas[:length],
                    "transl": torch.zeros(length, 2, 3),
                },
                device,
            )

        gt_geom = geom_from_params(
            endecoder, params(gt_orient, gt_pose, gt_betas)
        )["joints"]
        geometries = {
            "actual_pred_all": geom_from_params(
                endecoder, params(pred_orient, pred_pose, pred_betas)
            )["joints"],
            "gt_orient_pred_local": geom_from_params(
                endecoder, params(gt_orient, pred_pose, pred_betas)
            )["joints"],
            "pred_orient_gt_local": geom_from_params(
                endecoder, params(pred_orient, gt_pose, gt_betas)
            )["joints"],
        }
        angles = rotation_angle_deg(pred_orient[:length], gt_orient[:length])
        masks = selected_masks(length, row)
        for bin_name, selected in masks.items():
            selected = selected & gt_exists[:length]
            frame_counts[bin_name] += int(selected.sum())
            for hand_index, hand in ((None, "all"), (0, "left"), (1, "right")):
                mask = one_hand_mask(selected, hand_index)
                count = int(mask.sum())
                if count:
                    for case, joints in geometries.items():
                        value = masked_mean_l2_mm(
                            root_relative(joints), root_relative(gt_geom), mask
                        )
                        if value is not None:
                            metric_accum[bin_name][case][hand].append(
                                (float(value), count)
                            )
                    angle_values[bin_name][hand].append(angles[mask])
        print(f"[{index}/{manifest['sequence_count']}] seq_{seq}", flush=True)

    aggregate: dict[str, Any] = {}
    for bin_name in BINS:
        root_metrics = {
            case: {
                hand: weighted_mean(metric_accum[bin_name][case][hand])
                for hand in ("all", "left", "right")
            }
            for case in CASES
        }
        angle_metrics: dict[str, Any] = {}
        for hand in ("all", "left", "right"):
            values = angle_values[bin_name][hand]
            flat = torch.cat(values) if values else torch.empty(0)
            angle_metrics[hand] = {
                "mean": float(flat.mean()) if flat.numel() else None,
                "median": float(flat.median()) if flat.numel() else None,
                "p90": float(torch.quantile(flat, 0.9)) if flat.numel() else None,
                "n": int(flat.numel()),
            }
        actual = root_metrics["actual_pred_all"]["all"]
        oracle = root_metrics["gt_orient_pred_local"]["all"]
        drop = actual - oracle if actual is not None and oracle is not None else None
        aggregate[bin_name] = {
            "hand_frames": frame_counts[bin_name],
            "root_mpjpe_mm": root_metrics,
            "orientation_angle_deg": angle_metrics,
            "diagnosis": {
                "ra_drop_with_gt_orientation_mm": drop,
                "ra_error_removed_fraction": (
                    drop / actual if drop is not None and actual and actual > 0 else None
                ),
            },
        }

    payload = {
        "protocol": {
            "subset": str(args.manifest),
            "prediction": str(args.run_root),
            "gt": str(args.gt_h5_root),
            "gt_geometry": "refit beta + normal MANO left shapedirs",
            "orientation_frame": (
                "each rotated raw camera, matching pred_mano_params_c and the main RA table"
            ),
        },
        "aggregate": aggregate,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_markdown(payload, args.out_md)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    print(f"markdown={args.out_md}")
    print(f"json={args.out_json}")


if __name__ == "__main__":
    main()
