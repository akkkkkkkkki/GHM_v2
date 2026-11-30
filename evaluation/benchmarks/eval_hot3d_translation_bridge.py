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
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    batch_extrinsics,
    c0_points_to_camera,
    camera_points_to_c0,
    load_mano_params,
    prediction_rollout_features,
)
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    gt_geometry_schema,
    masked_mean_l2_mm,
)
from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    DEFAULT_MANO_ROOT,
    DEFAULT_PROCESSED_ROOT,
    RawManoRuntime,
    load_json,
    load_pt,
    raw_sequence,
)


DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json"
DEFAULT_OURS_RUN = ROOT_DIR / "outputs/hot3d_hawor_missing_strict_eval/run"
DEFAULT_HAWOR_RUN = ROOT_DIR / "outputs/hawor_infiller_e2e_anchored_v7gt/run"
DEFAULT_OURS_GT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world"
)
DEFAULT_HAWOR_GT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7"
)
DEFAULT_OUT_JSON = ROOT_DIR / "reports/hot3d_anchored_le30_translation_bridge.json"
DEFAULT_OUT_MD = ROOT_DIR / "reports/hot3d_anchored_le30_translation_bridge.md"

BINS = ("short_1_15", "medium_16_30", "combined_le30")
METRICS = ("mpjpe_abs_mm", "mpvpe_abs_mm", "wrist_l2_mm")


def finite_hand_geometry(joints: torch.Tensor, verts: torch.Tensor) -> torch.Tensor:
    return (
        torch.isfinite(joints).reshape(*joints.shape[:2], -1).all(dim=-1)
        & torch.isfinite(verts).reshape(*verts.shape[:2], -1).all(dim=-1)
    )


def camera_translations_to_c0(
    translations_c: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    """Map (L,H,3) MANO translations from each camera into fixed c0."""
    points = translations_c.unsqueeze(0).unsqueeze(-2)
    return camera_points_to_c0(points, t_w2c_raw)[0, :, :, 0]


def endpoint_corrected_rollout(
    transl_vel_c0: torch.Tensor,
    anchor_transl_c0: torch.Tensor,
    anchor_valid: torch.Tensor,
    segments: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    """Integrate velocity inside each gap and distribute endpoint drift linearly.

    All tensors are unbatched with shapes ``(L,H,3)`` and ``(L,H)``.  Segment
    ``start:end_exclusive`` contains the missing frames; ``start-1`` and
    ``end_exclusive`` are its visible anchors.
    """
    if transl_vel_c0.ndim != 3 or transl_vel_c0.shape[-2:] != (2, 3):
        raise ValueError(
            f"Expected transl_vel_c0 (L,2,3), got {tuple(transl_vel_c0.shape)}"
        )
    if anchor_transl_c0.shape != transl_vel_c0.shape:
        raise ValueError(
            "anchor_transl_c0 must match transl_vel_c0, got "
            f"{tuple(anchor_transl_c0.shape)} vs {tuple(transl_vel_c0.shape)}"
        )
    if anchor_valid.shape != transl_vel_c0.shape[:2]:
        raise ValueError(
            f"Expected anchor_valid {tuple(transl_vel_c0.shape[:2])}, "
            f"got {tuple(anchor_valid.shape)}"
        )

    length = transl_vel_c0.shape[0]
    output = torch.full_like(transl_vel_c0, float("nan"))
    filled = torch.zeros(length, 2, dtype=torch.bool)
    skipped: list[dict[str, Any]] = []

    for segment in segments:
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side = int(segment["side_index"])
        left = start - 1
        right = end
        if not (0 <= left < start <= end < length and 0 <= side < 2):
            raise IndexError(
                f"Invalid anchored segment start={start}, end={end}, side={side}, "
                f"length={length}"
            )
        if not bool(anchor_valid[left, side] and anchor_valid[right, side]):
            skipped.append(
                {
                    "start": start,
                    "end_exclusive": end,
                    "side_index": side,
                    "reason": "missing_finite_pred_cam_anchor",
                }
            )
            continue

        # v[t] is p[t] - p[t-1].  Roll from the left anchor through the right
        # anchor, then distribute the right-end drift over the whole bridge.
        velocities = transl_vel_c0[left + 1 : right + 1, side]
        raw = torch.cat(
            (
                anchor_transl_c0[left, side][None],
                anchor_transl_c0[left, side][None] + velocities.cumsum(dim=0),
            ),
            dim=0,
        )
        endpoint_error = anchor_transl_c0[right, side] - raw[-1]
        alpha = torch.linspace(
            0.0,
            1.0,
            right - left + 1,
            dtype=raw.dtype,
            device=raw.device,
        )[:, None]
        corrected = raw + alpha * endpoint_error
        output[left : right + 1, side] = corrected
        filled[start:end, side] = True

    return output, filled, skipped


def anchored_masks(
    length: int,
    row: dict[str, Any],
) -> dict[str, torch.Tensor]:
    masks = {name: torch.zeros(length, 2, dtype=torch.bool) for name in BINS}
    for segment in row["segments"]:
        start = int(segment["start"])
        end = int(segment["end_exclusive"])
        side = int(segment["side_index"])
        name = str(segment["bin"])
        masks[name][start:end, side] = True
        masks["combined_le30"][start:end, side] = True
    return masks


def points_world_to_camera(
    points_w: torch.Tensor,
    t_w2c_raw: torch.Tensor,
) -> torch.Tensor:
    """Transform unbatched world points (L,H,N,3) to moving cameras."""
    t_w2c = t_w2c_raw[0]
    rotation = t_w2c[:, :3, :3].to(points_w)
    translation = t_w2c[:, :3, 3].to(points_w)
    return (
        torch.einsum("lij,lhkj->lhki", rotation, points_w)
        + translation[:, None, None]
    )


def ours_bridge_geometry(
    sample: dict[str, Any],
    prediction: dict[str, Any],
    row: dict[str, Any],
    endecoder: MANOEnDecoder,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    if "T_w2c_raw" not in sample:
        raise KeyError("Ours translation bridge requires sample.T_w2c_raw")
    params_c = load_mano_params(sample["mano_params_c"], device)
    features, _ = prediction_rollout_features(
        prediction,
        params_c,
        device,
        anchor_source="pred",
    )
    t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], device)
    length = min(
        int(sample["length"]),
        features["transl_vel_c0"].shape[1],
        t_w2c_raw.shape[1],
    )

    params_pred_c = prediction.get("pred_mano_params_c")
    if not isinstance(params_pred_c, dict) or "transl" not in params_pred_c:
        raise KeyError("Ours prediction has no pred_mano_params_c.transl anchors")
    anchor_c = torch.as_tensor(params_pred_c["transl"], dtype=torch.float32, device=device)
    if anchor_c.ndim == 4 and anchor_c.shape[0] == 1:
        anchor_c = anchor_c[0]
    anchor_c = anchor_c[:length]
    if anchor_c.shape != (length, 2, 3):
        raise ValueError(f"Unexpected Ours anchor translation shape {tuple(anchor_c.shape)}")

    bbox = torch.as_tensor(sample["bbx_xys"], dtype=torch.float32, device=device)[:length]
    bbox_mask = torch.as_tensor(
        sample["mask"]["has_bbx_mask"], dtype=torch.bool, device=device
    )[:length]
    anchor_valid = (
        bbox_mask
        & torch.isfinite(bbox).all(dim=-1)
        & (bbox[..., 2] > 0)
        & torch.isfinite(anchor_c).all(dim=-1)
    )
    anchor_c0 = camera_translations_to_c0(anchor_c, t_w2c_raw[:, :length])
    transl_c0, bridge_valid, skipped = endpoint_corrected_rollout(
        features["transl_vel_c0"][0, :length],
        anchor_c0,
        anchor_valid,
        list(row["segments"]),
    )

    # NaNs outside selected bridges are harmless but some MANO kernels do not
    # tolerate them.  Use zero only for unscored slots, then restore validity
    # through bridge_valid when metrics are built.
    safe_transl_c0 = torch.nan_to_num(transl_c0)
    with torch.no_grad():
        geometry_c0 = endecoder.mano_forward(
            hand_pose=features["hand_pose"][:, :length],
            betas=features["betas"][:, :length],
            global_orient=features["global_orient_c0"][:, :length],
            transl=safe_transl_c0[None],
        )
    joints_c = c0_points_to_camera(
        geometry_c0["joints"], t_w2c_raw[:, :length]
    )[0].detach().cpu()
    verts_c = c0_points_to_camera(
        geometry_c0["verts"], t_w2c_raw[:, :length]
    )[0].detach().cpu()
    joints_c = canonicalize_mano21_joints(joints_c, verts_c)
    return joints_c, verts_c, bridge_valid.cpu(), skipped


def hawor_geometry(
    prediction: dict[str, Any],
    t_w2c_raw: torch.Tensor,
    length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    joints_w = torch.as_tensor(prediction["pred_joints_w"]).float()[:length]
    verts_w = torch.as_tensor(prediction["pred_verts_w"]).float()[:length]
    joints_c = points_world_to_camera(joints_w, t_w2c_raw[:, :length])
    verts_c = points_world_to_camera(verts_w, t_w2c_raw[:, :length])
    joints_c = canonicalize_mano21_joints(joints_c, verts_c)
    valid = finite_hand_geometry(joints_c, verts_c)
    return joints_c, verts_c, valid


def metric_values(
    pred_joints: torch.Tensor,
    pred_verts: torch.Tensor,
    gt_joints: torch.Tensor,
    gt_verts: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float | None]:
    return {
        "mpjpe_abs_mm": masked_mean_l2_mm(pred_joints, gt_joints, mask),
        "mpvpe_abs_mm": masked_mean_l2_mm(pred_verts, gt_verts, mask),
        "wrist_l2_mm": masked_mean_l2_mm(
            pred_joints[:, :, :1], gt_joints[:, :, :1], mask
        ),
    }


def weighted_mean(values: list[tuple[float, int]]) -> float | None:
    denominator = sum(weight for _, weight in values)
    if denominator == 0:
        return None
    return sum(value * weight for value, weight in values) / denominator


def format_value(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# HOT3D anchored translation-bridge comparison",
        "",
        (
            "Ours uses visible pred_cam anchors plus transl_vel_c0 rollout with "
            "linear endpoint-drift correction. Metrics use only hand-frames "
            "finite for both Ours and HaWoR. Ours is scored against refit GT; "
            "HaWoR is scored against original-beta corrected-left-shapedirs GT, "
            "matching the shared-detector method-specific protocol."
        ),
        "",
        "| Bin | Common hand-frames | Ours Abs MPJPE | HaWoR Abs MPJPE | Ours Abs MPVPE | HaWoR Abs MPVPE | Ours Wrist L2 | HaWoR Wrist L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in BINS:
        row = payload["aggregate"][name]
        ours = row["methods"]["ours_velocity_bridge"]
        hawor = row["methods"]["hawor_base_infiller"]
        lines.append(
            f"| {name} | {row['common_hand_frames']} | "
            f"{format_value(ours['mpjpe_abs_mm'])} | "
            f"{format_value(hawor['mpjpe_abs_mm'])} | "
            f"{format_value(ours['mpvpe_abs_mm'])} | "
            f"{format_value(hawor['mpvpe_abs_mm'])} | "
            f"{format_value(ours['wrist_l2_mm'])} | "
            f"{format_value(hawor['wrist_l2_mm'])} |"
        )
    lines.extend(["", "All errors are millimetres; lower is better.", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare absolute HOT3D missing-span errors for Ours velocity "
            "bridge and HaWoR base+infiller."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ours-run-root", type=Path, default=DEFAULT_OURS_RUN)
    parser.add_argument("--ours-prediction-name", default="ours_infill_all")
    parser.add_argument("--hawor-run-root", type=Path, default=DEFAULT_HAWOR_RUN)
    parser.add_argument("--hawor-prediction-name", default="hawor_infiller_e2e")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--mano-assets-root", type=Path, default=DEFAULT_MANO_ROOT)
    parser.add_argument("--ours-gt-root", type=Path, default=DEFAULT_OURS_GT_ROOT)
    parser.add_argument("--hawor-gt-root", type=Path, default=DEFAULT_HAWOR_GT_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        "cpu" if args.device == "auto" else args.device
    )
    manifest = load_json(args.manifest)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    raw_runtime = RawManoRuntime(args.mano_assets_root)

    accum: dict[str, dict[str, dict[str, list[tuple[float, int]]]]] = {
        name: {
            "ours_velocity_bridge": defaultdict(list),
            "hawor_base_infiller": defaultdict(list),
        }
        for name in BINS
    }
    coverage = {
        name: {"selected": 0, "ours": 0, "hawor": 0, "common": 0}
        for name in BINS
    }
    per_sequence: list[dict[str, Any]] = []

    for index, row in enumerate(manifest["sequences"], start=1):
        seq = str(row["seq"])
        ours_dir = (
            args.ours_run_root
            / "hot3d/test"
            / f"seq_{seq}"
            / "predictions"
            / args.ours_prediction_name
        )
        hawor_dir = (
            args.hawor_run_root
            / "hot3d/test"
            / f"seq_{seq}"
            / "predictions"
            / args.hawor_prediction_name
        )
        sample = load_pt(ours_dir / "sample.pt")
        ours_gt_sample = load_eval_sample(
            args.ours_gt_root / "hot3d/test" / f"seq_{seq}.h5"
        )
        hawor_gt_sample = load_eval_sample(
            args.hawor_gt_root / "hot3d/test" / f"seq_{seq}.h5"
        )
        ours_prediction = load_pt(ours_dir / "predict_output.pt")
        hawor_prediction = load_pt(hawor_dir / "predict_output.pt")
        t_w2c_raw = batch_extrinsics(sample["T_w2c_raw"], torch.device("cpu"))
        raw_ours = raw_sequence(ours_gt_sample, args.processed_root, raw_runtime)
        raw_hawor = raw_sequence(hawor_gt_sample, args.processed_root, raw_runtime)
        length = min(
            int(sample["length"]),
            raw_ours["gt_joints_c"].shape[0],
            raw_hawor["gt_joints_c"].shape[0],
            t_w2c_raw.shape[1],
        )
        ours_gt_joints = canonicalize_mano21_joints(
            raw_ours["gt_joints_c"][:length], raw_ours["gt_verts_c"][:length]
        )
        ours_gt_verts = raw_ours["gt_verts_c"][:length]
        hawor_gt_joints = canonicalize_mano21_joints(
            raw_hawor["gt_joints_c"][:length], raw_hawor["gt_verts_c"][:length]
        )
        hawor_gt_verts = raw_hawor["gt_verts_c"][:length]
        gt_valid = (
            raw_ours["gt_exists"][:length]
            & raw_hawor["gt_exists"][:length]
            & finite_hand_geometry(ours_gt_joints, ours_gt_verts)
            & finite_hand_geometry(hawor_gt_joints, hawor_gt_verts)
        )

        ours_joints, ours_verts, ours_valid, skipped = ours_bridge_geometry(
            sample, ours_prediction, row, endecoder, device
        )
        hawor_joints, hawor_verts, hawor_valid = hawor_geometry(
            hawor_prediction, t_w2c_raw, length
        )
        length = min(
            length,
            ours_joints.shape[0],
            hawor_joints.shape[0],
        )
        masks = anchored_masks(length, row)
        sequence_result: dict[str, Any] = {
            "seq": seq,
            "skipped_ours_segments": skipped,
            "bins": {},
        }
        for name, selected in masks.items():
            selected = selected & gt_valid[:length]
            ours_mask = selected & ours_valid[:length] & finite_hand_geometry(
                ours_joints[:length], ours_verts[:length]
            )
            hawor_mask = selected & hawor_valid[:length]
            common = ours_mask & hawor_mask
            counts = {
                "selected": int(selected.sum().item()),
                "ours": int(ours_mask.sum().item()),
                "hawor": int(hawor_mask.sum().item()),
                "common": int(common.sum().item()),
            }
            for key, value in counts.items():
                coverage[name][key] += value
            ours_metrics = metric_values(
                ours_joints[:length],
                ours_verts[:length],
                ours_gt_joints[:length],
                ours_gt_verts[:length],
                common,
            )
            hawor_metrics = metric_values(
                hawor_joints[:length],
                hawor_verts[:length],
                hawor_gt_joints[:length],
                hawor_gt_verts[:length],
                common,
            )
            for method, values in (
                ("ours_velocity_bridge", ours_metrics),
                ("hawor_base_infiller", hawor_metrics),
            ):
                for metric, value in values.items():
                    if value is not None and counts["common"]:
                        accum[name][method][metric].append(
                            (float(value), counts["common"])
                        )
            sequence_result["bins"][name] = {
                "coverage": counts,
                "methods": {
                    "ours_velocity_bridge": ours_metrics,
                    "hawor_base_infiller": hawor_metrics,
                },
            }
        per_sequence.append(sequence_result)
        print(f"[{index}/{manifest['sequence_count']}] seq_{seq}", flush=True)

    aggregate: dict[str, Any] = {}
    for name in BINS:
        aggregate[name] = {
            "selected_hand_frames": coverage[name]["selected"],
            "ours_available_hand_frames": coverage[name]["ours"],
            "hawor_available_hand_frames": coverage[name]["hawor"],
            "common_hand_frames": coverage[name]["common"],
            "methods": {
                method: {
                    metric: weighted_mean(accum[name][method][metric])
                    for metric in METRICS
                }
                for method in ("ours_velocity_bridge", "hawor_base_infiller")
            },
        }

    payload = {
        "protocol": {
            "gt_protocol": "method_specific_native",
            "ours_gt_root": str(args.ours_gt_root),
            "ours_gt_geometry": gt_geometry_schema(ours_gt_sample, "hot3d"),
            "hawor_gt_root": str(args.hawor_gt_root),
            "hawor_gt_geometry": gt_geometry_schema(hawor_gt_sample, "hot3d"),
            "subset": manifest["protocol"],
            "ours_translation": (
                "visible pred_cam+bbox anchors transformed to c0; integrate "
                "prediction.decode_dict.transl_vel_c0; distribute endpoint "
                "drift linearly over each two-sided anchored segment"
            ),
            "hawor_translation": "HaWoR base predictions + official infiller world translation",
            "ranking_mask": "intersection of finite Ours, finite HaWoR, and both method-specific GT-valid selected hand-frames",
            "coordinate_frame": "each moving raw camera after reconstruction in fixed c0/world",
        },
        "manifest": str(args.manifest),
        "ours_run_root": str(args.ours_run_root),
        "hawor_run_root": str(args.hawor_run_root),
        "sequence_count": len(per_sequence),
        "aggregate": aggregate,
        "per_sequence": per_sequence,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_markdown(payload, args.out_md)
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    print(f"markdown={args.out_md}")
    print(f"json={args.out_json}")


if __name__ == "__main__":
    main()
