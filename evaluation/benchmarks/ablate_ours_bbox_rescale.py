from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import canonicalize_mano21_joints  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    geom_from_params,
    load_mano_params,
    masked_mean_l2_mm,
    root_relative,
    to_tensor,
    valid_hand_mask,
)


DEFAULT_RUN_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/shared_detector_eval/"
    "eval_out/shared_detector_runs/"
    "cam0_rel_c0_vel_mix_120_6_hamer_v3_20260717_151532__epoch104_ego_rand12_seed20260626__shared_detector"
)
DEFAULT_OUTPUT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/"
    "ours_bbox_rescale_ablation/epoch104_shared_detector.json"
)


def _squeeze_sequence(value: Any, expected_ndim: int) -> torch.Tensor:
    tensor = to_tensor(value).detach().cpu().float()
    if tensor.ndim == expected_ndim + 1 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != expected_ndim:
        raise ValueError(f"Expected {expected_ndim}D tensor, got {tuple(tensor.shape)}")
    return tensor


def compute_full_translation(
    pred_cam: torch.Tensor,
    bbox: torch.Tensor,
    K_fullimg: torch.Tensor,
    size_multiplier: float,
) -> torch.Tensor:
    length = bbox.shape[0]
    K = K_fullimg.detach().cpu().float()
    if K.ndim == 2:
        K = K[None].expand(length, -1, -1)
    elif K.ndim == 3:
        K = K[:length]
    elif K.ndim == 4 and K.shape[0] == 1:
        K = K[0, :length]
    else:
        raise ValueError(f"Unexpected K_fullimg shape {tuple(K.shape)}")

    focal = K[:, 0, 0, None]
    principal_x = K[:, 0, 2, None]
    principal_y = K[:, 1, 2, None]
    scaled_size = bbox[..., 2] * float(size_multiplier)
    sb = pred_cam[..., 0] * scaled_size + 1e-9
    tx = pred_cam[..., 1] + 2.0 * (bbox[..., 0] - principal_x) / sb
    ty = pred_cam[..., 2] + 2.0 * (bbox[..., 1] - principal_y) / sb
    tz = 2.0 * focal / sb
    return torch.stack([tx, ty, tz], dim=-1)


def sequence_metrics(
    sample: dict[str, Any],
    prediction: dict[str, Any],
    endecoder: MANOEnDecoder,
    multipliers: list[float],
) -> dict[str, Any]:
    device = torch.device("cpu")
    gt_geom = geom_from_params(endecoder, load_mano_params(sample["mano_params_c"], device))
    gt_joints = canonicalize_mano21_joints(gt_geom["joints"], gt_geom["verts"])

    pred_geom = prediction["pred_geom_c"]
    pred_joints = canonicalize_mano21_joints(
        _squeeze_sequence(pred_geom["joints"], 4),
        _squeeze_sequence(pred_geom["verts"], 4),
    )
    pred_cam = _squeeze_sequence(prediction["pred_cam"], 3)
    old_transl = _squeeze_sequence(prediction["pred_mano_params_c"]["transl"], 3)
    bbox = _squeeze_sequence(sample["bbx_xys"], 3)
    length = min(pred_joints.shape[0], gt_joints.shape[0], bbox.shape[0])
    pred_joints = pred_joints[:length]
    gt_joints = gt_joints[:length]
    pred_cam = pred_cam[:length]
    old_transl = old_transl[:length]
    bbox = bbox[:length]

    gt_valid = valid_hand_mask(sample, bbox, length)
    bbox_mask_value = sample.get("mask", {}).get("has_bbx_mask")
    bbox_valid = (
        to_tensor(bbox_mask_value, dtype=torch.bool).detach().cpu()[:length]
        if bbox_mask_value is not None
        else torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    )
    pred_finite = torch.isfinite(pred_joints).flatten(-2).all(dim=-1)
    valid = gt_valid & bbox_valid & pred_finite
    gt_transl = _squeeze_sequence(sample["mano_params_c"]["transl"], 3)[:length]

    rows: dict[str, Any] = {}
    for multiplier in multipliers:
        new_transl = compute_full_translation(
            pred_cam,
            bbox,
            to_tensor(sample["K_fullimg"]),
            multiplier,
        )
        shifted_joints = pred_joints + (new_transl - old_transl)[..., None, :]
        rows[f"{multiplier:g}"] = {
            "bbox_size_multiplier": float(multiplier),
            "valid_hand_frames": int(valid.sum().item()),
            "mpjpe_abs_mm": masked_mean_l2_mm(shifted_joints, gt_joints, valid),
            "mpjpe_root_relative_mm": masked_mean_l2_mm(
                root_relative(shifted_joints),
                root_relative(gt_joints),
                valid,
            ),
            "pred_transl_l2_mm": masked_mean_l2_mm(new_transl, gt_transl, valid),
        }
    return rows


def weighted_metric(rows: list[dict[str, Any]], key: str) -> float | None:
    pairs = [
        (row.get(key), int(row.get("valid_hand_frames", 0)))
        for row in rows
        if row.get(key) is not None and int(row.get("valid_hand_frames", 0)) > 0
    ]
    denominator = sum(weight for _, weight in pairs)
    if denominator == 0:
        return None
    return sum(float(value) * weight for value, weight in pairs) / denominator


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_cases(run_root: Path) -> list[tuple[str, str, Path]]:
    cases = []
    for prediction_path in sorted(run_root.glob("*/*/seq_*/predictions/ours_detector/predict_output.pt")):
        seq_dir = prediction_path.parents[2]
        split_dir = seq_dir.parent
        dataset_dir = split_dir.parent
        cases.append((dataset_dir.name, split_dir.name, seq_dir))
    if not cases:
        raise FileNotFoundError(f"No Ours detector predictions under {run_root}")
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recompute Ours camera translation with scaled detector bbox sizes."
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--multipliers", type=float, nargs="+", default=(0.75, 1.0))
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.run_root.is_dir():
        raise FileNotFoundError(args.run_root)
    multipliers = [float(value) for value in args.multipliers]
    if not multipliers or any(value <= 0 for value in multipliers):
        raise ValueError(f"Multipliers must be positive, got {multipliers}")

    cases = discover_cases(args.run_root.resolve())
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    per_sequence = []
    for index, (dataset, split, seq_dir) in enumerate(cases, start=1):
        input_dir = seq_dir / "predictions/ours_detector"
        sample = torch.load(input_dir / "sample.pt", map_location="cpu", weights_only=False)
        prediction = torch.load(input_dir / "predict_output.pt", map_location="cpu", weights_only=False)
        metrics = sequence_metrics(sample, prediction, endecoder, multipliers)
        gtbox_path = seq_dir / "metrics/ours_gtbox.json"
        gtbox = load_json(gtbox_path) if gtbox_path.is_file() else None
        row = {
            "dataset": dataset,
            "split": split,
            "seq": seq_dir.name.removeprefix("seq_"),
            "metrics": metrics,
            "gtbox": (
                {
                    "valid_hand_frames": int(gtbox.get("valid_hand_frames", 0)),
                    "mpjpe_abs_mm": gtbox.get("mpjpe_abs_mm"),
                    "mpjpe_root_relative_mm": gtbox.get("mpjpe_root_relative_mm"),
                }
                if gtbox is not None
                else None
            ),
        }
        per_sequence.append(row)
        print(f"[{index}/{len(cases)}] {dataset}/{split}/seq_{row['seq']}", flush=True)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in per_sequence:
        grouped.setdefault((row["dataset"], row["split"]), []).append(row)

    aggregate = {}
    for (dataset, split), rows in grouped.items():
        label = f"{dataset}/{split}"
        scale_rows = {}
        for multiplier in multipliers:
            key = f"{multiplier:g}"
            values = [row["metrics"][key] for row in rows]
            scale_rows[key] = {
                "bbox_size_multiplier": multiplier,
                "num_sequences": len(rows),
                "valid_hand_frames": sum(int(value["valid_hand_frames"]) for value in values),
                "mpjpe_abs_mm": weighted_metric(values, "mpjpe_abs_mm"),
                "mpjpe_root_relative_mm": weighted_metric(values, "mpjpe_root_relative_mm"),
                "pred_transl_l2_mm": weighted_metric(values, "pred_transl_l2_mm"),
            }
        gtbox_values = [row["gtbox"] for row in rows if row["gtbox"] is not None]
        aggregate[label] = {
            "scales": scale_rows,
            "gtbox": (
                {
                    "num_sequences": len(gtbox_values),
                    "valid_hand_frames": sum(int(value["valid_hand_frames"]) for value in gtbox_values),
                    "mpjpe_abs_mm": weighted_metric(gtbox_values, "mpjpe_abs_mm"),
                    "mpjpe_root_relative_mm": weighted_metric(gtbox_values, "mpjpe_root_relative_mm"),
                }
                if gtbox_values
                else None
            ),
        }

    payload = {
        "run_root": str(args.run_root.resolve()),
        "multipliers": multipliers,
        "aggregate": aggregate,
        "per_sequence": per_sequence,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("dataset/split        current(1.0)   resized(0.75)  GTBox", flush=True)
    print("-------------------  -------------  -------------  -------------", flush=True)
    for label, summary in aggregate.items():
        current = summary["scales"].get("1", {}).get("mpjpe_abs_mm")
        resized = summary["scales"].get("0.75", {}).get("mpjpe_abs_mm")
        gtbox = (summary["gtbox"] or {}).get("mpjpe_abs_mm")
        values = ["—" if value is None else f"{float(value):.3f} mm" for value in (current, resized, gtbox)]
        print(f"{label:<19}  {values[0]:>13}  {values[1]:>13}  {values[2]:>13}", flush=True)
    print(f"metrics: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
