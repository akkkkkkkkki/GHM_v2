from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import normalize_sample_inplace  # noqa: E402
from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.cam_metrics import (  # noqa: E402
    CAM_METRIC_KEYS,
    has_current_cam_metric_schema,
    resolve_eval_fps,
)
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    diagnose,
    gt_geometry_schema,
    has_current_global_metric_schema,
    load_pt,
)


COORDINATE_JOINT_METRIC_KEYS = tuple(
    f"{coordinate}_{suffix}"
    for coordinate in ("camera", "c0")
    for suffix in (
        "mpjpe_abs_mm",
        "mpjpe_root_relative_mm",
        "pa_mpjpe_mm",
        "w_mpjpe_mm",
        "wa_mpjpe_mm",
        "accel_error_mps2",
        "rte_percent",
        "pa_joint_auc_0_50",
    )
)
COORDINATE_WEIGHT_KEYS = tuple(
    f"{coordinate}_{suffix}"
    for coordinate in ("camera", "c0")
    for suffix in (
        "valid_accel_triplets",
        "valid_rte_frames",
        "w_valid_hand_frames",
        "wa_valid_hand_frames",
    )
)

METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    *CAM_METRIC_KEYS,
    *COORDINATE_JOINT_METRIC_KEYS,
)
JOINT_ONLY_METRIC_KEYS = (
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    *CAM_METRIC_KEYS,
    *COORDINATE_JOINT_METRIC_KEYS,
)
HIGHER_IS_BETTER = frozenset({"pa_joint_auc_0_50"})


def load_overlay(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with h5py.File(path, "r") as handle:
        bbox = torch.from_numpy(handle["bbx_xys"][...]).float()
        mask = torch.from_numpy(handle["mask/has_bbx_mask"][...]).bool()
    return bbox, mask


def files_current(
    outputs: tuple[Path, ...],
    sources: tuple[Path, ...],
    force: bool = False,
) -> bool:
    if force or not all(path.is_file() for path in (*outputs, *sources)):
        return False
    newest_source = max(path.stat().st_mtime_ns for path in sources)
    return all(path.stat().st_mtime_ns >= newest_source for path in outputs)


def prepared_sample_outputs(out_dir: Path) -> tuple[Path, ...]:
    predictions_dir = out_dir.parent / "predictions"
    return (
        out_dir / "detector" / "sample.pt",
        out_dir / "gt" / "sample.pt",
        predictions_dir / "hamer_detector" / "sample.pt",
        predictions_dir / "hamer_detector" / "predict_output.pt",
        predictions_dir / "hamer_gt" / "sample.pt",
        predictions_dir / "hamer_gt" / "predict_output.pt",
    )


def hamer_kp2d_from_frontend(
    sample: dict[str, Any],
    frontend: dict[str, Any],
    length: int,
) -> torch.Tensor:
    """Project cached HaMeR camera-space joints to full-image pixel coordinates."""

    prediction = frontend.get("prediction", {})
    geometry = prediction.get("pred_geom_c", {})
    if "joints" not in geometry:
        raise KeyError("HaMeR frontend has no prediction.pred_geom_c.joints")
    joints = torch.as_tensor(geometry["joints"]).float()[:length]
    if joints.ndim != 4 or tuple(joints.shape[1:3]) != (2, 21):
        raise ValueError(
            "Expected HaMeR joints shape (L, 2, 21, 3), got "
            f"{tuple(joints.shape)}"
        )

    intrinsics = torch.as_tensor(sample["K_fullimg"]).float()
    if intrinsics.ndim == 2:
        intrinsics = intrinsics[None].expand(length, -1, -1)
    elif intrinsics.ndim == 3:
        intrinsics = intrinsics[:length]
    else:
        raise ValueError(
            f"Expected K_fullimg shape (3, 3) or (L, 3, 3), got {tuple(intrinsics.shape)}"
        )
    if tuple(intrinsics.shape) != (length, 3, 3):
        raise ValueError(
            f"Expected {length} camera intrinsics matrices, got {tuple(intrinsics.shape)}"
        )

    homogeneous = torch.einsum("lij,lhkj->lhki", intrinsics, joints)
    depth = homogeneous[..., 2]
    xy = homogeneous[..., :2] / depth[..., None]

    prediction_mask = frontend.get(
        "prediction_mask", frontend.get("has_f_imgseq_mask")
    )
    if prediction_mask is None:
        raise KeyError("HaMeR frontend has no prediction/feature validity mask")
    prediction_mask = torch.as_tensor(prediction_mask).bool()[:length]
    if tuple(prediction_mask.shape) != (length, 2):
        raise ValueError(
            f"Expected HaMeR validity mask shape ({length}, 2), got "
            f"{tuple(prediction_mask.shape)}"
        )

    visible = (
        prediction_mask[..., None]
        & torch.isfinite(joints).all(dim=-1)
        & torch.isfinite(xy).all(dim=-1)
        & (depth > 1e-6)
    )
    xy = torch.where(visible[..., None], xy, torch.zeros_like(xy))
    return torch.cat((xy, visible.to(xy.dtype)[..., None]), dim=-1)


def prepare_samples(
    base_sample_path: Path,
    detector_overlay: Path,
    detector_frontend: Path,
    ours_gt_frontend: Path,
    out_dir: Path,
    hamer_base_h5: Path | None = None,
    hamer_gt_frontend: Path | None = None,
    ours_kp2d_source: str = "package",
    force: bool = False,
) -> None:
    if ours_kp2d_source not in {"package", "hamer", "hamer_native"}:
        raise ValueError(
            "ours_kp2d_source must be 'package', 'hamer' or 'hamer_native', got "
            f"{ours_kp2d_source!r}"
        )
    hamer_base_h5 = hamer_base_h5 or base_sample_path
    hamer_gt_frontend = hamer_gt_frontend or ours_gt_frontend
    sources = (
        base_sample_path,
        hamer_base_h5,
        detector_overlay,
        detector_frontend,
        ours_gt_frontend,
        hamer_gt_frontend,
    )
    if files_current(prepared_sample_outputs(out_dir), sources, force):
        try:
            cached = load_pt(out_dir / "detector" / "sample.pt")
            cached_source = cached.get("ours_kp2d_source", "package")
        except (OSError, RuntimeError, TypeError, ValueError):
            cached_source = None
        if cached_source == ours_kp2d_source:
            print(f"[shared-samples] reuse {out_dir}", flush=True)
            return

    base = load_pt(base_sample_path)
    hamer_base = (
        base if hamer_base_h5 == base_sample_path else load_eval_sample(hamer_base_h5)
    )
    normalize_sample_inplace(base)
    normalize_sample_inplace(hamer_base)
    detector_bbox, detector_mask = load_overlay(detector_overlay)
    detector = load_pt(detector_frontend)
    ours_gt = load_pt(ours_gt_frontend)
    hamer_gt = load_pt(hamer_gt_frontend)
    length = int(base["length"])
    if int(hamer_base["length"]) != length:
        raise ValueError(
            f"Ours/HaMeR GT length mismatch: {length} vs {hamer_base['length']}"
        )
    expected_bbox_shape = tuple(base["bbx_xys"].shape)
    if detector_bbox.shape != expected_bbox_shape:
        raise ValueError(
            f"Detector/base bbox mismatch: {tuple(detector_bbox.shape)} "
            f"vs {expected_bbox_shape}"
        )

    def frontend_sample(
        sample_base: dict[str, Any],
        bbox: torch.Tensor,
        bbox_mask: torch.Tensor,
        frontend: dict[str, Any],
    ) -> dict[str, Any]:
        sample = dict(sample_base)
        sample["mask"] = dict(sample_base.get("mask", {}))
        sample["bbx_xys"] = bbox
        sample["f_imgseq"] = frontend["f_imgseq"][:length].float()
        sample["mask"]["has_bbx_mask"] = bbox_mask
        sample["mask"]["has_f_imgseq_mask"] = frontend["has_f_imgseq_mask"][
            :length
        ].bool()
        return sample

    ours_gt_bbox = torch.as_tensor(base["bbx_xys"]).float()
    ours_gt_mask = torch.isfinite(ours_gt_bbox).all(dim=-1) & (ours_gt_bbox[..., 2] > 0)
    hamer_gt_bbox = torch.as_tensor(hamer_base["bbx_xys"]).float()
    hamer_gt_mask = torch.isfinite(hamer_gt_bbox).all(dim=-1) & (
        hamer_gt_bbox[..., 2] > 0
    )
    ours_detector_sample = frontend_sample(base, detector_bbox, detector_mask, detector)
    ours_gt_sample = frontend_sample(base, ours_gt_bbox, ours_gt_mask, ours_gt)
    hamer_detector_sample = frontend_sample(
        hamer_base, detector_bbox, detector_mask, detector
    )
    hamer_gt_sample = frontend_sample(
        hamer_base, hamer_gt_bbox, hamer_gt_mask, hamer_gt
    )

    for sample, frontend, frontend_path in (
        (ours_detector_sample, detector, detector_frontend),
        (ours_gt_sample, ours_gt, ours_gt_frontend),
    ):
        sample["ours_kp2d_source"] = ours_kp2d_source
        if ours_kp2d_source == "hamer":
            sample["kp2d"] = hamer_kp2d_from_frontend(sample, frontend, length)
        elif ours_kp2d_source == "hamer_native":
            from script.eval_metrics.hamer_native_kp2d import native_kp2d

            sample["cond_kp2d"] = native_kp2d(sample, frontend, frontend_path, length)
            sample["kp2d_coordinate_space"] = "full_image_pixels"

    for name, sample in (("detector", ours_detector_sample), ("gt", ours_gt_sample)):
        target = out_dir / name
        target.mkdir(parents=True, exist_ok=True)
        torch.save(sample, target / "sample.pt")

    for name, frontend, sample in (
        ("hamer_detector", detector, hamer_detector_sample),
        ("hamer_gt", hamer_gt, hamer_gt_sample),
    ):
        target = out_dir.parent / "predictions" / name
        target.mkdir(parents=True, exist_ok=True)
        torch.save(sample, target / "sample.pt")
        torch.save(frontend["prediction"], target / "predict_output.pt")


def build_oracle_infill(
    detector_data_dir: Path,
    gt_sample_path: Path,
    out_all: Path,
    out_missed: Path,
    mano_assets_root: str,
    device_name: str,
    force: bool = False,
    endecoder: MANOEnDecoder | None = None,
) -> None:
    sources = (
        detector_data_dir / "sample.pt",
        detector_data_dir / "predict_output.pt",
        gt_sample_path,
    )
    outputs = (
        out_all / "sample.pt",
        out_all / "predict_output.pt",
        out_missed / "sample.pt",
        out_missed / "predict_output.pt",
    )
    if files_current(outputs, sources, force):
        print(f"[oracle-infill] reuse {out_all.parent}", flush=True)
        return

    prediction = load_pt(detector_data_dir / "predict_output.pt")
    detector_sample = load_pt(detector_data_dir / "sample.pt")
    gt_sample = load_pt(gt_sample_path)
    pred_cam = torch.as_tensor(prediction["pred_cam"]).float()
    if pred_cam.ndim == 4 and pred_cam.shape[0] == 1:
        pred_cam = pred_cam[0]
    det_bbox = torch.as_tensor(detector_sample["bbx_xys"]).float()
    gt_bbox = torch.as_tensor(gt_sample["bbx_xys"]).float()
    det_mask = torch.as_tensor(detector_sample["mask"]["has_bbx_mask"]).bool()
    hybrid_bbox = torch.where(det_mask[..., None], det_bbox, gt_bbox)
    K = torch.as_tensor(gt_sample["K_fullimg"]).float()
    if K.ndim not in (2, 3):
        raise ValueError(f"Unexpected unbatched K_fullimg shape: {tuple(K.shape)}")
    K_batch = K.unsqueeze(0)
    device = torch.device(
        device_name
        if device_name != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if endecoder is None:
        endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device).eval()
    with torch.no_grad():
        transl = endecoder.compute_transl_full_cam(
            pred_cam.unsqueeze(0).to(device),
            hybrid_bbox.unsqueeze(0).to(device),
            K_batch.to(device),
        )
        params = {
            key: torch.as_tensor(value).unsqueeze(0).to(device)
            for key, value in prediction["pred_mano_params_c"].items()
            if key in {"hand_pose", "betas", "global_orient"}
        }
        params["transl"] = transl
        geom = endecoder.mano_forward(**params)
    oracle_prediction = dict(prediction)
    oracle_prediction["pred_mano_params_c"] = {**params, "transl": transl}
    oracle_prediction["pred_geom_c"] = geom
    oracle_prediction = _cpu_squeeze(oracle_prediction)

    out_all.mkdir(parents=True, exist_ok=True)
    torch.save(gt_sample, out_all / "sample.pt")
    torch.save(oracle_prediction, out_all / "predict_output.pt")

    missed_sample = dict(gt_sample)
    missed_sample["mask"] = dict(gt_sample.get("mask", {}))
    gt_valid = torch.as_tensor(missed_sample["mask"]["hand_valid_mask"]).bool()
    missed_sample["mask"]["hand_valid_mask"] = gt_valid & ~det_mask
    out_missed.mkdir(parents=True, exist_ok=True)
    torch.save(missed_sample, out_missed / "sample.pt")
    torch.save(oracle_prediction, out_missed / "predict_output.pt")


def _cpu_squeeze(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value[0] if value.ndim and value.shape[0] == 1 else value
    if isinstance(value, dict):
        return {key: _cpu_squeeze(item) for key, item in value.items()}
    return value


def reusable_metrics(
    data_dir: Path,
    out_json: Path,
    dataset: str,
    protocol_mask: str,
) -> dict[str, Any] | None:
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    if not files_current((out_json,), (sample_path, prediction_path)):
        return None
    try:
        metrics = json.loads(out_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(metrics, dict):
        return None
    try:
        cached_sample = Path(str(metrics.get("sample", ""))).resolve()
        cached_prediction = Path(str(metrics.get("prediction", ""))).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if (
        cached_sample != sample_path.resolve()
        or cached_prediction != prediction_path.resolve()
    ):
        return None
    if (
        metrics.get("protocol_mask") != protocol_mask
        or metrics.get("eval_dataset") != dataset
    ):
        return None
    sample = load_pt(sample_path)
    if metrics.get("gt_geometry_schema") != gt_geometry_schema(sample, dataset):
        return None
    _, expected_fps, _ = resolve_eval_fps(dataset, None, sample_path)
    if not has_current_cam_metric_schema(metrics, expected_fps):
        return None
    if not has_current_global_metric_schema(metrics):
        return None
    if any(key not in metrics for key in METRIC_KEYS):
        return None
    return metrics


def evaluate_prediction(
    data_dir: Path,
    out_json: Path,
    dataset: str,
    device: str,
    mano_assets_root: str,
    protocol_mask: str,
    force: bool = False,
) -> dict[str, Any]:
    if not force:
        cached = reusable_metrics(data_dir, out_json, dataset, protocol_mask)
        if cached is not None:
            return cached

    metrics = diagnose(
        argparse.Namespace(
            data_dir=data_dir,
            sample=None,
            prediction=None,
            out_json=None,
            device=device,
            mano_assets_root=mano_assets_root,
            dataset=dataset,
            fps=None,
            eval_world=True,
        )
    )
    sample = load_pt(data_dir / "sample.pt")
    prediction = load_pt(data_dir / "predict_output.pt")
    hand_valid = torch.as_tensor(
        sample.get("mask", {}).get("hand_valid_mask"), dtype=torch.bool
    )
    bbox = torch.as_tensor(sample["bbx_xys"]).float()
    bbox_valid = torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    eval_mask = hand_valid & bbox_valid
    pred_geom = prediction.get("pred_geom_c", {})
    pred_joints = torch.as_tensor(pred_geom["joints"]).float()
    pred_verts = torch.as_tensor(pred_geom["verts"]).float()
    if pred_joints.ndim == 5 and pred_joints.shape[0] == 1:
        pred_joints = pred_joints[0]
    if pred_verts.ndim == 5 and pred_verts.shape[0] == 1:
        pred_verts = pred_verts[0]
    pred_finite = torch.isfinite(pred_joints).flatten(-2).all(dim=-1) & torch.isfinite(
        pred_verts
    ).flatten(-2).all(dim=-1)
    predicted_valid = eval_mask & pred_finite
    metrics["gt_valid_hand_frames"] = int(hand_valid.sum().item())
    metrics["protocol_valid_hand_frames"] = int(eval_mask.sum().item())
    metrics["valid_hand_frames"] = int(predicted_valid.sum().item())
    metrics["detector_coverage"] = float(
        eval_mask.sum().item() / max(int(hand_valid.sum().item()), 1)
    )
    metrics["prediction_coverage"] = float(
        predicted_valid.sum().item() / max(int(eval_mask.sum().item()), 1)
    )
    metrics["protocol_mask"] = protocol_mask
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def weighted_average(
    rows: list[dict[str, Any]],
    metric_keys: tuple[str, ...] = METRIC_KEYS,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in metric_keys:
        coordinate_prefix = (
            "camera" if key.startswith("camera_") else "c0" if key.startswith("c0_") else None
        )
        base_key = key[len(coordinate_prefix) + 1 :] if coordinate_prefix else key
        if base_key in ("cam_accel_error_mps2", "accel_error_mps2"):
            weight_suffix = "valid_accel_triplets"
        elif base_key in ("cam_rte_percent", "rte_percent"):
            weight_suffix = "valid_rte_frames"
        elif base_key == "w_mpjpe_mm":
            weight_suffix = "w_valid_hand_frames"
        elif base_key == "wa_mpjpe_mm":
            weight_suffix = "wa_valid_hand_frames"
        else:
            weight_suffix = "valid_hand_frames"
        weight_key = (
            f"{coordinate_prefix}_{weight_suffix}"
            if coordinate_prefix and weight_suffix != "valid_hand_frames"
            else weight_suffix
        )
        pairs = [(row.get(key), int(row.get(weight_key, 0) or 0)) for row in rows]
        denominator = sum(
            weight for value, weight in pairs if value is not None and weight > 0
        )
        result[key] = (
            sum(
                float(value) * weight
                for value, weight in pairs
                if value is not None and weight > 0
            )
            / denominator
            if denominator
            else None
        )
    for key in (
        "valid_hand_frames",
        "valid_accel_triplets",
        "valid_rte_frames",
        "w_valid_hand_frames",
        "wa_valid_hand_frames",
        "gt_valid_hand_frames",
        *COORDINATE_WEIGHT_KEYS,
    ):
        result[key] = sum(int(row.get(key, 0) or 0) for row in rows)
    protocol_total = sum(
        int(row.get("protocol_valid_hand_frames", row.get("valid_hand_frames", 0)) or 0)
        for row in rows
    )
    gt_total = int(result["gt_valid_hand_frames"])
    result["protocol_valid_hand_frames"] = protocol_total
    result["detector_coverage"] = protocol_total / max(gt_total, 1)
    result["prediction_coverage"] = int(result["valid_hand_frames"]) / max(
        protocol_total, 1
    )
    return result


def write_report(
    method: str,
    dataset: str,
    split: str,
    rows: list[dict[str, Any]],
    seqs: list[str],
    out: Path,
    protocol_mask: str,
    gt_reference_root: Path | None = None,
) -> None:
    metric_keys = JOINT_ONLY_METRIC_KEYS if dataset == "egodex" else METRIC_KEYS
    geometry_schemas = {
        str(row["gt_geometry_schema"])
        for row in rows
        if row.get("gt_geometry_schema") is not None
    }
    if len(geometry_schemas) != 1:
        raise ValueError(
            f"Expected one GT geometry schema for {dataset}/{split}, got "
            f"{sorted(geometry_schemas)}"
        )
    payload = {
        "kind": "shared-detector-protocol",
        "method": method,
        "dataset": dataset,
        "split": split,
        "seqs": seqs,
        "protocol_mask": protocol_mask,
        "gt_geometry_schema": next(iter(geometry_schemas)),
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "world_metric_coordinate_frame": PSEUDO_WORLD_COORDINATE_FRAME,
        "world_alignment_transform": "Sim(3)",
        "w_alignment_reference": "first_two_valid_frames_independently_per_hand",
        "wa_alignment_reference": "all_valid_frames_independently_per_hand",
        "metric_keys": list(metric_keys),
        "aggregate": weighted_average(rows, metric_keys),
        "per_seq": rows,
    }
    if gt_reference_root is not None:
        payload["gt_reference_root"] = str(gt_reference_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Utilities for the shared-detector evaluation protocol."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare-samples")
    prepare.add_argument("--base-sample", type=Path, required=True)
    prepare.add_argument("--detector-overlay", type=Path, required=True)
    prepare.add_argument("--detector-frontend", type=Path, required=True)
    prepare.add_argument("--gt-frontend", type=Path, required=True)
    prepare.add_argument("--out-dir", type=Path, required=True)
    oracle = sub.add_parser("oracle-infill")
    oracle.add_argument("--detector-data-dir", type=Path, required=True)
    oracle.add_argument("--gt-sample", type=Path, required=True)
    oracle.add_argument("--out-all", type=Path, required=True)
    oracle.add_argument("--out-missed", type=Path, required=True)
    oracle.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    oracle.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "prepare-samples":
        prepare_samples(
            args.base_sample,
            args.detector_overlay,
            args.detector_frontend,
            args.gt_frontend,
            args.out_dir,
        )
    else:
        build_oracle_infill(
            args.detector_data_dir,
            args.gt_sample,
            args.out_all,
            args.out_missed,
            args.mano_assets_root,
            args.device,
        )


if __name__ == "__main__":
    main()
