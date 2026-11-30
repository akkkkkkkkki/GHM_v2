from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import compose_config, instantiate_model  # noqa: E402
from script.eval_metrics.direct_regression import resolve_device, run_one  # noqa: E402
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402
from script.eval_metrics.shared_detector_protocol import (  # noqa: E402
    JOINT_ONLY_METRIC_KEYS,
    METRIC_KEYS,
    evaluate_prediction,
    weighted_average,
)
from script.eval_metrics.shared_hamer_frontend import (  # noqa: E402
    DEFAULT_HAMER_CKPT,
    DEFAULT_HAMER_ROOT,
    load_model as load_hamer_model,
    run_stream,
)


DEFAULT_BASE_RUN = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/"
    "shared_detector_eval/eval_out/shared_detector_runs/"
    "cam0_rel_c0_vel_mix_120_6_hamer_gtaug50_yolo50_pred_cam_direct_"
    "20260726_162539__epoch59_ego_rand12_seed20260626__shared_detector"
)
DEFAULT_FRONTEND_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/"
    "shared_detector_eval/eval_out/shared_detector_frontend/shared_hawor_yolo_v1"
)
DEFAULT_CKPT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/outputs/runs/"
    "cam0_rel_c0_vel_mix_120_6_hamer_gtaug50_yolo50_pred_cam_direct_"
    "20260726_162539/checkpoints/epoch59-val_loss_total569.6678.ckpt"
)
DEFAULT_WORK_ROOT = ROOT_DIR / "outputs/bbox_hamer_scale_epoch59"


@dataclass(frozen=True)
class Case:
    dataset: str
    split: str
    seq: str
    base_input_dir: Path
    base_prediction_dir: Path
    source_h5: Path
    frame_cache_dir: Path | None

    @property
    def label(self) -> str:
        return f"{self.dataset}/{self.split}/seq_{self.seq}"


def scale_tag(value: float) -> str:
    return f"x{value:.8g}".replace("-", "m").replace(".", "p")


def sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "model"


def load_pt(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_sha256(value: Any) -> str:
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def scale_detector_sample(
    sample: dict[str, Any],
    multiplier: float,
) -> dict[str, Any]:
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError(f"bbox multiplier must be finite and positive, got {multiplier}")

    result = dict(sample)
    result["mask"] = dict(sample.get("mask", {}))
    bbox = torch.as_tensor(sample["bbx_xys"]).detach().cpu().float().clone()
    mask_value = result["mask"].get("has_bbx_mask")
    bbox_mask = (
        torch.as_tensor(mask_value).detach().cpu().bool().clone()
        if mask_value is not None
        else torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    )
    valid = bbox_mask & torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    bbox[..., 2] = torch.where(valid, bbox[..., 2] * float(multiplier), bbox[..., 2])
    result["bbx_xys"] = bbox
    result["mask"]["has_bbx_mask"] = bbox_mask
    return result


def make_hamer_sample(
    source_h5: Path,
    scaled_sample: dict[str, Any],
) -> dict[str, Any]:
    sample = load_eval_sample(source_h5)
    sample["bbx_xys"] = torch.as_tensor(scaled_sample["bbx_xys"]).float()
    sample["mask"] = dict(sample.get("mask", {}))
    sample["mask"]["has_bbx_mask"] = torch.as_tensor(
        scaled_sample["mask"]["has_bbx_mask"]
    ).bool()
    return sample


def merge_hamer_features(
    scaled_sample: dict[str, Any],
    hamer_payload: dict[str, Any],
) -> dict[str, Any]:
    result = dict(scaled_sample)
    result["mask"] = dict(scaled_sample.get("mask", {}))

    expected_bbox_mask = torch.as_tensor(
        scaled_sample["mask"]["has_bbx_mask"]
    ).detach().cpu().bool()
    expected_feature_mask_value = scaled_sample["mask"].get("has_f_imgseq_mask")
    expected_feature_mask = (
        torch.as_tensor(expected_feature_mask_value).detach().cpu().bool()
        if expected_feature_mask_value is not None
        else expected_bbox_mask
    )
    actual_bbox_mask = torch.as_tensor(
        hamer_payload["has_bbx_mask"]
    ).detach().cpu().bool()
    actual_feature_mask = torch.as_tensor(
        hamer_payload["has_f_imgseq_mask"]
    ).detach().cpu().bool()

    if not torch.equal(actual_bbox_mask, expected_bbox_mask):
        raise RuntimeError("HaMeR bbox mask changed during the scale ablation")
    if not torch.equal(actual_feature_mask, expected_feature_mask):
        dropped = int((expected_feature_mask & ~actual_feature_mask).sum().item())
        added = int((actual_feature_mask & ~expected_feature_mask).sum().item())
        raise RuntimeError(
            "HaMeR feature mask differs from the baseline detector stream "
            f"(dropped={dropped}, added={added}); refusing an unmatched comparison"
        )

    features = torch.as_tensor(hamer_payload["f_imgseq"]).detach().cpu().float()
    baseline_features = torch.as_tensor(scaled_sample["f_imgseq"])
    if features.shape != baseline_features.shape:
        raise ValueError(
            f"HaMeR feature shape mismatch: {tuple(features.shape)} vs "
            f"{tuple(baseline_features.shape)}"
        )
    result["f_imgseq"] = features
    result["mask"]["has_bbx_mask"] = expected_bbox_mask
    result["mask"]["has_f_imgseq_mask"] = actual_feature_mask
    return result


def parse_dataset_specs(values: list[str] | None) -> set[tuple[str, str]] | None:
    if not values:
        return None
    specs: set[tuple[str, str]] = set()
    for value in values:
        parts = value.strip("/").split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"Expected DATASET/SPLIT, got {value!r}")
        specs.add((parts[0], parts[1]))
    return specs


def discover_cases(
    base_run: Path,
    frontend_root: Path,
    dataset_specs: set[tuple[str, str]] | None,
    seq_filter: set[str] | None,
) -> list[Case]:
    cases: list[Case] = []
    pattern = "*/*/seq_*/inputs/detector/sample.pt"
    for sample_path in sorted(base_run.glob(pattern)):
        seq_dir = sample_path.parents[2]
        split_dir = seq_dir.parent
        dataset_dir = split_dir.parent
        dataset, split = dataset_dir.name, split_dir.name
        seq = seq_dir.name.removeprefix("seq_")
        if dataset_specs is not None and (dataset, split) not in dataset_specs:
            continue
        if seq_filter is not None and seq not in seq_filter:
            continue

        frontend_dir = frontend_root / dataset / split / f"seq_{seq}"
        frontend_meta = frontend_dir / "hamer_detector.json"
        if not frontend_meta.is_file():
            raise FileNotFoundError(frontend_meta)
        metadata = json.loads(frontend_meta.read_text(encoding="utf-8"))
        source_h5 = Path(metadata["source_h5"]).expanduser().resolve()
        if not source_h5.is_file():
            raise FileNotFoundError(source_h5)
        base_prediction_dir = seq_dir / "predictions/ours_detector"
        if not (base_prediction_dir / "predict_output.pt").is_file():
            raise FileNotFoundError(base_prediction_dir / "predict_output.pt")
        frame_cache_dir = (
            frontend_root / dataset / split / "egodex_frames" / f"seq_{seq}"
            if dataset == "egodex"
            else None
        )
        cases.append(
            Case(
                dataset=dataset,
                split=split,
                seq=seq,
                base_input_dir=sample_path.parent,
                base_prediction_dir=base_prediction_dir,
                source_h5=source_h5,
                frame_cache_dir=frame_cache_dir,
            )
        )
    if not cases:
        raise FileNotFoundError(
            f"No matching detector samples under {base_run} for {dataset_specs}"
        )
    return cases


def case_root(work_root: Path, multiplier: float, case: Case) -> Path:
    return (
        work_root
        / scale_tag(multiplier)
        / case.dataset
        / case.split
        / f"seq_{case.seq}"
    )


def input_identity(
    case: Case,
    multiplier: float,
    base_sample: dict[str, Any],
    hamer_checkpoint: Path,
    hamer_rescale_factor: float,
) -> dict[str, Any]:
    return {
        "protocol": "detector_bbox_and_hamer_crop_bound_v1",
        "case": case.label,
        "bbox_size_multiplier": float(multiplier),
        "bbox_center_transform": "identity",
        "hamer_rescale_factor": float(hamer_rescale_factor),
        "base_sample": file_identity(case.base_input_dir / "sample.pt"),
        "base_bbox_sha256": tensor_sha256(base_sample["bbx_xys"]),
        "base_bbox_mask_sha256": tensor_sha256(
            base_sample["mask"]["has_bbx_mask"]
        ),
        "source_h5": file_identity(case.source_h5),
        "hamer_checkpoint": file_identity(hamer_checkpoint),
    }


def cache_matches(path: Path, expected: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return value == expected


def ensure_deprecation_compat() -> None:
    try:
        __import__("deprecation")
        return
    except ModuleNotFoundError:
        pass

    module = types.ModuleType("deprecation")

    def deprecated(*decorator_args: Any, **_decorator_kwargs: Any):
        if (
            len(decorator_args) == 1
            and callable(decorator_args[0])
            and not _decorator_kwargs
        ):
            return decorator_args[0]

        def decorate(value: Any) -> Any:
            return value

        return decorate

    module.deprecated = deprecated  # type: ignore[attr-defined]
    sys.modules["deprecation"] = module


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def prepare_scaled_inputs(
    args: argparse.Namespace,
    cases: list[Case],
    multipliers: list[float],
    device: torch.device,
) -> None:
    jobs: list[
        tuple[Case, float, dict[str, Any], dict[str, Any], Path, Path, Path]
    ] = []
    for multiplier in multipliers:
        if math.isclose(multiplier, 1.0) and args.reuse_base_scale_one:
            continue
        for case in cases:
            root = case_root(args.work_root, multiplier, case)
            frontend_path = root / "frontend/hamer_detector.pt"
            frontend_manifest = root / "frontend/manifest.json"
            input_path = root / "input/sample.pt"
            base_sample = load_pt(case.base_input_dir / "sample.pt")
            scaled_sample = scale_detector_sample(base_sample, multiplier)
            identity = input_identity(
                case,
                multiplier,
                base_sample,
                args.hamer_checkpoint,
                args.hamer_rescale_factor,
            )
            if (
                not args.force_hamer
                and frontend_path.is_file()
                and input_path.is_file()
                and cache_matches(frontend_manifest, identity)
            ):
                print(f"[hamer-cache] reuse {case.label} {scale_tag(multiplier)}")
                continue
            jobs.append(
                (
                    case,
                    multiplier,
                    base_sample,
                    scaled_sample,
                    frontend_path,
                    frontend_manifest,
                    input_path,
                )
            )
    if not jobs:
        return

    # The pinned HaMeR/timm stack imports an older wandb release that still
    # references this NumPy 1.x alias. Keep the compatibility shim local to
    # this ablation process instead of changing the shared environment.
    if not hasattr(np, "float_"):
        np.float_ = np.float64  # type: ignore[attr-defined]
    if not hasattr(np, "complex_"):
        np.complex_ = np.complex128  # type: ignore[attr-defined]
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    hamer_args = argparse.Namespace(
        hamer_root=args.hamer_root,
        checkpoint=args.hamer_checkpoint,
    )
    hamer_model, hamer_cfg = load_hamer_model(hamer_args, device)
    try:
        for index, job in enumerate(jobs, start=1):
            (
                case,
                multiplier,
                base_sample,
                scaled_sample,
                frontend_path,
                frontend_manifest,
                input_path,
            ) = job
            print(
                f"[hamer {index}/{len(jobs)}] {case.label} "
                f"{scale_tag(multiplier)}",
                flush=True,
            )
            hamer_sample = make_hamer_sample(case.source_h5, scaled_sample)
            payload = run_stream(
                hamer_model,
                hamer_cfg,
                hamer_sample,
                args.image_root,
                device,
                args.hamer_batch_size,
                args.hamer_rescale_factor,
                frame_cache_dir=case.frame_cache_dir,
            )
            identity = input_identity(
                case,
                multiplier,
                base_sample,
                args.hamer_checkpoint,
                args.hamer_rescale_factor,
            )
            payload["ablation_identity"] = identity
            merged_sample = merge_hamer_features(scaled_sample, payload)
            frontend_path.parent.mkdir(parents=True, exist_ok=True)
            input_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, frontend_path)
            torch.save(merged_sample, input_path)
            save_json(frontend_manifest, identity)
    finally:
        del hamer_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def prediction_dir(
    args: argparse.Namespace,
    multiplier: float,
    case: Case,
) -> Path:
    return case_root(args.work_root, multiplier, case) / "predictions" / args.model_tag


def prediction_identity(
    args: argparse.Namespace,
    multiplier: float,
    case: Case,
    input_path: Path,
) -> dict[str, Any]:
    return {
        "protocol": "detector_bbox_and_hamer_crop_bound_v1",
        "case": case.label,
        "bbox_size_multiplier": float(multiplier),
        "input_sample": file_identity(input_path),
        "model_checkpoint": file_identity(args.ckpt),
    }


def run_scaled_model(
    args: argparse.Namespace,
    cases: list[Case],
    multipliers: list[float],
    device: torch.device,
) -> None:
    jobs: list[tuple[Case, float, Path, Path, dict[str, Any]]] = []
    for multiplier in multipliers:
        if math.isclose(multiplier, 1.0) and args.reuse_base_scale_one:
            continue
        for case in cases:
            input_dir = case_root(args.work_root, multiplier, case) / "input"
            input_path = input_dir / "sample.pt"
            if not input_path.is_file():
                raise FileNotFoundError(input_path)
            out_dir = prediction_dir(args, multiplier, case)
            manifest = out_dir / "ablation_manifest.json"
            identity = prediction_identity(
                args,
                multiplier,
                case,
                input_path,
            )
            if (
                not args.force_model
                and (out_dir / "predict_output.pt").is_file()
                and cache_matches(manifest, identity)
            ):
                print(f"[model-cache] reuse {case.label} {scale_tag(multiplier)}")
                continue
            jobs.append((case, multiplier, input_dir, out_dir, identity))
    if not jobs:
        return

    ensure_deprecation_compat()
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=args.ckpt,
        scene_local_repo_path=str(ROOT_DIR / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(
            ROOT_DIR / "checkpoint/dinov2_vitl14_pretrain.pth"
        ),
        text_local_pretrained_path=str(
            ROOT_DIR
            / "checkpoint/models--t5-3b/snapshots/"
            "bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
        text_cache_dir=str(ROOT_DIR / "checkpoint"),
        text_local_files_only=True,
    )
    model, _ = instantiate_model(compose_config(config_args), args.ckpt, device)
    try:
        for index, (case, multiplier, input_dir, out_dir, identity) in enumerate(
            jobs, start=1
        ):
            print(
                f"[model {index}/{len(jobs)}] {case.label} "
                f"{scale_tag(multiplier)}",
                flush=True,
            )
            run_one(model, input_dir, out_dir, device, None)
            save_json(out_dir / "ablation_manifest.json", identity)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate(
    args: argparse.Namespace,
    cases: list[Case],
    multipliers: list[float],
) -> dict[str, Any]:
    ensure_deprecation_compat()
    per_scale: dict[str, Any] = {}
    for multiplier in multipliers:
        tag = scale_tag(multiplier)
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
        rows: list[dict[str, Any]] = []
        for case in cases:
            if math.isclose(multiplier, 1.0) and args.reuse_base_scale_one:
                data_dir = case.base_prediction_dir
            else:
                data_dir = prediction_dir(args, multiplier, case)
            metric_path = (
                case_root(args.work_root, multiplier, case)
                / "metrics"
                / f"{args.model_tag}.json"
            )
            metrics = evaluate_prediction(
                data_dir,
                metric_path,
                case.dataset,
                args.device,
                args.mano_assets_root,
                "detected",
            )
            metrics = dict(metrics)
            metrics.update(
                {
                    "dataset": case.dataset,
                    "split": case.split,
                    "seq": case.seq,
                }
            )
            rows.append(metrics)
            grouped.setdefault((case.dataset, case.split), []).append(metrics)

        datasets: dict[str, Any] = {}
        for (dataset, split), dataset_rows in grouped.items():
            metric_keys = JOINT_ONLY_METRIC_KEYS if dataset == "egodex" else METRIC_KEYS
            datasets[f"{dataset}/{split}"] = weighted_average(
                dataset_rows,
                metric_keys,
            )
        metric_keys = (
            JOINT_ONLY_METRIC_KEYS
            if all(case.dataset == "egodex" for case in cases)
            else METRIC_KEYS
        )
        aggregate_rows = [
            row for row in rows if row["dataset"] != "egodex"
        ] or rows
        per_scale[tag] = {
            "bbox_size_multiplier": float(multiplier),
            "datasets": datasets,
            "aggregate": weighted_average(aggregate_rows, metric_keys),
            "per_sequence": rows,
        }

    payload = {
        "kind": "detector-bbox-hamer-bound-scale-ablation",
        "protocol": {
            "bbox_center_transform": "identity",
            "bbox_size_transform": "base_detector_size * multiplier",
            "hamer_bbox": "the same scaled bbox",
            "hamer_rescale_factor": float(args.hamer_rescale_factor),
            "comparison_mask": "unchanged baseline detector and HaMeR feature masks",
            "scale_one_source": (
                "existing bound shared-detector run"
                if args.reuse_base_scale_one
                else "fresh bound rerun"
            ),
        },
        "base_run": str(args.base_run),
        "frontend_root": str(args.frontend_root),
        "model_checkpoint": str(args.ckpt),
        "model_tag": args.model_tag,
        "multipliers": multipliers,
        "num_cases": len(cases),
        "scales": per_scale,
    }
    save_json(args.report, payload)
    write_markdown(args.report.with_suffix(".md"), payload)
    return payload


def metric_text(value: Any) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Detector bbox + HaMeR bound scale ablation",
        "",
        "Each multiplier changes the detector square side, reruns HaMeR with the "
        "same scaled box, recomputes CliffCam, and reruns the model.",
        "",
        "| Scale | Dataset | Abs MPJPE (mm) | Root-rel MPJPE (mm) | Cam RTE (%) | Frames |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for scale in payload["scales"].values():
        for dataset, metrics in scale["datasets"].items():
            lines.append(
                f"| {scale['bbox_size_multiplier']:.3g} | {dataset} | "
                f"{metric_text(metrics.get('mpjpe_abs_mm'))} | "
                f"{metric_text(metrics.get('mpjpe_root_relative_mm'))} | "
                f"{metric_text(metrics.get('cam_rte_percent'))} | "
                f"{int(metrics.get('valid_hand_frames', 0))} |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scale shared detector boxes, rerun the matching HaMeR crops/tokens, "
            "rerun Ours, and evaluate on an unchanged detector-valid mask."
        )
    )
    parser.add_argument("--base-run", type=Path, default=DEFAULT_BASE_RUN)
    parser.add_argument("--frontend-root", type=Path, default=DEFAULT_FRONTEND_ROOT)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--model-tag")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--multipliers",
        type=float,
        nargs="+",
        default=(0.8, 1.0, 1.2),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Dataset selection as DATASET/SPLIT; repeat for multiple splits.",
    )
    parser.add_argument("--seq", action="append")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument("--hamer-checkpoint", type=Path, default=DEFAULT_HAMER_CKPT)
    parser.add_argument("--hamer-batch-size", type=int, default=16)
    parser.add_argument("--hamer-rescale-factor", type=float, default=2.0)
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--reuse-base-scale-one",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use the existing fully bound detector result for multiplier 1.0. "
            "Disable to re-encode and rerun the identity case."
        ),
    )
    parser.add_argument("--force-hamer", action="store_true")
    parser.add_argument("--force-model", action="store_true")
    parser.add_argument(
        "--skip-hamer",
        action="store_true",
        help=(
            "Reuse already materialized scaled input/sample.pt files. This is "
            "useful for evaluating another checkpoint on identical bound inputs."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.base_run = args.base_run.expanduser().resolve()
    args.frontend_root = args.frontend_root.expanduser().resolve()
    args.ckpt = args.ckpt.expanduser().resolve()
    args.work_root = args.work_root.expanduser().resolve()
    args.hamer_root = args.hamer_root.expanduser().resolve()
    args.hamer_checkpoint = args.hamer_checkpoint.expanduser().resolve()
    args.image_root = args.image_root.expanduser().resolve()
    for required in (
        args.base_run,
        args.frontend_root,
        args.ckpt,
        args.hamer_root,
        args.hamer_checkpoint,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    if args.hamer_batch_size <= 0:
        raise ValueError("--hamer-batch-size must be positive")
    if (
        not math.isfinite(args.hamer_rescale_factor)
        or args.hamer_rescale_factor <= 0
    ):
        raise ValueError("--hamer-rescale-factor must be finite and positive")

    multipliers = list(dict.fromkeys(float(value) for value in args.multipliers))
    if not multipliers or any(
        not math.isfinite(value) or value <= 0 for value in multipliers
    ):
        raise ValueError(f"Invalid bbox multipliers: {multipliers}")
    args.model_tag = sanitize_name(args.model_tag or args.ckpt.stem)
    args.report = (
        args.report.expanduser().resolve()
        if args.report is not None
        else args.work_root / f"{args.model_tag}_report.json"
    )
    dataset_specs = parse_dataset_specs(args.dataset)
    seq_filter = (
        {str(value).removeprefix("seq_") for value in args.seq}
        if args.seq
        else None
    )
    cases = discover_cases(
        args.base_run,
        args.frontend_root,
        dataset_specs,
        seq_filter,
    )
    print(
        f"[ablation] cases={len(cases)} scales={multipliers} "
        f"model={args.ckpt}",
        flush=True,
    )
    for case in cases:
        print(f"[ablation] {case.label}", flush=True)
    if args.dry_run:
        return

    device = resolve_device(args.device)
    if not args.skip_hamer:
        prepare_scaled_inputs(args, cases, multipliers, device)
    run_scaled_model(args, cases, multipliers, device)
    payload = evaluate(args, cases, multipliers)
    print(f"[ablation] JSON: {args.report}", flush=True)
    print(f"[ablation] MD:   {args.report.with_suffix('.md')}", flush=True)
    for tag, scale in payload["scales"].items():
        metrics = scale["aggregate"]
        print(
            f"[ablation] {tag}: abs={metric_text(metrics.get('mpjpe_abs_mm'))} "
            f"root={metric_text(metrics.get('mpjpe_root_relative_mm'))}",
            flush=True,
        )


if __name__ == "__main__":
    main()
