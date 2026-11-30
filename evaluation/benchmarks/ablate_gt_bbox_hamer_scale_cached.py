from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import compose_config, instantiate_model  # noqa: E402
from script.eval_metrics.ablate_detector_bbox_hamer_scale import (  # noqa: E402
    cache_matches,
    ensure_deprecation_compat,
    file_identity,
    load_pt,
    metric_text,
    sanitize_name,
    save_json,
    tensor_sha256,
)
from script.eval_metrics.direct_regression import resolve_device, run_one  # noqa: E402
from script.eval_metrics.shared_detector_protocol import (  # noqa: E402
    METRIC_KEYS,
    evaluate_prediction,
    weighted_average,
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
DEFAULT_WORK_ROOT = ROOT_DIR / "outputs/gt_bbox_hamer_scale_epoch59"
DEFAULT_REPORT = ROOT_DIR / "reports/gt_bbox_hamer_scale_epoch59_hot3d.json"

GT_TRAIN_HAMER_RESCALE = 4.0 / 3.0
CENTERED_HAMER_RESCALE = 5.0 / 3.0
LEGACY_HAMER_RESCALE = 2.0


@dataclass(frozen=True)
class Case:
    seq: str
    base_input_dir: Path
    base_prediction_dir: Path
    cache_4over3: Path
    cache_2: Path

    @property
    def label(self) -> str:
        return f"hot3d/test/seq_{self.seq}"


@dataclass(frozen=True)
class ScalePoint:
    tag: str
    protocol: str
    bbox_multiplier: float
    hamer_rescale_factor: float
    cache_rescale_factor: float
    cache_attr: str
    reuse_base_prediction: bool = False

    def validate(self) -> None:
        expected_cache_factor = self.bbox_multiplier * self.hamer_rescale_factor
        if not math.isclose(
            expected_cache_factor,
            self.cache_rescale_factor,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            raise ValueError(
                f"{self.tag}: scaled bbox crop factor {expected_cache_factor:g} "
                f"does not match cached crop factor {self.cache_rescale_factor:g}"
            )


def default_points(protocol_names: set[str]) -> list[ScalePoint]:
    points: list[ScalePoint] = []
    if "train" in protocol_names:
        points.extend(
            (
                ScalePoint(
                    tag="hamer1p333_bbox1",
                    protocol="fixed_hamer_4over3",
                    bbox_multiplier=1.0,
                    hamer_rescale_factor=GT_TRAIN_HAMER_RESCALE,
                    cache_rescale_factor=GT_TRAIN_HAMER_RESCALE,
                    cache_attr="cache_4over3",
                ),
                ScalePoint(
                    tag="hamer1p333_bbox1p5",
                    protocol="fixed_hamer_4over3",
                    bbox_multiplier=1.5,
                    hamer_rescale_factor=GT_TRAIN_HAMER_RESCALE,
                    cache_rescale_factor=LEGACY_HAMER_RESCALE,
                    cache_attr="cache_2",
                ),
            )
        )
    if "legacy" in protocol_names:
        points.extend(
            (
                ScalePoint(
                    tag="hamer2_bbox0p6666667",
                    protocol="fixed_hamer_2",
                    bbox_multiplier=2.0 / 3.0,
                    hamer_rescale_factor=LEGACY_HAMER_RESCALE,
                    cache_rescale_factor=GT_TRAIN_HAMER_RESCALE,
                    cache_attr="cache_4over3",
                ),
                ScalePoint(
                    tag="hamer2_bbox1",
                    protocol="fixed_hamer_2",
                    bbox_multiplier=1.0,
                    hamer_rescale_factor=LEGACY_HAMER_RESCALE,
                    cache_rescale_factor=LEGACY_HAMER_RESCALE,
                    cache_attr="cache_2",
                    reuse_base_prediction=True,
                ),
            )
        )
    if "centered" in protocol_names:
        points.extend(
            (
                ScalePoint(
                    tag="hamer1p666_bbox0p8",
                    protocol="fixed_hamer_5over3",
                    bbox_multiplier=0.8,
                    hamer_rescale_factor=CENTERED_HAMER_RESCALE,
                    cache_rescale_factor=GT_TRAIN_HAMER_RESCALE,
                    cache_attr="cache_4over3",
                ),
                ScalePoint(
                    tag="hamer1p666_bbox1p2",
                    protocol="fixed_hamer_5over3",
                    bbox_multiplier=1.2,
                    hamer_rescale_factor=CENTERED_HAMER_RESCALE,
                    cache_rescale_factor=LEGACY_HAMER_RESCALE,
                    cache_attr="cache_2",
                ),
            )
        )
    for point in points:
        point.validate()
    return points


def discover_cases(
    base_run: Path,
    frontend_root: Path,
    seq_filter: set[str] | None,
) -> list[Case]:
    cases: list[Case] = []
    for sample_path in sorted(base_run.glob("hot3d/test/seq_*/inputs/gt/sample.pt")):
        seq_dir = sample_path.parents[2]
        seq = seq_dir.name.removeprefix("seq_")
        if seq_filter is not None and seq not in seq_filter:
            continue
        frontend_dir = frontend_root / "hot3d/test" / f"seq_{seq}"
        cache_4over3 = frontend_dir / "hamer_gt_rescale_1p3333333.pt"
        cache_2 = frontend_dir / "hamer_gt.pt"
        base_prediction_dir = seq_dir / "predictions/ours_gt"
        for required in (
            cache_4over3,
            cache_2,
            base_prediction_dir / "sample.pt",
            base_prediction_dir / "predict_output.pt",
        ):
            if not required.is_file():
                raise FileNotFoundError(required)
        cases.append(
            Case(
                seq=seq,
                base_input_dir=sample_path.parent,
                base_prediction_dir=base_prediction_dir,
                cache_4over3=cache_4over3,
                cache_2=cache_2,
            )
        )
    if not cases:
        raise FileNotFoundError(
            f"No HOT3D/test GT cases under {base_run} matching {seq_filter}"
        )
    return cases


def point_root(work_root: Path, point: ScalePoint, case: Case) -> Path:
    return work_root / point.tag / "hot3d/test" / f"seq_{case.seq}"


def cache_path(point: ScalePoint, case: Case) -> Path:
    return getattr(case, point.cache_attr)


def recorded_cache_rescale(payload: dict[str, Any]) -> float:
    # hamer_gt.pt predates the explicit metadata field; that frontend's fixed
    # default was 2.0. Newer non-default caches record the factor.
    return float(payload.get("rescale_factor", LEGACY_HAMER_RESCALE))


def validate_cache(
    point: ScalePoint,
    case: Case,
    sample: dict[str, Any],
    payload: dict[str, Any],
) -> None:
    actual_rescale = recorded_cache_rescale(payload)
    if not math.isclose(
        actual_rescale,
        point.cache_rescale_factor,
        rel_tol=1e-6,
        abs_tol=1e-8,
    ):
        raise RuntimeError(
            f"{case.label} {point.tag}: cache rescale {actual_rescale:g}, "
            f"expected {point.cache_rescale_factor:g}"
        )
    if payload.get("stream") != "gt":
        raise RuntimeError(
            f"{case.label} {point.tag}: expected a GT HaMeR cache, "
            f"got stream={payload.get('stream')!r}"
        )

    sample_mask = sample.get("mask", {})
    for key in ("has_bbx_mask", "has_f_imgseq_mask"):
        expected = torch.as_tensor(sample_mask[key]).detach().cpu().bool()
        actual = torch.as_tensor(payload[key]).detach().cpu().bool()
        if not torch.equal(actual, expected):
            dropped = int((expected & ~actual).sum().item())
            added = int((actual & ~expected).sum().item())
            raise RuntimeError(
                f"{case.label} {point.tag}: {key} changed "
                f"(dropped={dropped}, added={added})"
            )

    expected_shape = tuple(torch.as_tensor(sample["f_imgseq"]).shape)
    actual_shape = tuple(torch.as_tensor(payload["f_imgseq"]).shape)
    if actual_shape != expected_shape:
        raise RuntimeError(
            f"{case.label} {point.tag}: feature shape {actual_shape}, "
            f"expected {expected_shape}"
        )


def make_bound_sample(
    point: ScalePoint,
    case: Case,
    base_sample: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any]:
    validate_cache(point, case, base_sample, payload)
    result = dict(base_sample)
    result["mask"] = dict(base_sample.get("mask", {}))

    bbox = torch.as_tensor(base_sample["bbx_xys"]).detach().cpu().float().clone()
    bbox_mask = (
        torch.as_tensor(result["mask"]["has_bbx_mask"]).detach().cpu().bool()
    )
    valid = bbox_mask & torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    bbox[..., 2] = torch.where(
        valid,
        bbox[..., 2] * float(point.bbox_multiplier),
        bbox[..., 2],
    )

    result["bbx_xys"] = bbox
    result["f_imgseq"] = (
        torch.as_tensor(payload["f_imgseq"]).detach().cpu().float().clone()
    )
    result["mask"]["has_bbx_mask"] = bbox_mask
    result["mask"]["has_f_imgseq_mask"] = (
        torch.as_tensor(payload["has_f_imgseq_mask"]).detach().cpu().bool().clone()
    )
    result["bbox_definition"] = (
        f"{base_sample.get('bbox_definition', 'GT bbox')} * "
        f"{point.bbox_multiplier:.8g} [bound scale ablation]"
    )
    result["gt_bbox_hamer_scale_ablation"] = {
        "protocol": point.protocol,
        "bbox_multiplier": float(point.bbox_multiplier),
        "hamer_rescale_factor": float(point.hamer_rescale_factor),
        "effective_crop_vs_base_gt_bbox": float(
            point.bbox_multiplier * point.hamer_rescale_factor
        ),
        "cache_rescale_factor": float(point.cache_rescale_factor),
        "cache_path": str(cache_path(point, case)),
    }
    return result


def input_identity(
    point: ScalePoint,
    case: Case,
    base_sample: dict[str, Any],
) -> dict[str, Any]:
    return {
        "protocol_version": "gt_bbox_hamer_bound_cached_equivalence_v1",
        "case": case.label,
        "point": point.tag,
        "fixed_hamer_rescale_factor": float(point.hamer_rescale_factor),
        "bbox_size_multiplier": float(point.bbox_multiplier),
        "bbox_center_transform": "identity",
        "effective_crop_vs_base_gt_bbox": float(
            point.bbox_multiplier * point.hamer_rescale_factor
        ),
        "base_sample": file_identity(case.base_input_dir / "sample.pt"),
        "base_bbox_sha256": tensor_sha256(base_sample["bbx_xys"]),
        "base_bbox_mask_sha256": tensor_sha256(
            base_sample["mask"]["has_bbx_mask"]
        ),
        "hamer_cache": file_identity(cache_path(point, case)),
        "hamer_cache_rescale_factor": float(point.cache_rescale_factor),
    }


def materialize_inputs(
    args: argparse.Namespace,
    cases: list[Case],
    points: list[ScalePoint],
) -> None:
    for point in points:
        if point.reuse_base_prediction:
            continue
        for case in cases:
            root = point_root(args.work_root, point, case)
            input_path = root / "input/sample.pt"
            manifest_path = root / "input/manifest.json"
            base_sample = load_pt(case.base_input_dir / "sample.pt")
            identity = input_identity(point, case, base_sample)
            if (
                not args.force_inputs
                and input_path.is_file()
                and cache_matches(manifest_path, identity)
            ):
                print(f"[input-cache] reuse {case.label} {point.tag}", flush=True)
                continue
            payload = load_pt(cache_path(point, case))
            bound_sample = make_bound_sample(point, case, base_sample, payload)
            input_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(bound_sample, input_path)
            save_json(manifest_path, identity)
            print(f"[input] saved {case.label} {point.tag}", flush=True)


def prediction_identity(
    args: argparse.Namespace,
    point: ScalePoint,
    case: Case,
    input_path: Path,
) -> dict[str, Any]:
    return {
        "protocol_version": "gt_bbox_hamer_bound_cached_equivalence_v1",
        "case": case.label,
        "point": point.tag,
        "input_sample": file_identity(input_path),
        "model_checkpoint": file_identity(args.ckpt),
    }


def prediction_dir(
    args: argparse.Namespace,
    point: ScalePoint,
    case: Case,
) -> Path:
    if point.reuse_base_prediction:
        return case.base_prediction_dir
    return point_root(args.work_root, point, case) / "predictions" / args.model_tag


def run_model(
    args: argparse.Namespace,
    cases: list[Case],
    points: list[ScalePoint],
    device: torch.device,
) -> None:
    jobs: list[tuple[ScalePoint, Case, Path, Path, dict[str, Any]]] = []
    for point in points:
        if point.reuse_base_prediction:
            continue
        for case in cases:
            input_dir = point_root(args.work_root, point, case) / "input"
            input_path = input_dir / "sample.pt"
            if not input_path.is_file():
                raise FileNotFoundError(input_path)
            out_dir = prediction_dir(args, point, case)
            identity = prediction_identity(args, point, case, input_path)
            manifest_path = out_dir / "ablation_manifest.json"
            if (
                not args.force_model
                and (out_dir / "predict_output.pt").is_file()
                and cache_matches(manifest_path, identity)
            ):
                print(f"[model-cache] reuse {case.label} {point.tag}", flush=True)
                continue
            jobs.append((point, case, input_dir, out_dir, identity))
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
        for index, (point, case, input_dir, out_dir, identity) in enumerate(
            jobs, start=1
        ):
            print(
                f"[model {index}/{len(jobs)}] {case.label} {point.tag}",
                flush=True,
            )
            run_one(model, input_dir, out_dir, device, None)
            save_json(out_dir / "ablation_manifest.json", identity)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def aggregate_pred_cam_diagnostics(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    weighted_rows = [
        (row, int(row.get("valid_hand_frames", 0) or 0))
        for row in rows
        if row.get("pred_cam_vs_gt") is not None
        and int(row.get("valid_hand_frames", 0) or 0) > 0
    ]
    total = sum(weight for _, weight in weighted_rows)
    if total == 0:
        return {
            "valid_hand_frames": 0,
            "pred_cam_vs_gt": None,
            "pred_cam_s_stats": None,
            "gt_pred_cam_s_stats": None,
        }

    comparison: dict[str, dict[str, float]] = {}
    for statistic in ("bias", "mae", "rmse"):
        components: dict[str, float] = {}
        for component in ("s", "tx", "ty"):
            values = [
                (
                    float(row["pred_cam_vs_gt"][statistic][component]),
                    weight,
                )
                for row, weight in weighted_rows
            ]
            if statistic == "rmse":
                value = math.sqrt(
                    sum(item * item * weight for item, weight in values) / total
                )
            else:
                value = sum(item * weight for item, weight in values) / total
            components[component] = value
        comparison[statistic] = components

    def aggregate_stats(key: str) -> dict[str, float]:
        return {
            "min": min(float(row[key]["min"]) for row, _ in weighted_rows),
            "mean": sum(
                float(row[key]["mean"]) * weight
                for row, weight in weighted_rows
            )
            / total,
            "max": max(float(row[key]["max"]) for row, _ in weighted_rows),
        }

    return {
        "valid_hand_frames": total,
        "pred_cam_vs_gt": comparison,
        "pred_cam_s_stats": aggregate_stats("pred_cam_s_stats"),
        "gt_pred_cam_s_stats": aggregate_stats("gt_pred_cam_s_stats"),
    }


def evaluate(
    args: argparse.Namespace,
    cases: list[Case],
    points: list[ScalePoint],
) -> dict[str, Any]:
    ensure_deprecation_compat()
    point_results: dict[str, Any] = {}
    for point in points:
        rows: list[dict[str, Any]] = []
        for case in cases:
            data_dir = prediction_dir(args, point, case)
            metric_path = (
                point_root(args.work_root, point, case)
                / "metrics"
                / f"{args.model_tag}.json"
            )
            metrics = evaluate_prediction(
                data_dir,
                metric_path,
                "hot3d",
                args.device,
                args.mano_assets_root,
                "gt_bbox_scaled_hamer_bound",
            )
            metrics = dict(metrics)
            metrics["seq"] = case.seq
            rows.append(metrics)
        point_results[point.tag] = {
            "protocol": point.protocol,
            "bbox_size_multiplier": float(point.bbox_multiplier),
            "hamer_rescale_factor": float(point.hamer_rescale_factor),
            "effective_crop_vs_base_gt_bbox": float(
                point.bbox_multiplier * point.hamer_rescale_factor
            ),
            "hamer_cache_rescale_factor": float(point.cache_rescale_factor),
            "prediction_source": (
                "existing ours_gt prediction"
                if point.reuse_base_prediction
                else "fresh model inference"
            ),
            "aggregate": weighted_average(rows, METRIC_KEYS),
            "pred_cam_diagnostics": aggregate_pred_cam_diagnostics(rows),
            "per_sequence": rows,
        }

    protocols: dict[str, Any] = {}
    for point in points:
        protocol = protocols.setdefault(
            point.protocol,
            {
                "fixed_hamer_rescale_factor": float(
                    point.hamer_rescale_factor
                ),
                "points": [],
            },
        )
        protocol["points"].append(point_results[point.tag])
    for protocol in protocols.values():
        protocol["points"].sort(key=lambda row: row["bbox_size_multiplier"])

    payload = {
        "kind": "gt-bbox-hamer-bound-cached-scale-ablation",
        "protocol_version": "gt_bbox_hamer_bound_cached_equivalence_v1",
        "base_gt_bbox_definition": "GT MANO-21 tight square * 1.5",
        "invariant": (
            "scaled_bbox_multiplier * fixed_hamer_rescale_factor "
            "== cached_base_bbox_rescale_factor"
        ),
        "bbox_center_transform": "identity",
        "comparison_mask": "unchanged GT bbox and HaMeR feature masks",
        "base_run": str(args.base_run),
        "frontend_root": str(args.frontend_root),
        "model_checkpoint": str(args.ckpt),
        "model_tag": args.model_tag,
        "num_cases": len(cases),
        "seqs": [case.seq for case in cases],
        "protocols": protocols,
        "points": point_results,
    }
    save_json(args.report, payload)
    write_markdown(args.report.with_suffix(".md"), payload)
    return payload


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# GT bbox + HaMeR bound scale ablation",
        "",
        "The GT square is `tight MANO-21 * 1.5` before the multiplier below. "
        "Within each protocol, the HaMeR rescale factor is fixed and its crop "
        "is generated from the same scaled bbox used by CliffCam and the model.",
        "",
        "| Protocol | HaMeR rescale | GT bbox scale | Effective crop | Abs MPJPE (mm) | Root-rel MPJPE (mm) | Cam RTE (%) | Pred-cam s RMSE | Pred-cam s bias | Frames |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for protocol_name, protocol in payload["protocols"].items():
        for point in protocol["points"]:
            metrics = point["aggregate"]
            pred_cam = point["pred_cam_diagnostics"]["pred_cam_vs_gt"]
            lines.append(
                f"| {protocol_name} | "
                f"{protocol['fixed_hamer_rescale_factor']:.3g} | "
                f"{point['bbox_size_multiplier']:.3g} | "
                f"{point['effective_crop_vs_base_gt_bbox']:.3g} | "
                f"{metric_text(metrics.get('mpjpe_abs_mm'))} | "
                f"{metric_text(metrics.get('mpjpe_root_relative_mm'))} | "
                f"{metric_text(metrics.get('cam_rte_percent'))} | "
                f"{metric_text(pred_cam['rmse']['s'] if pred_cam else None)} | "
                f"{metric_text(pred_cam['bias']['s'] if pred_cam else None)} | "
                f"{int(metrics.get('valid_hand_frames', 0))} |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate exact bound GT bbox/HaMeR scale pairs by reusing HaMeR "
            "caches whose physical crop is geometrically identical."
        )
    )
    parser.add_argument("--base-run", type=Path, default=DEFAULT_BASE_RUN)
    parser.add_argument("--frontend-root", type=Path, default=DEFAULT_FRONTEND_ROOT)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--model-tag")
    parser.add_argument(
        "--protocol",
        action="append",
        choices=("train", "centered", "legacy"),
        help=(
            "train: fixed HaMeR 4/3, bbox 1 vs 1.5; "
            "centered: fixed HaMeR 5/3, bbox 0.8 vs 1.2; "
            "legacy: fixed HaMeR 2, bbox 2/3 vs 1. Repeat to select "
            "multiple protocols; the default runs all three."
        ),
    )
    parser.add_argument("--seq", action="append")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--force-inputs", action="store_true")
    parser.add_argument("--force-model", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.base_run = args.base_run.expanduser().resolve()
    args.frontend_root = args.frontend_root.expanduser().resolve()
    args.ckpt = args.ckpt.expanduser().resolve()
    args.work_root = args.work_root.expanduser().resolve()
    args.report = args.report.expanduser().resolve()
    for required in (args.base_run, args.frontend_root, args.ckpt):
        if not required.exists():
            raise FileNotFoundError(required)

    args.model_tag = sanitize_name(args.model_tag or args.ckpt.stem)
    protocol_names = set(args.protocol or ("train", "centered", "legacy"))
    points = default_points(protocol_names)
    seq_filter = (
        {str(value).removeprefix("seq_") for value in args.seq}
        if args.seq
        else None
    )
    cases = discover_cases(args.base_run, args.frontend_root, seq_filter)
    print(
        f"[gt-scale] cases={len(cases)} points={len(points)} "
        f"protocols={sorted(protocol_names)}",
        flush=True,
    )
    for point in points:
        print(
            f"[gt-scale] {point.tag}: bbox={point.bbox_multiplier:g} "
            f"fixed_hamer={point.hamer_rescale_factor:g} "
            f"cache={point.cache_rescale_factor:g}",
            flush=True,
        )
    if args.dry_run:
        return

    materialize_inputs(args, cases, points)
    device = resolve_device(args.device)
    run_model(args, cases, points, device)
    payload = evaluate(args, cases, points)
    print(f"[gt-scale] JSON: {args.report}", flush=True)
    print(f"[gt-scale] MD:   {args.report.with_suffix('.md')}", flush=True)
    for protocol_name, protocol in payload["protocols"].items():
        for point in protocol["points"]:
            metrics = point["aggregate"]
            print(
                f"[gt-scale] {protocol_name} bbox="
                f"{point['bbox_size_multiplier']:g}: "
                f"abs={metric_text(metrics.get('mpjpe_abs_mm'))} "
                f"root={metric_text(metrics.get('mpjpe_root_relative_mm'))}",
                flush=True,
            )


if __name__ == "__main__":
    main()
