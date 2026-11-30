from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    gt_geometry_schema,
    has_current_global_metric_schema,
)
from script.eval_metrics.cam_metrics import (  # noqa: E402
    CAM_METRIC_KEYS,
    has_current_cam_metric_schema,
    resolve_eval_fps,
)
from script.eval_metrics.h5_sample import (  # noqa: E402
    egodex_bbox_source,
    load_eval_sample,
)
from script.eval_metrics.baseline_sequence_cache import (  # noqa: E402
    attach_cache_metadata,
    cache_lock,
    cache_path as sequence_cache_path,
    detector_read_lock,
    file_identity,
    load_current as load_current_sequence_cache,
    model_runtime_identity,
    save_atomic,
    sequence_identity,
)


DEFAULT_H5_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img"
)
DEFAULT_WILOR_ROOT = ROOT_DIR / "thirdparty/WiLoR"
DEFAULT_HAWOR_ROOT = ROOT_DIR / "thirdparty/HaWoR"
WORLD_METRIC_KEYS = ("w_mpjpe_mm", "wa_mpjpe_mm")
METRIC_KEYS = (
    "mpvpe_abs_mm",
    "mpvpe_root_relative_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    *CAM_METRIC_KEYS,
    "root_transl_l2_mm",
    "fullcam_t_vs_gt_root_l2_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
)
JOINT_ONLY_METRIC_KEYS = (
    "mpjpe_abs_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm",
    "wa_mpjpe_mm",
    *CAM_METRIC_KEYS,
)


def seq_sort_key(path: Path) -> tuple[int, str]:
    value = path.name.removeprefix("seq_")
    if value.isdigit():
        return int(value), path.name
    return 10**12, path.name


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def save_json(path: Path, payload: dict[str, Any]) -> None:
    save_atomic(path, payload)


def cache_sources_match(
    cached_metrics: dict[str, Any],
    h5_path: Path,
    bbox_sample_path: Path | None,
    gt_sample_path: Path | None = None,
) -> bool:
    """Require reusable metrics to come from the exact current H5 inputs."""

    def normalized_path(value: Any) -> Path | None:
        if not isinstance(value, str) or not value:
            return None
        return Path(value).expanduser().resolve()

    if (
        normalized_path(cached_metrics.get("sample_path"))
        != h5_path.expanduser().resolve()
    ):
        return False
    cached_bbox_path = normalized_path(cached_metrics.get("bbox_sample_path"))
    expected_bbox_path = (
        bbox_sample_path.expanduser().resolve()
        if bbox_sample_path is not None
        else None
    )
    cached_gt_path = normalized_path(cached_metrics.get("gt_sample_path"))
    expected_gt_path = (
        gt_sample_path.expanduser().resolve() if gt_sample_path is not None else None
    )
    return cached_bbox_path == expected_bbox_path and cached_gt_path == expected_gt_path


def infer_dataset_split(eval_root: Path) -> tuple[str, str]:
    parts = eval_root.resolve().parts
    if len(parts) < 3:
        raise ValueError(f"Cannot infer dataset/split from {eval_root}")
    return parts[-3], parts[-2]


def find_seq_ids(eval_root: Path, seqs: list[str] | None) -> list[str]:
    if seqs:
        return [seq.removeprefix("seq_") for seq in seqs]
    seq_dirs = sorted(eval_root.glob("seq_*"), key=seq_sort_key)
    if not seq_dirs:
        raise FileNotFoundError(f"No seq_* dirs under {eval_root}")
    return [path.name.removeprefix("seq_") for path in seq_dirs]


def weighted_average(
    rows: list[dict[str, Any]],
    metric_keys: tuple[str, ...] = METRIC_KEYS,
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    valid_total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in rows)
    accel_total = sum(int(row.get("valid_accel_triplets", 0) or 0) for row in rows)
    rte_total = sum(int(row.get("valid_rte_frames", 0) or 0) for row in rows)
    for key in metric_keys:
        numerator = 0.0
        denominator = 0
        if key == "cam_accel_error_mps2":
            weight_key = "valid_accel_triplets"
        elif key == "cam_rte_percent":
            weight_key = "valid_rte_frames"
        elif key == "w_mpjpe_mm":
            weight_key = "w_valid_hand_frames"
        elif key == "wa_mpjpe_mm":
            weight_key = "wa_valid_hand_frames"
        else:
            weight_key = "valid_hand_frames"
        for row in rows:
            value = row.get(key)
            valid = int(row.get(weight_key, 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        aggregate[key] = numerator / denominator if denominator else None
    aggregate["valid_hand_frames"] = valid_total
    aggregate["valid_accel_triplets"] = accel_total
    aggregate["valid_rte_frames"] = rte_total
    aggregate["w_valid_hand_frames"] = sum(
        int(row.get("w_valid_hand_frames", 0) or 0) for row in rows
    )
    aggregate["wa_valid_hand_frames"] = sum(
        int(row.get("wa_valid_hand_frames", 0) or 0) for row in rows
    )
    gt_total = sum(int(row.get("gt_valid_hand_frames", 0) or 0) for row in rows)
    protocol_total = sum(
        int(
            row.get("protocol_valid_hand_frames", row.get("gt_valid_hand_frames", 0))
            or 0
        )
        for row in rows
    )
    aggregate["gt_valid_hand_frames"] = gt_total
    aggregate["protocol_valid_hand_frames"] = protocol_total
    aggregate["detector_coverage"] = protocol_total / gt_total if gt_total else None
    aggregate["prediction_coverage"] = (
        valid_total / protocol_total if protocol_total else None
    )
    return aggregate


def default_output_dir(args: argparse.Namespace, dataset: str, split: str) -> Path:
    return (
        ROOT_DIR
        / "reports"
        / "image_baselines"
        / args.baseline
        / dataset
        / split
        / args.eval_root.name
    )


def evaluate_one(
    args: argparse.Namespace,
    h5_path: Path,
    dataset: str,
    bbox_sample_path: Path | None = None,
    gt_sample_path: Path | None = None,
    frame_cache_dir: Path | None = None,
) -> dict[str, Any]:
    common = {
        "sample_path": h5_path,
        "bbox_sample_path": bbox_sample_path,
        "gt_sample_path": gt_sample_path,
        "out_json": None,
        "out_prediction": None,
        "image_root": args.image_root,
        "mano_assets_root": args.mano_assets_root,
        "device": args.device,
        "hand": args.hand,
        "max_frames": args.max_frames,
        "dataset": dataset,
        "fps": getattr(args, "fps", None),
        "eval_world": getattr(args, "eval_world", False),
        "frame_cache_dir": frame_cache_dir,
        "preloaded_endecoder": getattr(args, "preloaded_endecoder", None),
        "preloaded_model": getattr(args, "preloaded_model", None),
        "preloaded_model_cfg": getattr(args, "preloaded_model_cfg", None),
    }
    if args.baseline == "wilor":
        from script.eval_metrics.wilor_hot3d_sample import evaluate

        return evaluate(
            argparse.Namespace(
                **common,
                wilor_root=args.wilor_root,
                checkpoint=args.wilor_checkpoint,
                manotorch_site_packages=args.manotorch_site_packages,
                batch_size=args.batch_size,
                rescale_factor=args.rescale_factor,
                camera_mode=args.camera_mode,
                fast=args.fast,
            )
        )
    if args.baseline == "hawor":
        from script.eval_metrics.hawor_hot3d_sample import evaluate

        return evaluate(
            argparse.Namespace(
                **common,
                hawor_root=args.hawor_root,
                checkpoint=args.hawor_checkpoint,
                min_chunk_len=args.min_chunk_len,
            )
        )
    raise ValueError(f"Unsupported baseline: {args.baseline}")


def metric_schema_is_current(
    args: argparse.Namespace,
    cached_metrics: dict[str, Any],
    expected_fps: float,
    expected_gt_geometry_schema: str,
) -> bool:
    return (
        has_current_cam_metric_schema(cached_metrics, expected_fps)
        and cached_metrics.get("gt_geometry_schema") == expected_gt_geometry_schema
        and (
            args.baseline != "hawor"
            or cached_metrics.get("prediction_geometry_schema")
            == "hawor_native_left_corrected_shapedirs_v1"
        )
        and (
            not getattr(args, "eval_world", False)
            or has_current_global_metric_schema(cached_metrics)
        )
    )


def legacy_metric_is_current(
    args: argparse.Namespace,
    cached_metrics: dict[str, Any],
    h5_path: Path,
    bbox_sample_path: Path | None,
    gt_sample_path: Path | None,
    expected_fps: float,
    expected_gt_geometry_schema: str,
    dataset: str,
) -> bool:
    """Conservatively promote a pre-global-cache per-run metric."""

    def same_path(value: Any, expected: Path) -> bool:
        return (
            isinstance(value, str)
            and Path(value).expanduser().resolve() == Path(expected).resolve()
        )

    def same_float(value: Any, expected: float) -> bool:
        try:
            return float(value) == float(expected)
        except (TypeError, ValueError):
            return False

    if getattr(args, "max_frames", None) is not None:
        return False
    if not metric_schema_is_current(
        args, cached_metrics, expected_fps, expected_gt_geometry_schema
    ):
        return False

    def cached_path(key: str) -> Path | None:
        value = cached_metrics.get(key)
        if not isinstance(value, str) or not value:
            return None
        return Path(value).expanduser().resolve()

    if cached_path("sample_path") != h5_path.resolve():
        return False
    if cached_path("gt_sample_path") != (
        gt_sample_path.resolve() if gt_sample_path is not None else None
    ):
        return False
    if cached_metrics.get("hand") != args.hand:
        return False

    cached_bbox_path = cached_path("bbox_sample_path")
    expected_bbox_path = (
        bbox_sample_path.resolve() if bbox_sample_path is not None else None
    )
    bbox_timestamp_source = expected_bbox_path
    if cached_bbox_path != expected_bbox_path:
        relocated_detector_overlay = (
            cached_bbox_path is not None
            and expected_bbox_path is not None
            and cached_bbox_path.name == "bbox_overlay.h5"
            and expected_bbox_path.name == "bbox_overlay.h5"
            and cached_bbox_path.is_file()
            and expected_bbox_path.is_file()
            and file_identity(cached_bbox_path, content_hash=True)["sha256"]
            == file_identity(expected_bbox_path, content_hash=True)["sha256"]
        )
        if not relocated_detector_overlay:
            return False
        # The old metric was computed from the old path. The new overlay may
        # have just been materialized, but identical bytes imply identical
        # crops and masks, so validate against the old source timestamp.
        bbox_timestamp_source = cached_bbox_path
    if expected_bbox_path is not None and cached_bbox_path is None:
        return False
    if bbox_timestamp_source is not None and cached_metrics_path_is_older(
        cached_metrics, bbox_timestamp_source
    ):
        return False
    if gt_sample_path is not None and cached_metrics_path_is_older(
        cached_metrics, gt_sample_path
    ):
        return False
    if dataset == "egodex" and not (
        cached_metrics.get("gt_supervision") == "joints_3d_c"
        and cached_metrics.get("bbox_source") == egodex_bbox_source()
    ):
        return False
    if args.baseline == "hawor":
        return (
            int(args.min_chunk_len) == 16
            and same_path(cached_metrics.get("checkpoint"), args.hawor_checkpoint)
            and same_path(cached_metrics.get("hawor_root"), args.hawor_root)
        )
    return (
        same_path(cached_metrics.get("checkpoint"), args.wilor_checkpoint)
        and same_path(cached_metrics.get("wilor_root"), args.wilor_root)
        and cached_metrics.get("camera_mode") == args.camera_mode
        and same_float(cached_metrics.get("rescale_factor"), args.rescale_factor)
        and bool(cached_metrics.get("fast", False)) == bool(args.fast)
    )


def cached_metrics_path_is_older(cached_metrics: dict[str, Any], source: Path) -> bool:
    metrics_json = cached_metrics.get("metrics_json")
    if not isinstance(metrics_json, str):
        return True
    path = Path(metrics_json)
    if not path.is_file():
        return True
    return path.stat().st_mtime_ns < source.stat().st_mtime_ns


def load_models(args: argparse.Namespace) -> None:
    """Load the estimator only after the sequence-cache scan found real misses."""

    current_runtime_identity = model_runtime_identity(args)
    if getattr(args, "preloaded_model", None) is not None:
        loaded_identity = getattr(args, "_baseline_model_runtime_identity", None)
        if loaded_identity is None or loaded_identity == current_runtime_identity:
            return
        # A checkpoint or MANO asset changed during a long evaluation. Do not
        # label predictions from the already-loaded model with the new input
        # identity.
        args.preloaded_model = None
        args.preloaded_model_cfg = None
        args.preloaded_endecoder = None
    import torch
    from model.mano_endecoder import MANOEnDecoder

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.baseline == "wilor":
        from script.eval_metrics.wilor_hot3d_sample import append_extra_site_packages

        append_extra_site_packages(args.manotorch_site_packages)
    args.preloaded_endecoder = (
        MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    )
    if args.baseline == "hawor":
        from script.eval_metrics.hawor_hot3d_sample import load_hawor_model

        args.preloaded_model = load_hawor_model(
            args.hawor_checkpoint.resolve(), args.hawor_root.resolve(), device
        )
    else:
        from script.eval_metrics.wilor_hot3d_sample import load_wilor_model

        args.preloaded_model, args.preloaded_model_cfg = load_wilor_model(
            args.wilor_checkpoint.resolve(),
            args.wilor_root.resolve(),
            device,
            fast=args.fast,
        )
    args._baseline_model_runtime_identity = current_runtime_identity


def gt_geometry_schema_from_path(path: Path, dataset: str) -> str:
    """Read only the small H5 fields needed to classify GT geometry."""

    if path.suffix != ".h5":
        return gt_geometry_schema(load_eval_sample(path), dataset)

    import h5py

    sample: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        for key in (
            "hot3d_left_gt_convention",
            "hot3d_left_beta_refit_schema",
            "hot3d_left_beta_refit_complete",
        ):
            if key in handle.attrs:
                value = handle.attrs[key]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                sample[key] = value
        if "mano_params_c" in handle:
            sample["mano_params_c"] = {}
        if "joints_3d_c" in handle:
            sample["joints_3d_c"] = True
        if "mask" in handle:
            mask_group = handle["mask"]
            if "has_mano" in mask_group:
                sample["mask"] = {"has_mano": mask_group["has_mano"][()]}
            elif "has_mano" in mask_group.attrs:
                sample["mask"] = {"has_mano": mask_group.attrs["has_mano"]}
    return gt_geometry_schema(sample, dataset)


def resolve_sequence_spec(
    args: argparse.Namespace,
    *,
    dataset: str,
    split: str,
    seq: str,
    eval_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    h5_path = args.h5_root / dataset / split / f"seq_{seq}.h5"
    if not h5_path.is_file():
        raise FileNotFoundError(h5_path)

    bbox_sample_path = None
    if args.bbox_h5_root is not None:
        bbox_sample_path = args.bbox_h5_root / dataset / split / f"seq_{seq}.h5"
        if not bbox_sample_path.is_file():
            detector_overlay = (
                args.bbox_h5_root / dataset / split / f"seq_{seq}" / "bbox_overlay.h5"
            )
            if detector_overlay.is_file():
                bbox_sample_path = detector_overlay
        if not bbox_sample_path.is_file():
            raise FileNotFoundError(bbox_sample_path)

    gt_sample_path = None
    gt_h5_root = getattr(args, "gt_h5_root", None)
    if gt_h5_root is not None:
        gt_sample_path = gt_h5_root / dataset / split / f"seq_{seq}.h5"
        if not gt_sample_path.is_file():
            raise FileNotFoundError(gt_sample_path)

    frame_cache_dir = (
        args.frame_cache_root / f"seq_{seq}"
        if args.frame_cache_root is not None
        else eval_root / f"seq_{seq}" / ".work" / "egodex_frames"
    )
    return {
        "seq": seq,
        "h5_path": h5_path.resolve(),
        "bbox_sample_path": (
            bbox_sample_path.resolve() if bbox_sample_path is not None else None
        ),
        "gt_sample_path": (
            gt_sample_path.resolve() if gt_sample_path is not None else None
        ),
        "expected_gt_geometry_schema": gt_geometry_schema_from_path(
            gt_sample_path or h5_path, dataset
        ),
        "frame_cache_dir": frame_cache_dir,
        "out_json": output_dir / f"seq_{seq}_{args.hand}.json",
    }


def current_sequence_identity(
    args: argparse.Namespace,
    spec: dict[str, Any],
    *,
    dataset: str,
    split: str,
    expected_fps: float,
) -> dict[str, Any]:
    return sequence_identity(
        args,
        dataset=dataset,
        split=split,
        seq=spec["seq"],
        h5_path=spec["h5_path"],
        bbox_sample_path=spec["bbox_sample_path"],
        gt_sample_path=spec["gt_sample_path"],
        expected_fps=expected_fps,
        expected_gt_geometry_schema=spec["expected_gt_geometry_schema"],
    )


def normalize_sequence_metrics(
    metrics: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, Any]:
    result = dict(metrics)
    result["seq"] = spec["seq"]
    result["h5_path"] = str(spec["h5_path"])
    if spec["bbox_sample_path"] is not None:
        result["bbox_h5_path"] = str(spec["bbox_sample_path"])
    else:
        result.pop("bbox_h5_path", None)
    if spec["gt_sample_path"] is not None:
        result["gt_h5_path"] = str(spec["gt_sample_path"])
    else:
        result.pop("gt_h5_path", None)
    return result


def evaluate_or_load_sequence(
    args: argparse.Namespace,
    spec: dict[str, Any],
    *,
    dataset: str,
    split: str,
    expected_fps: float,
    cache_root: Path,
    allow_legacy_promotion: bool,
) -> tuple[dict[str, Any], str]:
    """Return one stable result while pinning its detector overlay."""

    for attempt in range(1, 4):
        retry = False
        with detector_read_lock(spec["bbox_sample_path"]):
            identity = current_sequence_identity(
                args,
                spec,
                dataset=dataset,
                split=split,
                expected_fps=expected_fps,
            )
            path = sequence_cache_path(cache_root, identity)
            force_cache = bool(getattr(args, "force", False))
            cached = (
                None if force_cache else load_current_sequence_cache(path, identity)
            )
            if cached is not None and metric_schema_is_current(
                args,
                cached,
                expected_fps,
                spec["expected_gt_geometry_schema"],
            ):
                return normalize_sequence_metrics(cached, spec), "hit"

            if (
                allow_legacy_promotion
                and args.reuse_existing
                and not force_cache
                # Legacy metrics cannot prove that repaired RGB was used.
                and "rgb_overlay_signature" not in identity
            ):
                legacy_path = spec["out_json"]
                if legacy_path.is_file():
                    try:
                        legacy = load_json(legacy_path)
                    except (
                        OSError,
                        json.JSONDecodeError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        print(
                            f"[sequence-cache] ignoring unreadable legacy metric "
                            f"{legacy_path}: {exc}",
                            flush=True,
                        )
                    else:
                        if legacy_metric_is_current(
                            args,
                            legacy,
                            spec["h5_path"],
                            spec["bbox_sample_path"],
                            spec["gt_sample_path"],
                            expected_fps,
                            spec["expected_gt_geometry_schema"],
                            dataset,
                        ):
                            promoted = attach_cache_metadata(
                                normalize_sequence_metrics(legacy, spec),
                                identity,
                                path,
                            )
                            with cache_lock(path):
                                existing = load_current_sequence_cache(path, identity)
                                if existing is None or not metric_schema_is_current(
                                    args,
                                    existing,
                                    expected_fps,
                                    spec["expected_gt_geometry_schema"],
                                ):
                                    save_atomic(path, promoted)
                                else:
                                    promoted = existing
                            return normalize_sequence_metrics(promoted, spec), "promote"

            with cache_lock(path):
                # Another invocation may have completed while this process was
                # waiting for the sequence-level cache lock.
                cached = (
                    None if force_cache else load_current_sequence_cache(path, identity)
                )
                if cached is not None and metric_schema_is_current(
                    args,
                    cached,
                    expected_fps,
                    spec["expected_gt_geometry_schema"],
                ):
                    return normalize_sequence_metrics(cached, spec), "hit-after-wait"

                load_models(args)
                metrics = normalize_sequence_metrics(
                    dict(
                        evaluate_one(
                            args,
                            spec["h5_path"],
                            dataset,
                            bbox_sample_path=spec["bbox_sample_path"],
                            gt_sample_path=spec["gt_sample_path"],
                            frame_cache_dir=spec["frame_cache_dir"],
                        )
                    ),
                    spec,
                )
                final_identity = current_sequence_identity(
                    args,
                    spec,
                    dataset=dataset,
                    split=split,
                    expected_fps=expected_fps,
                )
                metrics_are_current = metric_schema_is_current(
                    args,
                    metrics,
                    expected_fps,
                    spec["expected_gt_geometry_schema"],
                )
                if final_identity != identity or not metrics_are_current:
                    retry = True
                    spec["expected_gt_geometry_schema"] = gt_geometry_schema_from_path(
                        spec["gt_sample_path"] or spec["h5_path"], dataset
                    )
                else:
                    result = attach_cache_metadata(metrics, identity, path)
                    save_atomic(path, result)
                    return result, "miss"
        if retry:
            print(
                f"[sequence-cache] inputs changed during seq_{spec['seq']} "
                f"(attempt {attempt}/3); retrying",
                flush=True,
            )
    raise RuntimeError(
        f"Inputs for {dataset}/{split}/seq_{spec['seq']} did not stabilize "
        "after three attempts"
    )


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    eval_root = args.eval_root.resolve()
    dataset, split = (
        (args.dataset, args.split)
        if args.dataset and args.split
        else infer_dataset_split(eval_root)
    )
    seqs = find_seq_ids(eval_root, args.seq)
    output_dir = args.output_dir or default_output_dir(args, dataset, split)
    sequence_cache_root = getattr(args, "sequence_cache_root", None)
    cache_root = (
        (
            sequence_cache_root
            if sequence_cache_root is not None
            else ROOT_DIR / "reports" / "baseline_sequence_cache" / "v1"
        )
        .expanduser()
        .resolve()
    )
    _, expected_fps, _ = resolve_eval_fps(
        dataset, getattr(args, "fps", None), eval_root
    )
    base_metric_keys = JOINT_ONLY_METRIC_KEYS if dataset == "egodex" else METRIC_KEYS
    metric_keys = tuple(
        key
        for key in base_metric_keys
        if getattr(args, "eval_world", False) or key not in WORLD_METRIC_KEYS
    )
    specs = [
        resolve_sequence_spec(
            args,
            dataset=dataset,
            split=split,
            seq=seq,
            eval_root=eval_root,
            output_dir=output_dir,
        )
        for seq in seqs
    ]
    rows_by_seq: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(specs, start=1):
        seq = spec["seq"]
        print(
            f"[{index}/{len(seqs)}] {args.baseline} {dataset}/{split} seq_{seq}",
            flush=True,
        )
        metrics, cache_status = evaluate_or_load_sequence(
            args,
            spec,
            dataset=dataset,
            split=split,
            expected_fps=expected_fps,
            cache_root=cache_root,
            allow_legacy_promotion=True,
        )
        metrics["metrics_json"] = metrics["sequence_cache"]["path"]
        rows_by_seq[seq] = metrics
        print(
            f"[sequence-cache] {cache_status}: {args.baseline} "
            f"{dataset}/{split} seq_{seq}",
            flush=True,
        )
        print(
            f"[{index}/{len(seqs)}] seq_{seq} mpvpe={metrics.get('mpvpe_abs_mm')} "
            f"valid={metrics.get('valid_hand_frames')}",
            flush=True,
        )

    # Guard against a source package/checkpoint being replaced between the
    # first cache hit and report aggregation. Detector artifacts themselves
    # are additionally pinned for the entire estimator read above.
    for stabilization_round in range(4):
        stale_specs = []
        for spec in specs:
            with detector_read_lock(spec["bbox_sample_path"]):
                identity = current_sequence_identity(
                    args,
                    spec,
                    dataset=dataset,
                    split=split,
                    expected_fps=expected_fps,
                )
            metadata = rows_by_seq[spec["seq"]].get("sequence_cache", {})
            if metadata.get("identity") != identity:
                stale_specs.append(spec)
        if not stale_specs:
            break
        if stabilization_round == 3:
            raise RuntimeError(
                f"Inputs for {dataset}/{split} kept changing during final validation"
            )
        print(
            f"[sequence-cache] final validation found {len(stale_specs)} "
            f"changed sequence(s), stabilization round {stabilization_round + 1}/3",
            flush=True,
        )
        for spec in stale_specs:
            metrics, cache_status = evaluate_or_load_sequence(
                args,
                spec,
                dataset=dataset,
                split=split,
                expected_fps=expected_fps,
                cache_root=cache_root,
                allow_legacy_promotion=False,
            )
            metrics["metrics_json"] = metrics["sequence_cache"]["path"]
            rows_by_seq[spec["seq"]] = metrics
            print(
                f"[sequence-cache] {cache_status}: stabilized "
                f"{dataset}/{split} seq_{spec['seq']}",
                flush=True,
            )
    rows = [rows_by_seq[seq] for seq in seqs]

    aggregate = weighted_average(rows, metric_keys)
    fps_values = {
        float(row["eval_fps"]) for row in rows if row.get("eval_fps") is not None
    }
    report_fps = next(iter(fps_values)) if len(fps_values) == 1 else None
    fps_sources = {
        str(row["eval_fps_source"])
        for row in rows
        if row.get("eval_fps_source") is not None
    }
    report_fps_source = next(iter(fps_sources)) if len(fps_sources) == 1 else None
    joint_definitions = {
        str(row["joint_definition"])
        for row in rows
        if row.get("joint_definition") is not None
    }
    report_joint_definition = (
        next(iter(joint_definitions)) if len(joint_definitions) == 1 else None
    )
    gt_geometry_schemas = {
        str(row["gt_geometry_schema"])
        for row in rows
        if row.get("gt_geometry_schema") is not None
    }
    if len(gt_geometry_schemas) != 1:
        raise ValueError(
            f"Expected one GT geometry schema for {dataset}/{split}, got "
            f"{sorted(gt_geometry_schemas)}"
        )
    aggregate["eval_fps"] = report_fps

    return {
        "kind": f"{args.baseline}-image-baseline-existing-samples",
        "baseline": args.baseline,
        "dataset": dataset,
        "split": split,
        "eval_root": str(eval_root),
        "h5_root": str(args.h5_root),
        "bbox_h5_root": (
            str(args.bbox_h5_root) if args.bbox_h5_root is not None else None
        ),
        "gt_h5_root": (
            str(args.gt_h5_root)
            if getattr(args, "gt_h5_root", None) is not None
            else None
        ),
        "frame_cache_root": (
            str(args.frame_cache_root) if args.frame_cache_root is not None else None
        ),
        "sequence_cache_root": str(cache_root),
        "protocol": getattr(args, "protocol", None),
        "output_dir": str(output_dir),
        "seqs": seqs,
        "num_seqs": len(seqs),
        "world_alignment_schema": (
            PSEUDO_WORLD_ALIGNMENT_SCHEMA
            if getattr(args, "eval_world", False)
            else None
        ),
        "world_metric_coordinate_frame": (
            PSEUDO_WORLD_COORDINATE_FRAME
            if getattr(args, "eval_world", False)
            else None
        ),
        "world_alignment_transform": (
            "Sim(3)" if getattr(args, "eval_world", False) else None
        ),
        "w_alignment_reference": (
            "first_two_valid_frames_independently_per_hand"
            if getattr(args, "eval_world", False)
            else None
        ),
        "wa_alignment_reference": (
            "all_valid_frames_independently_per_hand"
            if getattr(args, "eval_world", False)
            else None
        ),
        "metric_keys": list(metric_keys),
        "aggregate": aggregate,
        "per_seq": rows,
        "note": (
            "Uses packaged H5 camera inputs and mask/hand_valid_mask. EgoDex uses joints_3d_c GT "
            "and extracts its source MP4 into a persistent per-sequence frame cache. When "
            "gt_h5_root is set, evaluation GT geometry/masks are overridden from that H5 "
            "tree. When bbox_h5_root is set, bbx_xys is overridden afterwards. "
            "With --eval-world, W/WA are measured in fixed c0 pseudo-world coordinates "
            "with an independent sequence-wide Sim(3) per hand; W fits each hand's "
            "first two valid frames and WA fits all valid frames for that hand."
        ),
        "eval_world": bool(getattr(args, "eval_world", False)),
        "eval_fps": report_fps,
        "eval_fps_source": report_fps_source,
        "joint_definition": report_joint_definition,
        "gt_geometry_schema": next(iter(gt_geometry_schemas)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate WiLoR/HaWoR on image-attached H5 files for an existing eval sample set."
    )
    parser.add_argument("--baseline", choices=["wilor", "hawor"], required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument(
        "--bbox-h5-root",
        type=Path,
        help="Optional H5 root that supplies bbx_xys while --h5-root supplies image inputs.",
    )
    parser.add_argument(
        "--gt-h5-root",
        type=Path,
        help=(
            "Optional authoritative GT H5 root. MANO/joint geometry and GT validity masks "
            "come from this tree while image paths and camera inputs remain from --h5-root."
        ),
    )
    parser.add_argument("--dataset")
    parser.add_argument("--split")
    parser.add_argument(
        "--protocol",
        choices=["detector", "gt", "unspecified"],
        default="unspecified",
        help="Bounding-box protocol; included in the per-sequence cache identity.",
    )
    parser.add_argument(
        "--seq",
        action="append",
        help="Seq id to run. Defaults to all seq_* under eval-root.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument(
        "--sequence-cache-root",
        type=Path,
        help=(
            "Run-independent per-sequence metric cache. Defaults to "
            "reports/baseline_sequence_cache/v1."
        ),
    )
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument(
        "--frame-cache-root",
        type=Path,
        help="Optional EgoDex frame-cache root; defaults to each eval seq's .work/egodex_frames.",
    )
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hand", choices=["right", "left", "both"], default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute requested sequence metrics even when the global cache matches.",
    )
    parser.add_argument(
        "--fps", type=float, help="Override the dataset FPS used by acceleration error."
    )
    parser.add_argument(
        "--eval-world",
        action="store_true",
        help="Also compute c0 pseudo-world HaWoR W/WA-MPJPE with Sim(3).",
    )

    parser.add_argument("--wilor-root", type=Path, default=DEFAULT_WILOR_ROOT)
    parser.add_argument(
        "--wilor-checkpoint",
        type=Path,
        default=DEFAULT_WILOR_ROOT / "pretrained_models" / "wilor_final.ckpt",
    )
    parser.add_argument(
        "--manotorch-site-packages", default=os.environ.get("MANOTORCH_SITE_PACKAGES")
    )
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument(
        "--camera-mode", choices=["true-k", "wilor-demo"], default="true-k"
    )
    parser.add_argument("--fast", action="store_true")

    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument(
        "--hawor-checkpoint",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights" / "hawor" / "checkpoints" / "hawor.ckpt",
    )
    parser.add_argument("--min-chunk-len", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    out_json = args.out_json
    if out_json is None:
        dataset = report["dataset"]
        split = report["split"]
        out_json = (
            ROOT_DIR
            / "reports"
            / f"{args.eval_root.name}_{dataset}_{split}_{args.baseline}_image_baseline.json"
        )
    save_json(out_json, report)
    print(out_json, flush=True)


if __name__ == "__main__":
    main()
