#!/usr/bin/env python3
"""Compute pred-cam statistics from the effective training mixture.

Unlike ``compute_pred_cam_stats.py``, this script consumes an experiment config
and mirrors the views seen in one training epoch:

* regular sources use ``HandDataset``'s keep-first uniform downsampling;
* reconstruction sources use the configured sliding windows, including the
  explicit tail window;
* external visual sidecars override bbox/masks exactly as in ``HandDataset``;
* when enabled, one temporally coherent bbox perturbation is sampled per view
  and hand from the experiment's ``bbx_augmentation`` block.

HaMeR's crop-only ``rescale_factor`` is intentionally not applied here.  The
camera target and its loss are functions of the augmented ``bbx_xys`` itself.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import torch
from hydra import compose, initialize_config_dir


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from model.utils.bbx_augmentation import augment_bbx_xys  # noqa: E402
from dataset.hand_dataset import (  # noqa: E402
    build_external_imgseq_index,
    external_imgseq_key_candidates,
    external_sidecar_window_bounds,
    load_external_visual_sidecar,
    slice_external_visual_sidecar,
)
from script.compute_pred_cam_stats import (  # noqa: E402
    PRED_CAM_DIM_PER_HAND,
    PRED_CAM_DIM_TOTAL,
    RunningStats,
    merge_stats,
    to_jsonable,
)
from script.config_utils import (  # noqa: E402
    maybe_merge_experiment_config,
    maybe_merge_local_config,
)
from script.train_minimal import DatasetSource, resolve_train_sources  # noqa: E402


DEFAULT_EXPERIMENT = "cam0_rel_c0_vel_mix_v6_online_hamer"
DEFAULT_OUTPUT = REPO_ROOT / "tmp" / "pred_cam_stats_v6_bbxaug.json"
JOINT_ROOT_DATASETS = {"egodex"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute augmentation-aware pred_cam statistics for a training experiment."
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--limit-files-per-source",
        type=int,
        default=0,
        help="Debug-only source file limit. Zero scans the complete mixture.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N source files. Zero disables progress messages.",
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Record and skip unreadable files instead of failing the statistics build.",
    )
    return parser.parse_args()


def load_experiment_cfg(experiment: str):
    with initialize_config_dir(
        version_base="1.3",
        config_dir=str(REPO_ROOT / "conf"),
    ):
        cfg = compose(config_name="config")
    cfg = maybe_merge_local_config(cfg)
    return maybe_merge_experiment_config(cfg, experiment)


def canonical_dataset_name(data_dir: Path) -> str:
    if data_dir.name in {"train", "val", "test"}:
        return data_dir.parent.name
    return data_dir.name


def uniform_indices_keep_first(length: int, max_frames: int | None) -> np.ndarray:
    """Mirror ``HandDataset._uniform_indices_keep_first`` exactly."""
    if max_frames is None or length <= max_frames:
        return np.arange(length, dtype=np.int64)
    if max_frames <= 1:
        return np.zeros(1, dtype=np.int64)
    tail = torch.linspace(
        1,
        length - 1,
        steps=max_frames - 1,
        dtype=torch.float32,
    ).to(dtype=torch.long)
    return torch.cat([torch.zeros(1, dtype=torch.long), tail]).numpy()


def sliding_windows(
    length: int,
    window_size: int,
    stride: int,
    include_short: bool,
) -> list[slice]:
    """Mirror ``SlidingWindowHandDataset._build_windows`` for one sequence."""
    if length <= 0:
        return []
    if length < window_size:
        return [slice(0, length)] if include_short else []

    starts = list(range(0, length - window_size + 1, stride))
    tail_start = length - window_size
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return [
        slice(start, start + window_size)
        for start in sorted(set(int(value) for value in starts))
    ]


def source_view_selectors(source: DatasetSource, length: int) -> list[slice | np.ndarray]:
    if source.sliding_window is None:
        return [uniform_indices_keep_first(length, source.max_frames)]

    window_cfg = source.sliding_window
    return sliding_windows(
        length,
        window_size=int(window_cfg["window_size"]),
        stride=int(window_cfg["stride"]),
        include_short=bool(window_cfg["include_short"]),
    )


def select_time_major(value: np.ndarray, selector: slice | np.ndarray, length: int) -> np.ndarray:
    if value.ndim > 0 and int(value.shape[0]) == length:
        return value[selector]
    return value


def normalize_hand_mask(value: np.ndarray, length: int, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.bool_)
    if value.shape == (length,):
        return np.broadcast_to(value[:, None], (length, 2)).copy()
    if value.shape == (length, 1):
        return np.broadcast_to(value, (length, 2)).copy()
    if value.shape == (2, length):
        value = value.T
    if value.shape != (length, 2):
        raise ValueError(f"Expected {name} shape {(length, 2)}, got {value.shape}")
    return value


def _decode_attr(value: Any) -> Any:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def load_sequence_geometry(path: Path, dataset_name: str) -> dict[str, Any]:
    with h5py.File(path, "r") as h5_file:
        bbox = np.asarray(h5_file["bbx_xys"], dtype=np.float32)
        if bbox.ndim != 3 or bbox.shape[1:] != (2, 3):
            raise ValueError(f"Expected bbx_xys (F,2,3) in {path}, got {bbox.shape}")
        length = int(bbox.shape[0])

        K_fullimg = np.asarray(h5_file["K_fullimg"], dtype=np.float32)
        if K_fullimg.shape[-2:] != (3, 3):
            raise ValueError(f"Unexpected K_fullimg shape in {path}: {K_fullimg.shape}")

        if "mask/hand_valid_mask" in h5_file:
            hand_valid = normalize_hand_mask(
                np.asarray(h5_file["mask/hand_valid_mask"]),
                length,
                "hand_valid_mask",
            )
        else:
            hand_valid = np.ones((length, 2), dtype=np.bool_)

        if "mask/has_bbx_mask" in h5_file:
            has_bbox = normalize_hand_mask(
                np.asarray(h5_file["mask/has_bbx_mask"]),
                length,
                "has_bbx_mask",
            )
        else:
            has_bbox = np.isfinite(bbox).all(axis=-1) & (bbox[..., 2] > 0)

        if dataset_name in JOINT_ROOT_DATASETS:
            joints_3d_c = np.asarray(h5_file["joints_3d_c"], dtype=np.float32)
            if joints_3d_c.ndim != 4 or joints_3d_c.shape[:2] != (length, 2):
                raise ValueError(
                    f"Expected joints_3d_c (F,2,J,3) in {path}, got {joints_3d_c.shape}"
                )
            transl = joints_3d_c[..., 0, :]
            root_valid = np.isfinite(transl).all(axis=-1) & (transl[..., 2] > 0.05)
        else:
            transl = np.asarray(h5_file["mano_params_c/transl"], dtype=np.float32)
            if transl.shape != (length, 2, 3):
                raise ValueError(
                    f"Expected mano_params_c/transl {(length, 2, 3)} in {path}, "
                    f"got {transl.shape}"
                )
            root_valid = np.ones((length, 2), dtype=np.bool_)

        external_sample: dict[str, Any] = {
            "length": length,
            "join_key": str(_decode_attr(h5_file.attrs.get("join_key", path.stem))),
            "meta": {},
        }
        for name in ("window_start", "window_end", "source_length"):
            if name in h5_file.attrs:
                external_sample[name] = int(h5_file.attrs[name])
        if "meta" in h5_file and "seq_idx" in h5_file["meta"].attrs:
            external_sample["meta"]["seq_idx"] = _decode_attr(
                h5_file["meta"].attrs["seq_idx"]
            )

    return {
        "bbox": bbox,
        "K_fullimg": K_fullimg,
        "transl": transl,
        "hand_valid": hand_valid,
        "has_bbox": has_bbox,
        "root_valid": root_valid,
        "external_sample": external_sample,
    }


def apply_external_bbox_overlay(
    payload: dict[str, Any],
    external_index: dict[str, Path],
    source_path: Path,
) -> dict[str, Any]:
    """Apply the bbox/masks used by an external HaMeR detector sidecar."""
    sample = payload["external_sample"]
    key = str(sample["join_key"])
    candidates = external_imgseq_key_candidates(sample, key)
    sidecar_path = next(
        (external_index[candidate] for candidate in candidates if candidate in external_index),
        None,
    )
    if sidecar_path is None:
        raise KeyError(
            f"No external visual sidecar for {source_path}; "
            f"tried keys={candidates}"
        )

    sidecar = load_external_visual_sidecar(
        sidecar_path,
        include_f_imgseq=False,
    )
    bbox = sidecar.get("bbx_xys")
    if not torch.is_tensor(bbox) or bbox.ndim != 3 or tuple(bbox.shape[1:]) != (2, 3):
        raise RuntimeError(
            f"Unexpected external bbx_xys in {sidecar_path}: "
            f"{type(bbox)} {getattr(bbox, 'shape', None)}"
        )
    external_length = int(bbox.shape[0])
    sample_length = int(payload["bbox"].shape[0])
    start, end = external_sidecar_window_bounds(
        sample,
        external_length=external_length,
        sample_length=sample_length,
        key=key,
        path=sidecar_path,
    )
    if start != 0 or end != external_length:
        sidecar = slice_external_visual_sidecar(
            sidecar,
            start,
            end,
            external_length,
        )
        bbox = sidecar["bbx_xys"]

    mask_payload = sidecar.get("mask", {})
    has_bbox = mask_payload.get("has_bbx_mask")
    has_feature = mask_payload.get("has_f_imgseq_mask")
    if has_bbox is None:
        has_bbox = torch.isfinite(bbox).all(dim=-1) & (bbox[..., 2] > 0)
    else:
        has_bbox = torch.as_tensor(has_bbox, dtype=torch.bool)
    if has_feature is not None:
        has_bbox = has_bbox & torch.as_tensor(has_feature, dtype=torch.bool)
    has_bbox = (
        has_bbox
        & torch.isfinite(bbox).all(dim=-1)
        & (bbox[..., 2] > 0)
    )
    if tuple(bbox.shape) != tuple(payload["bbox"].shape):
        raise RuntimeError(
            f"External bbox shape mismatch for {source_path}: "
            f"{tuple(bbox.shape)} vs {tuple(payload['bbox'].shape)}"
        )

    result = dict(payload)
    result["bbox"] = bbox.numpy().astype(np.float32, copy=False)
    result["has_bbox"] = has_bbox.numpy().astype(np.bool_, copy=False)
    result["external_sidecar"] = str(sidecar_path)
    return result


def update_stats_for_view(
    stats: RunningStats,
    payload: dict[str, np.ndarray],
    selector: slice | np.ndarray,
    *,
    encoder: MANOEnDecoder,
    device: torch.device,
    generator: torch.Generator,
    augmentation: dict[str, float] | None,
) -> int:
    source_length = int(payload["bbox"].shape[0])
    bbox = torch.from_numpy(
        select_time_major(payload["bbox"], selector, source_length)
    ).to(device=device, dtype=torch.float32)
    transl = torch.from_numpy(
        select_time_major(payload["transl"], selector, source_length)
    ).to(device=device, dtype=torch.float32)
    K_fullimg = torch.from_numpy(
        select_time_major(payload["K_fullimg"], selector, source_length)
    ).to(device=device, dtype=torch.float32)
    hand_valid = torch.from_numpy(
        select_time_major(payload["hand_valid"], selector, source_length)
    ).to(device=device, dtype=torch.bool)
    has_bbox = torch.from_numpy(
        select_time_major(payload["has_bbox"], selector, source_length)
    ).to(device=device, dtype=torch.bool)
    root_valid = torch.from_numpy(
        select_time_major(payload["root_valid"], selector, source_length)
    ).to(device=device, dtype=torch.bool)

    if augmentation is not None:
        bbox, _ = augment_bbx_xys(
            bbox.unsqueeze(0),
            valid_mask=has_bbox.unsqueeze(0),
            probability=augmentation["probability"],
            scale_min=augmentation["scale_min"],
            scale_max=augmentation["scale_max"],
            center_shift_factor=augmentation["center_shift_factor"],
            generator=generator,
        )
        bbox = bbox.squeeze(0)

    pred_cam = encoder.get_a_pred_cam(
        transl.unsqueeze(0),
        bbox.unsqueeze(0),
        K_fullimg.unsqueeze(0),
    ).squeeze(0)
    pred_cam = torch.nan_to_num(pred_cam, nan=-1.0, posinf=-1.0, neginf=-1.0)
    valid = (
        hand_valid
        & has_bbox
        & root_valid
        & torch.isfinite(bbox).all(dim=-1)
        & (bbox[..., 2] > 0)
        & torch.isfinite(pred_cam).all(dim=-1)
    )

    stats.update_block(pred_cam[:, 0][valid[:, 0]], 0, PRED_CAM_DIM_PER_HAND)
    stats.update_block(
        pred_cam[:, 1][valid[:, 1]],
        PRED_CAM_DIM_PER_HAND,
        PRED_CAM_DIM_TOTAL,
    )
    stats.num_files += 1
    stats.num_sequences += 1
    stats.num_frames += int(bbox.shape[0])
    return int(bbox.shape[0])


def augmentation_from_cfg(cfg) -> dict[str, float] | None:
    raw_cfg = cfg.model.model_cfg.get("bbx_augmentation")
    if raw_cfg is None or not bool(raw_cfg.get("enabled", False)):
        return None
    return {
        "probability": float(raw_cfg.get("probability", 0.7)),
        "scale_min": float(raw_cfg.get("scale_min", 0.7)),
        "scale_max": float(raw_cfg.get("scale_max", 1.4)),
        "center_shift_factor": float(raw_cfg.get("center_shift_factor", 0.15)),
    }


def atomic_save_json(output: dict[str, Any], path: Path) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.building")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(to_jsonable(output), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def record_error(stats: RunningStats, path: Path, exc: Exception) -> None:
    stats.skipped_files += 1
    if len(stats.error_examples) < 20:
        stats.error_examples.append({"path": str(path), "error": repr(exc)})


def main() -> None:
    args = parse_args()
    if args.limit_files_per_source < 0:
        raise ValueError("--limit-files-per-source must be >= 0")
    if args.progress_every < 0:
        raise ValueError("--progress-every must be >= 0")

    cfg = load_experiment_cfg(args.experiment)
    sources = resolve_train_sources(cfg)
    augmentation = augmentation_from_cfg(cfg)
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    encoder = MANOEnDecoder(clip_std=False).to(device).eval()

    stats_by_dataset: dict[str, RunningStats] = defaultdict(
        lambda: RunningStats(dim=PRED_CAM_DIM_TOTAL)
    )
    source_summaries: list[dict[str, Any]] = []
    unique_files_by_dataset: dict[str, set[str]] = defaultdict(set)

    for source_index, source in enumerate(sources):
        data_dir = source.data_dir.expanduser().resolve()
        dataset_name = canonical_dataset_name(data_dir)
        external_index = None
        if source.external_imgseq_root is not None:
            split = data_dir.name if data_dir.name in {"train", "val", "test"} else None
            external_index = build_external_imgseq_index(
                dataset_name,
                source.external_imgseq_root,
                split,
            )
        files = sorted(data_dir.glob("*.h5"))
        if args.limit_files_per_source > 0:
            files = files[: args.limit_files_per_source]
        if not files:
            raise RuntimeError(f"No HDF5 files found for source {source.name}: {data_dir}")

        source_views = 0
        source_frames = 0
        source_errors = 0
        dataset_stats = stats_by_dataset[dataset_name]
        print(
            f"[{source_index + 1}/{len(sources)}] {source.name}: "
            f"dataset={dataset_name} files={len(files)}",
            flush=True,
        )

        for file_index, path in enumerate(files, start=1):
            unique_files_by_dataset[dataset_name].add(str(path.resolve()))
            try:
                payload = load_sequence_geometry(path, dataset_name)
                if external_index is not None:
                    payload = apply_external_bbox_overlay(
                        payload,
                        external_index,
                        path,
                    )
                selectors = source_view_selectors(source, int(payload["bbox"].shape[0]))
                for selector in selectors:
                    source_frames += update_stats_for_view(
                        dataset_stats,
                        payload,
                        selector,
                        encoder=encoder,
                        device=device,
                        generator=generator,
                        augmentation=augmentation,
                    )
                    source_views += 1
            except Exception as exc:
                source_errors += 1
                record_error(dataset_stats, path, exc)
                if not args.skip_errors:
                    raise RuntimeError(f"Failed to process {path}: {exc}") from exc

            if args.progress_every and (
                file_index == len(files) or file_index % args.progress_every == 0
            ):
                print(
                    f"  {file_index}/{len(files)} files, "
                    f"views={source_views}, frames={source_frames}",
                    flush=True,
                )

        source_summaries.append(
            {
                "name": source.name,
                "dataset": dataset_name,
                "data_dir": str(data_dir),
                "files": len(files),
                "views": source_views,
                "frames": source_frames,
                "errors": source_errors,
                "max_frames": source.max_frames,
                "sliding_window": source.sliding_window,
                "external_imgseq_root": (
                    str(source.external_imgseq_root.expanduser().resolve())
                    if source.external_imgseq_root is not None
                    else None
                ),
            }
        )

    output: dict[str, Any] = {
        "meta": {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "experiment": args.experiment,
            "seed": args.seed,
            "device": str(device),
            "augmentation": augmentation,
            "sampling": {
                "regular_sources": "keep-first uniform downsampling",
                "reconstruction_sources": "configured sliding windows including tail",
                "augmentation_scope": (
                    "one draw per source view and hand, shared over time"
                    if augmentation is not None
                    else "disabled"
                ),
                "dataset_weighting": "one pass over every configured train-source view",
            },
            "source_formula": "MANOEnDecoder.get_a_pred_cam",
            "hamer_rescale_applied": False,
            "joint_root_datasets": sorted(JOINT_ROOT_DATASETS),
            "feature_order": [
                "left_s",
                "left_tx",
                "left_ty",
                "right_s",
                "right_tx",
                "right_ty",
            ],
            "limit_files_per_source": args.limit_files_per_source,
            "sources": source_summaries,
        }
    }

    for dataset_name, stats in sorted(stats_by_dataset.items()):
        finalized = stats.finalize()
        finalized["num_unique_source_files"] = len(unique_files_by_dataset[dataset_name])
        finalized["num_sample_views"] = stats.num_sequences
        output[dataset_name] = finalized

    global_stats = merge_stats(
        list(stats_by_dataset.values()),
        dim=PRED_CAM_DIM_TOTAL,
    ).finalize()
    global_stats["num_unique_source_files"] = len(
        set().union(*unique_files_by_dataset.values())
    )
    global_stats["num_sample_views"] = sum(
        stats.num_sequences for stats in stats_by_dataset.values()
    )
    output["global"] = global_stats

    atomic_save_json(output, args.output)
    print(
        f"Saved {args.output}: views={global_stats['num_sample_views']} "
        f"frames={global_stats['num_frames']} "
        f"left={int(global_stats['count'][0])} "
        f"right={int(global_stats['count'][PRED_CAM_DIM_PER_HAND])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
