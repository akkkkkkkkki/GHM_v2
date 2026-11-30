#!/usr/bin/env python3
"""Run sidecar-routed regression-clamped diffusion infill on ARCTIC windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import compose_config, instantiate_model  # noqa: E402
from script.demo import apply_visual_sidecar  # noqa: E402
from script.eval_metrics.build_hot3d_c0_infill_no_post import (  # noqa: E402
    manifest_case_id,
    sequence_directory_name,
)
from script.eval_metrics.diffusion_steps import configure_model_diffusion_steps  # noqa: E402
from script.eval_metrics.direct_regression import resolve_device  # noqa: E402
from script.eval_metrics.run_hot3d_diffusion_inpaint_model import (  # noqa: E402
    prediction_current,
    run_one,
)
from script.eval_metrics.run_hot3d_hawor_missing_model import (  # noqa: E402
    strict_clear_missing_conditions,
)


DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "hot3d_filled_yolo_fixed_imgspan_prev_local_egodex_show3d_8gpu_b16_"
    "resume_epoch189_20260823_140934/checkpoints/"
    "epoch209-val_loss_total476.4788.ckpt"
)


def _stable_case_seed(base_seed: int, case_id: str) -> int:
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return int(base_seed) + int.from_bytes(digest[:4], "little") % 1_000_000


def _condition_mask(sample: dict[str, Any]) -> torch.Tensor:
    mask = sample.get("mask")
    if not isinstance(mask, dict):
        raise KeyError("ARCTIC sample.mask is required")
    bbox = torch.as_tensor(mask["has_bbx_mask"]).bool()
    feature = torch.as_tensor(mask["has_f_imgseq_mask"]).bool()
    if bbox.ndim != 2 or tuple(bbox.shape) != tuple(feature.shape) or bbox.shape[1] != 2:
        raise ValueError(
            "Expected sidecar condition masks shaped (F,2), got "
            f"{tuple(bbox.shape)} and {tuple(feature.shape)}"
        )
    return bbox & feature


def _materialize_input(
    row: dict[str, Any],
    input_root: Path,
    *,
    case_field: str,
) -> tuple[str, Path, Path, Path, dict[str, int]]:
    case_id = manifest_case_id(row, case_field)
    source_h5 = Path(str(row["output_h5"])).expanduser().resolve()
    sidecar_h5 = Path(str(row["sidecar_h5"])).expanduser().resolve()
    if not source_h5.is_file():
        raise FileNotFoundError(source_h5)
    if not sidecar_h5.is_file():
        raise FileNotFoundError(sidecar_h5)

    sample = load_data(source_h5)
    apply_visual_sidecar(sample, sidecar_h5)
    condition = _condition_mask(sample)
    valid_value = sample.get("mask", {}).get("hand_valid_mask")
    valid = (
        torch.ones_like(condition)
        if valid_value is None
        else torch.as_tensor(valid_value).bool()
    )
    if tuple(valid.shape) != tuple(condition.shape):
        raise ValueError(
            f"hand_valid_mask {tuple(valid.shape)} != condition {tuple(condition.shape)}"
        )
    input_dir = (
        input_root
        / "arctic"
        / "test"
        / sequence_directory_name(case_id)
        / "inputs/gt"
    )
    input_dir.mkdir(parents=True, exist_ok=True)
    sample_path = input_dir / "sample.pt"
    torch.save(sample, sample_path)
    reference = torch.as_tensor(
        sample["mask"]["reference_has_bbx_mask"]
    ).bool()
    missing_frames = [
        {
            "frame_offset": int(frame_offset),
            "side_index": int(side_index),
        }
        for frame_offset, side_index in torch.nonzero(
            ~reference,
            as_tuple=False,
        ).tolist()
    ]
    strict_stats = strict_clear_missing_conditions(
        sample_path,
        missing_frames,
    )
    residual = {
        key: value
        for key, value in strict_stats.items()
        if key != "missing" and value
    }
    if residual:
        raise RuntimeError(f"ARCTIC strict missing clear failed: {strict_stats}")
    sample = torch.load(sample_path, map_location="cpu", weights_only=False)
    condition = _condition_mask(sample)
    stats = {
        "valid_hand_frames": int(valid.sum().item()),
        "direct_hand_frames": int((valid & condition).sum().item()),
        "infill_hand_frames": int((valid & ~condition).sum().item()),
    }
    return case_id, source_h5, sidecar_h5, input_dir, stats


def _cache_current(
    prediction_dir: Path,
    checkpoint: Path,
    *,
    diffusion_steps: int,
    seed: int,
    source_h5: Path,
    sidecar_h5: Path,
    force: bool,
) -> bool:
    if not prediction_current(
        prediction_dir,
        checkpoint,
        diffusion_steps=diffusion_steps,
        seed=seed,
        force=force,
    ):
        return False
    prediction_path = prediction_dir / "predict_output.pt"
    return prediction_path.stat().st_mtime_ns >= max(
        source_h5.stat().st_mtime_ns,
        sidecar_h5.stat().st_mtime_ns,
    )


def _instantiate(
    checkpoint: Path,
    device: torch.device,
    diffusion_steps: int,
) -> Any:
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=checkpoint,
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
    model, _ = instantiate_model(compose_config(config_args), checkpoint, device)
    configure_model_diffusion_steps(model, diffusion_steps)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prediction-name", default="ours_diffusion_inpaint_all")
    parser.add_argument("--case-field", default="case_id")
    parser.add_argument("--diffusion-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.diffusion_steps <= 0:
        raise ValueError("--diffusion-steps must be positive")
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("--shard-index must be in [0, shard-count)")

    checkpoint = args.ckpt_path.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = list(manifest.get("sequences", manifest.get("windows", [])))
    if args.limit is not None:
        rows = rows[: args.limit]
    rows = [
        row
        for index, row in enumerate(rows)
        if index % args.shard_count == args.shard_index
    ]
    if not rows:
        print(f"No ARCTIC cases assigned to shard {args.shard_index}.")
        return

    output_root = args.output_root.expanduser().resolve()
    source_run = output_root / "run"
    input_root = output_root / "eval_out"
    pending: list[tuple[str, Path, Path, int]] = []
    totals = {
        "valid_hand_frames": 0,
        "direct_hand_frames": 0,
        "infill_hand_frames": 0,
    }
    for row in rows:
        case_id, source_h5, sidecar_h5, input_dir, stats = _materialize_input(
            row,
            input_root,
            case_field=args.case_field,
        )
        for key, value in stats.items():
            totals[key] += value
        case_seed = _stable_case_seed(args.seed, case_id)
        prediction_dir = (
            source_run
            / "arctic"
            / "test"
            / sequence_directory_name(case_id)
            / "predictions"
            / args.prediction_name
        )
        if not _cache_current(
            prediction_dir,
            checkpoint,
            diffusion_steps=args.diffusion_steps,
            seed=case_seed,
            source_h5=source_h5,
            sidecar_h5=sidecar_h5,
            force=args.force,
        ):
            pending.append((case_id, input_dir, prediction_dir, case_seed))

    print(
        f"[ARCTIC sidecar routing] cases={len(rows)} pending={len(pending)} "
        f"direct={totals['direct_hand_frames']} infill={totals['infill_hand_frames']}",
        flush=True,
    )
    if not pending:
        print("All requested ARCTIC diffusion-inpaint predictions are current.")
        return

    device = resolve_device(args.device)
    model = _instantiate(checkpoint, device, args.diffusion_steps)
    for index, (case_id, input_dir, prediction_dir, case_seed) in enumerate(
        pending,
        start=1,
    ):
        torch.manual_seed(case_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(case_seed)
        run_one(
            model,
            input_dir,
            prediction_dir,
            device,
            checkpoint,
            diffusion_steps=args.diffusion_steps,
            seed=case_seed,
        )
        print(
            f"[ARCTIC predict {index}/{len(pending)}] {case_id}",
            flush=True,
        )

    print(f"run_root={source_run}", flush=True)


if __name__ == "__main__":
    main()
