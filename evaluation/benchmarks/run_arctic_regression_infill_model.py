#!/usr/bin/env python3
"""Run one-pass sequence regression for ARCTIC missing-hand windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo.common import (  # noqa: E402
    compose_config,
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
)
from script.eval_metrics.direct_regression import (  # noqa: E402
    infer_text,
    resolve_device,
)
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    atomic_json,
    atomic_torch_save,
    squeeze_cpu,
)
from script.eval_metrics.inference_cache import (  # noqa: E402
    cache_fingerprint_matches,
    inference_code_fingerprint,
)
from script.eval_metrics.run_arctic_diffusion_inpaint_model import (  # noqa: E402
    _condition_mask,
    _materialize_input,
)


SCHEMA = "arctic_regression_infill_prediction_v1"
PROTOCOL = "one_pass_regression_missing_infill"
PROTOCOL_VERSION = 1
PREDICTION_NAME = "ours_regression_infill"


@lru_cache(maxsize=1)
def regression_inference_code_fingerprint() -> dict[str, object]:
    return inference_code_fingerprint(
        "script/eval_metrics/run_arctic_regression_infill_model.py",
        extra_relative_paths=(
            "script/eval_metrics/run_arctic_diffusion_inpaint_model.py",
            "script/eval_metrics/direct_regression.py",
            "script/demo.py",
        ),
    )


def stable_case_seed(base_seed: int, case_id: str) -> int:
    digest = hashlib.sha256(case_id.encode("utf-8")).digest()
    return int(base_seed) + int.from_bytes(digest[:4], "little") % 1_000_000


def instantiate_regression_model(checkpoint: Path, device: torch.device) -> Any:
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
    return model


def prediction_current(
    prediction_dir: Path,
    checkpoint: Path,
    *,
    source_h5: Path,
    sidecar_h5: Path,
    force: bool,
) -> bool:
    prediction_path = prediction_dir / "predict_output.pt"
    sample_path = prediction_dir / "sample.pt"
    metadata_path = prediction_dir / "regression_infill_meta.json"
    if force or not all(
        path.is_file() for path in (prediction_path, sample_path, metadata_path)
    ):
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cached_checkpoint = Path(str(metadata["checkpoint_path"])).resolve()
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False
    if not cache_fingerprint_matches(
        metadata,
        regression_inference_code_fingerprint(),
    ):
        return False
    newest_input = max(
        checkpoint.stat().st_mtime_ns,
        source_h5.stat().st_mtime_ns,
        sidecar_h5.stat().st_mtime_ns,
    )
    return (
        cached_checkpoint == checkpoint.resolve()
        and metadata.get("protocol") == PROTOCOL
        and int(metadata.get("protocol_version", -1)) == PROTOCOL_VERSION
        and prediction_path.stat().st_mtime_ns >= newest_input
        and sample_path.stat().st_mtime_ns >= max(
            source_h5.stat().st_mtime_ns,
            sidecar_h5.stat().st_mtime_ns,
        )
    )


def run_one(
    model: Any,
    input_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    checkpoint: Path,
    *,
    case_id: str,
    seed: int,
) -> None:
    sample_path = input_dir / "sample.pt"
    raw_sample = load_pt(sample_path)
    normalize_sample_inplace(raw_sample)
    text = infer_text(raw_sample, None)
    batch = prepare_demo_sample(raw_sample, text=text, mode="reconstruction")
    batch = move_to_device(batch, device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        model.prepare_batch(batch, mode=None)
        batch = model.create_condition_mask(
            batch,
            cond_mask_cfg=model.model_cfg.get("condition_mask", {}),
            mode=None,
            train=False,
        )
        regression_output = model.pipeline.diffusion.forward_regression_test(batch)
        regression_decode = model.endecoder.decode(
            regression_output["pred_x_start"]
        )

    observed = _condition_mask(raw_sample)
    payload = {
        "schema": SCHEMA,
        "protocol": PROTOCOL,
        "encode_type": str(model.endecoder.encode_type),
        "regression_decode_dict": squeeze_cpu(regression_decode),
        "observed_hand_mask": observed.detach().cpu(),
        "case_id": case_id,
    }
    prediction_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(prediction_dir / "predict_output.pt", payload)
    atomic_torch_save(prediction_dir / "sample.pt", raw_sample)
    atomic_json(
        prediction_dir / "regression_infill_meta.json",
        {
            "schema": SCHEMA,
            "protocol": PROTOCOL,
            "protocol_version": PROTOCOL_VERSION,
            "checkpoint_path": str(checkpoint.resolve()),
            "source_sample_path": str(sample_path.resolve()),
            "case_id": case_id,
            "seed": seed,
            "inference_code_fingerprint": regression_inference_code_fingerprint(),
        },
    )
    print(
        f"[ARCTIC regression] {case_id} observed={int(observed.sum())} "
        f"missing={int((~observed).sum())}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prediction-name", default=PREDICTION_NAME)
    parser.add_argument("--case-field", default="case_id")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    for row in rows:
        case_id, source_h5, sidecar_h5, input_dir, _ = _materialize_input(
            row,
            input_root,
            case_field=args.case_field,
        )
        prediction_dir = (
            source_run
            / "arctic"
            / "test"
            / case_id
            / "predictions"
            / args.prediction_name
        )
        if not prediction_current(
            prediction_dir,
            checkpoint,
            source_h5=source_h5,
            sidecar_h5=sidecar_h5,
            force=args.force,
        ):
            pending.append(
                (
                    case_id,
                    input_dir,
                    prediction_dir,
                    stable_case_seed(args.seed, case_id),
                )
            )

    print(
        f"[ARCTIC regression shard] cases={len(rows)} pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return
    device = resolve_device(args.device)
    model = instantiate_regression_model(checkpoint, device)
    for index, (case_id, input_dir, prediction_dir, seed) in enumerate(
        pending,
        start=1,
    ):
        run_one(
            model,
            input_dir,
            prediction_dir,
            device,
            checkpoint,
            case_id=case_id,
            seed=seed,
        )
        print(f"[ARCTIC regression {index}/{len(pending)}] {case_id}", flush=True)


if __name__ == "__main__":
    main()
