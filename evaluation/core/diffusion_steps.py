from __future__ import annotations

import argparse
from copy import deepcopy
import json
import shutil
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
    detach_to_cpu,
    instantiate_model,
    load_pt,
    move_to_device,
    normalize_sample_inplace,
    prepare_demo_sample,
    save_json,
    tensor_to_python,
)
from demo.run_demo import build_prediction_payload, squeeze_prediction  # noqa: E402
from script.eval_metrics.direct_regression import (  # noqa: E402
    DEFAULT_DINOV2_CKPT_PATH,
    DEFAULT_DINOV2_REPO_PATH,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_T5_SNAPSHOT_PATH,
    infer_ckpt_path,
    infer_text,
    resolve_device,
)
from script.eval_metrics.inference_cache import (  # noqa: E402
    cache_fingerprint_matches,
    inference_code_fingerprint,
)


RENDER_FACE_KEYS = ("left_faces", "right_faces")
CACHE_COMPANION_FILES = ("input_sample.info.json",)
DIFFUSION_STEPS_RUNNER_PATH = "script/eval_metrics/diffusion_steps.py"


@lru_cache(maxsize=1)
def diffusion_steps_inference_code_fingerprint() -> dict[str, object]:
    return inference_code_fingerprint(
        DIFFUSION_STEPS_RUNNER_PATH,
        extra_relative_paths=(
            "script/eval_metrics/direct_regression.py",
            "script/eval_metrics/full_image_eval.py",
            "script/eval_metrics/h5_sample.py",
            "script/eval_metrics/rgb_overlay.py",
            "model/full_image_feature_prefetch.py",
        ),
    )


def attach_prediction_render_faces(
    model: Any,
    prediction: dict[str, Any],
) -> dict[str, Any]:
    """Attach fixed MANO topology required by ``demo/render_only.py``."""
    faces = {
        "left_faces": model.endecoder.mano_layer_left.get_mano_closed_faces(),
        "right_faces": model.endecoder.mano_layer_right.get_mano_closed_faces(),
    }
    for key, value in faces.items():
        prediction[key] = value.detach().cpu() if isinstance(value, torch.Tensor) else value
    return prediction


def repair_cached_prediction_render_faces(data_dir: Path, out_dir: Path) -> bool:
    """Upgrade an old DDIM cache using topology from its regression source."""
    prediction_path = out_dir / "predict_output.pt"
    prediction = load_pt(prediction_path)
    missing = [key for key in RENDER_FACE_KEYS if prediction.get(key) is None]
    if not missing:
        return False

    source_path = data_dir / "predict_output.pt"
    if not source_path.is_file():
        raise FileNotFoundError(
            f"Cannot repair {prediction_path}; source prediction is missing: {source_path}"
        )
    source_prediction = load_pt(source_path)
    unavailable = [key for key in missing if source_prediction.get(key) is None]
    if unavailable:
        raise KeyError(
            f"Cannot repair {prediction_path}; {source_path} is missing {unavailable}"
        )
    for key in missing:
        prediction[key] = source_prediction[key]
    torch.save(prediction, prediction_path)
    print(
        f"[diffusion cache upgrade] added {missing} to {prediction_path} "
        f"from {source_path}",
        flush=True,
    )
    return True


def sync_cache_companion_files(data_dir: Path, out_dir: Path) -> list[Path]:
    """Copy source/provenance files needed to resolve render backgrounds."""
    copied: list[Path] = []
    for name in CACHE_COMPANION_FILES:
        source = data_dir / name
        if not source.is_file():
            continue
        destination = out_dir / name
        if destination.is_file() and destination.read_bytes() == source.read_bytes():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied.append(destination)
    if copied:
        print(
            "[diffusion cache upgrade] copied "
            + ", ".join(str(path) for path in copied),
            flush=True,
        )
    return copied


def override_diffusion_steps(cfg: Any, steps: int) -> None:
    if int(steps) <= 0:
        raise ValueError(f"Diffusion steps must be positive, got {steps}")
    cfg.model.pipeline.model_cfg.diffusion.test_timestep_respacing = str(int(steps))
    # Reconstruction defaults to the direct regression path in current
    # checkpoints. A diffusion-step sweep must override it explicitly or every
    # requested step count silently evaluates the same regression prediction.
    cfg.model.model_cfg.reconstruction_inference_mode = "diffusion"


def configure_model_diffusion_steps(
    model: Any, steps: int, *, single_step_timestep: int | None = None
) -> None:
    """Switch an instantiated model to reconstruction DDIM with ``steps``."""
    if int(steps) <= 0:
        raise ValueError(f"Diffusion steps must be positive, got {steps}")

    from model.diffusion_utils.model_util import create_gaussian_diffusion

    diffusion_module = model.pipeline.diffusion
    diffusion_cfg = deepcopy(diffusion_module.model_cfg.diffusion)
    diffusion_cfg.test_timestep_respacing = str(int(steps))
    diffusion_module.test_diffusion = create_gaussian_diffusion(
        diffusion_cfg,
        training=False,
    )
    if int(steps) == 1 and single_step_timestep is not None:
        from model.diffusion_utils.respace import SpacedDiffusion

        full_cfg = deepcopy(diffusion_cfg)
        full_cfg.test_timestep_respacing = ""
        full = create_gaussian_diffusion(full_cfg, training=False)
        if not 0 <= single_step_timestep < full.num_timesteps:
            raise ValueError("single_step_timestep is outside the training schedule")
        diffusion_module.test_diffusion = SpacedDiffusion(
            use_timesteps={single_step_timestep},
            betas=full.betas,
            model_mean_type=full.model_mean_type,
            model_var_type=full.model_var_type,
            loss_type=full.loss_type,
            rescale_timesteps=full.rescale_timesteps,
        )
    model.model_cfg.reconstruction_inference_mode = "diffusion"


def prediction_current(
    data_dir: Path,
    out_dir: Path,
    checkpoint_path: Path,
    *,
    mode: str,
    steps: int,
    seed: int,
    force: bool = False,
    expected_code_fingerprint: dict[str, object] | None = None,
) -> bool:
    sample_path = data_dir / "sample.pt"
    prediction_path = out_dir / "predict_output.pt"
    copied_sample_path = out_dir / "sample.pt"
    meta_path = out_dir / "diffusion_steps_meta.json"
    outputs = (prediction_path, copied_sample_path, meta_path)
    sources = (sample_path, checkpoint_path)
    if force or not all(path.is_file() for path in (*outputs, *sources)):
        return False
    newest_source = max(path.stat().st_mtime_ns for path in sources)
    if any(path.stat().st_mtime_ns < newest_source for path in outputs):
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_source = Path(str(metadata["source_sample_path"])).resolve()
        cached_checkpoint = Path(str(metadata["checkpoint_path"])).resolve()
    except (KeyError, OSError, RuntimeError, ValueError, json.JSONDecodeError):
        return False
    expected_code_fingerprint = (
        diffusion_steps_inference_code_fingerprint()
        if expected_code_fingerprint is None
        else expected_code_fingerprint
    )
    if not cache_fingerprint_matches(metadata, expected_code_fingerprint):
        return False
    return (
        cached_source == sample_path.resolve()
        and cached_checkpoint == checkpoint_path.resolve()
        and metadata.get("mode") == mode
        and int(metadata.get("diffusion_steps", -1)) == int(steps)
        and int(metadata.get("seed", -1)) == int(seed)
        and metadata.get("reconstruction_inference_mode") == "diffusion"
    )


def run_one(
    model: Any,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    text: str | None,
    mode: str,
    steps: int,
    seed: int,
    checkpoint_path: Path | None = None,
    full_image_frontend: Any | None = None,
) -> Path:
    sample_path = data_dir / "sample.pt"
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    torch.manual_seed(seed)
    raw_sample = load_pt(sample_path)
    normalize_sample_inplace(raw_sample)
    case_text = infer_text(raw_sample, text)
    batch = prepare_demo_sample(raw_sample, text=case_text, mode=mode)
    batch = move_to_device(batch, device)

    if full_image_frontend is not None:
        full_image_frontend(model, batch, data_dir)

    with torch.no_grad():
        outputs = model.predict(batch)

    prediction = build_prediction_payload(model, batch, outputs, sample_path, case_text, mode)
    attach_prediction_render_faces(model, prediction)
    prediction_cpu = detach_to_cpu(prediction)
    squeezed_prediction = squeeze_prediction(prediction_cpu)

    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = out_dir / "predict_output.pt"
    torch.save(squeezed_prediction, prediction_path)
    torch.save(raw_sample, out_dir / "sample.pt")
    sync_cache_companion_files(data_dir, out_dir)
    save_json(
        out_dir / "diffusion_steps_meta.json",
        {
            "source_data_dir": str(data_dir),
            "source_sample_path": str(sample_path),
            "prediction_path": str(prediction_path),
            "mode": mode,
            "reconstruction_inference_mode": "diffusion",
            "diffusion_steps": int(steps),
            "seed": int(seed),
            "text": case_text,
            "device": str(device),
            "checkpoint_path": (
                str(checkpoint_path) if checkpoint_path is not None else None
            ),
            "inference_code_fingerprint": (
                diffusion_steps_inference_code_fingerprint()
            ),
            "sample_meta": tensor_to_python(raw_sample.get("meta", {})),
            "full_image_stats": tensor_to_python(batch.get("_full_image_stats")),
            "rgb_overlay_signature": batch.get("rgb_overlay_signature"),
        },
    )
    print(f"[diffusion_steps={steps}] saved {prediction_path}", flush=True)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reconstruction diffusion with an overridden eval step count.")
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--ckpt-path", type=Path)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--out-name", type=str)
    parser.add_argument("--text", type=str)
    parser.add_argument("--mode", choices=["generation", "reconstruction", "trajectory"], default="reconstruction")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--exp", type=str)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--scene-local-repo-path", type=str, default=str(DEFAULT_DINOV2_REPO_PATH))
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=str(DEFAULT_DINOV2_CKPT_PATH))
    parser.add_argument("--text-local-pretrained-path", type=str, default=str(DEFAULT_T5_SNAPSHOT_PATH))
    parser.add_argument("--text-cache-dir", type=str, default=str(DEFAULT_HF_CACHE_DIR))
    parser.add_argument("--text-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--force", action="store_true", help="Recompute predictions even when cache metadata matches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError(f"--steps must be positive, got {args.steps}")

    data_dirs = [path.resolve() for path in args.data_dir]
    ckpt_path = args.ckpt_path or infer_ckpt_path(data_dirs)
    args.ckpt_path = ckpt_path
    out_name = args.out_name or f"{args.mode}_steps_{args.steps}"
    pending: list[tuple[Path, Path]] = []
    for data_dir in data_dirs:
        if args.out_root is None:
            out_dir = data_dir.parent / out_name
        else:
            seq_dir = data_dir.parent.parent if data_dir.parent.name == ".work" else data_dir
            out_dir = args.out_root / seq_dir.name
        if prediction_current(
            data_dir,
            out_dir,
            ckpt_path,
            mode=args.mode,
            steps=args.steps,
            seed=args.seed,
            force=args.force,
        ):
            repair_cached_prediction_render_faces(data_dir, out_dir)
            sync_cache_companion_files(data_dir, out_dir)
            print(f"[diffusion_steps={args.steps}] reuse {out_dir}", flush=True)
            continue
        pending.append((data_dir, out_dir))

    if not pending:
        return

    device = resolve_device(args.device)
    cfg = compose_config(args)
    override_diffusion_steps(cfg, args.steps)
    model, _ = instantiate_model(cfg, ckpt_path, device)
    for data_dir, out_dir in pending:
        run_one(
            model,
            data_dir,
            out_dir,
            device,
            args.text,
            args.mode,
            args.steps,
            args.seed,
            checkpoint_path=ckpt_path,
        )


if __name__ == "__main__":
    main()
