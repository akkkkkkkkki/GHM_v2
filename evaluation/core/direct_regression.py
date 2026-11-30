from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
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
from demo.run_demo import squeeze_prediction  # noqa: E402
from script.eval_metrics.inference_cache import (  # noqa: E402
    cache_fingerprint_matches,
    inference_code_fingerprint,
)


DEFAULT_DINOV2_REPO_PATH = ROOT_DIR / "checkpoint" / "dinov2"
DEFAULT_DINOV2_CKPT_PATH = ROOT_DIR / "checkpoint" / "dinov2_vitl14_pretrain.pth"
DEFAULT_T5_SNAPSHOT_PATH = (
    ROOT_DIR
    / "checkpoint"
    / "models--t5-3b"
    / "snapshots"
    / "bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
DEFAULT_HF_CACHE_DIR = ROOT_DIR / "checkpoint"
DIRECT_RUNNER_PATH = "script/eval_metrics/direct_regression.py"


@lru_cache(maxsize=1)
def direct_inference_code_fingerprint() -> dict[str, object]:
    return inference_code_fingerprint(
        DIRECT_RUNNER_PATH,
        extra_relative_paths=(
            "script/eval_metrics/full_image_eval.py",
            "script/eval_metrics/h5_sample.py",
            "script/eval_metrics/rgb_overlay.py",
            "model/full_image_feature_prefetch.py",
        ),
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu or --device auto.")
    return torch.device(name)


def find_manifest_for_data_dir(data_dir: Path) -> Path | None:
    data_dir = data_dir.resolve()
    for candidate_dir in (data_dir, *data_dir.parents):
        candidate = candidate_dir / "manifest.json"
        if candidate.is_file():
            return candidate
    return None


def infer_ckpt_path(data_dirs: list[Path]) -> Path:
    ckpt_paths = []
    for data_dir in data_dirs:
        manifest_path = find_manifest_for_data_dir(data_dir)
        if manifest_path is None:
            continue
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        ckpt_value = manifest.get("ckpt_path")
        if ckpt_value:
            ckpt_paths.append(Path(ckpt_value))

    unique_paths = sorted({str(path) for path in ckpt_paths})
    if len(unique_paths) != 1:
        raise ValueError(f"Could not infer one shared ckpt_path from manifests: {unique_paths}")
    ckpt_path = Path(unique_paths[0])
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    return ckpt_path


def infer_text(raw_sample: dict[str, Any], explicit_text: str | None) -> str:
    if explicit_text is not None:
        return explicit_text
    caption = raw_sample.get("caption")
    if isinstance(caption, str):
        return caption
    if isinstance(caption, (list, tuple)) and caption:
        return str(caption[0])
    text_options = raw_sample.get("text_options")
    if isinstance(text_options, dict) and text_options:
        first_key = sorted(text_options.keys(), key=str)[0]
        return str(text_options[first_key])
    if isinstance(text_options, (list, tuple)) and text_options:
        return str(text_options[0])
    return ""


def sequence_dir_for_data_dir(data_dir: Path) -> Path:
    """Return the nearest ``seq_N`` ancestor for a shared-eval input."""
    sequence_dir = next(
        (parent for parent in (data_dir, *data_dir.parents) if parent.name.startswith("seq_")),
        None,
    )
    if sequence_dir is None:
        raise ValueError(f"Could not infer seq_N directory from {data_dir}")
    return sequence_dir


def vipe_c2w_path_for_data_dir(data_dir: Path, vipe_root: Path) -> Path:
    """Locate ``<vipe_root>/seq_N/vipe.npz`` for a reconstruction input.

    The shared-detector inputs are nested as ``.../seq_N/inputs/<stream>``.
    Resolve the sequence directory from that structure instead of relying on a
    particular eval run tag, so an existing common70 ViPE cache can be reused
    for a separate Ours-only prediction run.
    """
    sequence_dir = sequence_dir_for_data_dir(data_dir)
    path = vipe_root / sequence_dir.name / "vipe.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing ViPE camera trajectory: {path}")
    return path


def with_vipe_camera_condition(
    sample: dict[str, Any],
    c2w_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an inference-only sample whose camera condition comes from ViPE.

    ``relative_c0_pose`` consumes ``T_w2c_raw``.  ViPE stores its predicted
    camera-to-world trajectory as ``c2w``, so this function injects
    ``inverse(c2w)`` only into the copy passed to the model.  The original
    sample is deliberately retained by the caller for metric decoding: native
    C0 W/WA must still use the HOT3D GT C0 target, not a ViPE-derived target.
    """
    if "T_w2c_raw" not in sample:
        raise KeyError("ViPE camera conditioning requires sample['T_w2c_raw']")
    with np.load(c2w_path, allow_pickle=False) as archive:
        if "c2w" not in archive:
            raise KeyError(f"{c2w_path} has no 'c2w' trajectory")
        c2w = torch.from_numpy(np.asarray(archive["c2w"], dtype=np.float32))
    if c2w.ndim != 3 or tuple(c2w.shape[-2:]) != (4, 4):
        raise ValueError(f"Expected ViPE c2w shape (F,4,4), got {tuple(c2w.shape)}")

    original = torch.as_tensor(sample["T_w2c_raw"])
    if original.ndim == 3:
        sequence_length = int(original.shape[0])
        replacement = torch.linalg.inv(c2w[:sequence_length])
    elif original.ndim == 4 and int(original.shape[0]) == 1:
        sequence_length = int(original.shape[1])
        replacement = torch.linalg.inv(c2w[:sequence_length]).unsqueeze(0)
    else:
        raise ValueError(
            "Expected unbatched (F,4,4) or single-batch (1,F,4,4) "
            f"T_w2c_raw, got {tuple(original.shape)}"
        )
    if len(c2w) < sequence_length:
        raise ValueError(
            f"ViPE trajectory is shorter than the reconstruction sample: "
            f"{len(c2w)} < {sequence_length}"
        )
    if not torch.isfinite(replacement).all():
        raise ValueError(f"ViPE trajectory has non-finite inverse transforms: {c2w_path}")

    inference_sample = dict(sample)
    inference_sample["T_w2c_raw"] = replacement.to(dtype=original.dtype)
    return inference_sample, {
        "source": "vipe_c2w_inverse",
        "path": str(c2w_path.resolve()),
        "sequence_length": sequence_length,
    }


def build_prediction_payload(
    model: Any,
    batch: dict[str, Any],
    outputs: dict[str, Any],
    sample_path: Path,
    text: str,
) -> dict[str, Any]:
    decode_dict = outputs.get("decode_dict")
    if decode_dict is None:
        raise RuntimeError("Regression output is missing decode_dict.")

    model_output = outputs.get("model_output", {})
    pred_cam = model_output.get("pred_cam")
    camera_translation_missing = pred_cam is None

    if pred_cam is not None:
        pred_cam = pred_cam.clone()
        pred_cam[..., 0].clamp_(min=0.5)
        pred_mano_params_c = model.endecoder.get_mano_params_incam(
            decode_dict=decode_dict,
            pred_cam=pred_cam,
            bbx_xys=batch["bbx_xys"],
            K_fullimg=batch["K_fullimg"],
        )
    else:
        pred_mano_params_c = {
            "hand_pose": decode_dict["hand_pose"],
            "betas": decode_dict["betas"],
            "global_orient": decode_dict["global_orient"],
            "transl": torch.zeros_like(batch["mano_params_c"]["transl"]),
        }

    with torch.no_grad():
        pred_geom_c = model.endecoder.mano_forward(**pred_mano_params_c)

    return {
        "decode_dict": decode_dict,
        "pred_mano_params_c": pred_mano_params_c,
        "pred_geom_c": pred_geom_c,
        "pred_cam": pred_cam,
        "pred_x_start": model_output.get("pred_x_start"),
        "camera_translation_missing": camera_translation_missing,
        "text": text,
        "mode": "reconstruction_regression_direct",
        "sample_path": str(sample_path),
        "sample_meta": batch.get("meta", {}),
    }


def prediction_current(
    data_dir: Path,
    out_dir: Path,
    checkpoint_path: Path | None = None,
    force: bool = False,
    *,
    allow_legacy_checkpoint: bool = False,
    expected_code_fingerprint: dict[str, object] | None = None,
) -> bool:
    sample_path = data_dir / "sample.pt"
    prediction_path = out_dir / "predict_output.pt"
    copied_sample_path = out_dir / "sample.pt"
    meta_path = out_dir / "regression_direct_meta.json"
    outputs = (prediction_path, copied_sample_path, meta_path)
    sources = (sample_path,) if checkpoint_path is None else (sample_path, checkpoint_path)
    if force or not all(path.is_file() for path in (*outputs, *sources)):
        return False
    newest_source = max(path.stat().st_mtime_ns for path in sources)
    if any(path.stat().st_mtime_ns < newest_source for path in outputs):
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_source = Path(str(metadata["source_sample_path"])).resolve()
    except (KeyError, OSError, RuntimeError, ValueError, json.JSONDecodeError):
        return False
    expected_code_fingerprint = (
        direct_inference_code_fingerprint()
        if expected_code_fingerprint is None
        else expected_code_fingerprint
    )
    if not cache_fingerprint_matches(metadata, expected_code_fingerprint):
        return False
    if cached_source != sample_path.resolve():
        return False
    cached_checkpoint = metadata.get("checkpoint_path")
    if (
        checkpoint_path is not None
        and cached_checkpoint is None
        and not allow_legacy_checkpoint
    ):
        return False
    if checkpoint_path is not None and cached_checkpoint is not None:
        try:
            if Path(str(cached_checkpoint)).resolve() != checkpoint_path.resolve():
                return False
        except (OSError, RuntimeError, ValueError):
            return False
    return True


def apply_reconstruction_condition_ablation(
    batch: dict[str, Any],
    *,
    disable_f_imgseq: bool = False,
    disable_scene: bool = False,
) -> dict[str, bool]:
    """Disable selected reconstruction inputs without changing GT/eval data.

    ``f_imgseq`` is zeroed as well as masked so the ablation remains safe if a
    future model path accidentally reads the value without consulting its
    existence mask.  CLIFF camera stays available because its mask is derived
    independently from ``has_img_mask`` and ``has_bbx_mask``.
    """

    if disable_f_imgseq:
        value = batch.get("f_imgseq")
        if not torch.is_tensor(value):
            raise KeyError("disable_f_imgseq requires batch['f_imgseq']")
        batch["f_imgseq"] = torch.zeros_like(value)
        mask = batch.setdefault("mask", {})
        available = mask.get("has_f_imgseq_mask")
        if not torch.is_tensor(available):
            raise KeyError(
                "disable_f_imgseq requires mask['has_f_imgseq_mask']"
            )
        mask["has_f_imgseq_mask"] = torch.zeros_like(
            available, dtype=torch.bool
        )

    if disable_scene:
        for key in (
            "first_img",
            "xyzmap",
            "scene_first_img",
            "scene_xyzmap",
        ):
            batch.pop(key, None)
        reference = batch.get("kp2d")
        if not torch.is_tensor(reference) or reference.ndim < 2:
            raise KeyError("disable_scene requires a batched kp2d tensor")
        batch.setdefault("condition_mask", {})["has_scene_mask"] = torch.zeros(
            reference.shape[:2],
            dtype=torch.bool,
            device=reference.device,
        )

    return {
        "f_imgseq": not disable_f_imgseq,
        "scene": not disable_scene,
        "kp2d": True,
        "cliffcam": True,
        "camera": True,
    }


def apply_sparse_kp2d_condition(
    batch: dict[str, Any], *, frame_stride: int | None = None
) -> dict[str, int | None]:
    """Keep conditional kp2d only at frames ``0, stride, 2*stride, ...``.

    This is an inference-only control ablation.  Both the availability mask and
    the inactive coordinates are cleared so a future path cannot accidentally
    consume hidden keypoints. When cond_kp2d exists, GT targets stay intact.
    """

    if frame_stride is None:
        return {"frame_stride": None, "active_frames": None}
    if frame_stride <= 0:
        raise ValueError("kp2d frame_stride must be positive")
    key = "cond_kp2d" if "cond_kp2d" in batch else "kp2d"
    kp2d = batch.get(key)
    if not torch.is_tensor(kp2d) or kp2d.ndim < 3:
        raise KeyError("sparse kp2d inference requires batched batch['kp2d']")
    batch_size, length = kp2d.shape[:2]
    frame_keep = torch.zeros(
        (batch_size, length), dtype=torch.bool, device=kp2d.device
    )
    frame_keep[:, ::frame_stride] = True
    condition_mask = batch.setdefault("condition_mask", {})
    available = condition_mask.get("has_2d_mask")
    if available is None:
        available = torch.ones_like(frame_keep)
    else:
        available = available.to(device=kp2d.device, dtype=torch.bool)
        if available.shape[:2] != frame_keep.shape:
            raise ValueError(
                "Expected kp2d availability with leading (B,L)="
                f"{tuple(frame_keep.shape)}, got {tuple(available.shape)}"
            )
    keep = frame_keep
    while keep.ndim < available.ndim:
        keep = keep.unsqueeze(-1)
    available = available & keep
    condition_mask["has_2d_mask"] = available

    value_keep = frame_keep
    while value_keep.ndim < kp2d.ndim:
        value_keep = value_keep.unsqueeze(-1)
    batch[key] = torch.where(value_keep, kp2d, torch.zeros_like(kp2d))
    return {
        "frame_stride": int(frame_stride),
        "active_frames": int(frame_keep.sum().item()),
    }


def run_one(
    model: Any,
    data_dir: Path,
    out_dir: Path,
    device: torch.device,
    text: str | None,
    checkpoint_path: Path | None = None,
    full_image_frontend: Any | None = None,
    camera_c2w_path: Path | None = None,
    disable_f_imgseq: bool = False,
    disable_scene: bool = False,
    kp2d_frame_stride: int | None = None,
) -> Path:
    sample_path = data_dir / "sample.pt"
    if not sample_path.is_file():
        raise FileNotFoundError(sample_path)

    raw_sample = load_pt(sample_path)
    normalize_sample_inplace(raw_sample)
    inference_sample = raw_sample
    camera_trajectory_override = None
    if camera_c2w_path is not None:
        inference_sample, camera_trajectory_override = with_vipe_camera_condition(
            raw_sample,
            camera_c2w_path,
        )
    case_text = infer_text(raw_sample, text)
    batch = prepare_demo_sample(inference_sample, text=case_text, mode="reconstruction")
    condition_contract = apply_reconstruction_condition_ablation(
        batch,
        disable_f_imgseq=disable_f_imgseq,
        disable_scene=disable_scene,
    )
    condition_contract["kp2d_sparse"] = apply_sparse_kp2d_condition(
        batch, frame_stride=kp2d_frame_stride
    )
    batch = move_to_device(batch, device)

    if full_image_frontend is not None:
        full_image_frontend(model, batch, data_dir)

    with torch.no_grad():
        model.prepare_batch(batch, mode=None)
        cond_mask_cfg = model.model_cfg.get("condition_mask", {})
        batch = model.create_condition_mask(batch, cond_mask_cfg=cond_mask_cfg, mode=None, train=False)
        if disable_f_imgseq and bool(
            batch["condition_mask"]["has_f_imgseq_input_mask"].any()
        ):
            raise RuntimeError("f_imgseq remained active after eval ablation")
        if disable_scene and bool(batch["has_scene_sample"].any()):
            raise RuntimeError("scene remained active after eval ablation")
        model_output = model.pipeline.diffusion.forward_val_loss(batch, mode="regression")
        outputs = model.pipeline._decode_and_compute_losses(
            batch,
            model_output,
            mode="regression",
            compute_loss=False,
        )

    prediction = build_prediction_payload(model, batch, outputs, sample_path, case_text)
    prediction_cpu = detach_to_cpu(prediction)
    squeezed_prediction = squeeze_prediction(prediction_cpu)

    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = out_dir / "predict_output.pt"
    torch.save(squeezed_prediction, prediction_path)
    torch.save(raw_sample, out_dir / "sample.pt")
    save_json(
        out_dir / "regression_direct_meta.json",
        {
            "source_data_dir": str(data_dir),
            "source_sample_path": str(sample_path),
            "prediction_path": str(prediction_path),
            "mode": "reconstruction_regression_direct",
            "text": case_text,
            "device": str(device),
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "inference_code_fingerprint": direct_inference_code_fingerprint(),
            "scene_condition_prepared": torch.is_tensor(batch.get("scene_tokens")),
            "full_image_stats": tensor_to_python(batch.get("_full_image_stats")),
            "rgb_overlay_signature": batch.get("rgb_overlay_signature"),
            "scene_condition_sample_mask": tensor_to_python(
                batch.get("has_scene_sample")
            ),
            "camera_trajectory_override": camera_trajectory_override,
            "reconstruction_condition_contract": condition_contract,
            "camera_condition_noise": getattr(
                model, "camera_condition_noise_config", None
            ),
            "sample_meta": tensor_to_python(raw_sample.get("meta", {})),
        },
    )
    print(f"[regression_direct] saved {prediction_path}", flush=True)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run direct regression branch on existing reconstruction samples.")
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--ckpt-path", type=Path)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--text", type=str)
    parser.add_argument(
        "--disable-f-imgseq",
        action="store_true",
        help="Mask and zero f_imgseq while retaining kp2d, CLIFF, and camera inputs.",
    )
    parser.add_argument(
        "--disable-scene",
        action="store_true",
        help="Disable RGB+XYZ scene tokens during reconstruction inference.",
    )
    parser.add_argument(
        "--kp2d-frame-stride",
        type=int,
        help="Keep kp2d only at frames 0, N, 2N, ... during reconstruction inference.",
    )
    parser.add_argument(
        "--vipe-c2w-root",
        type=Path,
        help=(
            "Optional root containing seq_N/vipe.npz. Its predicted c2w is "
            "inverted and used as Ours' reconstruction camera condition; "
            "the output sample keeps GT T_w2c_raw for evaluation targets."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--exp", type=str)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--scene-local-repo-path", type=str, default=str(DEFAULT_DINOV2_REPO_PATH))
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=str(DEFAULT_DINOV2_CKPT_PATH))
    parser.add_argument("--text-local-pretrained-path", type=str, default=str(DEFAULT_T5_SNAPSHOT_PATH))
    parser.add_argument("--text-cache-dir", type=str, default=str(DEFAULT_HF_CACHE_DIR))
    parser.add_argument("--text-local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    data_dirs = [path.resolve() for path in args.data_dir]
    ckpt_path = args.ckpt_path or infer_ckpt_path(data_dirs)
    device = resolve_device(args.device)

    args.ckpt_path = ckpt_path
    cfg = compose_config(args)
    model, _ = instantiate_model(cfg, ckpt_path, device)

    for data_dir in data_dirs:
        if args.out_root is None:
            out_dir = data_dir.parent / "regression_direct"
        else:
            # ``--data-dir`` can be repeated for common70.  The input stream is
            # named ``detector`` for every sequence, so it must not be used as
            # the output key or later predictions would overwrite earlier ones.
            out_dir = args.out_root / sequence_dir_for_data_dir(data_dir).name
        vipe_path = (
            vipe_c2w_path_for_data_dir(data_dir, args.vipe_c2w_root.resolve())
            if args.vipe_c2w_root is not None
            else None
        )
        run_one(
            model,
            data_dir,
            out_dir,
            device,
            args.text,
            ckpt_path,
            camera_c2w_path=vipe_path,
            disable_f_imgseq=args.disable_f_imgseq,
            disable_scene=args.disable_scene,
            kp2d_frame_stride=args.kp2d_frame_stride,
        )


if __name__ == "__main__":
    main()
