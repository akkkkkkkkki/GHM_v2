from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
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
    write_browser_compatible_rgb_video,
)
from demo.render import make_fixed_intrinsics, render_frame  # noqa: E402

PACKAGE_SPLIT_NAMES = {"train", "val", "test"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a GENHAND checkpoint on one packaged sample and render the predicted hand mesh.",
    )
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Optional experiment config name under conf/experiment, or a yaml path. Matches train_minimal.py.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "demo_out")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--mode",
        choices=["generation", "reconstruction", "trajectory"],
        default="generation",
    )
    parser.add_argument(
        "--disable-kp2d",
        action="store_true",
        help="Disable the kp2d condition during reconstruction inference.",
    )
    parser.add_argument(
        "--reconstruction-inference-mode",
        choices=["regression", "diffusion"],
        default=None,
        help="Override how reconstruction inference is run.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--render-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--camera-mode", choices=["dataset", "fixed"], default="dataset")
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--render-all", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fixed-width", type=int, default=512)
    parser.add_argument("--fixed-height", type=int, default=512)
    parser.add_argument("--fixed-focal", type=float, default=500.0)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--scene-local-repo-path", type=str, default="/mnt/homes/qiuyang-ldap/.cache/torch/hub/facebookresearch_dinov2_main")
    parser.add_argument("--scene-local-checkpoint-path", type=str, default="/mnt/homes/qiuyang-ldap/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth")
    parser.add_argument("--text-local-pretrained-path", type=str, default="/mnt/homes/qiuyang-ldap/.cache/huggingface/hub/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0")
    parser.add_argument("--text-cache-dir", type=str, default="/mnt/homes/qiuyang-ldap/.cache/huggingface/hub")
    parser.add_argument("--text-local-files-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hamer-root", type=Path, default="/mnt/archive/users/qiuyang/gen_hand/hamer")
    parser.add_argument("--hamer-cache-mode", choices=["any", "bbx", "auto"], default="bbx")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def default_output_dir(sample_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return ROOT_DIR / "demo_outputs" / f"{sample_path.stem}_{stamp}"


def sanitize_name(value: str, max_len: int = 48) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    if not cleaned:
        cleaned = "run"
    return cleaned[:max_len]


def build_run_dir(base_dir: Path, sample_path: Path, ckpt_path: Path, mode: str, run_name: str | None) -> Path:
    if run_name is not None and run_name.strip():
        dir_name = sanitize_name(run_name.strip(), max_len=96)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sample_part = sanitize_name(sample_path.stem, max_len=32)
        ckpt_part = sanitize_name(ckpt_path.stem, max_len=24)
        dir_name = f"{sample_part}__{ckpt_part}__{mode}__{stamp}"
    return base_dir / dir_name


def save_rgb(path: Path, image_rgb: Any) -> None:
    if image_rgb is None:
        return
    if isinstance(image_rgb, torch.Tensor):
        image_rgb = image_rgb.detach().cpu().numpy()
    elif isinstance(image_rgb, list):
        image_rgb = np.asarray(image_rgb)
    else:
        image_rgb = np.asarray(image_rgb)

    if image_rgb.dtype != np.uint8:
        if np.issubdtype(image_rgb.dtype, np.floating):
            scale = 255.0 if image_rgb.size and float(np.nanmax(image_rgb)) <= 1.0 else 1.0
            image_rgb = np.clip(image_rgb * scale, 0.0, 255.0).astype(np.uint8)
        else:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    image_rgb = np.ascontiguousarray(image_rgb)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_rgb_video(path: Path, frames_rgb: list[np.ndarray], fps: float) -> None:
    write_browser_compatible_rgb_video(path, frames_rgb, fps)


def squeeze_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    squeezed: dict[str, Any] = {}
    for key, value in prediction.items():
        if isinstance(value, dict):
            squeezed[key] = squeeze_prediction(value)
        elif isinstance(value, torch.Tensor) and value.shape[:1] == (1,):
            squeezed[key] = value[0]
        else:
            squeezed[key] = value
    return squeezed


def build_prediction_payload(
    model: Any,
    batch: dict[str, Any],
    outputs: dict[str, Any],
    sample_path: Path,
    text: str,
    mode: str,
) -> dict[str, Any]:
    decode_dict = outputs.get("decode_dict")
    if decode_dict is None:
        raise RuntimeError("Model output is missing decode_dict.")

    model_output = outputs.get("model_output", {})
    pred_cam = model_output.get("pred_cam")

    pred_mano_params_c = None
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

    payload = {
        "decode_dict": decode_dict,
        "pred_mano_params_c": pred_mano_params_c,
        "pred_geom_c": pred_geom_c,
        "pred_cam": pred_cam,
        "camera_translation_missing": camera_translation_missing,
        "text": text,
        "mode": mode,
        "sample_path": str(sample_path),
        "sample_meta": batch.get("meta", {}),
    }
    return payload


def select_frame_render_inputs(
    sample_raw: dict[str, Any],
    prediction: dict[str, Any],
    frame_idx: int,
) -> tuple[Any, Any]:
    length = int(sample_raw["length"])
    if frame_idx < 0 or frame_idx >= length:
        raise IndexError(f"frame_idx={frame_idx} out of range for length={length}")

    pred_geom_c = prediction["pred_geom_c"]
    verts_frame = pred_geom_c["verts"][frame_idx].detach().cpu().numpy()

    mask = sample_raw.get("mask", {})
    hand_valid_mask = mask.get("hand_valid_mask")
    if hand_valid_mask is None:
        hand_valid = torch.as_tensor(sample_raw["bbx_xys"][frame_idx, :, 2] > 0, dtype=torch.bool)
    else:
        hand_valid = torch.as_tensor(hand_valid_mask[frame_idx], dtype=torch.bool)

    return verts_frame, hand_valid.detach().cpu().numpy()


def _normalize_meta_id(value: Any) -> str:
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return str(value[1])
    return str(value)


def _infer_package_split(sample_path: Path) -> str | None:
    split = sample_path.parent.name
    return split if split in PACKAGE_SPLIT_NAMES else None


def _infer_dataset_id(sample_path: Path, raw_sample: dict[str, Any]) -> str:
    dataset_id = raw_sample.get("meta", {}).get("dataset_id")
    if dataset_id:
        return str(dataset_id)
    split = _infer_package_split(sample_path)
    if split is not None and sample_path.parent.parent.name:
        return sample_path.parent.parent.name
    return sample_path.parent.name


def _infer_hamer_key(sample_path: Path, raw_sample: dict[str, Any]) -> str:
    meta = raw_sample.get("meta", {})
    dataset_id = meta.get("dataset_id")
    if dataset_id == "hoi4d" and "clip_id" in meta:
        return _normalize_meta_id(meta["clip_id"])
    if dataset_id in {"oakink1", "oakink2", "oakink2clip"} and "seq_idx" in meta:
        return str(meta["seq_idx"])
    if dataset_id == "taco" and "seq_id" in meta:
        return str(meta["seq_id"])

    stem = sample_path.stem
    if stem.startswith("seq_"):
        return stem[len("seq_") :]
    return stem


def _find_hamer_file(
    sample_path: Path,
    raw_sample: dict[str, Any],
    hamer_root: Path,
    hamer_cache_mode: str,
) -> Path:
    dataset_id = _infer_dataset_id(sample_path, raw_sample)
    split = _infer_package_split(sample_path)
    key = _infer_hamer_key(sample_path, raw_sample)
    dataset_root = hamer_root / dataset_id

    mode_names = ("bbx", "auto") if hamer_cache_mode == "any" else (hamer_cache_mode,)
    candidates: list[Path] = []
    if split is not None:
        candidates.extend(dataset_root / split / mode / f"{key}.pt" for mode in mode_names)
    for mode in mode_names:
        candidates.extend(dataset_root.rglob(f"{mode}/{key}.pt"))
    candidates.extend(dataset_root.rglob(f"{key}.pt"))

    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Unable to locate a matching HaMeR file for sequence overlay: "
        f"dataset={dataset_id}, split={split}, key={key}, hamer_root={hamer_root}"
    )


def _load_hamer_image_paths(
    sample_path: Path,
    raw_sample: dict[str, Any],
    hamer_root: Path,
    hamer_cache_mode: str,
) -> list[str]:
    hamer_path = _find_hamer_file(sample_path, raw_sample, hamer_root=hamer_root, hamer_cache_mode=hamer_cache_mode)
    hamer_data = load_pt(hamer_path)
    image_paths = hamer_data.get("image_paths")
    if not image_paths:
        raise KeyError(f"HaMeR file does not contain image_paths required for overlay: {hamer_path}")

    seq_len = int(raw_sample["length"])
    if len(image_paths) != seq_len:
        raise RuntimeError(
            f"HaMeR image_paths length mismatch: package={seq_len}, hamer={len(image_paths)}, path={hamer_path}"
        )
    return [str(path) for path in image_paths]


def _load_rgb_image(path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _select_camera_intrinsics(raw_sample: dict[str, Any], frame_idx: int) -> np.ndarray:
    if "K_fullimg" not in raw_sample:
        raise KeyError("Sample does not contain K_fullimg required for --camera-mode dataset.")
    K = torch.as_tensor(raw_sample["K_fullimg"], dtype=torch.float32).cpu().numpy()
    if K.ndim == 2:
        return K
    if K.ndim == 3:
        return K[frame_idx]
    raise ValueError(f"Unexpected K_fullimg shape: {tuple(K.shape)}")


def _select_background_frame(
    raw_sample: dict[str, Any],
    frame_idx: int,
    background_image_paths: list[str] | None = None,
) -> np.ndarray:
    del frame_idx
    background_frame_idx = 0
    if "imgseq" in raw_sample:
        imgseq = torch.as_tensor(raw_sample["imgseq"], dtype=torch.uint8).cpu().numpy()
        return imgseq[background_frame_idx]
    if background_image_paths is not None:
        return _load_rgb_image(background_image_paths[background_frame_idx])
    if "first_img" in raw_sample:
        return torch.as_tensor(raw_sample["first_img"], dtype=torch.uint8).cpu().numpy()
    raise KeyError(
        "No background image available for overlay. "
        "Need imgseq, matching HaMeR image_paths, or first_img."
    )


def _infer_dataset_render_size(raw_sample: dict[str, Any], frame_idx: int, K: np.ndarray) -> tuple[int, int]:
    if "imgseq" in raw_sample:
        imgseq = torch.as_tensor(raw_sample["imgseq"], dtype=torch.uint8).cpu().numpy()
        return tuple(int(v) for v in imgseq[frame_idx].shape[:2])
    if frame_idx == 0 and "first_img" in raw_sample:
        first_img = torch.as_tensor(raw_sample["first_img"], dtype=torch.uint8).cpu().numpy()
        return tuple(int(v) for v in first_img.shape[:2])
    height = int(round(float(K[1, 2]) * 2.0))
    width = int(round(float(K[0, 2]) * 2.0))
    if height <= 0 or width <= 0:
        raise ValueError(f"Unable to infer render size from K_fullimg: {K.tolist()}")
    return height, width


def _project_points(points_xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    points_xyz = np.asarray(points_xyz, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    z = points_xyz[..., 2:3]
    z_safe = np.clip(z, 1e-6, None)
    u = points_xyz[..., 0:1] / z_safe * K[0, 0] + K[0, 2]
    v = points_xyz[..., 1:2] / z_safe * K[1, 1] + K[1, 2]
    return np.concatenate([u, v], axis=-1)


def _draw_joints_overlay(
    background_rgb: np.ndarray,
    joints_frame: np.ndarray,
    hand_valid: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    canvas = np.ascontiguousarray(np.asarray(background_rgb, dtype=np.uint8).copy())
    hand_colors = {
        0: (0, 220, 0),
        1: (255, 80, 0),
    }

    for hand_idx in range(min(len(hand_valid), joints_frame.shape[0])):
        if not bool(hand_valid[hand_idx]):
            continue
        joints_xyz = np.asarray(joints_frame[hand_idx], dtype=np.float32)
        joints_uv = _project_points(joints_xyz, K)
        z = joints_xyz[:, 2]
        color = hand_colors.get(hand_idx, (255, 255, 255))
        for joint_idx, (uv, depth) in enumerate(zip(joints_uv, z)):
            if not np.isfinite(uv).all() or float(depth) <= 0.0:
                continue
            pt = tuple(np.round(uv).astype(np.int32))
            cv2.circle(canvas, pt, 3, color, -1)
            cv2.putText(
                canvas,
                str(joint_idx),
                (pt[0] + 3, pt[1] - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


def main() -> None:
    args = parse_args()

    if args.render_all and args.frame_idx != 0:
        raise ValueError("--render-all does not accept --frame-idx other than 0. Omit it or keep 0.")
    if args.overlay and args.camera_mode != "dataset":
        raise ValueError("--overlay requires --camera-mode dataset.")

    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    render_device = resolve_device(args.render_device)
    if args.render_device == "auto":
        render_device = torch.device("cuda" if torch.cuda.is_available() else device.type)

    run_mode = f"{args.mode}_no_kp2d" if args.disable_kp2d else args.mode
    out_dir = build_run_dir(
        base_dir=args.out_dir,
        sample_path=args.sample_path,
        ckpt_path=args.ckpt_path,
        mode=run_mode,
        run_name=args.run_name,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_sample = load_pt(args.sample_path)
    normalize_sample_inplace(raw_sample)
    batch = prepare_demo_sample(raw_sample, text=args.text, mode=args.mode)
    batch = move_to_device(batch, device)

    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)

    with torch.no_grad():
        outputs = model.predict(batch)

    prediction = build_prediction_payload(model, batch, outputs, args.sample_path, args.text, args.mode)
    prediction_cpu = detach_to_cpu(prediction)
    squeezed_prediction = squeeze_prediction(prediction_cpu)

    predict_path = out_dir / "predict_output.pt"
    torch.save(squeezed_prediction, predict_path)

    render_length = int(raw_sample["length"]) if args.render_all else 1
    frame_indices = list(range(render_length)) if args.render_all else [args.frame_idx]
    background_image_paths = None
    needs_hamer_backgrounds = (
        args.overlay
        and "imgseq" not in raw_sample
        and "first_img" not in raw_sample
    )
    if needs_hamer_backgrounds:
        background_image_paths = _load_hamer_image_paths(
            args.sample_path,
            raw_sample,
            hamer_root=args.hamer_root,
            hamer_cache_mode=args.hamer_cache_mode,
        )
    fixed_K = None
    if args.camera_mode == "fixed":
        height = args.fixed_height
        width = args.fixed_width
        fixed_K = make_fixed_intrinsics(width=width, height=height, focal=args.fixed_focal)

    if render_device.type != "cuda":
        raise RuntimeError(
            "nvdiffrast rendering requires a CUDA device in this demo script. "
            f"Got render_device={render_device}."
        )
    import nvdiffrast.torch as dr

    glctx = dr.RasterizeCudaContext()
    rgb_frames: list[np.ndarray] = []
    overlay_frames: list[np.ndarray] = []
    joints_overlay_frames: list[np.ndarray] = []
    frame_metas: list[dict[str, Any]] = []

    for frame_idx in frame_indices:
        verts_frame, hand_valid = select_frame_render_inputs(raw_sample, squeezed_prediction, frame_idx)
        joints_frame = (
            squeezed_prediction["pred_geom_c"]["joints"][frame_idx]
            .detach()
            .cpu()
            .numpy()
        )

        background = None
        if args.camera_mode == "dataset":
            K = _select_camera_intrinsics(raw_sample, frame_idx)
            background = _select_background_frame(
                raw_sample,
                frame_idx,
                background_image_paths=background_image_paths,
            )
            if background is not None:
                height, width = background.shape[:2]
            else:
                height, width = _infer_dataset_render_size(raw_sample, frame_idx, K)
        else:
            K = fixed_K
            height = args.fixed_height
            width = args.fixed_width

        render_result = render_frame(
            verts_frame=verts_frame,
            valid_hands=hand_valid,
            endecoder=model.endecoder,
            K=K,
            height=height,
            width=width,
            render_device=render_device,
            background_rgb=background if args.overlay else None,
            glctx=glctx,
        )
        rgb_frames.append(render_result.rgb)
        if render_result.overlay is not None:
            overlay_frames.append(render_result.overlay)
        if background is not None:
            joints_overlay_frames.append(
                _draw_joints_overlay(
                    background_rgb=background,
                    joints_frame=joints_frame,
                    hand_valid=hand_valid,
                    K=K,
                )
            )

        frame_metas.append(
            {
                "frame_idx": frame_idx,
                **render_result.meta,
                "intrinsics": tensor_to_python(K),
                "valid_hands": hand_valid.tolist(),
            }
        )

    if args.render_all:
        rgb_dir = out_dir / "render_rgb_frames"
        overlay_dir = out_dir / "render_overlay_frames"
        joints_dir = out_dir / "joints_overlay_frames"
        for frame_idx, frame_rgb in zip(frame_indices, rgb_frames):
            save_rgb(rgb_dir / f"frame_{frame_idx:04d}.png", frame_rgb)
        save_rgb_video(out_dir / "render_rgb.mp4", rgb_frames, fps=args.fps)
        if overlay_frames:
            for frame_idx, frame_overlay in zip(frame_indices, overlay_frames):
                save_rgb(overlay_dir / f"frame_{frame_idx:04d}.png", frame_overlay)
            save_rgb_video(out_dir / "render_overlay.mp4", overlay_frames, fps=args.fps)
        if joints_overlay_frames:
            for frame_idx, frame_overlay in zip(frame_indices, joints_overlay_frames):
                save_rgb(joints_dir / f"frame_{frame_idx:04d}.png", frame_overlay)
            save_rgb_video(out_dir / "joints_overlay.mp4", joints_overlay_frames, fps=args.fps)
    else:
        save_rgb(out_dir / "render_rgb.png", rgb_frames[0])
        if overlay_frames:
            save_rgb(out_dir / "render_overlay.png", overlay_frames[0])
        if joints_overlay_frames:
            save_rgb(out_dir / "joints_overlay.png", joints_overlay_frames[0])

    render_meta = {
        "ckpt_path": str(args.ckpt_path),
        "sample_path": str(args.sample_path),
        "predict_output_path": str(predict_path),
        "text": args.text,
        "mode": args.mode,
        "disable_kp2d": args.disable_kp2d,
        "frame_idx": args.frame_idx,
        "render_all": args.render_all,
        "fps": args.fps,
        "camera_mode": args.camera_mode,
        "overlay": args.overlay,
        "background_frame_idx": 0,
        "device": str(device),
        "render_device": str(render_device),
        "checkpoint_load": incompatible,
        "camera_translation_missing": bool(squeezed_prediction["camera_translation_missing"]),
        "render": frame_metas[0] if len(frame_metas) == 1 else None,
        "render_sequence": frame_metas if len(frame_metas) > 1 else None,
        "sample_meta": tensor_to_python(raw_sample.get("meta", {})),
    }
    save_json(out_dir / "render_meta.json", render_meta)

    sample_info = {
        "sample_path": str(args.sample_path),
        "length": int(raw_sample["length"]),
        "mode": args.mode,
        "disable_kp2d": args.disable_kp2d,
        "meta": tensor_to_python(raw_sample.get("meta", {})),
        "keys": sorted(raw_sample.keys()),
    }
    save_json(out_dir / "input_sample.info.json", sample_info)

    print(f"Saved prediction to: {predict_path}")
    print(f"Saved render metadata to: {out_dir / 'render_meta.json'}")
    print(f"Output directory: {out_dir}")


if __name__ == "__main__":
    main()
