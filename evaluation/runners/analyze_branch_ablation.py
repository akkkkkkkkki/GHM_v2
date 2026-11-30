from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import (  # noqa: E402
    compose_config,
    detach_to_cpu,
    instantiate_model,
    move_to_device,
    prepare_demo_sample,
    save_json,
    tensor_to_python,
)


DEFAULT_CKPT_PATH = ROOT_DIR / "checkpoint" / "mine" / "last.ckpt"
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure coarse condition-branch influence by input/mask ablation.",
    )
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["generation", "reconstruction", "trajectory"],
        default="generation",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Prompt text. Defaults to sample caption/text_options[0] when available.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument(
        "--scene-local-repo-path",
        type=str,
        default=str(DEFAULT_DINOV2_REPO_PATH),
    )
    parser.add_argument(
        "--scene-local-checkpoint-path",
        type=str,
        default=str(DEFAULT_DINOV2_CKPT_PATH),
    )
    parser.add_argument(
        "--text-local-pretrained-path",
        type=str,
        default=str(DEFAULT_T5_SNAPSHOT_PATH),
    )
    parser.add_argument(
        "--text-cache-dir",
        type=str,
        default=str(DEFAULT_HF_CACHE_DIR),
    )
    parser.add_argument(
        "--text-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu or --device auto.")
    return torch.device(name)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return as_text(value.item())
        return ""
    return "" if value is None else str(value)


def infer_text(sample: dict[str, Any], explicit_text: str | None) -> str:
    if explicit_text is not None:
        return explicit_text

    caption = as_text(sample.get("caption")).strip()
    if caption:
        return caption

    text_options = sample.get("text_options")
    if isinstance(text_options, dict) and "0" in text_options:
        return as_text(text_options["0"]).strip()
    if isinstance(text_options, (list, tuple)) and text_options:
        return as_text(text_options[0]).strip()
    return ""


def select_first_text_embed(sample: dict[str, Any]) -> None:
    """Mirror the dataset's assembled-text selection for direct h5/pt loading."""
    if "text_embed" in sample:
        return

    text_embeds = sample.get("text_embeds")
    if torch.is_tensor(text_embeds) and text_embeds.ndim == 3 and text_embeds.shape[0] > 0:
        sample["text_embed"] = text_embeds[0]
        sample["has_text"] = True
        sample.setdefault("mask", {})["has_text"] = True
        return

    if "text_embed" not in sample:
        sample["text_embed"] = torch.zeros(77, 1024, dtype=torch.float32)


def ensure_condition_mask(sample: dict[str, Any]) -> dict[str, Any]:
    length = int(sample["length"])
    condition_mask = sample.setdefault("condition_mask", {})
    for key in ("has_2d_mask", "has_cam_mask", "has_scene_mask"):
        if key not in condition_mask:
            condition_mask[key] = torch.ones(length, dtype=torch.bool)
    return condition_mask


def set_sequence_mask_false(sample: dict[str, Any], group: str, key: str) -> bool:
    length = int(sample["length"])
    parent = sample.setdefault(group, {})
    current = parent.get(key)
    if torch.is_tensor(current):
        parent[key] = torch.zeros_like(current, dtype=torch.bool)
    else:
        parent[key] = torch.zeros(length, dtype=torch.bool)
    return True


def zero_tensor_if_present(sample: dict[str, Any], key: str) -> bool:
    value = sample.get(key)
    if torch.is_tensor(value):
        sample[key] = torch.zeros_like(value)
        return True
    return False


def apply_no_text(sample: dict[str, Any]) -> dict[str, Any]:
    sample["caption"] = ""
    sample["has_text"] = False
    sample.setdefault("mask", {})["has_text"] = False
    changed = zero_tensor_if_present(sample, "text_embed")
    changed = zero_tensor_if_present(sample, "text_embeds") or changed
    return {"changed": True, "zeroed_text_tensor": changed}


def apply_no_scene(sample: dict[str, Any]) -> dict[str, Any]:
    ensure_condition_mask(sample)
    changed = set_sequence_mask_false(sample, "condition_mask", "has_scene_mask")
    changed = zero_tensor_if_present(sample, "scene_tokens") or changed
    return {"changed": changed}


def apply_no_2d(sample: dict[str, Any]) -> dict[str, Any]:
    ensure_condition_mask(sample)
    return {"changed": set_sequence_mask_false(sample, "condition_mask", "has_2d_mask")}


def apply_no_camera(sample: dict[str, Any]) -> dict[str, Any]:
    ensure_condition_mask(sample)
    return {"changed": set_sequence_mask_false(sample, "condition_mask", "has_cam_mask")}


def apply_no_image_mask(sample: dict[str, Any]) -> dict[str, Any]:
    return {"changed": set_sequence_mask_false(sample, "mask", "has_img_mask")}


def apply_no_f_imgseq(sample: dict[str, Any]) -> dict[str, Any]:
    changed = zero_tensor_if_present(sample, "f_imgseq")
    return {
        "changed": changed,
        "skipped_reason": None if changed else "sample has no tensor f_imgseq",
    }


ABLATIONS: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any]] | None]] = [
    ("baseline", None),
    ("no_text", apply_no_text),
    ("no_scene", apply_no_scene),
    ("no_2d", apply_no_2d),
    ("no_camera", apply_no_camera),
    ("no_image_mask", apply_no_image_mask),
    ("no_f_imgseq", apply_no_f_imgseq),
]


def build_case_sample(
    raw_sample: dict[str, Any],
    text: str,
    mode: str,
    apply_ablation: Callable[[dict[str, Any]], dict[str, Any]] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sample = copy.deepcopy(raw_sample)
    select_first_text_embed(sample)

    metadata: dict[str, Any] = {"changed": False, "skipped_reason": None}
    case_text = text
    if apply_ablation is not None:
        metadata.update(apply_ablation(sample))
        if sample.get("has_text") is False:
            case_text = ""

    batch = prepare_demo_sample(sample, text=case_text, mode=mode)
    return batch, metadata


def safe_tensor(value: Any) -> torch.Tensor | None:
    return value if torch.is_tensor(value) else None


def predict_payload(model: Any, batch: dict[str, Any]) -> dict[str, Any]:
    outputs = model.predict(batch)
    model_output = outputs.get("model_output", {})
    pred_x_start = safe_tensor(model_output.get("pred_x_start"))
    decode_dict = outputs.get("decode_dict")
    payload = {
        "pred_x_start": pred_x_start,
        "pred_x_components": split_pred_x_components(model, pred_x_start),
        "pred_cam": safe_tensor(model_output.get("pred_cam")),
        "decode_components": tensor_dict_subset(
            decode_dict,
            (
                "hand_pose",
                "betas",
                "global_orient",
                "global_orient_gv",
                "local_transl_vel",
                "relative_transl_gv0",
                "relative_transl_w",
            ),
        ),
        "decode_dict": decode_dict,
        "pred_mano_params_c": outputs.get("pred_mano_params_c"),
        "shapes": {},
    }

    pred_mano_params_c = payload["pred_mano_params_c"]
    if isinstance(pred_mano_params_c, dict):
        with torch.no_grad():
            pred_geom_c = model.endecoder.mano_forward(**pred_mano_params_c)
        payload["pred_joints_c"] = safe_tensor(pred_geom_c.get("joints"))
    else:
        payload["pred_joints_c"] = None

    for key in ("pred_x_start", "pred_cam", "pred_joints_c"):
        tensor = payload.get(key)
        if torch.is_tensor(tensor):
            payload["shapes"][key] = list(tensor.shape)

    return detach_to_cpu(payload)


def tensor_dict_subset(value: Any, keys: tuple[str, ...]) -> dict[str, torch.Tensor | None]:
    if not isinstance(value, dict):
        return {}
    return {key: safe_tensor(value.get(key)) for key in keys if torch.is_tensor(value.get(key))}


def split_pred_x_components(model: Any, pred_x_start: torch.Tensor | None) -> dict[str, torch.Tensor]:
    if pred_x_start is None:
        return {}

    endecoder = model.endecoder
    if pred_x_start.shape[-1] != endecoder.motion_dim_total:
        return {}

    x = endecoder.denormalize(pred_x_start)
    per_hand = endecoder.motion_dim_per_hand
    hand_tensors = [x[..., :per_hand], x[..., per_hand:]]
    components: dict[str, torch.Tensor] = {}

    for key, index in endecoder.indices_per_hand.items():
        index = index.to(device=x.device)
        values = [hand_x.index_select(-1, index) for hand_x in hand_tensors]
        components[key] = torch.stack(values, dim=2)

    return components


def mse_delta(a: torch.Tensor | None, b: torch.Tensor | None) -> float | None:
    if a is None or b is None or tuple(a.shape) != tuple(b.shape):
        return None
    return float((a.float() - b.float()).square().mean().item())


def l2_mean_delta(a: torch.Tensor | None, b: torch.Tensor | None) -> float | None:
    if a is None or b is None or tuple(a.shape) != tuple(b.shape):
        return None
    diff = a.float() - b.float()
    if diff.ndim == 0:
        return float(diff.abs().item())
    return float(diff.reshape(-1, diff.shape[-1]).norm(dim=-1).mean().item())


def metric_or_rank_value(value: float | None) -> float:
    if value is None or not math.isfinite(value):
        return float("-inf")
    return value


def compare_to_baseline(case_payload: dict[str, Any], baseline_payload: dict[str, Any]) -> dict[str, Any]:
    pred_x = safe_tensor(case_payload.get("pred_x_start"))
    base_x = safe_tensor(baseline_payload.get("pred_x_start"))
    pred_cam = safe_tensor(case_payload.get("pred_cam"))
    base_cam = safe_tensor(baseline_payload.get("pred_cam"))
    pred_joints = safe_tensor(case_payload.get("pred_joints_c"))
    base_joints = safe_tensor(baseline_payload.get("pred_joints_c"))

    return {
        "pred_x_start_mse": mse_delta(pred_x, base_x),
        "pred_x_start_l2_mean": l2_mean_delta(pred_x, base_x),
        "pred_cam_mse": mse_delta(pred_cam, base_cam),
        "pred_cam_l2_mean": l2_mean_delta(pred_cam, base_cam),
        "joints_c_mpjpe_like_mean": l2_mean_delta(pred_joints, base_joints),
        "pred_x_component_metrics": compare_component_dicts(
            case_payload.get("pred_x_components", {}),
            baseline_payload.get("pred_x_components", {}),
        ),
        "decoded_component_metrics": compare_component_dicts(
            case_payload.get("decode_components", {}),
            baseline_payload.get("decode_components", {}),
        ),
    }


def compare_component_dicts(case_components: Any, baseline_components: Any) -> dict[str, dict[str, float | None]]:
    if not isinstance(case_components, dict) or not isinstance(baseline_components, dict):
        return {}

    metrics: dict[str, dict[str, float | None]] = {}
    for key in sorted(set(case_components) & set(baseline_components)):
        case_tensor = safe_tensor(case_components.get(key))
        baseline_tensor = safe_tensor(baseline_components.get(key))
        metrics[key] = {
            "mse": mse_delta(case_tensor, baseline_tensor),
            "l2_mean": l2_mean_delta(case_tensor, baseline_tensor),
        }
    return metrics


def default_out_path(sample_path: Path, mode: str) -> Path:
    return ROOT_DIR / "ablation_out" / f"{sample_path.stem}__{mode}__branch_ablation.json"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed)

    raw_sample = load_data(args.sample_path)
    text = infer_text(raw_sample, args.text)

    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)

    results: list[dict[str, Any]] = []
    baseline_payload: dict[str, Any] | None = None

    for case_name, ablation_fn in ABLATIONS:
        case_record: dict[str, Any] = {
            "case": case_name,
            "ok": False,
            "ablation": {},
            "metrics": {},
            "shapes": {},
        }
        try:
            batch, ablation_meta = build_case_sample(
                raw_sample=raw_sample,
                text=text,
                mode=args.mode,
                apply_ablation=ablation_fn,
            )
            case_record["ablation"] = ablation_meta

            if ablation_meta.get("skipped_reason"):
                case_record["ok"] = True
                case_record["skipped"] = True
                results.append(case_record)
                continue

            set_seed(args.seed)
            batch = move_to_device(batch, device)
            with torch.no_grad():
                payload = predict_payload(model, batch)

            case_record["ok"] = True
            case_record["shapes"] = payload.get("shapes", {})

            if case_name == "baseline":
                baseline_payload = payload
                case_record["metrics"] = {
                    "pred_x_start_mse": 0.0,
                    "pred_x_start_l2_mean": 0.0,
                    "pred_cam_mse": 0.0,
                    "pred_cam_l2_mean": 0.0,
                    "joints_c_mpjpe_like_mean": 0.0,
                    "pred_x_component_metrics": zero_component_metrics(
                        payload.get("pred_x_components", {})
                    ),
                    "decoded_component_metrics": zero_component_metrics(
                        payload.get("decode_components", {})
                    ),
                }
            elif baseline_payload is None:
                raise RuntimeError("Baseline payload is missing.")
            else:
                case_record["metrics"] = compare_to_baseline(payload, baseline_payload)
        except Exception as exc:  # noqa: BLE001 - keep batch ablation report complete.
            case_record["error"] = f"{type(exc).__name__}: {exc}"

        results.append(case_record)

    sorted_results = sorted(
        results,
        key=lambda item: metric_or_rank_value(
            item.get("metrics", {}).get("pred_x_start_l2_mean")
        ),
        reverse=True,
    )

    payload = {
        "ckpt_path": str(args.ckpt_path),
        "sample_path": str(args.sample_path),
        "mode": args.mode,
        "seed": args.seed,
        "device": str(device),
        "text": text,
        "checkpoint_load": incompatible,
        "results": sorted_results,
        "results_original_order": results,
    }

    out_path = args.out_path or default_out_path(args.sample_path, args.mode)
    save_json(out_path, tensor_to_python(payload))
    print(f"[ablation] wrote {out_path}")


def zero_component_metrics(components: Any) -> dict[str, dict[str, float]]:
    if not isinstance(components, dict):
        return {}
    return {
        key: {"mse": 0.0, "l2_mean": 0.0}
        for key, value in components.items()
        if torch.is_tensor(value)
    }


if __name__ == "__main__":
    main()
