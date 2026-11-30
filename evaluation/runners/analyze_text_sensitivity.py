from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import (  # noqa: E402
    WITH_COORD,
    WITHOUT_COORD,
    load_data,
    normalize_text_option_coord_states,
    normalize_text_options,
)
from demo.common import (  # noqa: E402
    compose_config,
    detach_to_cpu,
    instantiate_model,
    move_to_device,
    prepare_demo_sample,
    save_json,
    tensor_to_python,
)
from script.analyze_branch_ablation import (  # noqa: E402
    DEFAULT_CKPT_PATH,
    DEFAULT_DINOV2_CKPT_PATH,
    DEFAULT_DINOV2_REPO_PATH,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_T5_SNAPSHOT_PATH,
    as_text,
    compare_component_dicts,
    infer_text,
    l2_mean_delta,
    mse_delta,
    resolve_device,
    safe_tensor,
    set_seed,
    split_pred_x_components,
    tensor_dict_subset,
)
from script.demo import build_prediction_payload, squeeze_prediction  # noqa: E402


TARGET_XY_PATTERN = re.compile(
    r"<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*>"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one sample with multiple text prompts and compare text-conditioned outputs.",
    )
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--sample-path", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=[
            "generation",
            "generation_cliffcam",
            "reconstruction",
            "trajectory",
        ],
        default="generation",
    )
    parser.add_argument(
        "--text",
        action="append",
        default=[],
        help="Text prompt. Repeat this flag to test multiple prompts.",
    )
    parser.add_argument(
        "--text-file",
        type=Path,
        default=None,
        help="Optional UTF-8 file with one prompt per non-empty line.",
    )
    parser.add_argument(
        "--include-sample-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the sample's own caption/text_options[0] as the first prompt.",
    )
    parser.add_argument(
        "--include-dataset-paired-texts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include one same-group with_coord/without_coord pair from sample text_options.",
    )
    parser.add_argument(
        "--require-dataset-paired-texts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail if --include-dataset-paired-texts cannot find a same-group coord pair.",
    )
    parser.add_argument(
        "--use-precomputed-text-embed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use text_embed/text_embeds stored in the sample. Default false forces "
            "T5 re-encoding so changed --text actually reaches the model."
        ),
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--out-path", type=Path, default=None)
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save each text case as sample.pt + predict_output.pt for later rendering.",
    )
    parser.add_argument(
        "--predictions-out-dir",
        type=Path,
        default=ROOT_DIR / "text_sensitivity_out",
        help="Root directory for per-text renderable prediction cases.",
    )
    parser.add_argument("--scene-local-repo-path", type=str, default=str(DEFAULT_DINOV2_REPO_PATH))
    parser.add_argument("--scene-local-checkpoint-path", type=str, default=str(DEFAULT_DINOV2_CKPT_PATH))
    parser.add_argument("--text-local-pretrained-path", type=str, default=str(DEFAULT_T5_SNAPSHOT_PATH))
    parser.add_argument("--text-cache-dir", type=str, default=str(DEFAULT_HF_CACHE_DIR))
    parser.add_argument(
        "--text-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def _text_option_group_ids(raw_sample: dict[str, Any], expected_len: int) -> list[str]:
    group_ids = normalize_text_options(raw_sample.get("text_option_group_id"))
    if len(group_ids) != expected_len:
        return []
    return group_ids


def _coord_state_for_text(text: str) -> str:
    return WITH_COORD if parse_target_xy(text) is not None else WITHOUT_COORD


def dataset_paired_text_cases(raw_sample: dict[str, Any]) -> list[dict[str, Any]]:
    options = normalize_text_options(raw_sample.get("text_options"))
    if not options:
        return []

    states = normalize_text_option_coord_states(
        raw_sample.get("text_option_coord_state"),
        expected_len=len(options),
    )
    if not states:
        states = [_coord_state_for_text(text) for text in options]

    group_ids = _text_option_group_ids(raw_sample, len(options))
    if not group_ids:
        return []

    groups: dict[str, dict[str, list[tuple[int, str]]]] = {}
    group_order: list[str] = []
    for index, (text, state, group_id) in enumerate(zip(options, states, group_ids)):
        if group_id not in groups:
            groups[group_id] = {WITH_COORD: [], WITHOUT_COORD: []}
            group_order.append(group_id)
        if state in {WITH_COORD, WITHOUT_COORD}:
            groups[group_id][state].append((index, text))

    caption = infer_text(raw_sample, explicit_text=None).strip()
    preferred_group: str | None = None
    if caption:
        for group_id in group_order:
            paired = groups[group_id]
            if not paired[WITH_COORD] or not paired[WITHOUT_COORD]:
                continue
            if any(text == caption for _, text in paired[WITH_COORD] + paired[WITHOUT_COORD]):
                preferred_group = group_id
                break

    selected_group = preferred_group
    if selected_group is None:
        for group_id in group_order:
            paired = groups[group_id]
            if paired[WITH_COORD] and paired[WITHOUT_COORD]:
                selected_group = group_id
                break
    if selected_group is None:
        return []

    paired = groups[selected_group]
    selected = [
        (WITH_COORD, *paired[WITH_COORD][0]),
        (WITHOUT_COORD, *paired[WITHOUT_COORD][0]),
    ]
    return [
        {
            "text": text,
            "text_source": "dataset_text_option",
            "text_option_index": index,
            "text_option_coord_state": state,
            "text_option_group_id": selected_group,
        }
        for state, index, text in selected
    ]


def read_text_cases(args: argparse.Namespace, raw_sample: dict[str, Any]) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    if args.include_dataset_paired_texts:
        paired_cases = dataset_paired_text_cases(raw_sample)
        if not paired_cases and args.require_dataset_paired_texts:
            raise ValueError(
                "No same-group with_coord/without_coord pair found in sample text_options."
            )
        cases.extend(paired_cases)

    if args.include_sample_text:
        sample_text = infer_text(raw_sample, explicit_text=None).strip()
        if sample_text:
            cases.append(
                {
                    "text": sample_text,
                    "text_source": "sample_text",
                    "text_option_index": None,
                    "text_option_coord_state": _coord_state_for_text(sample_text),
                    "text_option_group_id": None,
                }
            )

    cases.extend(
        {
            "text": text.strip(),
            "text_source": "provided",
            "text_option_index": None,
            "text_option_coord_state": _coord_state_for_text(text.strip()),
            "text_option_group_id": None,
        }
        for text in args.text
        if text.strip()
    )

    if args.text_file is not None:
        with args.text_file.open("r", encoding="utf-8") as f:
            cases.extend(
                {
                    "text": line.strip(),
                    "text_source": "text_file",
                    "text_option_index": None,
                    "text_option_coord_state": _coord_state_for_text(line.strip()),
                    "text_option_group_id": None,
                }
                for line in f
                if line.strip()
            )

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        text = case["text"]
        if text in seen:
            continue
        deduped.append(case)
        seen.add(text)

    if not deduped:
        raise ValueError("No text prompts provided. Use --text, --text-file, or keep --include-sample-text.")
    return deduped


def remove_precomputed_text(sample: dict[str, Any]) -> None:
    sample.pop("text_embed", None)
    sample.pop("text_embeds", None)
    sample.pop("text_options", None)
    mask = sample.setdefault("mask", {})
    mask["has_text"] = True


def parse_target_xy(text: str) -> list[float] | None:
    match = TARGET_XY_PATTERN.search(text)
    if match is None:
        return None
    return [float(match.group(1)), float(match.group(2))]


def build_batch(raw_sample: dict[str, Any], text: str, mode: str, use_precomputed_text_embed: bool) -> dict[str, Any]:
    sample = copy.deepcopy(raw_sample)
    if not use_precomputed_text_embed:
        remove_precomputed_text(sample)
    return prepare_demo_sample(sample, text=text, mode=mode)


def sanitize_case_name(value: str, max_len: int = 56) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    return (cleaned or "text")[:max_len]


def default_predictions_dir(sample_path: Path, mode: str) -> Path:
    return ROOT_DIR / "text_sensitivity_out" / f"{sample_path.stem}__{mode}__text_sensitivity"


def unbatch_for_render(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: unbatch_for_render(item) for key, item in value.items()}
    if torch.is_tensor(value) and value.shape[:1] == (1,):
        return value[0]
    if isinstance(value, list) and len(value) == 1:
        return unbatch_for_render(value[0])
    return value


def predict_payload_from_outputs(model: Any, outputs: dict[str, Any]) -> dict[str, Any]:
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

    return detach_to_cpu(payload)


def save_render_case(
    *,
    model: Any,
    batch: dict[str, Any],
    outputs: dict[str, Any],
    sample_path: Path,
    text: str,
    text_source: str,
    text_option_index: int | None,
    text_option_coord_state: str | None,
    text_option_group_id: str | None,
    mode: str,
    index: int,
    case_dir: Path,
) -> dict[str, str]:
    case_dir.mkdir(parents=True, exist_ok=True)
    sample_cpu = unbatch_for_render(detach_to_cpu(batch))
    prediction = build_prediction_payload(
        model=model,
        batch=batch,
        outputs=outputs,
        sample_path=sample_path,
        text=text,
        mode=mode,
    )
    prediction_cpu = squeeze_prediction(detach_to_cpu(prediction))

    sample_pt_path = case_dir / "sample.pt"
    predict_output_path = case_dir / "predict_output.pt"
    torch.save(sample_cpu, sample_pt_path)
    torch.save(prediction_cpu, predict_output_path)
    save_json(
        case_dir / "input_sample.info.json",
        {
            "sample_path": str(sample_path),
            "index": index,
            "text": text,
            "text_source": text_source,
            "text_option_index": text_option_index,
            "text_option_coord_state": text_option_coord_state,
            "text_option_group_id": text_option_group_id,
            "mode": mode,
            "target_xy": parse_target_xy(text),
            "keys": sorted(sample_cpu.keys()) if isinstance(sample_cpu, dict) else [],
        },
    )
    return {
        "case_dir": str(case_dir),
        "sample": str(sample_pt_path),
        "prediction": str(predict_output_path),
    }


def tensor_mean(value: Any) -> Any:
    tensor = safe_tensor(value)
    if tensor is None:
        return None
    if tensor.numel() == 0:
        return None
    return tensor.float().mean(dim=tuple(range(tensor.ndim - 1))).detach().cpu()


def text_case_summary(payload: dict[str, Any]) -> dict[str, Any]:
    pred_cam = safe_tensor(payload.get("pred_cam"))
    pred_joints = safe_tensor(payload.get("pred_joints_c"))
    pred_mano_params_c = payload.get("pred_mano_params_c")
    transl_c = None
    if isinstance(pred_mano_params_c, dict):
        transl_c = safe_tensor(pred_mano_params_c.get("transl"))

    summary = {
        "pred_cam_mean": tensor_mean(pred_cam),
        "transl_c_mean": tensor_mean(transl_c),
        "joint0_c_mean": tensor_mean(pred_joints[..., 0, :]) if pred_joints is not None else None,
    }
    return summary


def pred_cam_component_stats(pred_cam: torch.Tensor | None, base_pred_cam: torch.Tensor | None) -> dict[str, Any]:
    if pred_cam is None:
        return {}

    names = ("s", "tx", "ty")
    flat = pred_cam.float().reshape(-1, pred_cam.shape[-1])
    stats: dict[str, Any] = {}

    base_flat = None
    delta_flat = None
    if base_pred_cam is not None and tuple(base_pred_cam.shape) == tuple(pred_cam.shape):
        base_flat = base_pred_cam.float().reshape(-1, base_pred_cam.shape[-1])
        delta_flat = flat - base_flat

    for idx, name in enumerate(names[: flat.shape[-1]]):
        item: dict[str, Any] = {
            "mean": float(flat[:, idx].mean().item()),
            "std": float(flat[:, idx].std(unbiased=False).item()),
            "min": float(flat[:, idx].min().item()),
            "max": float(flat[:, idx].max().item()),
        }
        if delta_flat is not None and base_flat is not None:
            delta = delta_flat[:, idx]
            base_mean = float(base_flat[:, idx].mean().item())
            item.update(
                {
                    "baseline_mean": base_mean,
                    "delta_mean": float(delta.mean().item()),
                    "delta_abs_mean": float(delta.abs().mean().item()),
                    "delta_min": float(delta.min().item()),
                    "delta_max": float(delta.max().item()),
                    "relative_delta_mean": (
                        float(delta.mean().item()) / base_mean
                        if abs(base_mean) > 1e-8
                        else None
                    ),
                }
            )
        stats[name] = item

    return stats


def transl_component_stats(transl: torch.Tensor | None, base_transl: torch.Tensor | None) -> dict[str, Any]:
    if transl is None:
        return {}

    names = ("x", "y", "z")
    flat = transl.float().reshape(-1, transl.shape[-1])
    stats: dict[str, Any] = {}

    base_flat = None
    delta_flat = None
    if base_transl is not None and tuple(base_transl.shape) == tuple(transl.shape):
        base_flat = base_transl.float().reshape(-1, base_transl.shape[-1])
        delta_flat = flat - base_flat

    for idx, name in enumerate(names[: flat.shape[-1]]):
        item: dict[str, Any] = {
            "mean": float(flat[:, idx].mean().item()),
            "std": float(flat[:, idx].std(unbiased=False).item()),
            "min": float(flat[:, idx].min().item()),
            "max": float(flat[:, idx].max().item()),
        }
        if delta_flat is not None and base_flat is not None:
            delta = delta_flat[:, idx]
            base_mean = float(base_flat[:, idx].mean().item())
            item.update(
                {
                    "baseline_mean": base_mean,
                    "delta_mean": float(delta.mean().item()),
                    "delta_abs_mean": float(delta.abs().mean().item()),
                    "delta_min": float(delta.min().item()),
                    "delta_max": float(delta.max().item()),
                    "relative_delta_mean": (
                        float(delta.mean().item()) / base_mean
                        if abs(base_mean) > 1e-8
                        else None
                    ),
                }
            )
        stats[name] = item

    return stats


def compare_payload(case_payload: dict[str, Any], baseline_payload: dict[str, Any]) -> dict[str, Any]:
    pred_cam = safe_tensor(case_payload.get("pred_cam"))
    base_cam = safe_tensor(baseline_payload.get("pred_cam"))
    pred_joints = safe_tensor(case_payload.get("pred_joints_c"))
    base_joints = safe_tensor(baseline_payload.get("pred_joints_c"))

    pred_mano_params_c = case_payload.get("pred_mano_params_c")
    base_mano_params_c = baseline_payload.get("pred_mano_params_c")
    pred_transl = safe_tensor(pred_mano_params_c.get("transl")) if isinstance(pred_mano_params_c, dict) else None
    base_transl = safe_tensor(base_mano_params_c.get("transl")) if isinstance(base_mano_params_c, dict) else None

    return {
        "pred_cam_mse": mse_delta(pred_cam, base_cam),
        "pred_cam_l2_mean": l2_mean_delta(pred_cam, base_cam),
        "transl_c_mse": mse_delta(pred_transl, base_transl),
        "transl_c_l2_mean": l2_mean_delta(pred_transl, base_transl),
        "joints_c_mse": mse_delta(pred_joints, base_joints),
        "joints_c_l2_mean": l2_mean_delta(pred_joints, base_joints),
        "pred_cam_component_stats": pred_cam_component_stats(pred_cam, base_cam),
        "transl_c_component_stats": transl_component_stats(pred_transl, base_transl),
        "pred_x_component_metrics": compare_component_dicts(
            case_payload.get("pred_x_components", {}),
            baseline_payload.get("pred_x_components", {}),
        ),
        "decoded_component_metrics": compare_component_dicts(
            case_payload.get("decode_components", {}),
            baseline_payload.get("decode_components", {}),
        ),
    }


def default_out_path(sample_path: Path, mode: str) -> Path:
    return ROOT_DIR / "ablation_out" / f"{sample_path.stem}__{mode}__text_sensitivity.json"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed)

    raw_sample = load_data(args.sample_path)
    text_cases = read_text_cases(args, raw_sample)
    predictions_root = args.predictions_out_dir
    if args.save_predictions and predictions_root == ROOT_DIR / "text_sensitivity_out":
        predictions_root = default_predictions_dir(args.sample_path, args.mode)

    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)

    baseline_payload: dict[str, Any] | None = None
    results: list[dict[str, Any]] = []

    for index, text_case in enumerate(text_cases):
        text = text_case["text"]
        record: dict[str, Any] = {
            "index": index,
            "text": text,
            "text_source": text_case.get("text_source"),
            "text_option_index": text_case.get("text_option_index"),
            "text_option_coord_state": text_case.get("text_option_coord_state"),
            "text_option_group_id": text_case.get("text_option_group_id"),
            "target_xy": parse_target_xy(text),
            "ok": False,
            "metrics_vs_baseline_text": {},
            "summary": {},
        }
        try:
            set_seed(args.seed)
            batch = build_batch(
                raw_sample,
                text=text,
                mode=args.mode,
                use_precomputed_text_embed=args.use_precomputed_text_embed,
            )
            batch = move_to_device(batch, device)
            with torch.no_grad():
                outputs = model.predict(batch)
            payload = predict_payload_from_outputs(model, outputs)

            if baseline_payload is None:
                baseline_payload = payload
                baseline_pred_cam = safe_tensor(payload.get("pred_cam"))
                baseline_mano_params_c = payload.get("pred_mano_params_c")
                baseline_transl_c = (
                    safe_tensor(baseline_mano_params_c.get("transl"))
                    if isinstance(baseline_mano_params_c, dict)
                    else None
                )
                record["metrics_vs_baseline_text"] = {
                    "pred_cam_mse": 0.0,
                    "pred_cam_l2_mean": 0.0,
                    "transl_c_mse": 0.0,
                    "transl_c_l2_mean": 0.0,
                    "joints_c_mse": 0.0,
                    "joints_c_l2_mean": 0.0,
                    "pred_cam_component_stats": pred_cam_component_stats(
                        baseline_pred_cam,
                        baseline_pred_cam,
                    ),
                    "transl_c_component_stats": transl_component_stats(
                        baseline_transl_c,
                        baseline_transl_c,
                    ),
                }
            else:
                record["metrics_vs_baseline_text"] = compare_payload(payload, baseline_payload)

            record["summary"] = text_case_summary(payload)
            if args.save_predictions:
                case_name = f"{index:02d}__{sanitize_case_name(text)}"
                record["paths"] = save_render_case(
                    model=model,
                    batch=batch,
                    outputs=outputs,
                    sample_path=args.sample_path,
                    text=text,
                    text_source=str(text_case.get("text_source") or "text_sensitivity"),
                    text_option_index=text_case.get("text_option_index"),
                    text_option_coord_state=text_case.get("text_option_coord_state"),
                    text_option_group_id=text_case.get("text_option_group_id"),
                    mode=args.mode,
                    index=index,
                    case_dir=predictions_root / case_name,
                )
            record["ok"] = True
        except Exception as exc:  # noqa: BLE001 - keep report complete.
            record["error"] = f"{type(exc).__name__}: {exc}"

        results.append(record)

    payload = {
        "ckpt_path": str(args.ckpt_path),
        "sample_path": str(args.sample_path),
        "mode": args.mode,
        "seed": args.seed,
        "device": str(device),
        "uses_precomputed_text_embed": bool(args.use_precomputed_text_embed),
        "predictions_out_dir": str(predictions_root) if args.save_predictions else None,
        "checkpoint_load": incompatible,
        "results": results,
    }

    out_path = args.out_path or default_out_path(args.sample_path, args.mode)
    save_json(out_path, tensor_to_python(payload))
    print(f"[text_sensitivity] wrote {out_path}")


if __name__ == "__main__":
    main()
