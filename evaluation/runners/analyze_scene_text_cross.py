from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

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
from script.analyze_branch_ablation import (  # noqa: E402
    DEFAULT_CKPT_PATH,
    DEFAULT_DINOV2_CKPT_PATH,
    DEFAULT_DINOV2_REPO_PATH,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_T5_SNAPSHOT_PATH,
    infer_text,
    predict_payload,
    resolve_device,
    safe_tensor,
    set_seed,
)
from script.analyze_text_sensitivity import (  # noqa: E402
    compare_payload,
    parse_target_xy,
    pred_cam_component_stats,
    remove_precomputed_text,
    text_case_summary,
    transl_component_stats,
)
from script.demo import build_prediction_payload, squeeze_prediction  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a 2x2 scene/text cross test: A_scene+A_text, A_scene+B_text, "
            "B_scene+A_text, B_scene+B_text."
        ),
    )
    parser.add_argument("--sample-a", type=Path, required=True)
    parser.add_argument("--sample-b", type=Path, required=True)
    parser.add_argument("--text-a", type=str, default=None)
    parser.add_argument("--text-b", type=str, default=None)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument(
        "--mode",
        choices=["generation", "reconstruction", "trajectory"],
        default="generation",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument("--exp", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "cross_out")
    parser.add_argument(
        "--save-predictions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save each cross case as sample.pt + predict_output.pt.",
    )
    parser.add_argument(
        "--use-precomputed-text-embed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Default false forces prompt re-encoding for the cross text.",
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


def sanitize_name(value: str, max_len: int = 48) -> str:
    import re

    cleaned = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("._")
    return (cleaned or "case")[:max_len]


def make_case_sample(
    raw_sample: dict[str, Any],
    text: str,
    mode: str,
    use_precomputed_text_embed: bool,
) -> dict[str, Any]:
    sample = copy.deepcopy(raw_sample)
    if not use_precomputed_text_embed:
        remove_precomputed_text(sample)
    return prepare_demo_sample(sample, text=text, mode=mode)


def maybe_encode_text_in_batch(model: Any, batch: dict[str, Any]) -> None:
    """Mirror demo.py: prepare text_embed outside model when absent."""
    if "text_embed" in batch:
        return
    with torch.no_grad():
        batch["text_embed"] = model.encode_text(
            batch.get("caption"),
            batch.get("has_text"),
        )


def unbatch_for_render(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: unbatch_for_render(item) for key, item in value.items()}
    if torch.is_tensor(value) and value.shape[:1] == (1,):
        return value[0]
    if isinstance(value, list) and len(value) == 1:
        return unbatch_for_render(value[0])
    return value


def run_case(
    model: Any,
    raw_sample: dict[str, Any],
    scene_path: Path,
    scene_name: str,
    text: str,
    text_name: str,
    args: argparse.Namespace,
    device: torch.device,
    case_dir: Path,
) -> dict[str, Any]:
    set_seed(args.seed)
    batch = make_case_sample(
        raw_sample=raw_sample,
        text=text,
        mode=args.mode,
        use_precomputed_text_embed=args.use_precomputed_text_embed,
    )
    batch = move_to_device(batch, device)
    maybe_encode_text_in_batch(model, batch)

    with torch.no_grad():
        outputs = model.predict(batch)

    analysis_payload = predict_payload_from_outputs(model, batch, outputs)
    summary = text_case_summary(analysis_payload)

    record = {
        "case": f"{scene_name}_scene__{text_name}_text",
        "scene_name": scene_name,
        "text_name": text_name,
        "scene_path": str(scene_path),
        "text": text,
        "target_xy": parse_target_xy(text),
        "summary": summary,
        "paths": {},
    }

    if args.save_predictions:
        case_dir.mkdir(parents=True, exist_ok=True)
        sample_cpu = unbatch_for_render(detach_to_cpu(batch))
        prediction = build_prediction_payload(
            model=model,
            batch=batch,
            outputs=outputs,
            sample_path=scene_path,
            text=text,
            mode=args.mode,
        )
        prediction_cpu = squeeze_prediction(detach_to_cpu(prediction))
        sample_path = case_dir / "sample.pt"
        predict_path = case_dir / "predict_output.pt"
        torch.save(sample_cpu, sample_path)
        torch.save(prediction_cpu, predict_path)
        save_json(
            case_dir / "input_sample.info.json",
            {
                "scene_path": str(scene_path),
                "scene_name": scene_name,
                "text_name": text_name,
                "text": text,
                "mode": args.mode,
                "target_xy": parse_target_xy(text),
            },
        )
        record["paths"] = {
            "case_dir": str(case_dir),
            "sample": str(sample_path),
            "prediction": str(predict_path),
        }

    record["_analysis_payload"] = analysis_payload
    return record


def predict_payload_from_outputs(model: Any, batch: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
    """Same analysis fields as analyze_branch_ablation.predict_payload, without rerunning model.predict."""
    from script.analyze_branch_ablation import split_pred_x_components, tensor_dict_subset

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


def compare_records(case: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    metrics = compare_payload(case["_analysis_payload"], baseline["_analysis_payload"])
    pred_cam = safe_tensor(case["_analysis_payload"].get("pred_cam"))
    base_cam = safe_tensor(baseline["_analysis_payload"].get("pred_cam"))
    pred_mano = case["_analysis_payload"].get("pred_mano_params_c")
    base_mano = baseline["_analysis_payload"].get("pred_mano_params_c")
    pred_transl = safe_tensor(pred_mano.get("transl")) if isinstance(pred_mano, dict) else None
    base_transl = safe_tensor(base_mano.get("transl")) if isinstance(base_mano, dict) else None
    metrics["pred_cam_component_stats"] = pred_cam_component_stats(pred_cam, base_cam)
    metrics["transl_c_component_stats"] = transl_component_stats(pred_transl, base_transl)
    return metrics


def strip_private_payload(record: dict[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out.pop("_analysis_payload", None)
    return out


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed)

    raw_a = load_data(args.sample_a)
    raw_b = load_data(args.sample_b)
    text_a = infer_text(raw_a, args.text_a)
    text_b = infer_text(raw_b, args.text_b)
    if not text_a.strip():
        raise ValueError("Could not infer text A; pass --text-a.")
    if not text_b.strip():
        raise ValueError("Could not infer text B; pass --text-b.")

    out_dir = (
        args.out_dir
        / f"cross__{sanitize_name(args.sample_a.stem)}__{sanitize_name(args.sample_b.stem)}__{args.mode}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = compose_config(args)
    model, incompatible = instantiate_model(cfg, args.ckpt_path, device)

    case_specs = [
        ("A", raw_a, args.sample_a, "A", text_a),
        ("A", raw_a, args.sample_a, "B", text_b),
        ("B", raw_b, args.sample_b, "A", text_a),
        ("B", raw_b, args.sample_b, "B", text_b),
    ]

    records: dict[str, dict[str, Any]] = {}
    for scene_name, raw_sample, scene_path, text_name, text in case_specs:
        case_key = f"{scene_name}{text_name}"
        records[case_key] = run_case(
            model=model,
            raw_sample=raw_sample,
            scene_path=scene_path,
            scene_name=scene_name,
            text=text,
            text_name=text_name,
            args=args,
            device=device,
            case_dir=out_dir / case_key,
        )

    comparisons = {
        "text_swap_same_scene": {
            "A_scene_B_text_vs_A_scene_A_text": compare_records(records["AB"], records["AA"]),
            "B_scene_A_text_vs_B_scene_B_text": compare_records(records["BA"], records["BB"]),
        },
        "scene_swap_same_text": {
            "B_scene_A_text_vs_A_scene_A_text": compare_records(records["BA"], records["AA"]),
            "A_scene_B_text_vs_B_scene_B_text": compare_records(records["AB"], records["BB"]),
        },
    }

    summary = {
        "ckpt_path": str(args.ckpt_path),
        "mode": args.mode,
        "seed": args.seed,
        "device": str(device),
        "uses_precomputed_text_embed": bool(args.use_precomputed_text_embed),
        "checkpoint_load": incompatible,
        "sample_a": str(args.sample_a),
        "sample_b": str(args.sample_b),
        "text_a": text_a,
        "text_b": text_b,
        "out_dir": str(out_dir),
        "cases": {key: strip_private_payload(value) for key, value in records.items()},
        "comparisons": comparisons,
        "how_to_read": {
            "text_swap_same_scene": "If these metrics are small, changing text under the same scene has little effect.",
            "scene_swap_same_text": "If these metrics are large, scene dominates under the same text.",
        },
    }
    save_json(out_dir / "cross_scene_text_summary.json", tensor_to_python(summary))
    print(f"[cross] wrote {out_dir}")


if __name__ == "__main__":
    main()
