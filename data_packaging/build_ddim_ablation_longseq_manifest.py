#!/usr/bin/env python3
"""Build a matched long-sequence manifest for a generation DDIM ablation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument(
        "--base-genhand-method",
        default="genhand",
        help="GenHand method to use as the per-condition template.",
    )
    parser.add_argument("--inference-root", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument(
        "--candidate-task",
        choices=("generation", "generation_wrist"),
        default="generation_wrist",
    )
    parser.add_argument("--method-prefix", required=True)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(step <= 0 for step in args.steps):
        raise ValueError("All DDIM step counts must be positive")

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    oracle_wrist = args.candidate_task == "generation_wrist"
    entries: list[dict] = []
    for source in base["entries"]:
        if source["method"] == args.base_genhand_method:
            for step in args.steps:
                candidate = copy.deepcopy(source)
                candidate["method"] = f"{args.method_prefix}_ddim{step}"
                prediction = (
                    args.inference_root
                    / f"ddim{step}"
                    / "holoassist"
                    / "val"
                    / args.run_label
                    / str(source["condition_id"])
                    / ".work"
                    / args.candidate_task
                    / "predict_output.pt"
                ).resolve()
                if not prediction.is_file():
                    raise FileNotFoundError(prediction)
                candidate["prediction_path"] = str(prediction)
                candidate_options = {
                    "checkpoint_comparison_role": "ddim_ablation_candidate",
                    "generation_mode": args.candidate_task,
                    "conditioning_protocol": (
                        "oracle_full_future_2d_wrist"
                        if oracle_wrist
                        else "text_scene_mano0_no_future_wrist"
                    ),
                    "comparison_scope": (
                        "diagnostic_upper_bound_not_latentact_fair"
                        if oracle_wrist
                        else "no_future_wrist_vs_latentact_native_contact"
                    ),
                    "inference_seed": 0,
                    "guidance_scale": args.guidance_scale,
                    "cfg_strict_text_uncond": True,
                    "ddim_steps": step,
                }
                if oracle_wrist:
                    candidate_options["wrist_source"] = (
                        "H5 kp2d wrist joint normalized by image size"
                    )
                candidate.setdefault("options", {}).update(candidate_options)
                entries.append(candidate)
        elif source["method"] in {"latentact", "latentact_chunk_concat"}:
            reference = copy.deepcopy(source)
            reference.setdefault("options", {}).update(
                {
                    "checkpoint_comparison_role": "fixed_latentact_reference",
                    "conditioning_protocol": "latentact_native_3d_contact_no_future_wrist",
                    "comparison_scope": "visual_reference_different_conditioning",
                }
            )
            entries.append(reference)

    payload = {
        **base,
        "comparison_protocol": (
            "genhand_oracle_wrist_ddim_ablation_vs_latentact_v1"
            if oracle_wrist
            else "genhand_no_wrist_ddim_ablation_vs_latentact_v1"
        ),
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    methods = sorted({entry["method"] for entry in entries})
    conditions = sorted({entry["condition_id"] for entry in entries})
    print(f"Manifest: {args.output.resolve()}")
    print(f"Methods: {methods}")
    print(f"Conditions: {conditions}")


if __name__ == "__main__":
    main()
