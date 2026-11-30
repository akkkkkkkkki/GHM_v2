#!/usr/bin/env python3
"""Build a GenHand checkpoint-swap versus baseline/LatentAct manifest."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--new-inference-root", type=Path, required=True)
    parser.add_argument("--new-run-label", required=True)
    parser.add_argument(
        "--candidate-task",
        choices=("generation", "generation_wrist"),
        required=True,
    )
    parser.add_argument(
        "--candidate-method",
        help="Manifest method name for the candidate checkpoint.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    oracle_wrist = args.candidate_task == "generation_wrist"
    candidate_method = args.candidate_method or (
        "genhand_0912_step310k_oracle_2d_wrist"
        if oracle_wrist
        else "genhand_0912_step310k_no_wrist"
    )
    entries = []
    for source in base["entries"]:
        current = copy.deepcopy(source)
        if current["method"] == "genhand":
            current["method"] = "genhand_0917_step210k"
            current.setdefault("options", {}).update(
                {
                    "checkpoint_comparison_role": "current_baseline",
                    "conditioning_protocol": "text_scene_mano0_no_future_wrist",
                }
            )
            entries.append(current)

            replacement = copy.deepcopy(current)
            replacement["method"] = candidate_method
            prediction = (
                args.new_inference_root
                / "holoassist"
                / "val"
                / args.new_run_label
                / str(source["condition_id"])
                / ".work"
                / args.candidate_task
                / "predict_output.pt"
            ).resolve()
            if not prediction.is_file():
                raise FileNotFoundError(prediction)
            replacement["prediction_path"] = str(prediction)
            candidate_options = {
                "checkpoint_comparison_role": "candidate",
                "generation_mode": args.candidate_task,
                "conditioning_protocol": (
                    "oracle_full_future_2d_wrist"
                    if oracle_wrist
                    else "text_scene_mano0_no_future_wrist"
                ),
                "comparison_scope": (
                    "diagnostic_upper_bound_not_latentact_fair"
                    if oracle_wrist
                    else "same_inference_protocol_as_genhand_0917_baseline"
                ),
                "inference_seed": 0,
                "guidance_scale": 1.0,
                "cfg_strict_text_uncond": True,
            }
            if oracle_wrist:
                candidate_options["wrist_source"] = (
                    "H5 kp2d wrist joint normalized by image size"
                )
            replacement.setdefault("options", {}).update(candidate_options)
            entries.append(replacement)
        elif current["method"] == "latentact_chunk_concat":
            current.setdefault("options", {}).update(
                {
                    "checkpoint_comparison_role": "fixed_latentact_reference",
                    "conditioning_protocol": (
                        "latentact_native_3d_contact_no_future_wrist"
                    ),
                    "comparison_scope": "visual_reference_different_conditioning",
                }
            )
            entries.append(current)

    payload = {
        **base,
        "comparison_protocol": (
            "genhand_oracle_wrist_checkpoint_swap_vs_latentact_direct_chunks_v1"
            if oracle_wrist
            else "genhand_no_wrist_checkpoint_swap_vs_latentact_direct_chunks_v1"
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
