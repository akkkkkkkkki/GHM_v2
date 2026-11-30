#!/usr/bin/env python3
"""Build a matched high-motion manifest with a static first-frame baseline."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hand_eval.generation.adapters import ManoDecoder, ManifestEntry, load_entry
from hand_eval.generation.metrics import _latentact_30step_view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--inference-root", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=(5, 10))
    parser.add_argument(
        "--candidate-task",
        choices=("generation", "generation_wrist"),
        default="generation",
    )
    parser.add_argument("--method-prefix")
    parser.add_argument(
        "--replace-ddim2-from-inference",
        action="store_true",
        help="Load DDIM-2 from inference-root instead of retaining the base entry.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mano-assets-root", type=Path, default=Path("assets/mano_v1_2")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    requested = {
        value if value.startswith("seq_") else f"seq_{int(value)}"
        for value in args.conditions
    }
    if any(step <= 0 for step in args.steps):
        raise ValueError("DDIM steps must be positive")
    if not args.replace_ddim2_from_inference and 2 in args.steps:
        raise ValueError(
            "DDIM-2 is already retained from the base manifest; either omit step 2 "
            "or pass --replace-ddim2-from-inference"
        )
    if args.replace_ddim2_from_inference and 2 not in args.steps:
        raise ValueError("Replacement mode requires DDIM-2 in --steps")

    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    by_condition: dict[str, dict[str, dict]] = {}
    for entry in base["entries"]:
        condition_id = str(entry["condition_id"])
        if condition_id not in requested:
            continue
        by_condition.setdefault(condition_id, {})[str(entry["method"])] = entry

    missing = requested - set(by_condition)
    if missing:
        raise ValueError(f"Conditions absent from base manifest: {sorted(missing)}")

    decoder = ManoDecoder(args.mano_assets_root, device="cpu")
    static_root = args.output.parent / "static_predictions"
    output_entries: list[dict] = []
    method_names: set[str] = set()

    for condition_id in sorted(requested, key=lambda value: int(value.split("_")[1])):
        methods = by_condition[condition_id]
        latentact_entries = [
            entry for name, entry in methods.items() if name == "latentact"
        ]
        ddim2_entries = [
            entry for name, entry in methods.items() if name.endswith("_ddim2")
        ]
        if len(latentact_entries) != 1 or len(ddim2_entries) != 1:
            raise ValueError(
                f"{condition_id} requires exactly one LatentAct and DDIM-2 entry"
            )
        latentact = copy.deepcopy(latentact_entries[0])
        ddim2 = copy.deepcopy(ddim2_entries[0])
        prefix = args.method_prefix or str(ddim2["method"]).removesuffix("_ddim2")

        source_entry = ManifestEntry.from_mapping(ddim2)
        _, ground_truth = load_entry(source_entry, decoder)
        _, ground_truth_30, _, _ = _latentact_30step_view(
            ground_truth, ground_truth, window_steps=30
        )
        static = replace(
            ground_truth_30,
            method="static_first_frame",
            rollout_id="static",
            joints_m=np.repeat(ground_truth_30.joints_m[:1], 30, axis=0),
            global_orient=np.repeat(
                ground_truth_30.global_orient[:1], 30, axis=0
            ),
            hand_valid=np.repeat(ground_truth_30.hand_valid[:1], 30, axis=0),
        )
        static_path = (static_root / f"{condition_id}.npz").resolve()
        static.save_npz(static_path)
        static_entry = copy.deepcopy(ddim2)
        static_entry.update(
            {
                "method": "static_first_frame",
                "rollout_id": "static",
                "adapter": "canonical_npz",
                "prediction_path": str(static_path),
                "fps": float(static.fps),
            }
        )
        static_entry.setdefault("options", {}).update(
            {
                "comparison_role": "observed_first_frame_copy_baseline",
                "conditioning_protocol": "ground_truth_frame0_repeated",
            }
        )

        output_entries.append(static_entry)
        method_names.add("static_first_frame")
        if not args.replace_ddim2_from_inference:
            output_entries.append(ddim2)
            method_names.add(str(ddim2["method"]))
        for step in args.steps:
            candidate = copy.deepcopy(ddim2)
            candidate["method"] = f"{prefix}_ddim{step}"
            prediction = (
                args.inference_root
                / f"ddim{step}"
                / "holoassist"
                / "val"
                / args.run_label
                / condition_id
                / ".work"
                / args.candidate_task
                / "predict_output.pt"
            ).resolve()
            if not prediction.is_file():
                raise FileNotFoundError(prediction)
            candidate["prediction_path"] = str(prediction)
            candidate.setdefault("options", {}).update(
                {
                    "generation_mode": args.candidate_task,
                    "conditioning_protocol": (
                        "oracle_full_future_2d_wrist"
                        if args.candidate_task == "generation_wrist"
                        else "text_scene_mano0_no_future_wrist"
                    ),
                    "inference_seed": 0,
                    "guidance_scale": 1.0,
                    "cfg_strict_text_uncond": True,
                    "ddim_steps": step,
                }
            )
            output_entries.append(candidate)
            method_names.add(str(candidate["method"]))

        output_entries.append(latentact)
        method_names.add("latentact")

    payload = {
        **base,
        "protocol": "latentact_30step",
        "comparison_protocol": (
            "oracle_wrist_ddim_ablation_with_static_v1"
            if args.candidate_task == "generation_wrist"
            else "no_wrist_ddim_ablation_with_static_v1"
        ),
        "entries": output_entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {args.output.resolve()}")
    print(f"Conditions: {sorted(requested)}")
    print(f"Methods: {sorted(method_names)}")


if __name__ == "__main__":
    main()
