#!/usr/bin/env python3
"""Build a matched generation manifest from several checkpoint inference roots."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def parse_prediction(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "--prediction must be METHOD=PATH_TEMPLATE"
        )
    method, template = value.split("=", 1)
    if not method or not template:
        raise argparse.ArgumentTypeError(
            "--prediction must contain a non-empty method and path template"
        )
    if "{condition_id}" not in template:
        raise argparse.ArgumentTypeError(
            "prediction path template must contain {condition_id}"
        )
    return method, template


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", required=True)
    parser.add_argument(
        "--prediction",
        type=parse_prediction,
        action="append",
        required=True,
        help="Repeat METHOD=PATH_TEMPLATE; template must contain {condition_id}.",
    )
    parser.add_argument("--ddim-steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--retain-latentact",
        action="store_true",
        help="Retain the LatentAct entry as context, not as an ablation arm.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.ddim_steps <= 0:
        raise ValueError("--ddim-steps must be positive")
    methods = [method for method, _ in args.prediction]
    if len(set(methods)) != len(methods):
        raise ValueError(f"Duplicate prediction methods: {methods}")

    requested = {
        value if value.startswith("seq_") else f"seq_{int(value)}"
        for value in args.conditions
    }
    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    by_condition: dict[str, list[dict]] = {}
    for entry in base["entries"]:
        condition_id = str(entry["condition_id"])
        if condition_id in requested:
            by_condition.setdefault(condition_id, []).append(entry)
    missing = requested - set(by_condition)
    if missing:
        raise ValueError(f"Conditions absent from base manifest: {sorted(missing)}")

    output_entries: list[dict] = []
    for condition_id in sorted(requested, key=lambda item: int(item.split("_")[1])):
        sources = by_condition[condition_id]
        genhand_sources = [
            entry for entry in sources if str(entry.get("adapter")) == "genhand_pt"
        ]
        if not genhand_sources:
            raise ValueError(f"No GenHand template entry for {condition_id}")
        template = genhand_sources[0]

        for method, path_template in args.prediction:
            prediction_path = Path(
                path_template.format(condition_id=condition_id)
            ).resolve()
            if not prediction_path.is_file():
                raise FileNotFoundError(prediction_path)
            candidate = copy.deepcopy(template)
            candidate.update(
                {
                    "method": method,
                    "rollout_id": "seed_0",
                    "prediction_path": str(prediction_path),
                }
            )
            candidate.setdefault("options", {}).update(
                {
                    "generation_mode": "generation_wrist",
                    "conditioning_protocol": "oracle_full_future_2d_wrist",
                    "comparison_scope": "reconstruction_training_ablation",
                    "inference_seed": 0,
                    "guidance_scale": 1.0,
                    "cfg_strict_text_uncond": True,
                    "ddim_steps": args.ddim_steps,
                }
            )
            output_entries.append(candidate)

        if args.retain_latentact:
            latentact = [
                entry for entry in sources if str(entry.get("method")) == "latentact"
            ]
            if len(latentact) != 1:
                raise ValueError(
                    f"Expected one latentact entry for {condition_id}, got {len(latentact)}"
                )
            contextual = copy.deepcopy(latentact[0])
            contextual.setdefault("options", {})["comparison_scope"] = (
                "context_only_different_conditioning"
            )
            output_entries.append(contextual)

    payload = {
        "kind": "geometric_generation_metrics_manifest_v2",
        "protocol": "latentact_30step",
        "comparison_protocol": "reconstruction_training_generation_wrist_v1",
        "entries": output_entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest: {args.output.resolve()}")
    print(f"Conditions: {len(requested)}")
    print(f"Ablation methods: {methods}")


if __name__ == "__main__":
    main()
