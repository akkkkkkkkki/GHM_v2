#!/usr/bin/env python3
"""Build a paired no-wrist/oracle-2D-wrist GenHand diagnostic manifest."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--wrist-inference-root", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = json.loads(args.base_manifest.read_text(encoding="utf-8"))
    entries = []
    for source in base["entries"]:
        if source["method"] == "latentact_chunk_concat":
            latentact = copy.deepcopy(source)
            latentact.setdefault("options", {}).update(
                {
                    "conditioning_protocol": "latentact_native_3d_contact_no_future_wrist",
                    "comparison_scope": "visual_reference_different_conditioning",
                }
            )
            entries.append(latentact)
            continue
        if source["method"] != "genhand":
            continue
        condition_id = str(source["condition_id"])
        no_wrist = copy.deepcopy(source)
        no_wrist["method"] = "genhand_no_wrist"
        no_wrist.setdefault("options", {})["conditioning_protocol"] = (
            "text_scene_mano0_no_future_wrist"
        )
        entries.append(no_wrist)

        oracle_wrist = copy.deepcopy(source)
        oracle_wrist["method"] = "genhand_oracle_2d_wrist"
        prediction = (
            args.wrist_inference_root
            / "holoassist"
            / "val"
            / args.run_label
            / condition_id
            / ".work"
            / "generation_wrist"
            / "predict_output.pt"
        ).resolve()
        if not prediction.is_file():
            raise FileNotFoundError(prediction)
        oracle_wrist["prediction_path"] = str(prediction)
        oracle_wrist.setdefault("options", {}).update(
            {
                "conditioning_protocol": "oracle_full_future_2d_wrist",
                "wrist_source": "H5 kp2d wrist joint normalized by image size",
                "comparison_scope": "diagnostic_upper_bound_not_latentact_fair",
            }
        )
        entries.append(oracle_wrist)

    if not entries:
        raise ValueError("Base manifest contains no GenHand entries")
    payload = {
        "kind": "generation_manifest_v1",
        "protocol": "full_sequence",
        "comparison_protocol": (
            "genhand_oracle_future_2d_wrist_with_latentact_visual_reference_v1"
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
