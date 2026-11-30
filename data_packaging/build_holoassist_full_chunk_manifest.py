#!/usr/bin/env python3
"""Build a full-action GenHand versus LatentAct-chunk metric manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_SELECTION = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_eval_data/"
    "holoassist_latentact_action_start_v1/tasks_test.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--genhand-manifest", type=Path, required=True)
    parser.add_argument(
        "--genhand-source-method",
        default="genhand",
        help="Method name to copy from --genhand-manifest (default: genhand).",
    )
    parser.add_argument(
        "--genhand-output-method",
        help="Optional method name to write for the copied GenHand entries.",
    )
    parser.add_argument("--latentact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def main() -> int:
    args = parse_args()
    args.selection = args.selection.expanduser().resolve()
    args.genhand_manifest = args.genhand_manifest.expanduser().resolve()
    args.latentact_root = args.latentact_root.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    selection = read_json(args.selection)
    records = selection.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"No records in {args.selection}")
    genhand_payload = read_json(args.genhand_manifest)
    source_entries = genhand_payload.get("entries")
    if not isinstance(source_entries, list):
        raise ValueError(f"No entries in {args.genhand_manifest}")
    genhand_by_condition = {
        str(entry["condition_id"]): entry
        for entry in source_entries
        if entry.get("method") == args.genhand_source_method
    }
    if not genhand_by_condition:
        raise ValueError(
            f"No entries with method {args.genhand_source_method!r} in "
            f"{args.genhand_manifest}"
        )

    entries: list[dict[str, Any]] = []
    missing: list[str] = []
    fallback_count = 0
    chunk_count = 0
    for record in records:
        condition_id = str(record["condition_id"])
        sample_dir = args.latentact_root / condition_id
        prediction = sample_dir / "window_predicted_motion.npy"
        metadata_path = sample_dir / "metadata.json"
        if condition_id not in genhand_by_condition or not prediction.is_file() or not metadata_path.is_file():
            missing.append(condition_id)
            continue
        metadata = read_json(metadata_path)
        if metadata.get("protocol") != "latentact_full_action_direct_chunk_v1":
            raise ValueError(f"Unexpected chunk metadata protocol: {metadata_path}")
        fallback_count += len(metadata.get("fallback_windows", []))
        chunk_count += len(metadata.get("window_starts", []))

        genhand = dict(genhand_by_condition[condition_id])
        if args.genhand_output_method:
            genhand["method"] = args.genhand_output_method
        genhand["fps"] = float(record["fps"])
        genhand["gt_fps"] = float(record["fps"])
        genhand["gt_h5"] = str(Path(record["h5"]).resolve())
        genhand["options"] = {
            "evaluation_protocol": "full_action_vs_direct_latentact_chunks_v1",
            "holoassist_source_fps": float(record["source_fps"]),
            "source_video_group": str(record["source_video_group"]),
            "source_action_group": str(record["source_action_group"]),
        }
        entries.append(genhand)
        entries.append(
            {
                "method": "latentact_chunk_concat",
                "condition_id": condition_id,
                "rollout_id": "seed_0",
                "adapter": "latentact_chunk_npy",
                "prediction_path": str(prediction.resolve()),
                "fps": float(record["source_fps"]),
                "gt_h5": str(Path(record["h5"]).resolve()),
                "gt_fps": float(record["fps"]),
                "gt_start_frame": 0,
                "options": {
                    "metadata_path": str(metadata_path.resolve()),
                    "use_predicted_camera_rotation": True,
                    "evaluation_protocol": "full_action_vs_direct_latentact_chunks_v1",
                    "holoassist_source_fps": float(record["source_fps"]),
                    "source_video_group": str(record["source_video_group"]),
                    "source_action_group": str(record["source_action_group"]),
                },
            }
        )
    if missing and not args.allow_partial:
        raise FileNotFoundError(
            f"Missing GenHand or LatentAct artifacts for {len(missing)} conditions: {missing}"
        )
    if not entries:
        raise ValueError("No matched full-action entries were found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "generation_manifest_v1",
        "protocol": "full_sequence",
        "comparison_protocol": "full_action_vs_direct_latentact_chunks_v1",
        "entries": entries,
        "audit": {
            "matched_condition_count": len(entries) // 2,
            "latentact_model_call_count": chunk_count,
            "fallback_tail_window_count": fallback_count,
            "missing_conditions": missing,
            "genhand_generation": "one full-action prediction per condition",
            "latentact_generation": "raw 30-frame calls concatenated without contact registration or cross-fade",
            "metric_time_alignment": "each complete prediction and GT are independently resampled by normalized action progress",
        },
    }
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["audit"], indent=2, ensure_ascii=False))
    print(f"Manifest: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
