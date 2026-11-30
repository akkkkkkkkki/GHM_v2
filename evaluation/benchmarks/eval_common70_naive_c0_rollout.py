#!/usr/bin/env python3
"""Re-score a common70 native-C0 report with the naive C0 rollout protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    C0_ROLLOUT_SCHEMA_VERSION,
    evaluate_one,
    weighted_average,
)


SOURCE_TO_OUTPUT_SCHEMA = {
    "ours_hot3d_common70_native_c0_v3": "ours_hot3d_common70_naive_c0_rollout_v1",
    "ours_hot3d_all333_native_c0_v1": "ours_hot3d_all333_naive_c0_rollout_v1",
}
SCOPES = ("shared_yolo", "all_gt_valid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    args = parse_args()
    source_path = args.source_report.expanduser().resolve()
    output_path = args.output_json.expanduser().resolve()
    source = load_json(source_path)
    output_schema = SOURCE_TO_OUTPUT_SCHEMA.get(source.get("schema"))
    if output_schema is None:
        raise ValueError(f"Unexpected source schema: {source.get('schema')!r}")
    seqs = [str(value) for value in source.get("seqs", [])]
    if not seqs:
        raise ValueError("Source report has no sequences")
    if output_path.is_file() and not args.force:
        cached = load_json(output_path)
        if (
            cached.get("schema") == output_schema
            and cached.get("source_report") == str(source_path)
            and output_path.stat().st_mtime_ns >= source_path.stat().st_mtime_ns
        ):
            print(f"[naive-c0] reuse {output_path}", flush=True)
            return

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    endecoder = MANOEnDecoder(
        mano_assets_root=args.mano_assets_root.expanduser().resolve()
    ).to(device).eval()

    scope_reports: dict[str, Any] = {}
    for scope in SCOPES:
        block = source.get(scope)
        rows = block.get("per_seq") if isinstance(block, dict) else None
        if not isinstance(rows, list) or [str(row.get("seq")) for row in rows] != seqs:
            raise ValueError(f"Invalid {scope} rows in {source_path}")
        output_rows = []
        for index, row in enumerate(rows, start=1):
            seq = str(row["seq"])
            prediction_path = Path(str(row.get("prediction", ""))).expanduser().resolve()
            sample_path = Path(str(row.get("sample", ""))).expanduser().resolve()
            if not prediction_path.is_file() or not sample_path.is_file():
                raise FileNotFoundError(
                    f"seq_{seq}: missing cached sample/prediction: "
                    f"{sample_path}, {prediction_path}"
                )
            if prediction_path.parent != sample_path.parent:
                raise ValueError(f"seq_{seq}: sample and prediction directories differ")
            metrics = evaluate_one(
                prediction_path.parent,
                source="prediction",
                anchor_source="pred",
                dataset="hot3d",
                fps=None,
                device=device,
                endecoder=endecoder,
                bbox_protocol=str(block.get("protocol_mask", scope)),
                require_valid_first_frame=True,
            )
            metrics["seq"] = seq
            output_rows.append(metrics)
            print(
                f"[naive-c0] {scope} {index}/{len(rows)} seq_{seq} "
                f"W={metrics.get('w_mpjpe_mm')}",
                flush=True,
            )
        scope_reports[scope] = {
            "method": f"Ours-NaiveC0Rollout-{scope}",
            "protocol_mask": block.get("protocol_mask"),
            "seqs": seqs,
            "aggregate": weighted_average(output_rows),
            "per_seq": output_rows,
        }

    payload = {
        "schema": output_schema,
        "c0_rollout_schema_version": C0_ROLLOUT_SCHEMA_VERSION,
        "method": "Ours-NaiveC0Rollout",
        "selection_sha256": source.get("selection_sha256"),
        "seqs": seqs,
        "source_report": str(source_path),
        "prediction_route": (
            "decode_dict C0 branch: adjacent delta_global_orient_prev rollout "
            "from the predicted frame-0 camera anchor plus absolute transl_c0"
        ),
        "translation_anchor_source": "pred",
        "require_valid_first_frame": True,
        "evaluator_applies_time_varying_gt_extrinsics_to_prediction": False,
        "gt_target_route": (
            "HOT3D T_w2c_raw constructs the fixed-C0 GT target; temporal GT "
            "extrinsics do not construct the predicted C0 trajectory"
        ),
        **scope_reports,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(output_path, flush=True)


if __name__ == "__main__":
    main()
