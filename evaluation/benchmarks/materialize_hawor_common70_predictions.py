#!/usr/bin/env python3
"""Materialize HaWoR camera-space predictions for an existing common70 report.

The source report pins the exact H5, shared-detector bbox overlay, checkpoint,
and temporal frontend settings.  This script reruns only the HaWoR image model
and stores its camera-space geometry so a separate evaluator can apply HaWoR's
own predicted camera trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.hawor_hot3d_sample import (  # noqa: E402
    evaluate,
    load_hawor_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save common70 HaWoR camera-space hand predictions."
    )
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_path(row: dict[str, Any], *keys: str) -> Path | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value:
            return Path(value).expanduser().resolve()
    return None


def prediction_is_current(path: Path, expected: dict[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
    provenance = payload.get("common70_provenance") if isinstance(payload, dict) else None
    return isinstance(provenance, dict) and all(
        provenance.get(key) == value for key, value in expected.items()
    )


def main() -> None:
    args = parse_args()
    source_path = args.source_report.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    report = load_json(source_path)
    rows = report.get("per_seq")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Source report has no per_seq rows: {source_path}")
    seqs = [str(row["seq"]) for row in rows]
    if seqs != [str(value) for value in report.get("seqs", [])]:
        raise ValueError("Source report per_seq order does not match seqs")

    first = rows[0]
    checkpoint = normalized_path(first, "checkpoint")
    hawor_root = normalized_path(first, "hawor_root")
    if checkpoint is None or hawor_root is None:
        raise ValueError("Source report does not pin HaWoR checkpoint/root")
    for row in rows:
        if normalized_path(row, "checkpoint") != checkpoint:
            raise ValueError("Source report mixes HaWoR checkpoints")
        if normalized_path(row, "hawor_root") != hawor_root:
            raise ValueError("Source report mixes HaWoR roots")
        if str(row.get("hand")) != "both":
            raise ValueError("Expected a both-hands common70 HaWoR report")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    model = load_hawor_model(checkpoint, hawor_root, device)
    source_hash = file_sha256(source_path)
    manifest_rows: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        seq = str(row["seq"])
        output_path = output_root / f"seq_{seq}" / "predict_output.pt"
        expected = {
            "source_report": str(source_path),
            "source_report_sha256": source_hash,
            "seq": seq,
        }
        if args.resume and not args.force and prediction_is_current(output_path, expected):
            print(f"[{index}/{len(rows)}] reuse seq_{seq}: {output_path}", flush=True)
            manifest_rows.append({**expected, "prediction_path": str(output_path)})
            continue

        sample_path = normalized_path(row, "sample_path", "h5_path")
        bbox_path = normalized_path(row, "bbox_sample_path", "bbox_h5_path")
        gt_path = normalized_path(row, "gt_sample_path", "gt_h5_path")
        if sample_path is None or bbox_path is None:
            raise ValueError(f"seq_{seq}: source report lacks sample/bbox path")
        print(f"[{index}/{len(rows)}] infer seq_{seq}", flush=True)
        metrics = evaluate(
            argparse.Namespace(
                sample_path=sample_path,
                bbox_sample_path=bbox_path,
                gt_sample_path=gt_path,
                out_json=None,
                out_prediction=output_path,
                image_root=Path(str(row.get("image_root", "/"))),
                frame_cache_dir=None,
                hawor_root=hawor_root,
                checkpoint=checkpoint,
                mano_assets_root=args.mano_assets_root,
                device=str(device),
                hand="both",
                min_chunk_len=16,
                max_frames=None,
                dataset="hot3d",
                fps=30.0,
                eval_world=False,
                preloaded_endecoder=endecoder,
                preloaded_model=model,
                preloaded_model_cfg=None,
            )
        )
        try:
            payload = torch.load(output_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(output_path, map_location="cpu")
        payload["common70_provenance"] = expected
        payload["camera_space_metrics"] = {
            key: metrics.get(key)
            for key in (
                "valid_hand_frames",
                "mpjpe_abs_mm",
                "mpjpe_root_relative_mm",
                "pa_mpjpe_mm",
            )
        }
        torch.save(payload, output_path)
        manifest_rows.append({**expected, "prediction_path": str(output_path)})

    manifest = {
        "schema": "hawor_common70_camera_predictions_v1",
        "source_report": str(source_path),
        "source_report_sha256": source_hash,
        "checkpoint": str(checkpoint),
        "hawor_root": str(hawor_root),
        "seqs": seqs,
        "rows": manifest_rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(manifest_path, flush=True)


if __name__ == "__main__":
    main()
