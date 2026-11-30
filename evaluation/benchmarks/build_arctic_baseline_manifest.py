#!/usr/bin/env python3
"""Build one frozen ARCTIC protocol shared by HaWoR and Dyn-HaMR.

The source ARCTIC manifest defines non-overlapping windows.  This adapter
materializes only the already-visible crop tokens/masks needed by external
baselines; target MANO ground truth remains in ``filled_gt_h5`` for scoring and
is never stored in the frontend artifact.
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
from script.eval_metrics.eval_arctic_regression_infill_metrics import (  # noqa: E402
    build_case_protocol,
    gt_joints_c0,
    prediction_directory,
)
from script.eval_metrics.eval_hot3d_ckpt_infill_fair import (  # noqa: E402
    ALL_HANDS_MANIFEST_SCHEMA,
    atomic_json,
    atomic_torch_save,
    mask_sha256,
)
from script.eval_metrics.reconstruction_infill import load_pt  # noqa: E402
from script.eval_metrics.run_arctic_regression_infill_model import (  # noqa: E402
    PREDICTION_NAME,
    PROTOCOL,
    SCHEMA as REGRESSION_SCHEMA,
)
from script.eval_metrics.shared_detector_frontend import (  # noqa: E402
    image_paths_from_h5,
    image_signature,
)


SCHEMA = "arctic_allgap_external_baseline_manifest_v1"
FRONTEND_SCHEMA = "arctic_allgap_frozen_token_frontend_v1"


def selected_indices(mask: torch.Tensor, side: int) -> list[int]:
    return torch.nonzero(mask[:, side], as_tuple=False).flatten().tolist()


def selection_sha(rows: list[dict[str, Any]]) -> str:
    payload = [
        (row["seq"], row["target_mask_sha256"], row["observed_mask_sha256"])
        for row in rows
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def frontend_path(root: Path, seq: str) -> Path:
    return root / "frontend" / f"seq_{seq}" / "shared_frontend.pt"


def build_row(
    source_row: dict[str, Any],
    *,
    source_run: Path,
    prediction_name: str,
    output_root: Path,
    image_root: Path,
    endecoder: MANOEnDecoder,
) -> dict[str, Any]:
    case_id = str(source_row["case_id"])
    seq = case_id.removeprefix("seq_")
    prediction_root = prediction_directory(source_run, case_id, prediction_name)
    prediction_path = prediction_root / "predict_output.pt"
    sample_path = prediction_root / "sample.pt"
    prediction = load_pt(prediction_path)
    sample = load_pt(sample_path)
    if prediction.get("schema") != REGRESSION_SCHEMA:
        raise ValueError(f"Unexpected regression cache schema: {prediction_path}")
    _gt, gt_finite = gt_joints_c0(sample, endecoder)
    protocol_row, masks = build_case_protocol(
        sample,
        prediction,
        gt_finite=gt_finite,
    )
    target = masks["all_targets"]
    observed = masks["observed"]
    if bool((target & observed).any()):
        raise RuntimeError(f"{case_id}: target observation leakage")

    crop = torch.as_tensor(sample["f_imgseq"]).float().clone()
    boxes = torch.as_tensor(sample["bbx_xys"]).float()
    length = int(source_row["length"])
    if crop.shape[:2] != (length, 2) or boxes.shape[:2] != (length, 2):
        raise ValueError(f"{case_id}: frontend length/hand shape mismatch")
    crop[~observed] = 0.0
    frozen_frontend = {
        "schema": FRONTEND_SCHEMA,
        "dataset": "arctic",
        "case_id": case_id,
        "f_imgseq": crop,
        "has_f_imgseq_mask": observed.clone(),
        "has_bbx_mask": observed.clone(),
        "prediction_mask": observed.clone(),
        "source": "frozen ARCTIC sidecar tokens; target slots removed",
    }
    frontend = frontend_path(output_root, seq)
    current = load_pt(frontend) if frontend.is_file() else None
    unchanged = isinstance(current, dict) and all(
        torch.equal(torch.as_tensor(current[key]), torch.as_tensor(value))
        for key, value in frozen_frontend.items()
        if isinstance(value, torch.Tensor) and key in current
    ) and all(key in current for key in ("f_imgseq", "has_f_imgseq_mask", "has_bbx_mask"))
    if not unchanged:
        atomic_torch_save(frontend, frozen_frontend)

    source_h5 = Path(source_row["output_h5"]).expanduser().resolve()
    paths = image_paths_from_h5(source_h5, image_root)
    atomic_json(
        frontend.parent / "manifest.json",
        {
            "schema": FRONTEND_SCHEMA,
            "source_h5": str(source_h5),
            "image_signature": image_signature(paths),
            "length": length,
        },
    )
    segments = protocol_row["segments"]
    return {
        "seq": seq,
        "dataset": "arctic",
        "case_id": case_id,
        "source_sequence": str(source_row.get("seq", "")),
        "window_start": source_row.get("window_start"),
        "window_end": source_row.get("window_end"),
        "length": length,
        "source_h5": str(source_h5),
        "filled_gt_h5": str(source_h5),
        "bbox_overlay": str(sample_path.resolve()),
        "frontend": str(frontend.resolve()),
        "target_indices": {
            "left": selected_indices(target, 0),
            "right": selected_indices(target, 1),
        },
        "observed_indices": {
            "left": selected_indices(observed, 0),
            "right": selected_indices(observed, 1),
        },
        "target_mask_sha256": mask_sha256(target),
        "observed_mask_sha256": mask_sha256(observed),
        "target_frames": int(target.sum()),
        "observed_frames": int(observed.sum()),
        "segments": segments,
        "in_common70": True,
        "observation_source": "shared_yolo",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--prediction-name", default=PREDICTION_NAME)
    parser.add_argument("--image-root", type=Path, default=Path("/"))
    parser.add_argument(
        "--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2"
    )
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for key in (
        "source_manifest",
        "source_run",
        "output_root",
        "out_manifest",
        "image_root",
        "mano_assets_root",
    ):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    source_rows = list(source.get("sequences", source.get("windows", [])))
    if args.limit is not None:
        source_rows = source_rows[: args.limit]
    if not source_rows:
        raise ValueError(f"No ARCTIC windows in {args.source_manifest}")
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).eval()
    rows = [
        build_row(
            row,
            source_run=args.source_run,
            prediction_name=args.prediction_name,
            output_root=args.output_root,
            image_root=args.image_root,
            endecoder=endecoder,
        )
        for row in source_rows
    ]
    selection = selection_sha(rows)
    selected_frames = sum(int(row["target_frames"]) for row in rows)
    selected_segments = sum(len(row["segments"]) for row in rows)
    payload = {
        # The baseline adapters accept the all-hands HOT3D wire format.  The
        # explicit dataset/protocol fields below prevent it being mistaken for
        # a HOT3D benchmark result.
        "schema": ALL_HANDS_MANIFEST_SCHEMA,
        "dataset": "arctic",
        "adapter_schema": SCHEMA,
        "observation_source": "shared_yolo",
        "source_protocol": PROTOCOL,
        "source_manifest": str(args.source_manifest),
        "source_run": str(args.source_run),
        "frontend_root": str(args.output_root / "frontend"),
        "protocol": {
            "target_hand": "both hands",
            "target_local_visual": "bbox and crop token unavailable",
            "gt_conditioning": "disabled",
            "coverage": "missing outputs stay in the requested denominator",
        },
        "selection_sha256": selection,
        "common70_selection_sha256": selection,
        "target_sequence_count": len(rows),
        "common70_target_sequence_count": len(rows),
        "selected_frames": selected_frames,
        "common70_selected_frames": selected_frames,
        "selected_segments": selected_segments,
        "sequences": rows,
    }
    atomic_json(args.out_manifest, payload)
    print(
        f"[ARCTIC baseline manifest] windows={len(rows)} "
        f"targets={selected_frames} gaps={selected_segments} "
        f"manifest={args.out_manifest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
