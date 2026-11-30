"""Lightweight paired scorer for camera-condition noise experiments.

This evaluates one cached Ours prediction stream (``ours_infill_all`` by
default).  It avoids the shared-detector evaluator's detector/HaMeR/core
metric stages while keeping the repository's regular MPJPE and native
naive-C0 W/WA definitions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    evaluate_native_c0_w_wa,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    diagnose,
)


def seq_sort_key(path: Path) -> tuple[int, str]:
    value = path.name.removeprefix("seq_")
    return (int(value), value) if value.isdigit() else (10**12, value)


def finite(value: Any) -> bool:
    return value is not None and bool(torch.isfinite(torch.tensor(float(value))))


def weighted(rows: list[dict[str, Any]], value_key: str, weight_key: str) -> tuple[float | None, int]:
    pairs = [
        (float(row[value_key]), int(row.get(weight_key, 0) or 0))
        for row in rows
        if finite(row.get(value_key)) and int(row.get(weight_key, 0) or 0) > 0
    ]
    denominator = sum(weight for _, weight in pairs)
    if denominator == 0:
        return None, 0
    return sum(value * weight for value, weight in pairs) / denominator, denominator


def run_one(
    seq_dir: Path,
    *,
    prediction_name: str,
    dataset: str,
    device: torch.device,
    mano_assets_root: Path,
    endecoder: MANOEnDecoder,
) -> dict[str, Any]:
    data_dir = seq_dir / "predictions" / prediction_name
    sample_path = data_dir / "sample.pt"
    prediction_path = data_dir / "predict_output.pt"
    if not sample_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError(f"Incomplete prediction cache: {data_dir}")

    args = argparse.Namespace(
        data_dir=data_dir,
        sample=None,
        prediction=None,
        device=str(device),
        dataset=dataset,
        fps=None,
        mano_assets_root=mano_assets_root,
        eval_world=False,
    )
    regular = diagnose(args)
    native_c0 = evaluate_native_c0_w_wa(
        data_dir,
        dataset,
        device,
        endecoder,
        bbox_protocol="all_gt_valid",
    )
    return {
        "seq": seq_dir.name.removeprefix("seq_"),
        "frames": regular.get("frames"),
        "valid_hand_frames": regular.get("valid_hand_frames", 0),
        "mpjpe_abs_mm": regular.get("mpjpe_abs_mm"),
        "native_c0_w_mpjpe_mm": native_c0.get("w_mpjpe_mm"),
        "native_c0_wa_mpjpe_mm": native_c0.get("wa_mpjpe_mm"),
        "native_c0_w_valid_hand_frames": native_c0.get("w_valid_hand_frames", 0),
        "native_c0_wa_valid_hand_frames": native_c0.get("wa_valid_hand_frames", 0),
        "native_c0_prediction_geometry_route": native_c0.get("prediction_geometry_route"),
        "regular_metric_source": regular.get("prediction"),
    }


def score_run(
    run_root: Path,
    *,
    prediction_name: str,
    dataset: str,
    device: torch.device,
    mano_assets_root: Path,
) -> dict[str, Any]:
    seq_root = run_root / "hot3d" / "test"
    seq_dirs = sorted(
        (path for path in seq_root.glob("seq_*") if path.is_dir()),
        key=seq_sort_key,
    )
    if not seq_dirs:
        raise FileNotFoundError(f"No seq_* directories under {seq_root}")
    endecoder = MANOEnDecoder(mano_assets_root=mano_assets_root).to(device).eval()
    rows = []
    for index, seq_dir in enumerate(seq_dirs, start=1):
        print(f"[camera-noise-score] {run_root.name}: {index}/{len(seq_dirs)} {seq_dir.name}", flush=True)
        rows.append(
            run_one(
                seq_dir,
                prediction_name=prediction_name,
                dataset=dataset,
                device=device,
                mano_assets_root=mano_assets_root,
                endecoder=endecoder,
            )
        )

    mpjpe, mpjpe_frames = weighted(rows, "mpjpe_abs_mm", "valid_hand_frames")
    c0_w, c0_w_frames = weighted(
        rows,
        "native_c0_w_mpjpe_mm",
        "native_c0_w_valid_hand_frames",
    )
    c0_wa, c0_wa_frames = weighted(
        rows,
        "native_c0_wa_mpjpe_mm",
        "native_c0_wa_valid_hand_frames",
    )
    metadata = None
    for row in rows:
        for metadata_name in (prediction_name, "ours_gt"):
            meta_path = (
                run_root
                / "hot3d"
                / "test"
                / f"seq_{row['seq']}"
                / "predictions"
                / metadata_name
                / "regression_direct_meta.json"
            )
            if meta_path.is_file():
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                break
        if metadata is not None:
            break
    return {
        "run_root": str(run_root.resolve()),
        "run_tag": run_root.name,
        "dataset": dataset,
        "prediction_name": prediction_name,
        "num_sequences": len(rows),
        "camera_condition_noise": (metadata or {}).get("camera_condition_noise"),
        "aggregate": {
            "mpjpe_abs_mm": mpjpe,
            "mpjpe_valid_hand_frames": mpjpe_frames,
            "naive_c0_w_mpjpe_mm": c0_w,
            "naive_c0_w_valid_hand_frames": c0_w_frames,
            "naive_c0_wa_mpjpe_mm": c0_wa,
            "naive_c0_wa_valid_hand_frames": c0_wa_frames,
        },
        "per_seq": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="hot3d")
    parser.add_argument("--prediction-name", default="ours_infill_all")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT_DIR / "assets" / "mano_v1_2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    results = [
        score_run(
            run_root.resolve(),
            prediction_name=args.prediction_name,
            dataset=args.dataset,
            device=device,
            mano_assets_root=args.mano_assets_root.resolve(),
        )
        for run_root in args.run_root
    ]
    payload = {
        "schema": "camera_condition_noise_paired_score_v1",
        "metric_definitions": {
            "mpjpe_abs_mm": "regular camera-space absolute MANO-21 MPJPE",
            "naive_c0_w_mpjpe_mm": "native c0 prediction, per-hand first-two-valid-frame Sim(3) W",
            "naive_c0_wa_mpjpe_mm": "native c0 prediction, per-hand all-valid-frame Sim(3) WA",
        },
        "runs": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)
    print(f"[camera-noise-score] wrote {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
