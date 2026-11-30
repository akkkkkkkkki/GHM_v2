from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_HAWOR_ROOT = ROOT_DIR.parent / "HaWoR"
DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json"
DEFAULT_SOURCE_RUN = ROOT_DIR / "outputs/hot3d_hawor_missing_strict_eval/run"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs/hawor_base_anchored"
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)

for alias, replacement in {
    "float_": np.float64,
    "complex_": np.complex128,
    "bool": np.bool_,
    "int": int,
    "float": float,
    "complex": complex,
    "object": object,
    "str": str,
    "long": int,
}.items():
    if not hasattr(np, alias):
        setattr(np, alias, replacement)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.hawor_hot3d_sample import (  # noqa: E402
    evaluate,
    load_hawor_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run HaWoR's official image regressor on visible chunks for the "
            "fixed anchored HOT3D-Clips subset and retain MANO parameters."
        )
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/hawor.ckpt",
    )
    parser.add_argument("--min-chunk-len", type=int, default=16)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a failed sequence and continue the shard.",
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_hawor_model(
        args.checkpoint.resolve(), args.hawor_root.resolve(), device
    )
    endecoder = MANOEnDecoder(
        mano_assets_root=ROOT_DIR / "assets/mano_v1_2"
    ).to(device).eval()

    completed = 0
    for row_index, row in enumerate(payload["sequences"]):
        if row_index % args.shard_count != args.shard_index:
            continue
        seq = str(row["seq"])
        output_dir = args.output_root / f"seq_{seq}"
        prediction_path = output_dir / "hawor_base_prediction.pt"
        metrics_path = output_dir / "hawor_base_metrics.json"
        if args.resume and prediction_path.is_file():
            continue
        source_dir = args.source_run / "hot3d/test" / f"seq_{seq}"
        sample_path = source_dir / "predictions/ours_infill_all/sample.pt"
        if not sample_path.is_file():
            sample_path = source_dir / "inputs/gt/sample.pt"
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            metrics = evaluate(
                argparse.Namespace(
                    sample_path=sample_path,
                    bbox_sample_path=None,
                    out_json=metrics_path,
                    out_prediction=prediction_path,
                    image_root=args.processed_root,
                    mano_assets_root=ROOT_DIR / "assets/mano_v1_2",
                    device=str(device),
                    hand="both",
                    max_frames=None,
                    dataset="hot3d",
                    fps=None,
                    eval_world=True,
                    frame_cache_dir=None,
                    preloaded_endecoder=endecoder,
                    preloaded_model=model,
                    preloaded_model_cfg=None,
                    hawor_root=args.hawor_root,
                    checkpoint=args.checkpoint,
                    min_chunk_len=args.min_chunk_len,
                )
            )
        except Exception as error:
            if not args.continue_on_error:
                raise
            metrics_path.write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "seq": seq,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[failed] seq_{seq}: {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
            continue
        completed += 1
        inferred = sum(
            int(metrics["per_hand"].get(side, {}).get("num_inferred_frames", 0))
            for side in ("left", "right")
        )
        print(
            f"[{completed}] seq_{seq}: inferred_hand_frames={inferred}",
            flush=True,
        )


if __name__ == "__main__":
    main()
