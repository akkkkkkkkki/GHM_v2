from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_HAWOR_ROOT = ROOT_DIR.parent / "HaWoR"
DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json"
DEFAULT_SOURCE_RUN = ROOT_DIR / "outputs/hot3d_hawor_missing_strict_eval/run"
DEFAULT_OUTPUT_RUN = ROOT_DIR / "outputs/hawor_infiller_oracle_anchors/run"
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)

# HaWoR's dependency stack still uses NumPy 1.x aliases removed in NumPy 2.
for alias, replacement in {
    "float_": np.float64,
    "complex_": np.complex128,
    "string_": np.bytes_,
    "unicode_": np.str_,
}.items():
    if not hasattr(np, alias):
        setattr(np, alias, replacement)

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.probe_hot3d_invisible_masks import (  # noqa: E402
    RawManoRuntime,
    first_nonzero_shape,
    load_json,
    load_pt,
    raw_sequence,
)
from script.eval_metrics.h5_sample import load_eval_sample  # noqa: E402


DEFAULT_HAWOR_GT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_mano_parameters(
    sample: dict[str, Any],
    processed_root: Path,
    runtime: RawManoRuntime,
) -> dict[str, np.ndarray]:
    sequence_id = str(sample["meta"]["sequence_id"])
    sequence_root = processed_root / sequence_id
    manifest = load_json(sequence_root / "frame_manifest.json")
    length = min(int(sample["length"]), len(manifest["frames"]))
    trans = np.zeros((2, length, 3), dtype=np.float32)
    rot = np.zeros((2, length, 3), dtype=np.float32)
    pose = np.zeros((2, length, 45), dtype=np.float32)
    betas = np.zeros((2, length, 10), dtype=np.float32)
    exists = np.zeros((2, length), dtype=bool)

    for side_index, side in enumerate(("left", "right")):
        shape = first_nonzero_shape(sample, side_index).numpy()
        betas[side_index] = shape
        for frame_offset, frame in enumerate(manifest["frames"][:length]):
            frame_index = int(frame.get("frame_idx", frame_offset))
            hand_path = (
                sequence_root
                / "processed_hands"
                / f"{frame_index:06d}.hands.json"
            )
            hand = load_json(hand_path).get(side)
            if not isinstance(hand, dict):
                continue
            mano_pose = hand.get("mano_pose", {})
            wrist = mano_pose.get("wrist_xform")
            thetas = mano_pose.get("thetas")
            if not (
                isinstance(wrist, list)
                and len(wrist) >= 6
                and isinstance(thetas, list)
                and len(thetas) > 0
            ):
                continue
            exists[side_index, frame_offset] = True
            rot[side_index, frame_offset] = np.asarray(wrist[:3], dtype=np.float32)
            trans[side_index, frame_offset] = np.asarray(
                wrist[3:6], dtype=np.float32
            )
            pose[side_index, frame_offset] = (
                runtime.expand_pose(side, thetas).numpy()
            )
    return {
        "trans": trans,
        "rot": rot,
        "hand_pose": pose,
        "betas": betas,
        "exists": exists,
    }


def seed_first_frame(parameters: dict[str, np.ndarray], valid: np.ndarray) -> None:
    """HaWoR canonicalizes from frame zero even when it is masked."""
    for side_index in range(2):
        valid_indices = np.flatnonzero(valid[side_index])
        if len(valid_indices) == 0:
            raise ValueError(f"No visible input for side {side_index}")
        source_index = int(valid_indices[0])
        for key in ("trans", "rot", "hand_pose", "betas"):
            parameters[key][side_index, 0] = parameters[key][
                side_index, source_index
            ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the official HaWoR infiller checkpoint on the fixed anchored "
            "HOT3D-Clips subset using oracle MANO values at visible anchors."
        )
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--gt-h5-root", type=Path, default=DEFAULT_HAWOR_GT_ROOT)
    parser.add_argument(
        "--weight",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip sequence outputs that already exist.",
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    # HaWoR's MANO helpers resolve `_DATA/...` from the current directory.
    # Preserve relative CLI argument semantics before entering the HaWoR root.
    for path_arg in (
        "hawor_root", "manifest", "source_run", "output_run", "processed_root", "gt_h5_root", "weight",
    ):
        setattr(args, path_arg, getattr(args, path_arg).expanduser().resolve())
    os.chdir(args.hawor_root)

    sys.path.insert(0, str(args.hawor_root))
    if not torch.cuda.is_available():
        # HaWoR's MANO helpers unconditionally call .cuda(); keep the official
        # math unchanged while allowing this evaluation host to run on CPU.
        torch.nn.Module.cuda = lambda module, device=None: module  # type: ignore[method-assign]
        torch.Tensor.cuda = lambda tensor, device=None, non_blocking=False: tensor  # type: ignore[method-assign]
    from infiller.lib.model.network import TransformerModel
    from lib.eval_utils.filling_utils import (
        filling_postprocess,
        filling_preprocess,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_sha256 = file_sha256(args.weight)
    run_metadata = {
        "protocol": "official_hawor_infiller_with_oracle_visible_mano",
        "weight": {
            "path": str(args.weight),
            "sha256": weight_sha256,
        },
        "manifest": str(args.manifest),
        "source_run": str(args.source_run),
        "processed_root": str(args.processed_root),
        "gt_h5_root": str(args.gt_h5_root),
        "shard_count": args.shard_count,
    }
    args.output_run.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_run / "run_metadata.json"
    if metadata_path.is_file():
        existing_metadata = json.loads(metadata_path.read_text())
        if existing_metadata != run_metadata:
            raise ValueError(
                f"Existing run metadata does not match this invocation: {metadata_path}"
            )
    else:
        metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n")

    checkpoint = torch.load(args.weight, map_location=device, weights_only=False)
    model = TransformerModel(
        seq_len=120,
        input_dim=218,
        d_model=384,
        nhead=8,
        d_hid=2048,
        nlayers=8,
        dropout=0.05,
        out_dim=218,
        masked_attention_stage=True,
    ).to(device)
    model.load_state_dict(checkpoint["transformer_encoder_state_dict"])
    model.eval()

    runtime = RawManoRuntime(ROOT_DIR / "assets/mano_v1_2")
    manifest = load_json(args.manifest)
    completed = 0
    with torch.inference_mode():
        for row_index, row in enumerate(manifest["sequences"]):
            if row_index % args.shard_count != args.shard_index:
                continue
            seq = str(row["seq"])
            output_dir = (
                args.output_run
                / "hot3d/test"
                / f"seq_{seq}"
                / "predictions/hawor_infiller_oracle_anchors"
            )
            prediction_path = output_dir / "predict_output.pt"
            if args.resume and prediction_path.is_file():
                continue
            source_dir = args.source_run / "hot3d/test" / f"seq_{seq}"
            sample_path = (
                source_dir / "predictions/ours_infill_all/sample.pt"
            )
            if not sample_path.is_file():
                sample_path = source_dir / "inputs/gt/sample.pt"
            sample = load_pt(sample_path)
            gt_sample_path = args.gt_h5_root / "hot3d/test" / f"seq_{seq}.h5"
            if not gt_sample_path.is_file():
                raise FileNotFoundError(gt_sample_path)
            gt_sample = load_eval_sample(gt_sample_path)
            parameters = raw_mano_parameters(gt_sample, args.processed_root, runtime)
            raw = raw_sequence(gt_sample, args.processed_root, runtime)
            visible = (
                parameters["exists"]
                & (raw["projected_inside"].numpy().T >= 2)
            )
            length = parameters["trans"].shape[1]
            pred_joints = torch.full(
                (length, 2, 21, 3), float("nan"), dtype=torch.float32
            )
            pred_verts = torch.full(
                (length, 2, 778, 3), float("nan"), dtype=torch.float32
            )

            for segment in row["segments"]:
                start = int(segment["start"])
                end = int(segment["end_exclusive"])
                side_index = int(segment["side_index"])

                # Match the demo's preference for a preceding frame where both
                # hands are visible. The selected segment and right anchor are
                # always retained within the 120-frame horizon.
                both_visible = np.flatnonzero(visible[:, :start].all(axis=0))
                window_start = (
                    int(both_visible[-1])
                    if len(both_visible)
                    else int(segment["left_anchor"])
                )
                window_start = max(window_start, end - 119)
                window_end = min(length, window_start + 120)
                if window_end <= int(segment["right_anchor"]):
                    window_end = int(segment["right_anchor"]) + 1
                    window_start = max(0, window_end - 120)

                filling_seq = {
                    key: value[:, window_start:window_end].copy()
                    for key, value in parameters.items()
                    if key != "exists"
                }
                seq_valid = visible[:, window_start:window_end].copy()
                seed_first_frame(filling_seq, seq_valid)
                filling_seq["valid"] = seq_valid
                filling_input, transform = filling_preprocess(filling_seq)
                original_length = len(filling_input)
                filling_tensor = (
                    torch.from_numpy(filling_input)
                    .float()
                    .unsqueeze(1)
                    .to(device)
                )
                if original_length < 120:
                    pad_length = 120 - original_length
                    padding = filling_tensor[-1:].repeat(pad_length, 1, 1)
                    filling_tensor = torch.cat((filling_tensor, padding), dim=0)
                    seq_valid_padding = np.concatenate(
                        (
                            seq_valid,
                            np.ones((2, pad_length), dtype=bool),
                        ),
                        axis=1,
                    )
                else:
                    seq_valid_padding = seq_valid

                common_valid = torch.from_numpy(
                    seq_valid_padding.all(axis=0)
                ).to(device)
                data_mask = torch.zeros(
                    (120, 1, 1), dtype=filling_tensor.dtype, device=device
                )
                data_mask[common_valid, 0, 0] = 1
                attention_mask = (
                    ~common_valid[None, None, None, :]
                ).expand(1, 1, 120, 120)
                source_mask = torch.zeros(
                    (120, 120), dtype=torch.bool, device=device
                )
                output = model(
                    filling_tensor,
                    source_mask,
                    data_mask,
                    attention_mask,
                )
                output = (
                    output.permute(1, 0, 2)
                    .reshape(120, 2, -1)
                    .cpu()[:original_length]
                )
                filled = filling_postprocess(output, transform)
                local_start = start - window_start
                local_end = end - window_start
                side = ("left", "right")[side_index]
                side_joints, side_verts = runtime.geometry(
                    side,
                    torch.from_numpy(
                        filled["rot"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["hand_pose"][side_index, local_start:local_end]
                    ).float(),
                    torch.from_numpy(
                        filled["betas"][side_index, local_start:local_end]
                    ).float(),
                    corrected_left=side == "left",
                )
                translation = torch.from_numpy(
                    filled["trans"][side_index, local_start:local_end]
                ).float()
                pred_joints[start:end, side_index] = (
                    side_joints + translation[:, None]
                )
                pred_verts[start:end, side_index] = (
                    side_verts + translation[:, None]
                )

            output_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample_path, output_dir / "sample.pt")
            torch.save(
                {
                    "pred_joints_w": pred_joints,
                    "pred_verts_w": pred_verts,
                    "protocol": "official_hawor_infiller_with_oracle_visible_mano",
                    "weight": {
                        "path": str(args.weight),
                        "sha256": weight_sha256,
                    },
                },
                prediction_path,
            )
            completed += 1
            print(
                f"[{completed}/{manifest['sequence_count']}] seq_{seq}: "
                f"{len(row['segments'])} segments",
                flush=True,
            )


if __name__ == "__main__":
    main()
