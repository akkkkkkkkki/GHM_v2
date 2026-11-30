from __future__ import annotations

import argparse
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
DEFAULT_BASE_ROOT = ROOT_DIR / "outputs/hawor_base_anchored"
DEFAULT_OUTPUT_RUN = ROOT_DIR / "outputs/hawor_infiller_e2e_anchored/run"


def select_max_coverage_window(
    valid: np.ndarray,
    *,
    start: int,
    end: int,
    side_index: int,
    max_len: int = 120,
) -> tuple[tuple[int, int] | None, dict[str, Any]]:
    """Select the strongest HaWoR window that fully contains one missing run."""
    length = int(valid.shape[1])
    window_len = min(max_len, length)
    if end - start >= window_len:
        return None, {"reason": "segment_too_long_for_context"}
    first_start = max(0, end - window_len)
    last_start = min(start, length - window_len)
    if first_start > last_start:
        return None, {"reason": "segment_does_not_fit_window"}

    best: tuple[tuple[int, ...], int, dict[str, Any]] | None = None
    for window_start in range(first_start, last_start + 1):
        window_end = window_start + window_len
        seq_valid = valid[:, window_start:window_end]
        if (seq_valid.sum(axis=1) < 1).any() or not seq_valid.all(axis=0).any():
            continue
        target_valid = valid[side_index]
        left_count = int(target_valid[window_start:start].sum())
        right_count = int(target_valid[end:window_end].sum())
        metadata = {
            "window_start": window_start,
            "window_end_exclusive": window_end,
            "target_left_observations": left_count,
            "target_right_observations": right_count,
            "common_observations": int(seq_valid.all(axis=0).sum()),
            "total_observations": int(seq_valid.sum()),
        }
        # Prefer two-sided target context, then the densest available context.
        distance = min(
            start - window_start if left_count else window_len + 1,
            window_end - end if right_count else window_len + 1,
        )
        score = (
            int(left_count > 0 and right_count > 0),
            int(left_count > 0) + int(right_count > 0),
            left_count + right_count,
            metadata["common_observations"],
            metadata["total_observations"],
            -distance,
            -window_start,
        )
        if best is None or score > best[0]:
            best = (score, window_start, metadata)
    if best is None:
        return None, {"reason": "no_jointly_valid_two_hand_attention_anchor"}
    return (best[1], best[1] + window_len), best[2]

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
    load_json,
    load_pt,
)
from script.eval_metrics.run_hawor_infiller_anchored import (  # noqa: E402
    seed_first_frame,
)


def camera_to_world_parameters(
    sample: dict[str, Any],
    base_prediction: dict[str, Any],
    *,
    angle_axis_to_rotation_matrix,
    cam2world_convert,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    params_c = base_prediction["pred_mano_params_c"]
    valid = torch.as_tensor(base_prediction["valid"]).bool()
    length = valid.shape[0]
    extrinsics_key = "T_w2c_raw" if "T_w2c_raw" in sample else "T_w2c"
    t_w2c = torch.as_tensor(sample[extrinsics_key]).float()[:length]
    t_c2w = torch.linalg.inv(t_w2c)
    r_c2w = t_c2w[:, :3, :3]
    trans_c2w = t_c2w[:, :3, 3]

    output = {
        "trans": np.zeros((2, length, 3), dtype=np.float32),
        "rot": np.zeros((2, length, 3), dtype=np.float32),
        "hand_pose": np.zeros((2, length, 45), dtype=np.float32),
        "betas": np.zeros((2, length, 10), dtype=np.float32),
    }
    for side_index, side in enumerate(("left", "right")):
        side_valid = valid[:, side_index]
        root = torch.nan_to_num(
            torch.as_tensor(params_c["global_orient"]).float()[
                :length, side_index
            ]
        )
        pose = torch.nan_to_num(
            torch.as_tensor(params_c["hand_pose"]).float()[
                :length, side_index
            ]
        ).reshape(length, 15, 3)
        shape = torch.nan_to_num(
            torch.as_tensor(params_c["betas"]).float()[:length, side_index]
        )
        trans = torch.nan_to_num(
            torch.as_tensor(params_c["transl"]).float()[:length, side_index]
        )
        data_c = {
            "init_root_orient": angle_axis_to_rotation_matrix(root).unsqueeze(0),
            "init_hand_pose": angle_axis_to_rotation_matrix(pose).unsqueeze(0),
            "init_betas": shape.unsqueeze(0),
            "init_trans": trans.unsqueeze(0),
        }
        world = cam2world_convert(
            r_c2w,
            trans_c2w,
            data_c,
            side,
        )
        output["trans"][side_index] = world["init_trans"][0].numpy()
        output["rot"][side_index] = world["init_root_orient"][0].numpy()
        output["hand_pose"][side_index] = (
            world["init_hand_pose"][0].reshape(length, 45).numpy()
        )
        output["betas"][side_index] = world["init_betas"][0].numpy()
        for key in output:
            output[key][side_index, ~side_valid.numpy()] = 0.0
    return output, valid.numpy().T


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Feed HaWoR image-regressor predictions into the official HaWoR "
            "infiller on the fixed anchored HOT3D-Clips subset."
        )
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source-run", type=Path, default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--output-run", type=Path, default=DEFAULT_OUTPUT_RUN)
    parser.add_argument(
        "--weight",
        type=Path,
        default=DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt",
    )
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-missing-base", action="store_true")
    parser.add_argument(
        "--window-policy",
        choices=("anchored", "maximize_coverage"),
        default="anchored",
    )
    parser.add_argument(
        "--prediction-name",
        default="hawor_infiller_e2e",
        help="Prediction subdirectory name; use a distinct name for new protocols.",
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")

    # HaWoR's MANO helpers resolve `_DATA/...` from the current directory.
    # Preserve relative CLI argument semantics before entering the HaWoR root.
    for path_arg in (
        "hawor_root", "manifest", "source_run", "base_root", "output_run", "weight",
    ):
        setattr(args, path_arg, getattr(args, path_arg).expanduser().resolve())
    os.chdir(args.hawor_root)

    sys.path.insert(0, str(args.hawor_root))
    if not torch.cuda.is_available():
        torch.nn.Module.cuda = lambda module, device=None: module  # type: ignore[method-assign]
        torch.Tensor.cuda = lambda tensor, device=None, non_blocking=False: tensor  # type: ignore[method-assign]
    from hawor.utils.rotation import angle_axis_to_rotation_matrix
    from infiller.lib.model.network import TransformerModel
    from lib.eval_utils.custom_utils import cam2world_convert
    from lib.eval_utils.filling_utils import (
        filling_postprocess,
        filling_preprocess,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                / "predictions"
                / args.prediction_name
            )
            prediction_path = output_dir / "predict_output.pt"
            if args.resume and prediction_path.is_file():
                continue
            source_dir = args.source_run / "hot3d/test" / f"seq_{seq}"
            sample_path = source_dir / "predictions/ours_infill_all/sample.pt"
            if not sample_path.is_file():
                sample_path = source_dir / "inputs/gt/sample.pt"
            base_path = args.base_root / f"seq_{seq}/hawor_base_prediction.pt"
            if args.skip_missing_base and not base_path.is_file():
                continue
            sample = load_pt(sample_path)
            base = load_pt(base_path)
            parameters, valid = camera_to_world_parameters(
                sample,
                base,
                angle_axis_to_rotation_matrix=angle_axis_to_rotation_matrix,
                cam2world_convert=cam2world_convert,
            )
            length = valid.shape[1]
            pred_joints = torch.full(
                (length, 2, 21, 3), float("nan"), dtype=torch.float32
            )
            pred_verts = torch.full(
                (length, 2, 778, 3), float("nan"), dtype=torch.float32
            )
            skipped: list[dict[str, Any]] = []
            segment_windows: list[dict[str, Any]] = []

            for segment in row["segments"]:
                start = int(segment["start"])
                end = int(segment["end_exclusive"])
                side_index = int(segment["side_index"])
                # Enforce the evaluation vacuum even if the image regressor
                # happens to emit a detection inside a GT-missing interval.
                # This keeps HaWoR from observing frames hidden from Ours.
                segment_valid = valid.copy()
                segment_valid[side_index, start:end] = False
                selection_metadata: dict[str, Any] = {}
                if args.window_policy == "maximize_coverage":
                    selected, selection_metadata = select_max_coverage_window(
                        segment_valid,
                        start=start,
                        end=end,
                        side_index=side_index,
                    )
                    if selected is None:
                        skipped.append(
                            {
                                "start": start,
                                "end_exclusive": end,
                                "side_index": side_index,
                                **selection_metadata,
                            }
                        )
                        continue
                    window_start, window_end = selected
                else:
                    right_anchor = segment.get("right_anchor")
                    if right_anchor is None:
                        skipped.append(
                            {
                                "start": start,
                                "end_exclusive": end,
                                "side_index": side_index,
                                "reason": "anchored_policy_requires_right_anchor",
                            }
                        )
                        continue
                    common_before = np.flatnonzero(
                        segment_valid[:, :start].all(axis=0)
                    )
                    window_start = (
                        int(common_before[-1])
                        if len(common_before)
                        else max(0, end - 119)
                    )
                    window_end = min(length, window_start + 120)
                    if window_end <= int(right_anchor):
                        window_end = int(right_anchor) + 1
                        window_start = max(0, window_end - 120)
                seq_valid = segment_valid[:, window_start:window_end].copy()
                # The demo runs even with a single preceding prediction; its
                # interpolation helpers simply leave values unchanged when
                # fewer than two valid samples exist.
                if (
                    (seq_valid.sum(axis=1) < 1).any()
                    or not seq_valid.all(axis=0).any()
                ):
                    skipped.append(
                        {
                            "start": start,
                            "end_exclusive": end,
                            "side_index": side_index,
                            "reason": "no_jointly_valid_two_hand_attention_anchor",
                        }
                    )
                    continue
                segment_windows.append(
                    {
                        "start": start,
                        "end_exclusive": end,
                        "side_index": side_index,
                        "forced_missing_frames": end - start,
                        "window_start": window_start,
                        "window_end_exclusive": window_end,
                        **selection_metadata,
                    }
                )
                filling_seq = {
                    key: value[:, window_start:window_end].copy()
                    for key, value in parameters.items()
                }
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
                    filling_tensor = torch.cat(
                        (
                            filling_tensor,
                            filling_tensor[-1:].repeat(pad_length, 1, 1),
                        ),
                        dim=0,
                    )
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
                output = model(
                    filling_tensor,
                    torch.zeros((120, 120), dtype=torch.bool, device=device),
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
                    "protocol": (
                        "hawor_base_then_official_infiller_"
                        f"{args.window_policy}"
                    ),
                    "window_policy": args.window_policy,
                    "segment_windows": segment_windows,
                    "skipped_segments": skipped,
                },
                prediction_path,
            )
            completed += 1
            print(
                f"[{completed}] seq_{seq}: skipped={len(skipped)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
