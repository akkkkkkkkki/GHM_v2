#!/usr/bin/env python3
"""Audit HOT3D C0 visual/label alignment without additional training.

The audit keeps the GT/bbox sequence fixed while shifting only ``f_imgseq`` in
time, and separately tests left/right swaps.  It loads the checkpoint once,
runs the deterministic reconstruction regression branch, derives root-motion
GT-component hybrids from the real-condition prediction, and evaluates every
cache with the schema-8 C0 evaluator.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dataset.hand_dataset import load_data  # noqa: E402
from demo.common import compose_config, instantiate_model  # noqa: E402
from model.utils.rotation_conversions import (  # noqa: E402
    axis_angle_to_matrix,
    matrix_to_axis_angle,
)
from script.demo import apply_visual_sidecar  # noqa: E402
from script.eval_metrics.c0_rollout_metrics import (  # noqa: E402
    build_markdown,
    build_report,
    load_mano_params,
    world_mano_params_to_offset_aware_c0,
)
from script.eval_metrics.direct_regression import run_one as run_regression_one  # noqa: E402
from script.materialize_120h5_reconstruction import process_source_file  # noqa: E402


DEFAULT_SEQS = (
    2,
    5,
    6,
    8,
    9,
    10,
    11,
    14,
    17,
    20,
    21,
    25,
    26,
    27,
    28,
    30,
    31,
    33,
    41,
    44,
)
DEFAULT_OFFSETS = (-16, -8, -4, -2, 0, 2, 4, 8, 16)
TRAIN_SEQS = {0, 7, 38, 62}


def condition_name(offset: int) -> str:
    if offset == 0:
        return "real"
    return f"fimg_shift_{offset:+d}".replace("+", "p").replace("-", "m")


def clamped_shift_indices(length: int, offset: int) -> torch.Tensor:
    """Return source indices where output[t] = input[clamp(t + offset)]."""
    return (torch.arange(length, dtype=torch.long) + int(offset)).clamp(0, length - 1)


def shifted_fimg_sample(sample: dict[str, Any], offset: int) -> dict[str, Any]:
    result = deepcopy(sample)
    length = int(result["length"])
    indices = clamped_shift_indices(length, offset)
    result["f_imgseq"] = torch.as_tensor(result["f_imgseq"]).index_select(0, indices)
    result["mask"]["has_f_imgseq_mask"] = torch.as_tensor(
        result["mask"]["has_f_imgseq_mask"]
    ).index_select(0, indices)
    result.setdefault("meta", {})["c0_alignment_condition"] = condition_name(offset)
    result["meta"]["f_imgseq_shift_semantics"] = (
        f"condition[t] = original[clamp(t + {int(offset)}, 0, L-1)]"
    )
    return result


def swapped_sample(sample: dict[str, Any], *, bundle: bool) -> dict[str, Any]:
    result = deepcopy(sample)
    hand_indices = torch.tensor([1, 0], dtype=torch.long)
    result["f_imgseq"] = torch.as_tensor(result["f_imgseq"]).index_select(1, hand_indices)
    result["mask"]["has_f_imgseq_mask"] = torch.as_tensor(
        result["mask"]["has_f_imgseq_mask"]
    ).index_select(1, hand_indices)
    name = "swap_fimg_only"
    if bundle:
        result["bbx_xys"] = torch.as_tensor(result["bbx_xys"]).index_select(
            1, hand_indices
        )
        result["mask"]["has_bbx_mask"] = torch.as_tensor(
            result["mask"]["has_bbx_mask"]
        ).index_select(1, hand_indices)
        name = "swap_visual_bundle"
    result.setdefault("meta", {})["c0_alignment_condition"] = name
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def materialize_first_window(
    source_path: Path,
    source_root: Path,
    output_root: Path,
    *,
    force: bool,
) -> Path:
    results = process_source_file(
        source_path,
        source_root,
        output_root,
        split="train",
        window_size=120,
        stride=120,
        compression="lzf",
        overwrite=force,
        dry_run=False,
        write_zero_text_embed=True,
        keep_text=False,
        output_dataset_name="hot3d",
    )
    failures = [row for row in results if row.status == "error"]
    if failures:
        raise RuntimeError(f"Failed to materialize {source_path}: {failures[0].error}")
    first = [row for row in results if row.window_start == 0]
    if len(first) != 1:
        raise RuntimeError(f"Expected one frame-0 window for {source_path}, got {first}")
    return Path(first[0].output_path)


def validate_real_sample(sample: dict[str, Any], seq: int) -> None:
    if int(sample["length"]) != 120:
        raise ValueError(f"seq {seq}: expected 120 frames, got {sample['length']}")
    expected = {
        "f_imgseq": (120, 2, 1024),
        "bbx_xys": (120, 2, 3),
    }
    for key, shape in expected.items():
        if tuple(torch.as_tensor(sample[key]).shape) != shape:
            raise ValueError(f"seq {seq}: {key} has {tuple(torch.as_tensor(sample[key]).shape)}")
    valid0 = (
        torch.as_tensor(sample["mask"]["hand_valid_mask"])[0].bool()
        & torch.as_tensor(sample["mask"]["has_bbx_mask"])[0].bool()
        & torch.as_tensor(sample["mask"]["has_f_imgseq_mask"])[0].bool()
    )
    if not bool(valid0.all()):
        raise ValueError(f"seq {seq}: expected both hands valid at frame 0, got {valid0.tolist()}")


def save_condition_sample(eval_root: Path, seq: int, name: str, sample: dict[str, Any]) -> Path:
    data_dir = eval_root / f"seq_{seq}" / ".work" / name
    data_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sample, data_dir / "sample.pt")
    return data_dir


def make_gt_root_hybrids(
    model: Any,
    real_dir: Path,
    out_dirs: dict[str, Path],
    device: torch.device,
) -> None:
    sample = torch.load(real_dir / "sample.pt", map_location="cpu", weights_only=False)
    prediction = torch.load(
        real_dir / "predict_output.pt", map_location="cpu", weights_only=False
    )
    params_w = load_mano_params(sample["mano_params_w"], device)
    t_w2c_raw = torch.as_tensor(sample["T_w2c_raw"], device=device)
    if t_w2c_raw.ndim == 3:
        t_w2c_raw = t_w2c_raw.unsqueeze(0)
    with torch.no_grad():
        gt_go, gt_transl = world_mano_params_to_offset_aware_c0(
            model.endecoder,
            params_w,
            t_w2c_raw,
        )
    gt_rot = axis_angle_to_matrix(gt_go.float())
    identity = torch.eye(3, device=device, dtype=gt_rot.dtype).reshape(1, 1, 1, 3, 3)
    identity = identity.expand(gt_rot.shape[0], 1, gt_rot.shape[2], -1, -1)
    adjacent = gt_rot[:, :-1].transpose(-1, -2) @ gt_rot[:, 1:]
    gt_delta = matrix_to_axis_angle(torch.cat((identity, adjacent), dim=1))[0].cpu()
    gt_transl = gt_transl[0].cpu()

    replacements = {
        "real_gt_transl": {"transl_c0": gt_transl},
        "real_gt_go": {"delta_global_orient_prev": gt_delta},
        "real_gt_root_motion": {
            "transl_c0": gt_transl,
            "delta_global_orient_prev": gt_delta,
        },
    }
    for name, fields in replacements.items():
        hybrid = deepcopy(prediction)
        for key, value in fields.items():
            hybrid["decode_dict"][key] = value
        out_dir = out_dirs[name]
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(sample, out_dir / "sample.pt")
        torch.save(hybrid, out_dir / "predict_output.pt")


def metric_args(
    eval_root: Path,
    prediction_name: str,
    seqs: list[int],
    device: str,
    anchor_source: str,
) -> argparse.Namespace:
    return argparse.Namespace(
        eval_root=eval_root,
        prediction_name=prediction_name,
        source="prediction",
        anchor_source=anchor_source,
        dataset="hot3d",
        bbox_protocol="gt_reference",
        fps=None,
        seq=[str(seq) for seq in seqs],
        device=device,
        mano_assets_root="assets/mano_v1_2",
        require_valid_first_frame=True,
    )


def compact_metrics(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row.get(key)
        for key in (
            "rollout_transl_l2_mm",
            "rollout_global_orient_geodesic_deg",
            "mpvpe_abs_mm",
            "mpjpe_abs_mm",
            "valid_hand_frames",
        )
    }


def rank_summary(reports: dict[str, dict[str, Any]], seqs: list[int]) -> dict[str, Any]:
    temporal = [condition_name(offset) for offset in DEFAULT_OFFSETS]
    per_seq = {}
    zero_wins = {"translation": 0, "orientation": 0, "mpvpe": 0}
    best_offsets = {"translation": [], "orientation": [], "mpvpe": []}
    key_map = {
        "translation": "rollout_transl_l2_mm",
        "orientation": "rollout_global_orient_geodesic_deg",
        "mpvpe": "mpvpe_abs_mm",
    }
    indexed = {
        name: {int(row["seq"]): row for row in report["per_seq"]}
        for name, report in reports.items()
    }
    for seq in seqs:
        seq_row = {}
        for label, metric_key in key_map.items():
            ranked = sorted(
                (
                    (int(offset), float(indexed[condition_name(offset)][seq][metric_key]))
                    for offset in DEFAULT_OFFSETS
                ),
                key=lambda item: item[1],
            )
            best_offsets[label].append(ranked[0][0])
            zero_wins[label] += int(ranked[0][0] == 0)
            seq_row[label] = {
                "best_offset": ranked[0][0],
                "best_value": ranked[0][1],
                "offset0_value": float(indexed["real"][seq][metric_key]),
            }
        per_seq[str(seq)] = seq_row

    swap = {}
    for name in ("swap_fimg_only", "swap_visual_bundle"):
        swap[name] = {}
        for label, metric_key in key_map.items():
            improved = 0
            relative_changes = []
            for seq in seqs:
                base = float(indexed["real"][seq][metric_key])
                value = float(indexed[name][seq][metric_key])
                improved += int(value < base)
                relative_changes.append((value - base) / base if base else 0.0)
            relative_changes.sort()
            swap[name][label] = {
                "improved_sequences": improved,
                "num_sequences": len(seqs),
                "median_relative_change": relative_changes[len(relative_changes) // 2],
            }

    return {
        "temporal_conditions": temporal,
        "zero_offset_wins": zero_wins,
        "best_offsets": best_offsets,
        "swap_vs_real": swap,
        "per_seq_temporal_best": per_seq,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--sidecar-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seq", type=int, action="append")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--metric-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--conditions",
        choices=("alignment", "baseline"),
        default="alignment",
        help="Run the full shift/swap audit or only real input plus GT root hybrids.",
    )
    parser.add_argument(
        "--allow-trained-seqs",
        action="store_true",
        help="Allow the four overfit training IDs for an explicit alignment control run.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seqs = list(args.seq or DEFAULT_SEQS)
    if len(seqs) != len(set(seqs)):
        raise ValueError("Duplicate --seq values")
    trained = sorted(set(seqs) & TRAIN_SEQS)
    is_train_split = args.source_root.name == "train"
    if trained and is_train_split and not args.allow_trained_seqs:
        raise ValueError(f"Audit sequences include four-sequence training IDs: {trained}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    eval_root = args.output_root / "eval"
    materialized_root = args.output_root / "materialized"

    offsets = DEFAULT_OFFSETS if args.conditions == "alignment" else (0,)
    condition_names = [condition_name(offset) for offset in offsets]
    if args.conditions == "alignment":
        condition_names.extend(("swap_fimg_only", "swap_visual_bundle"))
    hybrid_names = ("real_gt_transl", "real_gt_go", "real_gt_root_motion")

    source_dataset_root = args.source_root.parent
    condition_dirs: dict[int, dict[str, Path]] = {}
    manifest = []
    for seq in seqs:
        source = args.source_root / f"seq_{seq}.h5"
        sidecar = args.sidecar_root / f"hot3dclip_{seq}.h5"
        if not source.is_file() or not sidecar.is_file():
            raise FileNotFoundError(f"seq {seq}: source={source.is_file()} sidecar={sidecar.is_file()}")
        window = materialize_first_window(
            source,
            source_dataset_root,
            materialized_root,
            force=args.force,
        )
        real = load_data(window)
        apply_visual_sidecar(real, sidecar)
        validate_real_sample(real, seq)
        condition_dirs[seq] = {}
        for offset in offsets:
            name = condition_name(offset)
            sample = real if offset == 0 else shifted_fimg_sample(real, offset)
            condition_dirs[seq][name] = save_condition_sample(eval_root, seq, name, sample)
        if args.conditions == "alignment":
            for name, sample in (
                ("swap_fimg_only", swapped_sample(real, bundle=False)),
                ("swap_visual_bundle", swapped_sample(real, bundle=True)),
            ):
                condition_dirs[seq][name] = save_condition_sample(eval_root, seq, name, sample)
        for name in hybrid_names:
            condition_dirs[seq][name] = eval_root / f"seq_{seq}" / ".work" / name
        manifest.append(
            {
                "seq": seq,
                "source": str(source),
                "sidecar": str(sidecar),
                "materialized_window": str(window),
            }
        )
    write_json(args.output_root / "manifest.json", {"seqs": seqs, "rows": manifest})

    device = torch.device(args.device)
    model_args = argparse.Namespace(
        exp=None,
        config_name="config",
        ckpt_path=args.ckpt_path,
        mode="reconstruction",
        disable_kp2d=False,
        reconstruction_inference_mode="regression",
        scene_local_repo_path=str(ROOT_DIR / "checkpoint" / "dinov2"),
        scene_local_checkpoint_path=str(ROOT_DIR / "checkpoint" / "dinov2_vitl14_pretrain.pth"),
        text_local_pretrained_path=None,
        text_cache_dir=None,
        text_local_files_only=True,
    )
    cfg = compose_config(model_args)
    model, _ = instantiate_model(cfg, args.ckpt_path, device)
    model.eval()

    timing = []
    for seq in seqs:
        for name in condition_names:
            data_dir = condition_dirs[seq][name]
            prediction_path = data_dir / "predict_output.pt"
            if prediction_path.is_file() and not args.force:
                continue
            started = time.perf_counter()
            run_regression_one(
                model,
                data_dir,
                data_dir,
                device,
                text=None,
                checkpoint_path=args.ckpt_path,
            )
            timing.append({"seq": seq, "condition": name, "seconds": time.perf_counter() - started})
        make_gt_root_hybrids(
            model,
            condition_dirs[seq]["real"],
            condition_dirs[seq],
            device,
        )
    write_json(args.output_root / "inference_timing.json", timing)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    reports = {}
    reports_dir = args.output_root / "reports"
    for name in (*condition_names, *hybrid_names):
        report = build_report(
            metric_args(eval_root, name, seqs, args.metric_device, "pred")
        )
        reports[name] = report
        write_json(reports_dir / f"{name}.json", report)
        (reports_dir / f"{name}.md").write_text(build_markdown(report))
    gt_anchor_report = build_report(
        metric_args(eval_root, "real", seqs, args.metric_device, "gt")
    )
    reports["real_gt_anchor"] = gt_anchor_report
    write_json(reports_dir / "real_gt_anchor.json", gt_anchor_report)
    (reports_dir / "real_gt_anchor.md").write_text(build_markdown(gt_anchor_report))
    for prediction_name in (
        "real_gt_transl",
        "real_gt_go",
        "real_gt_root_motion",
    ):
        report_name = f"{prediction_name}_gt_anchor"
        report = build_report(
            metric_args(
                eval_root,
                prediction_name,
                seqs,
                args.metric_device,
                "gt",
            )
        )
        reports[report_name] = report
        write_json(reports_dir / f"{report_name}.json", report)
        (reports_dir / f"{report_name}.md").write_text(build_markdown(report))

    summary = {
        "schema": "hot3d_c0_condition_alignment_v1",
        "checkpoint": str(args.ckpt_path.resolve()),
        "four_sequence_training_ids": sorted(TRAIN_SEQS),
        "trained_sequences_included_as_control": trained if is_train_split else [],
        "seqs": seqs,
        "conditions": args.conditions,
        "offset_semantics": "condition[t] = original[clamp(t + offset, 0, L-1)]",
        "aggregate": {
            name: compact_metrics(report["aggregate"])
            for name, report in reports.items()
        },
        "ranking": (
            rank_summary(reports, seqs)
            if args.conditions == "alignment"
            else None
        ),
    }
    write_json(reports_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
