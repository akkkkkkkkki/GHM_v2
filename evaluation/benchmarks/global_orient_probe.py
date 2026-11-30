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
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle  # noqa: E402
from script.eval_metrics.model_metrics import (  # noqa: E402
    geom_from_params,
    load_mano_params,
    load_pt,
    masked_mean_l2_mm,
    maybe_squeeze_batch,
    root_relative,
    to_tensor,
    valid_hand_mask,
)


def seq_sort_key(path: Path) -> tuple[int, str]:
    name = path.name.removeprefix("seq_")
    return (int(name), name) if name.isdigit() else (10**12, name)


def find_seq_dirs(eval_root: Path, seqs: list[str] | None) -> list[Path]:
    if seqs:
        seq_dirs = [eval_root / f"seq_{seq.removeprefix('seq_')}" for seq in seqs]
    else:
        seq_dirs = sorted(eval_root.glob("seq_*"), key=seq_sort_key)
    missing = [path for path in seq_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing seq dirs: {[str(path) for path in missing]}")
    return seq_dirs


def rotation_angle_deg(pred_aa: torch.Tensor, gt_aa: torch.Tensor) -> torch.Tensor:
    pred_r = axis_angle_to_matrix(pred_aa.float())
    gt_r = axis_angle_to_matrix(gt_aa.float())
    rel = pred_r @ gt_r.transpose(-1, -2)
    cos = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos))


def gt_global_orient_c0(sample: dict[str, Any]) -> torch.Tensor | None:
    if "mano_params_w" not in sample or "T_w2c_raw" not in sample:
        return None
    global_orient_w = to_tensor(sample["mano_params_w"]["global_orient"])
    t_w2c_raw = to_tensor(sample["T_w2c_raw"])
    if global_orient_w.ndim == 4 and global_orient_w.shape[0] == 1:
        global_orient_w = global_orient_w[0]
    if t_w2c_raw.ndim == 4 and t_w2c_raw.shape[0] == 1:
        t_w2c_raw = t_w2c_raw[0]
    r_w = axis_angle_to_matrix(global_orient_w.float())
    r_w2c0 = t_w2c_raw[0, :3, :3].float()
    r_c0 = torch.einsum("ij,fhjk->fhik", r_w2c0, r_w)
    return matrix_to_axis_angle(r_c0)


def gt_delta_global_orient_c0(sample: dict[str, Any]) -> torch.Tensor | None:
    global_orient_c0 = gt_global_orient_c0(sample)
    if global_orient_c0 is None:
        return None
    r_c0 = axis_angle_to_matrix(global_orient_c0.float())
    r_delta = r_c0[:1].transpose(-1, -2) @ r_c0
    return matrix_to_axis_angle(r_delta)


def recover_global_orient_c0_from_delta(
    sample: dict[str, Any],
    delta_global_orient_c0: torch.Tensor,
) -> torch.Tensor | None:
    mano_c = sample.get("mano_params_c")
    if not isinstance(mano_c, dict) or "global_orient" not in mano_c:
        return None

    anchor = to_tensor(mano_c["global_orient"])
    if anchor.ndim == 4 and anchor.shape[0] == 1:
        anchor = anchor[0]
    if delta_global_orient_c0.ndim == 4 and delta_global_orient_c0.shape[0] == 1:
        delta_global_orient_c0 = delta_global_orient_c0[0]
    if anchor.ndim != 3 or anchor.shape[0] < 1 or anchor.shape[-2:] != (2, 3):
        return None
    if delta_global_orient_c0.ndim != 3 or delta_global_orient_c0.shape[-2:] != (2, 3):
        return None

    r_anchor = axis_angle_to_matrix(anchor[0].float())
    r_delta = axis_angle_to_matrix(delta_global_orient_c0.float())
    r_c0 = torch.einsum("hij,fhjk->fhik", r_anchor, r_delta)
    return matrix_to_axis_angle(r_c0)


def aggregate_values(values: list[torch.Tensor]) -> dict[str, float | int | None]:
    if not values:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    non_empty = [value.reshape(-1).float() for value in values if value.numel() > 0]
    if not non_empty:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    flat = torch.cat(non_empty)
    if flat.numel() == 0:
        return {"mean": None, "median": None, "p90": None, "n": 0}
    return {
        "mean": float(flat.mean()),
        "median": float(flat.median()),
        "p90": float(torch.quantile(flat, 0.9)),
        "n": int(flat.numel()),
    }


def weighted_metric(rows: list[dict[str, Any]], key: str) -> dict[str, float | int | None]:
    result: dict[str, float | int | None] = {}
    for hand in ("all", "left", "right"):
        numerator = 0.0
        denominator = 0
        for row in rows:
            block = row["root_mpjpe_mm"][hand]
            value = block.get(key)
            count = int(block.get("valid_hand_frames", 0) or 0)
            if value is None or count <= 0:
                continue
            numerator += float(value) * count
            denominator += count
        result[hand] = numerator / denominator if denominator else None
    return result


def hand_mask_for(sample: dict[str, Any], length: int) -> torch.Tensor:
    bbx = maybe_squeeze_batch(to_tensor(sample["bbx_xys"]), 3)[:length]
    return valid_hand_mask(sample, bbx, length)


def metric_for_case(pred_joints: torch.Tensor, gt_joints: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
    out: dict[str, Any] = {}
    masks = {"all": mask}
    for hand_idx, hand in enumerate(("left", "right")):
        one = torch.zeros_like(mask)
        one[:, hand_idx] = mask[:, hand_idx]
        masks[hand] = one
    for hand, one_mask in masks.items():
        out[hand] = {
            "mpjpe_root_relative_mm": masked_mean_l2_mm(
                root_relative(pred_joints),
                root_relative(gt_joints),
                one_mask,
            ),
            "valid_hand_frames": int(one_mask.sum().item()),
        }
    return out


def evaluate_seq(seq_dir: Path, prediction_name: str, endecoder: MANOEnDecoder) -> dict[str, Any]:
    data_dir = seq_dir / ".work" / prediction_name
    sample = load_pt(data_dir / "sample.pt")
    prediction = load_pt(data_dir / "predict_output.pt")

    pred_params = load_mano_params(prediction["pred_mano_params_c"], torch.device("cpu"))
    gt_params = load_mano_params(sample["mano_params_c"], torch.device("cpu"))
    pred_geom = geom_from_params(endecoder, pred_params)
    gt_geom = geom_from_params(endecoder, gt_params)

    length = min(
        pred_geom["joints"].shape[0],
        gt_geom["joints"].shape[0],
        int(sample.get("length", gt_geom["joints"].shape[0])),
    )
    mask = hand_mask_for(sample, length)

    rows: dict[str, Any] = {
        "seq": seq_dir.name.removeprefix("seq_"),
        "data_dir": str(data_dir),
        "root_mpjpe_mm": {},
        "angle_deg": {},
    }
    rows["root_mpjpe_mm"]["actual_pred_all"] = metric_for_case(
        pred_geom["joints"][:length],
        gt_geom["joints"][:length],
        mask,
    )

    pred_go_gt_local_params = {
        "hand_pose": gt_params["hand_pose"][:, :length],
        "betas": gt_params["betas"][:, :length],
        "global_orient": pred_params["global_orient"][:, :length],
        "transl": gt_params["transl"][:, :length],
    }
    gt_go_pred_local_params = {
        "hand_pose": pred_params["hand_pose"][:, :length],
        "betas": pred_params["betas"][:, :length],
        "global_orient": gt_params["global_orient"][:, :length],
        "transl": gt_params["transl"][:, :length],
    }
    rows["root_mpjpe_mm"]["pred_go_gt_local"] = metric_for_case(
        geom_from_params(endecoder, pred_go_gt_local_params)["joints"][:length],
        gt_geom["joints"][:length],
        mask,
    )
    rows["root_mpjpe_mm"]["gt_go_pred_local"] = metric_for_case(
        geom_from_params(endecoder, gt_go_pred_local_params)["joints"][:length],
        gt_geom["joints"][:length],
        mask,
    )

    decode_dict = prediction.get("decode_dict", {})
    gt_go_c0 = gt_global_orient_c0(sample)
    pred_delta_go_c0 = decode_dict.get("delta_global_orient_c0")
    angle_targets = {
        "global_orient": (
            decode_dict.get("global_orient"),
            to_tensor(sample["mano_params_c"]["global_orient"]),
        ),
        "global_orient_c0": (
            decode_dict.get("global_orient_c0"),
            gt_go_c0,
        ),
    }
    if pred_delta_go_c0 is not None:
        pred_delta_go_c0 = to_tensor(pred_delta_go_c0)
        angle_targets["delta_global_orient_c0"] = (
            pred_delta_go_c0,
            gt_delta_global_orient_c0(sample),
        )
        angle_targets["global_orient_c0_from_delta"] = (
            recover_global_orient_c0_from_delta(sample, pred_delta_go_c0),
            gt_go_c0,
        )

    for name, (pred_go, gt_go) in angle_targets.items():
        if pred_go is None or gt_go is None:
            continue
        pred_go = to_tensor(pred_go)
        if pred_go.ndim == 4 and pred_go.shape[0] == 1:
            pred_go = pred_go[0]
        if gt_go.ndim == 4 and gt_go.shape[0] == 1:
            gt_go = gt_go[0]
        err = rotation_angle_deg(pred_go[:length], gt_go[:length])
        rows["angle_deg"][name] = {}
        for hand_idx, hand in enumerate(("left", "right")):
            selected = err[:, hand_idx][mask[:, hand_idx].bool()]
            rows["angle_deg"][name][hand] = aggregate_values([selected])

    return rows


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    seq_dirs = find_seq_dirs(args.eval_root, args.seq)
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root)
    endecoder.eval()
    rows = [evaluate_seq(seq_dir, args.prediction_name, endecoder) for seq_dir in seq_dirs]

    angle_aggregate: dict[str, Any] = {}
    angle_names = sorted({name for row in rows for name in row["angle_deg"].keys()})
    for name in angle_names:
        angle_aggregate[name] = {}
        for hand in ("left", "right"):
            values = []
            for row in rows:
                block = row["angle_deg"].get(name, {}).get(hand)
                if block and block["n"]:
                    # Re-read from per-seq summaries is not enough for exact p90;
                    # weighted mean is exact enough for the summary table.
                    values.append((float(block["mean"]), int(block["n"])))
            n = sum(count for _, count in values)
            mean = sum(mean * count for mean, count in values) / n if n else None
            angle_aggregate[name][hand] = {"mean": mean, "n": n}

    root_aggregate: dict[str, Any] = {}
    for case in ("actual_pred_all", "pred_go_gt_local", "gt_go_pred_local"):
        case_rows = []
        for row in rows:
            case_rows.append({"root_mpjpe_mm": row["root_mpjpe_mm"][case]})
        root_aggregate[case] = weighted_metric(case_rows, "mpjpe_root_relative_mm")

    return {
        "eval_root": str(args.eval_root.resolve()),
        "prediction_name": args.prediction_name,
        "seqs": [path.name.removeprefix("seq_") for path in seq_dirs],
        "angle_deg_aggregate": angle_aggregate,
        "root_mpjpe_mm_aggregate": root_aggregate,
        "per_seq": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe global-orient errors for model predictions.")
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--prediction-name", default="regression_direct")
    parser.add_argument("--seq", action="append")
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
