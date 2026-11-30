#!/usr/bin/env python3
"""Audit cached wrist placement: crop-camera, MANO root offset, clip bias.

This performs CPU post-processing only. Clip-mean subtraction uses GT and is
an oracle diagnostic, not a reconstruction method or held-out calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.decompose_camera_reconstruction import load_pt, unbatch, write_csv
from script.eval_metrics.h5_sample import load_h5_sample
from script.eval_metrics.model_metrics import HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA, valid_hand_mask


def mean_l2(value):
    return float(np.linalg.norm(value, axis=-1).mean())


def fields(value):
    result = {"l2_mm": mean_l2(value), "mse_mm2": float(np.square(value).sum(-1).mean())}
    for i, axis in enumerate("xyz"):
        result[f"{axis}_bias_mm"] = float(value[:, i].mean())
        result[f"{axis}_mae_mm"] = float(np.abs(value[:, i]).mean())
        result[f"{axis}_mse_mm2"] = float(np.square(value[:, i]).mean())
    return result


def flatten(value, prefix=""):
    if isinstance(value, dict):
        return {k2: v2 for k, v in value.items() for k2, v2 in flatten(v, f"{prefix}.{k}" if prefix else k).items()}
    if isinstance(value, list):
        return {k2: v2 for i, v in enumerate(value) for k2, v2 in flatten(v, f"{prefix}[{i}]").items()}
    return {prefix: value}


def camera_terms(cam, trans, gt_trans, bbox, intrinsics):
    if intrinsics.ndim == 2:
        intrinsics = intrinsics[None].expand(len(cam), -1, -1)
    f = intrinsics[:, None, 0, 0]
    ray_xy = (bbox[..., :2] - intrinsics[:, None, :2, 2]) / f[..., None]
    decoded_z = 2 * f / (cam[..., 0] * bbox[..., 2] + 1e-9)
    decoded = torch.cat((cam[..., 1:] + ray_xy * decoded_z[..., None], decoded_z[..., None]), -1)
    # Decompose transl error using the translation stored with the prediction,
    # after verifying the cached crop camera recovers that translation.
    gt_crop_xy = gt_trans[..., :2] - ray_xy * gt_trans[..., 2:3]
    crop_error = torch.cat((cam[..., 1:] - gt_crop_xy, torch.zeros_like(decoded_z[..., None])), -1)
    depth_error = torch.cat((ray_xy, torch.ones_like(decoded_z[..., None])), -1) * (trans[..., 2:3] - gt_trans[..., 2:3])
    return decoded, crop_error, depth_error, gt_crop_xy, ray_xy


def self_test():
    dtype = torch.float64
    k = torch.tensor([[100., 0., 50.], [0., 100., 60.], [0., 0., 1.]], dtype=dtype)
    bbox = torch.tensor([[[70., 40., 80.], [30., 80., 100.]]], dtype=dtype)
    cam = torch.tensor([[[5., .01, -.02], [4., -.03, .04]]], dtype=dtype)
    z = 2 * 100 / (cam[..., 0] * bbox[..., 2])
    ray = (bbox[..., :2] - torch.tensor([50., 60.], dtype=dtype)) / 100
    trans = torch.cat((cam[..., 1:] + ray * z[..., None], z[..., None]), -1)
    gt = trans + torch.tensor([.003, -.004, .02], dtype=dtype)
    decoded, crop, depth, _, _ = camera_terms(cam, trans, gt, bbox, k)
    torch.testing.assert_close(decoded, trans, atol=1e-10, rtol=0)
    torch.testing.assert_close(crop + depth, trans - gt, atol=1e-10, rtol=0)
    e = np.array([[1., 2., 3.], [3., 4., 5.]])
    assert np.isclose(np.square(e).sum(-1).mean(), np.square(e.mean(0)).sum() + np.square(e - e.mean(0)).sum(-1).mean())
    print("Synthetic camera-decomposition and bias/variance checks passed", flush=True)


@torch.no_grad()
def run(args):
    manifest = json.loads(args.pair_manifest.read_text())
    reports = {name: json.loads(Path(path).read_text()) for name, path in manifest.items()}
    indexes = {name: {str(r["seq"]): r for r in report["per_seq"]} for name, report in reports.items()}
    seqs = sorted(next(iter(indexes.values())), key=int)
    if any(set(rows) != set(seqs) for rows in indexes.values()):
        raise ValueError("Input sequence sets differ")
    args.output_root.mkdir(parents=True, exist_ok=True)
    accum, vel_accum, clip_rows, frame_rows = {}, {}, [], []
    audit = {"max_camera_decode_error_mm": 0., "max_component_sum_error_mm": 0., "support": []}
    for ix, seq in enumerate(seqs, 1):
        first = next(iter(indexes.values()))[seq]
        gt_path = Path(first["gt_h5"])
        sample = load_h5_sample(gt_path)
        cache = load_pt(args.gt_cache_root / f"seq_{seq}.pt")
        if cache.get("schema") != HOT3D_CORRECTED_LEFT_GT_GEOMETRY_SCHEMA or cache.get("source_h5") != str(gt_path) or cache.get("source_mtime_ns") != gt_path.stat().st_mtime_ns:
            raise ValueError(f"Stale GT cache seq {seq}")
        gt_roots = unbatch(cache["joints"], 4)[..., 0, :].double()
        gt_trans = unbatch(sample["mano_params_c"]["transl"], 3).double()
        recording = str(sample.get("meta", {}).get("hot3d_sequence_id", "unknown"))
        frame_ids = np.asarray(sample.get("meta", {}).get("raw_frame_ids", np.arange(len(gt_roots))))
        timestamps = sample.get("meta", {}).get("raw_timestamp_ns")
        reference = None
        for name, rows in indexes.items():
            row = rows[seq]
            if Path(row["gt_h5"]) != gt_path:
                raise ValueError("Different GT files")
            pred_path = Path(row["prediction"])
            payload = load_pt(pred_path)
            input_path = pred_path.parents[2] / "inputs/detector/sample.pt"
            if not input_path.is_file():
                source_input = payload.get("sample_path")
                if not isinstance(source_input, str) or not Path(source_input).is_file():
                    raise FileNotFoundError(f"Cannot locate original detector input for {pred_path}")
                input_path = Path(source_input)
            inp = load_pt(input_path)
            roots = unbatch(payload["pred_geom_c"]["joints"], 4)[..., 0, :].double()
            trans = unbatch(payload["pred_mano_params_c"]["transl"], 3).double()
            cam = unbatch(payload["pred_cam"], 3).double()
            bbox = unbatch(inp["bbx_xys"], 3).double()
            k = torch.as_tensor(inp["K_fullimg"]).double()
            n = int(row["frames"])
            roots, trans, cam, bbox = [v[:n] for v in (roots, trans, cam, bbox)]
            mask = valid_hand_mask(sample, bbox, n)
            if int(mask.sum()) != row["valid_hand_frames"]:
                raise ValueError("Support count differs")
            if not torch.equal(k, torch.as_tensor(sample["K_fullimg"]).double()):
                raise ValueError("Prediction and GT intrinsics differ")
            if reference is None:
                reference = mask, bbox, k
                audit["support"].append({"seq": seq, "recording": recording, "valid_hand_frames": int(mask.sum()), "mask_sha256": hashlib.sha256(mask.numpy().tobytes()).hexdigest()})
            elif any(not torch.equal(a, b) for a, b in zip(reference, (mask, bbox, k))):
                raise ValueError("Paired masks, bbox or intrinsics differ")
            decoded, crop, depth, gt_crop_xy, ray = camera_terms(cam, trans, gt_trans[:n], bbox, k)
            root_offset = (roots - trans) - (gt_roots[:n] - gt_trans[:n])
            wrist = roots - gt_roots[:n]
            decode_error = float((decoded - trans)[mask].abs().max() * 1000)
            component_error = float((wrist - crop - depth - root_offset)[mask].abs().max() * 1000)
            audit["max_camera_decode_error_mm"] = max(audit["max_camera_decode_error_mm"], decode_error)
            audit["max_component_sum_error_mm"] = max(audit["max_component_sum_error_mm"], component_error)
            if max(decode_error, component_error) > .001:
                raise ValueError(f"Camera decoding mismatch {seq}/{name}: {decode_error} / {component_error} mm")
            arrays = {key: value.numpy() * 1000 for key, value in {
                "wrist": wrist, "mano_translation": trans - gt_trans[:n],
                "crop_offset": crop, "depth_projected": depth, "mano_root_offset": root_offset,
            }.items()}
            for hand, h in (("left", 0), ("right", 1)):
                selected = mask[:, h].numpy()
                if int(selected.sum()) != row["per_hand"][hand]["valid_hand_frames"]:
                    raise ValueError("Per-hand support differs")
                if not selected.any():
                    continue
                values = {key: value[:, h][selected] for key, value in arrays.items()}
                if any(not np.isfinite(v).all() for v in values.values()):
                    raise ValueError("Nonfinite components")
                error = values["wrist"]
                mu = error.mean(0)
                values["clip_bias"] = np.broadcast_to(mu, error.shape).copy()
                values["clip_centered_wrist"] = error - mu
                values["gt_crop_offset_wrist"] = error - values["crop_offset"]
                values["gt_depth_wrist"] = error - values["depth_projected"]
                values["gt_mano_root_offset_wrist"] = error - values["mano_root_offset"]
                # Sign-flip is a diagnostic for a simple left/right tx convention
                # error, not a proposed correction.
                values["flip_crop_tx_wrist"] = error.copy()
                values["flip_crop_tx_wrist"][:, 0] -= 2 * cam[:, h, 1].numpy()[selected] * 1000
                for scope in (hand, "both"):
                    for key, value in values.items():
                        accum.setdefault(name, {}).setdefault(scope, {}).setdefault(key, []).append(value)
                clip_rows.append({"model": name, "seq": seq, "recording": recording, "hand": hand, "valid_hand_frames": int(selected.sum()), **{f"{key}_{metric}": value for key, array in values.items() for metric, value in fields(array).items()}})
                adjacent = selected[1:] & selected[:-1] & (np.diff(frame_ids[:n]) == 1)
                if timestamps is not None:
                    dt = np.diff(np.asarray(timestamps)[:n]) * 1e-9
                else:
                    dt = np.full(n - 1, 1 / float(row.get("eval_fps", 30)))
                adjacent &= np.isfinite(dt) & (dt > 0)
                velocity_error = np.diff(arrays["wrist"][:, h], axis=0)[adjacent] / dt[adjacent, None]
                for scope in (hand, "both"):
                    vel_accum.setdefault(name, {}).setdefault(scope, []).append(velocity_error)
                for j, frame in enumerate(np.flatnonzero(selected)):
                    frame_rows.append({"model": name, "seq": seq, "recording": recording, "hand": hand, "frame_index": int(frame),
                                       "bbox_size_px": float(bbox[frame, h, 2]),
                                       "bbox_ray_x": float(ray[frame, h, 0]), "bbox_ray_y": float(ray[frame, h, 1]),
                                       "gt_depth_m": float(gt_roots[frame, h, 2]),
                                       "pred_crop_tx_m": float(cam[frame, h, 1]), "gt_crop_tx_m": float(gt_crop_xy[frame, h, 0]),
                                       **{f"{key}_{axis}_mm": float(value[j, dim]) for key, value in values.items() for dim, axis in enumerate("xyz")}})
            del inp, payload
        if ix % 10 == 0 or ix == len(seqs):
            print(f"[{ix}/{len(seqs)}] camera decode, support and error identity verified", flush=True)
    summaries = []
    for model, scopes in accum.items():
        for hand, components in scopes.items():
            joined = {key: np.concatenate(value) for key, value in components.items()}
            summary = {"model": model, "hand": hand, "valid_hand_frames": len(joined["wrist"]),
                       **{f"{key}_{metric}": value for key, array in joined.items() for metric, value in fields(array).items()}}
            velocity = np.concatenate(vel_accum[model][hand])
            summary["valid_velocity_pairs"] = len(velocity)
            summary["wrist_velocity_error_mm_s"] = mean_l2(velocity)
            for axis in ("", "x_", "y_", "z_"):
                suffix = f"{axis}mse_mm2"
                delta = summary[f"wrist_{suffix}"] - summary[f"clip_bias_{suffix}"] - summary[f"clip_centered_wrist_{suffix}"]
                if abs(delta) > 1e-8:
                    raise ValueError(f"Bias/variance identity failed: {delta}")
            summaries.append(summary)
    config_audit = {}
    for model, path in manifest.items():
        run = Path(path).parents[3]
        config = run / "resolved_config.yaml"
        provenance = run / "training_provenance.json"
        if config.exists():
            config_audit[model] = {"config_path": str(config), "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(), "flattened_config": flatten(yaml.safe_load(config.read_text()))}
        if provenance.exists() and model in config_audit:
            config_audit[model]["training_provenance"] = json.loads(provenance.read_text())
    output = {"created_utc": datetime.now(timezone.utc).isoformat(), "sources": manifest, "completed_sequences": len(seqs), "audit": audit, "summary": summaries,
              "notes": ["All positions and errors are camera-space.", "wrist error = crop-offset error + projected-depth error + MANO physical-root-offset error; only signed vectors add, norms do not.", "Per-clip per-hand MSE = squared clip mean + within-clip centered MSE, weighted by valid hand frames.", "Clip centering uses GT for diagnosis and is not an inference method.", "Velocity errors use consecutive raw frames and actual timestamps where available.", "MANO root-offset error combines shape, articulation and orientation; it is not a pure shape metric."],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output_root / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    (args.output_root / "config_audit.json").write_text(json.dumps(config_audit, indent=2, allow_nan=False) + "\n")
    write_csv(args.output_root / "summary.csv", summaries)
    write_csv(args.output_root / "per_clip_hand.csv", clip_rows)
    write_csv(args.output_root / "per_frame.csv", frame_rows)
    print(json.dumps({"output": str(args.output_root), "summary": [{k: r[k] for k in ("model", "hand", "valid_hand_frames", "wrist_l2_mm", "clip_centered_wrist_l2_mm", "wrist_mse_mm2", "clip_bias_mse_mm2", "clip_centered_wrist_mse_mm2", "wrist_velocity_error_mm_s")} for r in summaries]}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair-manifest", type=Path, required=True)
    p.add_argument("--gt-cache-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    self_test()
    run(a)


if __name__ == "__main__":
    main()
