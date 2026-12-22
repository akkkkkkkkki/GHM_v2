#!/usr/bin/env python3
"""Rigorous, clean evaluation of New Targeted Experiment (Warm380k + Route A + PureGen No-Wrist, 50k steps).

Compares 4 models side-by-side across Zero-Shot H2O, Unseen HOT3D/test, OakInk2Clip, and TACO:
  1. Orig v1 (380k)
  2. Exp 1-B: Warm380k + Fix (10k)
  3. Exp 2-A: RouteA Scratch (20k)
  4. NEW: Warm380k + RouteA + NoWrist (50k)

Outputs:
  - Clean, star-free native 16:9 widescreen videos (BOTH `with_mano0` normal demo mode AND `no_mano0` pure text+scene mode)
  - Physically grounded, un-gameable metrics:
      * Valid In-View % (catches off-screen / behind-camera drift)
      * GT Prompt 3D Wrist Error (mm, lower is better)
      * Text-Alignment Win Rate (%) & Alignment Gain = err(CF_text, GT) - err(GT_text, GT) (mm, higher > 0 is better)
      * Active-vs-Static Verb Excursion Win Rate (%) (active verb path > hold-steady path)
      * Unseen HOT3D/test 3D Target Switching (<TGT> Object A vs Object B >= 24cm apart)
"""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PATH"] = f"/root/miniconda3/envs/genmo/bin:{os.environ.get('PATH', '')}"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault(
    "GENHAND_DATASET_INDEX_CACHE_DIR",
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices",
)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from dataset.batching import collate_by_dataset_and_length
from demo.render import render_frame
from model.losses.consistency import _get_gt_mano_params_in_first_raw_camera
from script.build_interleaved_prompt_sidecar import COORD_PATTERN
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    FINGERTIP_VERT_INDICES,
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    build_hand_dataset,
    extract_hot3d_test_cases,
    load_eval_model,
    parse_args,
    resolve_train_sources,
    run_generation_rollout,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def strip_coords(text: str) -> str:
    return re.sub(r"\s+", " ", COORD_PATTERN.sub("", str(text))).strip()


def compute_gt_j3d_c0(sample: dict[str, Any], endecoder: Any) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return (gt_j3d_c0 [L,2,21,3], hand_valid [L,2]) in first camera frame."""
    hand_valid = sample["mask"]["hand_valid_mask"].bool()
    batch1 = collate_by_dataset_and_length([sample])
    ref_t = torch.zeros(1, int(sample["length"]), 2, 45)
    gt_c0 = _get_gt_mano_params_in_first_raw_camera(batch1, ref_t)
    if gt_c0 is None:
        return None, hand_valid
    with torch.no_grad():
        gt_geom = endecoder.mano_forward(**gt_c0)
    return gt_geom["joints"][0].detach().cpu(), hand_valid


def make_counterfactual_spec(cap: str) -> tuple[str, str]:
    """Return (cf_prompt, test_kind) where test_kind in {'active_vs_static', 'hand_swap'}."""
    low = cap.lower()
    if "right hand" in low and "left hand" not in low:
        return (
            "The left hand reaches out to grasp and lift the object high up while the right hand stays still at rest.",
            "hand_swap",
        )
    if "left hand" in low and "right hand" not in low:
        return (
            "The right hand reaches out to grasp and push the object across the table while the left hand stays still at rest.",
            "hand_swap",
        )
    return (
        "Both hands rest flat and hold completely still on the table without lifting, tilting, pouring, or moving any object.",
        "active_vs_static",
    )


def load_h2o_benchmark(cfg, endecoder) -> list[dict[str, Any]]:
    ds_h2o = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train",
        dataset_name="h2o",
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    # Curated 2 visual hero clips + 6 additional zero-shot H2O clips with crisp GT motion
    hero_specs = [
        (
            7,
            "The right hand tilts the carton of milk over the mug to pour while the left hand stays nearby.",
            "Both hands rest flat and hold completely still next to the carton of milk without tilting or pouring.",
            "active_vs_static",
        ),
        (
            2,
            "Both hands grasp and pull out the brown box of cappuccino, lifting it up above the table.",
            "Both hands hold the brown box of cappuccino steady in place on the table without lifting or pulling it.",
            "active_vs_static",
        ),
    ]
    idx_by_seq: dict[int, int] = {}
    for i in range(min(len(ds_h2o), 150)):
        s = ds_h2o[i]
        seq_id = int(s.get("meta", {}).get("seq_idx", -1))
        idx_by_seq[seq_id] = i

    cases: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    for seq_id, text_gt_like, text_cf, kind in hero_specs:
        ds_i = idx_by_seq.get(seq_id, seq_id % len(ds_h2o))
        used_indices.add(ds_i)
        s = ds_h2o[ds_i]
        gt_j3d, hv = compute_gt_j3d_c0(s, endecoder)
        cases.append({
            "name": f"H2O seq_{seq_id}",
            "sample": s,
            "text_a": text_gt_like,
            "text_b": text_cf,
            "kind": kind,
            "gt_j3d_c0": gt_j3d,
            "hand_valid": hv,
        })

    for i in range(0, min(len(ds_h2o), 120), 9):
        if len(cases) >= 8:
            break
        if i in used_indices:
            continue
        s = ds_h2o[i]
        cap = strip_coords(s.get("caption", ""))
        if len(cap) < 20:
            continue
        gt_j3d, hv = compute_gt_j3d_c0(s, endecoder)
        if gt_j3d is None or int(hv.sum().item()) < 40:
            continue
        # Ensure real motion in GT (> 45mm wrist excursion) so active_vs_static is meaningful
        w_gt = gt_j3d[:, :, 0, :]  # (L, 2, 3)
        exc = max(
            float((w_gt[hv[:, h], h] - w_gt[hv[:, h], h][0:1]).norm(dim=-1).max().item()) if int(hv[:, h].sum()) > 5 else 0.0
            for h in (0, 1)
        )
        if exc < 0.045:
            continue
        cf_text, kind = make_counterfactual_spec(cap)
        seq_id = int(s.get("meta", {}).get("seq_idx", i))
        cases.append({
            "name": f"H2O seq_{seq_id}",
            "sample": s,
            "text_a": cap,
            "text_b": cf_text,
            "kind": kind,
            "gt_j3d_c0": gt_j3d,
            "hand_valid": hv,
        })
    return cases


def load_ego_source_benchmark(cfg, source_name: str, prefix: str, endecoder) -> list[dict[str, Any]]:
    src = next(s for s in resolve_train_sources(cfg) if s.name == source_name)
    ds = build_hand_dataset(
        data_dir=src.data_dir,
        dataset_name=src.name,
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,
        sliding_window=src.sliding_window,
        external_scene_root=src.external_scene_root,
        external_scene_required=src.external_scene_required,
        visual_condition=src.visual_condition,
        coordinate_sidecar_root=None,
        coordinate_text_mode="off",
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    cases: list[dict[str, Any]] = []
    stride = max(1, len(ds) // 45)
    for i in range(5, len(ds), stride):
        if len(cases) >= 8:
            break
        s = ds[i]
        cap = strip_coords(s.get("caption", ""))
        if len(cap) < 22:
            continue
        gt_j3d, hv = compute_gt_j3d_c0(s, endecoder)
        if gt_j3d is None or int(hv.sum().item()) < 40:
            continue
        w_gt = gt_j3d[:, :, 0, :]
        exc = max(
            float((w_gt[hv[:, h], h] - w_gt[hv[:, h], h][0:1]).norm(dim=-1).max().item()) if int(hv[:, h].sum()) > 5 else 0.0
            for h in (0, 1)
        )
        if exc < 0.045:
            continue
        cf_text, kind = make_counterfactual_spec(cap)
        cases.append({
            "name": f"{prefix} #{i}",
            "sample": s,
            "text_a": cap,
            "text_b": cf_text,
            "kind": kind,
            "gt_j3d_c0": gt_j3d,
            "hand_valid": hv,
        })
    return cases


def compute_in_view_pct(j3d_c0: torch.Tensor, K: np.ndarray, H: int, W: int, hand_valid: torch.Tensor) -> float:
    """Percentage of GT-valid hand frames where predicted wrist has Z in [0.08, 1.8]m and projects inside [-0.08, 1.08] image."""
    wrist = j3d_c0[:, :, 0, :].numpy()  # (L, 2, 3)
    hv = hand_valid.numpy().astype(bool)
    K0 = K[0] if K.ndim == 3 else K
    fx, fy, cx, cy = float(K0[0, 0]), float(K0[1, 1]), float(K0[0, 2]), float(K0[1, 2])
    total = 0
    ok = 0
    for t in range(wrist.shape[0]):
        for h in (0, 1):
            if not hv[t, h]:
                continue
            total += 1
            x, y, z = wrist[t, h]
            if not np.isfinite([x, y, z]).all() or z < 0.08 or z > 1.80:
                continue
            u = (fx * (x / z) + cx) / float(W)
            v = (fy * (y / z) + cy) / float(H)
            if -0.08 <= u <= 1.08 and -0.08 <= v <= 1.08:
                ok += 1
    return 100.0 * ok / max(1, total)


def compute_wrist_err_mm(pred_j3d: torch.Tensor, gt_j3d: torch.Tensor, hand_valid: torch.Tensor, start_t: int = 12) -> float:
    """Mean 3D wrist error (mm) on valid frames t >= start_t."""
    mask = hand_valid.clone().bool()
    if mask.shape[0] > start_t + 5:
        mask[:start_t] = False
    if not bool(mask.any()):
        mask = hand_valid.bool()
    diff = (pred_j3d[:, :, 0, :] - gt_j3d[:, :, 0, :]).norm(dim=-1)  # (L, 2)
    return float(diff[mask].mean().item() * 1000.0)


def compute_motion_path_mm(j3d_c0: torch.Tensor, hand_valid: torch.Tensor | None = None) -> tuple[float, float, float]:
    """Return (total_path_mm, left_path_mm, right_path_mm) of wrist trajectory."""
    w = j3d_c0[:, :, 0, :]  # (L, 2, 3)
    step_d = (w[1:] - w[:-1]).norm(dim=-1) * 1000.0  # (L-1, 2)
    left_p = float(step_d[:, 0].sum().item())
    right_p = float(step_d[:, 1].sum().item())
    if hand_valid is not None:
        active_h = [h for h in (0, 1) if int(hand_valid[:, h].sum().item()) >= 15]
        if active_h:
            tot = sum(float(step_d[:, h].sum().item()) for h in active_h) / len(active_h)
            return tot, left_p, right_p
    return 0.5 * (left_p + right_p), left_p, right_p


def worker_eval_model(
    gpu_id: int,
    spec: dict[str, Any],
    plain_datasets: list[tuple[str, str, list[dict[str, Any]]]],
    hot3d_cases: list[dict[str, Any]],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    out_pkl_path: Path,
):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    print(f"[GPU {gpu_id}] Loading {spec['title']} ...", flush=True)
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=25, cfg_scale=2.5)
    is_interleaved = spec.get("interleaved", False)

    sc_cache: dict[int, tuple[Any, ...]] = {}
    uid = 0
    ds_results: dict[str, Any] = {}
    vis_verts: dict[str, dict[str, list[tuple[torch.Tensor, torch.Tensor]]]] = {}

    for ds_k, ds_label, clist in plain_datasets:
        vis_verts[ds_k] = {"with_mano0": [], "no_mano0": []}
        mode_stats: dict[str, list[dict[str, float]]] = {"with_mano0": [], "no_mano0": []}

        for c_i, c in enumerate(clist):
            uid += 1
            ea = embed_map[c["text_a"]]
            eb = embed_map[c["text_b"]]
            seed_val = 91000 + uid * 23
            bg = c["sample"]["first_img"]
            H_img, W_img = int(bg.shape[0]), int(bg.shape[1])
            K_np = c["sample"]["K_fullimg"].numpy()

            for m_name, drop_m0 in (("with_mano0", False), ("no_mano0", True)):
                oa = run_generation_rollout(
                    model, c["sample"], ea, c["text_a"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
                )
                ob = run_generation_rollout(
                    model, c["sample"], eb, c["text_b"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
                )
                in_view_a = compute_in_view_pct(oa["j3d_c0"], K_np, H_img, W_img, c["hand_valid"])
                in_view_b = compute_in_view_pct(ob["j3d_c0"], K_np, H_img, W_img, c["hand_valid"])
                err_a = compute_wrist_err_mm(oa["j3d_c0"], c["gt_j3d_c0"], c["hand_valid"])
                err_b = compute_wrist_err_mm(ob["j3d_c0"], c["gt_j3d_c0"], c["hand_valid"])
                align_gain = err_b - err_a
                align_win = 1.0 if err_a < err_b else 0.0

                tot_a, la, ra = compute_motion_path_mm(oa["j3d_c0"], c["hand_valid"])
                tot_b, lb, rb = compute_motion_path_mm(ob["j3d_c0"], c["hand_valid"])
                if c["kind"] == "active_vs_static":
                    adhere = 1.0 if tot_a > tot_b * 1.08 else 0.0
                    verb_ratio = tot_a / max(10.0, tot_b)
                else:
                    # hand_swap: check if active hand dominance shifts in requested direction
                    low_a = c["text_a"].lower()
                    if "right hand" in low_a and "left hand" not in low_a:
                        adhere = 1.0 if (ra - la) > (rb - lb) else 0.0
                    else:
                        adhere = 1.0 if (la - ra) > (lb - rb) else 0.0
                    verb_ratio = 1.0

                mode_stats[m_name].append({
                    "in_view_pct": 0.5 * (in_view_a + in_view_b),
                    "gt_err_mm": err_a,
                    "cf_err_mm": err_b,
                    "align_gain_mm": align_gain,
                    "align_win": align_win,
                    "adhere": adhere,
                    "active_path_mm": tot_a,
                    "static_path_mm": tot_b,
                    "verb_ratio": verb_ratio,
                })
                if c_i < 2:
                    vis_verts[ds_k][m_name].append((oa["verts_c0"], ob["verts_c0"]))

        ds_results[ds_k] = {}
        for m_name, rows in mode_stats.items():
            ds_results[ds_k][m_name] = {
                "in_view_pct": round(float(np.mean([r["in_view_pct"] for r in rows])), 1),
                "gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in rows])), 1),
                "cf_err_mm": round(float(np.mean([r["cf_err_mm"] for r in rows])), 1),
                "align_gain_mm": round(float(np.mean([r["align_gain_mm"] for r in rows])), 1),
                "align_win_pct": round(100.0 * float(np.mean([r["align_win"] for r in rows])), 1),
                "verb_or_hand_adhere_pct": round(100.0 * float(np.mean([r["adhere"] for r in rows])), 1),
            }

    # Unseen HOT3D/test grounded <TGT> target-switching check (10 clips)
    hot3d_stats: dict[str, list[dict[str, float]]] = {"with_mano0": [], "no_mano0": []}
    for h_i, hc in enumerate(hot3d_cases):
        uid += 1
        seed_val = 95000 + uid * 17
        h_idx = int(hc["active_hand"])
        hw = hc["hand_word"]
        if is_interleaved:
            p_str = f"The {hw} reaches for and manipulates <TGT> object A </TGT>."
            span_m = span_map[p_str]
        else:
            p_str = f"The {hw} reaches for and manipulates the target object."
            span_m = None
        emb = embed_map[p_str]
        uv_a = hc["gt_uv"].view(1, 2)
        uv_b = hc["alt_uv"].view(1, 2)
        cm = torch.tensor([True], dtype=torch.bool)
        p3d_a = hc["gt_p3d"]
        p3d_b = hc["alt_p3d"]

        for m_name, drop_m0 in (("with_mano0", False), ("no_mano0", True)):
            oa = run_generation_rollout(
                model, hc["sample"], emb, p_str, uv_a, cm, span_m,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            ob = run_generation_rollout(
                model, hc["sample"], emb, p_str, uv_b, cm, span_m,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            tips_a = oa["verts_c0"][10:, h_idx, FINGERTIP_VERT_INDICES, :]  # (T, 5, 3)
            tips_b = ob["verts_c0"][10:, h_idx, FINGERTIP_VERT_INDICES, :]
            da_to_a = float((tips_a - p3d_a.view(1, 1, 3)).norm(dim=-1).min().item() * 1000.0)
            da_to_b = float((tips_a - p3d_b.view(1, 1, 3)).norm(dim=-1).min().item() * 1000.0)
            db_to_b = float((tips_b - p3d_b.view(1, 1, 3)).norm(dim=-1).min().item() * 1000.0)
            db_to_a = float((tips_b - p3d_a.view(1, 1, 3)).norm(dim=-1).min().item() * 1000.0)
            dir_gain = 0.5 * ((da_to_b - db_to_b) + (db_to_a - da_to_a))
            hit_both = 0.5 * (float(da_to_a < 100.0) + float(db_to_b < 100.0))
            hot3d_stats[m_name].append({"dir_gain_mm": dir_gain, "hit10cm": hit_both, "min_dist_mm": 0.5 * (da_to_a + db_to_b)})

    ds_results["hot3d_target_switch"] = {
        m_name: {
            "directional_gain_mm": round(float(np.mean([r["dir_gain_mm"] for r in rows])), 1),
            "target_hit_10cm_pct": round(100.0 * float(np.mean([r["hit10cm"] for r in rows])), 1),
            "mean_min_dist_to_clicked_mm": round(float(np.mean([r["min_dist_mm"] for r in rows])), 1),
        }
        for m_name, rows in hot3d_stats.items()
    }

    torch.save({
        "key": spec["key"],
        "title": spec["title"],
        "step": ckpt_step,
        "metrics": ds_results,
        "vis_verts": vis_verts,
    }, out_pkl_path)
    print(f"[GPU {gpu_id}] Finished {spec['title']} in {time.time() - t0:.1f}s -> {out_pkl_path.name}", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_new50k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "pilot_step2a_warm380k_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder)
    endec_cpu.eval()

    print("[1/4] Loading multi-dataset benchmark clips (H2O zero-shot, OakInk2Clip, TACO, HOT3D/test) ...", flush=True)
    h2o_cases = load_h2o_benchmark(cfg, endec_cpu)
    oak_cases = load_ego_source_benchmark(cfg, "text120_ego_oakink2clip", "OakInk2Clip", endec_cpu)
    taco_cases = load_ego_source_benchmark(cfg, "text120_ego_taco", "TACO", endec_cpu)
    hot3d_cases = extract_hot3d_test_cases(cfg, max_cases=10)

    plain_datasets = [
        ("h2o", "Zero-Shot Unseen H2O", h2o_cases),
        ("oakink2clip", "OakInk2Clip Manipulation", oak_cases),
        ("taco", "TACO Tool-Object Interaction", taco_cases),
    ]

    print("[2/4] Encoding all prompts once with local T5-3B ...", flush=True)
    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    all_texts: list[str] = []
    interleaved_texts: list[str] = []
    for _, _, clist in plain_datasets:
        for c in clist:
            all_texts.extend([c["text_a"], c["text_b"]])
    for hc in hot3d_cases:
        hw = hc["hand_word"]
        p_plain = f"The {hw} reaches for and manipulates the target object."
        p_inter = f"The {hw} reaches for and manipulates <TGT> object A </TGT>."
        all_texts.extend([p_plain, p_inter])
        interleaved_texts.append(p_inter)

    uniq_texts = list(dict.fromkeys(all_texts))
    embs = pcache.encode_prompts(uniq_texts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
    span_map = {}
    for pt in set(interleaved_texts):
        span_map[pt] = pcache.build_span_mask([pt], num_slots=1)[0].cpu()
    pcache.unload()

    model_specs = [
        {
            "key": "orig_380k",
            "title": "Orig v1 (380k)",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": "/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt",
            "interleaved": False,
        },
        {
            "key": "exp1b_warm10k",
            "title": "Exp 1-B: Warm380k+Fix (10k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "pilot_clean_text_bugfix_warm380k_seed42" / "final_weights_only.ckpt"),
            "interleaved": False,
        },
        {
            "key": "exp2a_scratch20k",
            "title": "Exp 2-A: RouteA Scratch (20k)",
            "exp": "pilot_step2a_sinkfree_interleaved",
            "ckpt": str(MIRROR_ROOT / "pilot_step2a_sinkfree_interleaved_seed42" / "final_weights_only.ckpt"),
            "interleaved": True,
        },
        {
            "key": "new_warm380k_routea_50k",
            "title": "NEW: Warm380k+RouteA+NoWrist (50k)",
            "exp": "pilot_step2a_warm380k_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_warm380k_puregen_nowrist_50k_seed42" / "final_weights_only.ckpt"),
            "interleaved": True,
        },
    ]

    print("[3/4] Running 4 models in parallel across GPUs 0..3 ...", flush=True)
    procs = []
    out_files = []
    for g_i, spec in enumerate(model_specs):
        out_f = tmp_dir / f"res_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(
            target=worker_eval_model,
            args=(g_i, spec, plain_datasets, hot3d_cases, embed_map, span_map, out_f),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker process failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary = {
        "models": {item["key"]: {"title": item["title"], "step": item["step"], "metrics": item["metrics"]} for item in loaded}
    }
    json_out = ARTIFACT_DIR / "eval_new_warm380k_routea_50k_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[METRICS SAVED] {json_out}", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    print("[4/4] Rendering clean 16:9 widescreen videos (with_mano0 & no_mano0) ...", flush=True)
    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [m["title"] for m in model_specs]

    for ds_k, ds_label, clist in plain_datasets:
        for m_name, m_banner in (("with_mano0", "Normal Demo Mode: Frame-0 Hand Given"), ("no_mano0", "Pure Scene+Text Mode: No Frame-0 Hand")):
            ds_frames: list[np.ndarray] = []
            for c_i in range(2):
                c = clist[c_i]
                bg = c["sample"]["first_img"].numpy()
                K_np = c["sample"]["K_fullimg"].numpy()
                if K_np.ndim == 3:
                    K_np = K_np[0]
                top_panels = []
                bot_panels = []
                for item in loaded:
                    va, vb = item["vis_verts"][ds_k][m_name][c_i]
                    top_panels.append(render_clean_16x9_overlay(va, bg, K_np, endec_gpu, glctx, r_dev))
                    bot_panels.append(render_clean_16x9_overlay(vb, bg, K_np, endec_gpu, glctx, r_dev))
                clip_frames = assemble_clean_switch_video(
                    top_row_panels=top_panels,
                    bot_row_panels=bot_panels,
                    col_titles=col_titles,
                    prompt_top=c["text_a"],
                    prompt_bot=c["text_b"],
                    dataset_banner=f"{ds_label} - {c['name']} ({m_banner})",
                )
                ds_frames.extend(clip_frames)
                if c_i == 0:
                    save_keyframe_strip(
                        clip_frames,
                        ARTIFACT_DIR / f"new50k_strip_{ds_k}_{m_name}.png",
                        indices=(12, 48, 84, 114),
                    )
            out_mp4 = OUT_VIDEO_DIR / f"new50k_{ds_k}_{m_name}.mp4"
            write_h264_mp4(out_mp4, ds_frames, fps=24.0)
            shutil.copy2(out_mp4, ARTIFACT_DIR / out_mp4.name)
            print(f"[SAVED VIDEO] {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
