#!/usr/bin/env python3
"""Comprehensive 30k Early-Comparison Suite for Scene-Centric v3d (Fix 1: Ungated 1.0 CA) & v3e (Fix 1 + Fix 3: +3D Contact Anchor)
against v3c (50k) and NEW+ (150k).

1. Archives slim `step00030000_weights_only.ckpt` for v3d and v3e if not yet archived.
2. Reuses cached NEW+ (150k) and v3c (50k) rollouts, running v3d (30k) on GPU 0 and v3e (30k) on GPU 1 in parallel.
3. Renders Suite 1 (4-dataset fixed-120f), Suite 2 (4-verb kinematics), Suite 3 (Visual+3D <TGT> prompt, including
   direct 4-model side-by-side deictic <TGT> comparison!), and 3-model 3D Contact Heatmap comparison across GPUs 0..3.
"""
from __future__ import annotations

import gc
import json
import os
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

from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from script.eval_fixed120_multidataset_notaco import (
    load_non_taco_120_benchmarks,
    summarize_motion_pair,
)
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    load_eval_model,
    parse_args,
    run_generation_rollout,
)
from script.eval_pure_verb_following_150k import (
    VERB_COL_TITLES,
    analyze_4verbs_kinematics,
    load_verb_benchmarks,
)
from script.eval_visual_prompt_vs_pure_text_150k import (
    build_benchmarks as load_visprompt_benchmarks,
    draw_subtle_prompt_cue,
    lookup_3d_point_from_uv,
    min_hand_dist_to_3d_mm,
    rollout_with_visual_prompt,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")
OUTPUTS_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs")


def ensure_slim_30k_milestone(run_name: str) -> Path:
    mdir = MIRROR_ROOT / run_name / "milestones"
    mdir.mkdir(parents=True, exist_ok=True)
    slim_p = mdir / "step00030000_weights_only.ckpt"
    if slim_p.is_file() and slim_p.stat().st_size > 1_500_000_000:
        print(f"  [MILESTONE READY] {slim_p}", flush=True)
        return slim_p
    rec_cands = sorted((OUTPUTS_ROOT / run_name).rglob("recovery/step00030000.ckpt"))
    if not rec_cands:
        fallback_25k = mdir / "step00025000_weights_only.ckpt"
        if fallback_25k.is_file():
            print(f"  [FALLBACK 25k] {fallback_25k}", flush=True)
            return fallback_25k
        raise FileNotFoundError(f"Neither 30k recovery nor 25k milestone found for {run_name}")
    src = rec_cands[-1]
    print(f"  [ARCHIVING SLIM 30k] {src} -> {slim_p} ...", flush=True)
    raw = torch.load(src, map_location="cpu", weights_only=False)
    slim = {
        "state_dict": raw["state_dict"],
        "global_step": int(raw.get("global_step", 30000)),
        "epoch": int(raw.get("epoch", 0)),
    }
    if "genhand_meta" in raw:
        slim["genhand_meta"] = raw["genhand_meta"]
    tmp = slim_p.with_suffix(".tmp")
    torch.save(slim, tmp)
    tmp.replace(slim_p)
    del raw, slim
    gc.collect()
    print(f"  [ARCHIVED] {slim_p} ({slim_p.stat().st_size / 1e9:.2f} GB)", flush=True)
    return slim_p


def worker_all_suites(
    gpu_id: int,
    spec: dict[str, Any],
    fixed_pairs: list[dict[str, Any]],
    verb_scenes: list[dict[str, Any]],
    vp_cases: list[dict[str, Any]],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    out_f: Path,
):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    print(f"[GPU {gpu_id}] Loading {spec['title']} from {spec['ckpt']} ...", flush=True)
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=30, cfg_scale=3.0)

    captured_heatmaps: dict[str, Any] = {}
    last_hm_prob: list[torch.Tensor] = []
    diff_mod = getattr(model.pipeline, "diffusion", None)
    denoiser = getattr(diff_mod, "denoiser", None) if diff_mod is not None else getattr(model.pipeline, "denoiser", None)
    inject_scale_val = None
    if denoiser is not None and getattr(denoiser, "scene_contact_heatmap_enabled", False) and denoiser.scene_contact_head is not None:
        if hasattr(denoiser, "scene_contact_inject_scale") and denoiser.scene_contact_inject_scale is not None:
            inject_scale_val = float(denoiser.scene_contact_inject_scale.detach().float().cpu().item())

        def _hm_hook(_mod, _inp, out_logits):
            if not last_hm_prob:
                last_hm_prob.append(torch.sigmoid(out_logits[0].detach().float()).cpu())

        denoiser.scene_contact_head.register_forward_hook(_hm_hook)
        print(f"[GPU {gpu_id}] Hooked scene_contact_head (inject_scale={inject_scale_val})", flush=True)

    hm_pair_targets = {
        "h2o_310_fixed120",
        "h2o_174_fixed120",
        "arctic_laptop_fixed120",
        "arctic_notebook_fixed120",
    }

    # ---- Suite 1: Fixed-120f 4-Dataset Generalization ----
    sc_cache_1: dict[int, tuple[Any, ...]] = {}
    s1_metrics: dict[str, Any] = {}
    s1_verts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for p_i, pair in enumerate(fixed_pairs):
        pid = pair["pair_id"]
        s1_metrics[pid] = {"orig_gt_len": pair["sample"]["orig_gt_length"]}
        s1_verts[pid] = {}
        ea, eb = embed_map[pair["text_a"]], embed_map[pair["text_b"]]
        seed_val = 55000 + (p_i + 1) * 41
        uid = 100 + p_i
        for m_name, drop_m0 in (("no_mano0", True), ("with_mano0", False)):
            last_hm_prob.clear()
            oa = run_generation_rollout(
                model, pair["sample"], ea, pair["text_a"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_1, sample_uid=uid,
            )
            if m_name == "no_mano0" and last_hm_prob and pid in hm_pair_targets:
                captured_heatmaps[f"{pid}__A"] = {
                    "prob": last_hm_prob[0],
                    "spatial_sz": sc_cache_1[uid][2],
                    "prompt": pair["text_a"],
                }
            last_hm_prob.clear()
            ob = run_generation_rollout(
                model, pair["sample"], eb, pair["text_b"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_1, sample_uid=uid,
            )
            if m_name == "no_mano0" and last_hm_prob and pid in hm_pair_targets:
                captured_heatmaps[f"{pid}__B"] = {
                    "prob": last_hm_prob[0],
                    "spatial_sz": sc_cache_1[uid][2],
                    "prompt": pair["text_b"],
                }
            s1_metrics[pid][m_name] = summarize_motion_pair(oa, ob)
            s1_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])
    print(f"[GPU {gpu_id}] Suite 1 done at +{time.time() - t0:.1f}s", flush=True)

    # ---- Suite 2: Controlled 4-Verb Same-Object Action Following ----
    sc_cache_2: dict[int, tuple[Any, ...]] = {}
    s2_metrics: dict[str, Any] = {}
    s2_verts: dict[str, dict[str, list[torch.Tensor]]] = {}
    verb_target_uvs = {
        "hot3d_mug_4verbs": (0.85, 0.91),
        "h2o_milk_4verbs": (0.50, 0.41),
        "oakink2_bowl_4verbs": (0.50, 0.48),
    }
    for s_i, sc in enumerate(verb_scenes):
        sid = sc["scene_id"]
        s2_metrics[sid] = {}
        s2_verts[sid] = {}
        seed_val = 77000 + (s_i + 1) * 53
        uid = 200 + s_i
        p3d_obj = lookup_3d_point_from_uv(sc["sample"], verb_target_uvs[sid])
        for m_name, drop_m0 in (("no_mano0", True), ("with_mano0", False)):
            outs = []
            for v_txt in sc["verbs"]:
                out = run_generation_rollout(
                    model, sc["sample"], embed_map[v_txt], v_txt, None, None, None,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_2, sample_uid=uid,
                )
                outs.append(out)
            kin = analyze_4verbs_kinematics(outs, hand_idx=1)
            for vk, out in zip(("lift_up", "slide_table", "tilt_pour", "twist_cap"), outs):
                kin["per_verb"][vk]["min_fingertip_dist_to_obj_mm"] = min_hand_dist_to_3d_mm(out["verts_c0"], 1, p3d_obj)
            s2_metrics[sid][m_name] = kin
            s2_verts[sid][m_name] = [o["verts_c0"] for o in outs]
    print(f"[GPU {gpu_id}] Suite 2 done at +{time.time() - t0:.1f}s", flush=True)

    # ---- Suite 3: Interleaved Visual+3D Prompt (<TGT> Point & BBox) ----
    s3_metrics: dict[str, Any] = {}
    s3_verts: dict[str, dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
    if spec.get("run_visprompt", False):
        sc_cache_3: dict[int, tuple[Any, ...]] = {}
        for c_i, case in enumerate(vp_cases):
            cid = case["case_id"]
            s3_metrics[cid] = {}
            s3_verts[cid] = {}
            seed_val = 88000 + (c_i + 1) * 43
            uid = 300 + c_i
            p3d_a = lookup_3d_point_from_uv(case["sample"], case["uv_a"])
            p3d_b = lookup_3d_point_from_uv(case["sample"], case["uv_b"])

            for mode_key in ("pure_text", "aligned_point", "deictic_point", "deictic_box"):
                s3_metrics[cid][mode_key] = {}
                s3_verts[cid][mode_key] = {}
                if mode_key == "pure_text":
                    txt_a, txt_b = case["pure_a"], case["pure_b"]
                    uv_a = uv_b = bbox_a = bbox_b = span_a = span_b = None
                elif mode_key == "aligned_point":
                    txt_a, txt_b = case["aligned_a"], case["aligned_b"]
                    uv_a, uv_b = case["uv_a"], case["uv_b"]
                    bbox_a = bbox_b = None
                    span_a, span_b = span_map[txt_a], span_map[txt_b]
                elif mode_key == "deictic_point":
                    txt_a, txt_b = case["deictic_a"], case["deictic_b"]
                    uv_a, uv_b = case["uv_a"], case["uv_b"]
                    bbox_a = bbox_b = None
                    span_a, span_b = span_map[txt_a], span_map[txt_b]
                else:
                    txt_a, txt_b = case["deictic_a"], case["deictic_b"]
                    uv_a, uv_b = case["uv_a"], case["uv_b"]
                    bbox_a, bbox_b = case["bbox_a"], case["bbox_b"]
                    span_a, span_b = span_map[txt_a], span_map[txt_b]

                for m_name, drop_m0 in (("no_mano0", True), ("with_mano0", False)):
                    last_hm_prob.clear()
                    oa = rollout_with_visual_prompt(
                        model, case["sample"], embed_map[txt_a], txt_a,
                        uv=uv_a, bbox=bbox_a, span_mask=span_a,
                        seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_3, sample_uid=uid,
                    )
                    if m_name == "no_mano0" and mode_key == "deictic_point" and last_hm_prob and cid == "oakink2_pure_visual_target_switch":
                        captured_heatmaps["oakink2_deictic_point__A"] = {
                            "prob": last_hm_prob[0],
                            "spatial_sz": sc_cache_3[uid][2],
                            "prompt": f"{txt_a} @ uv={uv_a}",
                        }
                    last_hm_prob.clear()
                    ob = rollout_with_visual_prompt(
                        model, case["sample"], embed_map[txt_b], txt_b,
                        uv=uv_b, bbox=bbox_b, span_mask=span_b,
                        seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_3, sample_uid=uid,
                    )
                    if m_name == "no_mano0" and mode_key == "deictic_point" and last_hm_prob and cid == "oakink2_pure_visual_target_switch":
                        captured_heatmaps["oakink2_deictic_point__B"] = {
                            "prob": last_hm_prob[0],
                            "spatial_sz": sc_cache_3[uid][2],
                            "prompt": f"{txt_b} @ uv={uv_b}",
                        }
                    md = summarize_motion_pair(oa, ob)
                    md["min_fingertip_dist_to_targetA_mm"] = min_hand_dist_to_3d_mm(oa["verts_c0"], case["hand_a"], p3d_a)
                    md["min_fingertip_dist_to_targetB_mm"] = min_hand_dist_to_3d_mm(ob["verts_c0"], case["hand_b"], p3d_b)
                    md["end_wrist_A_m"] = [round(float(x), 3) for x in oa["j3d_c0"][-1, case["hand_a"], 0].tolist()]
                    md["end_wrist_B_m"] = [round(float(x), 3) for x in ob["j3d_c0"][-1, case["hand_b"], 0].tolist()]
                    md["mid_wrist_A_m"] = [round(float(x), 3) for x in oa["j3d_c0"][60, case["hand_a"], 0].tolist()]
                    md["mid_wrist_B_m"] = [round(float(x), 3) for x in ob["j3d_c0"][60, case["hand_b"], 0].tolist()]
                    s3_metrics[cid][mode_key][m_name] = md
                    s3_verts[cid][mode_key][m_name] = (oa["verts_c0"], ob["verts_c0"])
        print(f"[GPU {gpu_id}] Suite 3 done at +{time.time() - t0:.1f}s", flush=True)

    torch.save(
        {
            "key": spec["key"],
            "title": spec["title"],
            "short_title": spec["short_title"],
            "step": ckpt_step,
            "inject_scale": inject_scale_val,
            "s1_metrics": s1_metrics,
            "s1_verts": s1_verts,
            "s2_metrics": s2_metrics,
            "s2_verts": s2_verts,
            "s3_metrics": s3_metrics,
            "s3_verts": s3_verts,
            "captured_heatmaps": captured_heatmaps,
        },
        out_f,
    )
    print(f"[GPU {gpu_id}] FINISHED {spec['title']} (step={ckpt_step}) in {time.time() - t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def render_3model_heatmaps(
    hm_v3c: dict[str, Any],
    hm_v3d: dict[str, Any],
    hm_v3e: dict[str, Any],
    fixed_pairs: list[dict[str, Any]],
    vp_cases: list[dict[str, Any]],
    out_png: Path,
):
    if not hm_v3d and not hm_v3e:
        return
    bg_by_key: dict[str, np.ndarray] = {p["pair_id"]: p["sample"]["first_img"].numpy() for p in fixed_pairs}
    for c in vp_cases:
        if c["case_id"] == "oakink2_pure_visual_target_switch":
            bg_by_key["oakink2_deictic_point"] = c["sample"]["first_img"].numpy()

    def _draw_hm(bg_small: np.ndarray, info: dict[str, Any], title_prefix: str) -> np.ndarray | None:
        prob = info["prob"].numpy()
        sz = info["spatial_sz"]
        if sz is not None:
            hp, wp = int(sz[0]) // 14, int(sz[1]) // 14
            if hp * wp != prob.shape[0]:
                hp, wp = int(sz[0]), int(sz[1])
        else:
            hp = int(round(np.sqrt(prob.shape[0])))
            wp = prob.shape[0] // hp
        if hp * wp != prob.shape[0]:
            for cand_h in range(8, 33):
                if prob.shape[0] % cand_h == 0:
                    hp, wp = cand_h, prob.shape[0] // cand_h
                    if abs(hp - 16) <= 4:
                        break
        if hp * wp != prob.shape[0]:
            return None
        p_l = cv2.resize(prob[:, 0].reshape(hp, wp), (300, 200), interpolation=cv2.INTER_CUBIC)
        p_r = cv2.resize(prob[:, 1].reshape(hp, wp), (300, 200), interpolation=cv2.INTER_CUBIC)
        max_l, max_r = float(p_l.max()), float(p_r.max())
        n_l = np.clip(p_l / max(max_l, 0.08), 0.0, 1.0)
        n_r = np.clip(p_r / max(max_r, 0.08), 0.0, 1.0)
        over = bg_small.astype(np.float32) * 0.50
        over[..., 0] += n_r * 230.0 + n_l * 25.0
        over[..., 1] += n_r * 95.0 + n_l * 200.0
        over[..., 2] += n_l * 245.0 + n_r * 20.0
        over = np.clip(over, 0, 255).astype(np.uint8)
        banner = np.full((44, 300, 3), 24, dtype=np.uint8)
        cv2.putText(
            banner, f"{title_prefix} | L={max_l:.2f} R={max_r:.2f}",
            (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (240, 244, 248), 1, cv2.LINE_AA,
        )
        cv2.putText(
            banner, info["prompt"][:50],
            (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (175, 230, 190), 1, cv2.LINE_AA,
        )
        return np.concatenate([banner, over], axis=0)

    rows = []
    for base_key in ("h2o_174_fixed120", "h2o_310_fixed120", "arctic_notebook_fixed120", "oakink2_deictic_point"):
        if base_key not in bg_by_key:
            continue
        bg_s = cv2.resize(bg_by_key[base_key], (300, 200), interpolation=cv2.INTER_AREA)
        cols = []
        for m_lbl, hm_dict in (("v3c(50k)", hm_v3c), ("v3d(30k)", hm_v3d), ("v3e(30k)", hm_v3e)):
            for ab in ("A", "B"):
                k = f"{base_key}__{ab}"
                if k in hm_dict:
                    p_im = _draw_hm(bg_s, hm_dict[k], f"{m_lbl} {base_key[:9]} {ab}")
                    if p_im is not None:
                        cols.append(p_im)
        if len(cols) == 6:
            rows.append(np.concatenate(cols, axis=1))
    if rows:
        canvas = np.concatenate(rows, axis=0)
        cv2.imwrite(str(out_png), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"[SAVED HEATMAP] {out_png}", flush=True)


def render_worker(gpu_id: int, tasks: list[dict[str, Any]]):
    import nvdiffrast.torch as dr
    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    r_dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(r_dev)
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = instantiate(cfg.model.pipeline.endecoder).eval().to(r_dev)

    loaded_cache: dict[str, Any] = {}

    def _get_item(pt_path: Path):
        k = str(pt_path)
        if k not in loaded_cache:
            loaded_cache[k] = torch.load(pt_path, map_location="cpu", weights_only=False)
        return loaded_cache[k]

    for t in tasks:
        kind = t["kind"]
        if kind == "s1":
            items = [_get_item(p) for p in t["pt_files"]]
            col_titles = t["col_titles"]
            ds_name = t["ds_name"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            ds_pairs = t["ds_pairs"]
            out_w, out_h = ds_pairs[0]["render_wh"]
            all_frames = []
            for p_i, pair in enumerate(ds_pairs):
                pid = pair["pair_id"]
                bg = pair["sample"]["first_img"].numpy()
                K_np = pair["sample"]["K_fullimg"].numpy()
                if K_np.ndim == 3:
                    K_np = K_np[0]
                top_p, bot_p = [], []
                for item in items:
                    va, vb = item["s1_verts"][pid][m_name]
                    top_p.append(render_clean_16x9_overlay(va, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                    bot_p.append(render_clean_16x9_overlay(vb, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                cframes = assemble_clean_switch_video(
                    top_row_panels=top_p,
                    bot_row_panels=bot_p,
                    col_titles=col_titles,
                    prompt_top=pair["text_a"],
                    prompt_bot=pair["text_b"],
                    dataset_banner=f"{pair['banner']} [{m_lbl}]",
                )
                all_frames.extend(cframes)
                strip_p = OUT_VIDEO_DIR / f"v3de_30k_fixed120_strip_{ds_name}_clip{p_i + 1}_{pid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
            mp4_p = OUT_VIDEO_DIR / f"v3de_30k_fixed120_{ds_name}_{m_name}.mp4"
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S1] {mp4_p.name}", flush=True)

        elif kind == "s2":
            top_item = _get_item(t["top_pt"])
            bot_item = _get_item(t["bot_pt"])
            sc = t["sc"]
            sid = sc["scene_id"]
            cmp_tag = t["cmp_tag"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            out_w, out_h = sc["render_wh"]
            bg = sc["sample"]["first_img"].numpy()
            K_np = sc["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            top_panels = [
                render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h)
                for v in top_item["s2_verts"][sid][m_name]
            ]
            bot_panels = [
                render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h)
                for v in bot_item["s2_verts"][sid][m_name]
            ]
            cframes = assemble_clean_switch_video(
                top_row_panels=top_panels,
                bot_row_panels=bot_panels,
                col_titles=VERB_COL_TITLES,
                prompt_top=f"Top Row: {t['top_label']}  |  [Lift Up | Slide | Tilt/Pour | Twist]",
                prompt_bot=f"Bot Row: {t['bot_label']}  |  [Lift Up | Slide | Tilt/Pour | Twist]",
                dataset_banner=f"{sc['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"v3de_30k_verb4_strip_{cmp_tag}_{sid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"v3de_30k_verb4_{cmp_tag}_{sid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S2] {mp4_p.name}", flush=True)

        elif kind == "s3_per_model":
            m_item = _get_item(t["pt_file"])
            m_tag = t["m_tag"]
            case = t["case"]
            cid = case["case_id"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            out_w, out_h = case["render_wh"]
            raw_bg = case["sample"]["first_img"].numpy()
            K_np = case["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            vp_modes = [
                ("pure_text", "Col 1: Pure Text (No Point/Box)"),
                ("aligned_point", "Col 2: Noun + 2D Point Click"),
                ("deictic_point", "Col 3: Deictic 'object A' + Point"),
                ("deictic_box", "Col 4: Deictic 'object A' + BBox"),
            ]
            top_p, bot_p = [], []
            for mode_key, _ in vp_modes:
                bg_a = draw_subtle_prompt_cue(raw_bg, mode_key, case["uv_a"], case["bbox_a"])
                bg_b = draw_subtle_prompt_cue(raw_bg, mode_key, case["uv_b"], case["bbox_b"])
                va, vb = m_item["s3_verts"][cid][mode_key][m_name]
                top_p.append(render_clean_16x9_overlay(va, bg_a, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                bot_p.append(render_clean_16x9_overlay(vb, bg_b, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=[x[1] for x in vp_modes],
                prompt_top=f"[{t['m_label']}] Top: {case['pure_a']}  (Cols 3&4: '{case['deictic_a']}')",
                prompt_bot=f"[{t['m_label']}] Bot: {case['pure_b']}  (Cols 3&4: '{case['deictic_b']}')",
                dataset_banner=f"{case['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"v3de_30k_visprompt_strip_{m_tag}_{cid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"v3de_30k_visprompt_{m_tag}_{cid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S3] {mp4_p.name}", flush=True)

        elif kind == "s3_4models_deictic":
            items = [_get_item(p) for p in t["pt_files"]]
            col_titles = t["col_titles"]
            case = t["case"]
            cid = case["case_id"]
            mode_key = t["mode_key"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            out_w, out_h = case["render_wh"]
            raw_bg = case["sample"]["first_img"].numpy()
            K_np = case["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            bg_a = draw_subtle_prompt_cue(raw_bg, mode_key, case["uv_a"], case["bbox_a"])
            bg_b = draw_subtle_prompt_cue(raw_bg, mode_key, case["uv_b"], case["bbox_b"])
            top_p, bot_p = [], []
            for item in items:
                va, vb = item["s3_verts"][cid][mode_key][m_name]
                top_p.append(render_clean_16x9_overlay(va, bg_a, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                bot_p.append(render_clean_16x9_overlay(vb, bg_b, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=col_titles,
                prompt_top=f"Top [Deictic Point]: '{case['deictic_a']}' @ green dot",
                prompt_bot=f"Bot [Deictic Point]: '{case['deictic_b']}' @ green dot",
                dataset_banner=f"4-Model Direct Deictic <TGT> Comparison — {case['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"v3de_30k_visprompt_4models_strip_{cid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"v3de_30k_visprompt_4models_{cid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S3-4WAY] {mp4_p.name}", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    prev_tmp = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3c_50k_tmp")
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3de_30k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print("[0/4] Ensuring slim 30k milestones for v3d and v3e ...", flush=True)
    ckpt_v3d = ensure_slim_30k_milestone("pilot_scene_v3d_hi224_noln_future_heatmap_ungated_scratch100k_seed42")
    ckpt_v3e = ensure_slim_30k_milestone("pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d_scratch100k_seed42")

    # Copy cached NEW+ 150k & v3c 50k (& v3a 100k) so only v3d 30k and v3e 30k need GPU rollout!
    for cached_name in ("v3eval_new_cont_full16_150k.pt", "v3eval_scene_v3c_50k.pt", "v3eval_scene_v3a_100k.pt"):
        src_p = prev_tmp / cached_name
        dst_p = tmp_dir / cached_name
        if src_p.is_file() and not dst_p.is_file():
            shutil.copy2(src_p, dst_p)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())

    print("[1/4] Loading benchmarks across Suite 1 (4-dataset), Suite 2 (4-verb), Suite 3 (Visual+3D prompt) ...", flush=True)
    fixed_pairs = load_non_taco_120_benchmarks(cfg)
    verb_scenes = load_verb_benchmarks(cfg)
    vp_cases = [
        c for c in load_visprompt_benchmarks(cfg)
        if c["case_id"] in {"oakink2_pure_visual_target_switch", "h2o_milk_slide_and_cap_twist"}
    ]

    model_specs = [
        {
            "key": "new_cont_full16_150k",
            "title": "Col 1: NEW+ Warm+RouteA (150k)",
            "short_title": "NEW+ Warm+RouteA (150k)",
            "exp": "step2a_full_big_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
            "run_visprompt": True,
        },
        {
            "key": "scene_v3c_50k",
            "title": "Col 2: v3c OldGate+HM (50k)",
            "short_title": "v3c: OldGate+HM (50k)",
            "exp": "pilot_scene_v3c_hi224_noln_future_heatmap",
            "ckpt": str(MIRROR_ROOT / "pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42" / "milestones" / "step00050000_weights_only.ckpt"),
            "run_visprompt": True,
        },
        {
            "key": "scene_v3d_30k",
            "title": "Col 3: v3d UngatedCA (30k)",
            "short_title": "v3d: UngatedCA (30k)",
            "exp": "pilot_scene_v3d_hi224_noln_future_heatmap_ungated",
            "ckpt": str(ckpt_v3d),
            "run_visprompt": True,
        },
        {
            "key": "scene_v3e_30k",
            "title": "Col 4: v3e +Anchor3D (30k)",
            "short_title": "v3e: +Anchor3D (30k)",
            "exp": "pilot_scene_v3e_hi224_noln_future_heatmap_ungated_anchor3d",
            "ckpt": str(ckpt_v3e),
            "run_visprompt": True,
        },
    ]

    out_files = []
    pending = []
    for spec in model_specs:
        out_f = tmp_dir / f"v3eval_{spec['key']}.pt"
        out_files.append(out_f)
        if out_f.is_file() and out_f.stat().st_size > 100_000:
            print(f"  [CACHE HIT] {spec['title']} -> {out_f.name}", flush=True)
        else:
            pending.append((spec, out_f))

    if pending:
        print("[2/4] Encoding prompts & referent span masks on CPU (0 GPU VRAM) ...", flush=True)
        pcache = PromptEncoderCache(device=torch.device("cpu"))
        all_txts: list[str] = []
        for p in fixed_pairs:
            all_txts.extend([p["text_a"], p["text_b"]])
        for sc in verb_scenes:
            all_txts.extend(sc["verbs"])
        for c in vp_cases:
            all_txts.extend([c["pure_a"], c["pure_b"], c["aligned_a"], c["aligned_b"], c["deictic_a"], c["deictic_b"]])
        uniq_texts = list(dict.fromkeys(all_txts))
        embs = pcache.encode_prompts(uniq_texts)
        embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
        span_map = {
            t: build_referent_span_mask_from_captions(
                pcache.tokenizer, [t], num_slots=1, max_text_len=77, device=torch.device("cpu")
            )[0]
            for t in uniq_texts
        }
        pcache.unload()

        print(f"[3/4] Running {len(pending)} uncached models in parallel on GPUs 0..{len(pending)-1} ...", flush=True)
        procs = []
        for g_i, (spec, out_f) in enumerate(pending):
            p = mp.Process(
                target=worker_all_suites,
                args=(g_i % 4, spec, fixed_pairs, verb_scenes, vp_cases, embed_map, span_map, out_f),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Rollout worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    by_key = {item["key"]: item for item in loaded}

    summary_models = {}
    for item in loaded:
        summary_models[item["key"]] = {
            "title": item["title"],
            "step": item["step"],
            "inject_scale": item.get("inject_scale"),
            "suite1_fixed120_4datasets": item["s1_metrics"],
            "suite2_4verbs": item["s2_metrics"],
            "suite3_visual_prompt": item["s3_metrics"],
        }
    json_out = OUT_VIDEO_DIR / "v3de_30k_ablation_full_summary.json"
    json_out.write_text(json.dumps({"models": summary_models}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED SUMMARY] {json_out}", flush=True)

    render_3model_heatmaps(
        by_key["scene_v3c_50k"].get("captured_heatmaps", {}),
        by_key["scene_v3d_30k"].get("captured_heatmaps", {}),
        by_key["scene_v3e_30k"].get("captured_heatmaps", {}),
        fixed_pairs,
        vp_cases,
        OUT_VIDEO_DIR / "v3de_30k_vs_v3c50k_contact_heatmaps.png",
    )
    del loaded, by_key
    gc.collect()

    print("[4/4] Rendering all H.264 videos & ALL-CLIP keyframe strips in parallel across 4 GPUs ...", flush=True)
    render_tasks: list[dict[str, Any]] = []
    col_titles_s1 = [m["title"] for m in model_specs]
    for ds_name in ("h2o", "arctic_test", "oakink2_val", "hot3d_test"):
        ds_pairs = [p for p in fixed_pairs if p["dataset"] == ds_name]
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            render_tasks.append({
                "kind": "s1",
                "pt_files": out_files,
                "col_titles": col_titles_s1,
                "ds_name": ds_name,
                "ds_pairs": ds_pairs,
                "m_name": m_name,
                "m_lbl": m_lbl,
            })

    pt_by_key = {spec["key"]: out_f for spec, out_f in zip(model_specs, out_files)}
    lbl_by_key = {spec["key"]: spec["short_title"] for spec in model_specs}
    for cmp_tag, k_top, k_bot in [
        ("v3c50k_vs_v3d30k", "scene_v3c_50k", "scene_v3d_30k"),
        ("v3d30k_vs_v3e30k", "scene_v3d_30k", "scene_v3e_30k"),
    ]:
        for sc in verb_scenes:
            for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
                render_tasks.append({
                    "kind": "s2",
                    "cmp_tag": cmp_tag,
                    "top_pt": pt_by_key[k_top],
                    "bot_pt": pt_by_key[k_bot],
                    "top_label": lbl_by_key[k_top],
                    "bot_label": lbl_by_key[k_bot],
                    "sc": sc,
                    "m_name": m_name,
                    "m_lbl": m_lbl,
                })

    for m_tag, m_key in (("v3d30k", "scene_v3d_30k"), ("v3e30k", "scene_v3e_30k")):
        for case in vp_cases:
            for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
                render_tasks.append({
                    "kind": "s3_per_model",
                    "m_tag": m_tag,
                    "pt_file": pt_by_key[m_key],
                    "m_label": lbl_by_key[m_key],
                    "case": case,
                    "m_name": m_name,
                    "m_lbl": m_lbl,
                })

    for case in vp_cases:
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            render_tasks.append({
                "kind": "s3_4models_deictic",
                "pt_files": out_files,
                "col_titles": col_titles_s1,
                "case": case,
                "mode_key": "deictic_point",
                "m_name": m_name,
                "m_lbl": m_lbl,
            })

    shards = [render_tasks[i::4] for i in range(4)]
    r_procs = []
    for g_i in range(4):
        if not shards[g_i]:
            continue
        p = mp.Process(target=render_worker, args=(g_i, shards[g_i]))
        p.start()
        r_procs.append(p)
    for p in r_procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Render worker failed with exitcode={p.exitcode}")
    print("[ALL V3DE 30K VIDEOS & STRIPS RENDERED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
