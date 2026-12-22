#!/usr/bin/env python3
"""Comprehensive 40k Evaluation Suite for Generation-3 Scene-Centric Ablation (v3a & v3b vs NEW+ 150k & FullBig 380k).

Runs in parallel across 4 GPUs (each GPU loads 1 model once):
  GPU 0: FullBig Scratch+Fix (380k FINAL)
  GPU 1: NEW+ Warm+RouteA (150k = 50k + 100k milestone)
  GPU 2: Scene v3a: 224 + No XYZ LayerNorm (Scratch 40k)
  GPU 3: Scene v3b: v3a + 3D Contact Heatmap + Dynamic Verb Losses (Scratch 40k)

Evaluates 3 suites + v3b Contact Heatmap visualization:
  1. Fixed-120f 4-Dataset Generalization & ARCTIC Single-Hand Test (H2O, ARCTIC/test, OakInk2/val, HOT3D/test)
  2. Controlled 4-Verb Same-Object Action Following (Lift vs Slide vs Pour vs Twist)
  3. Interleaved Visual+3D Prompt (<TGT> Point & BBox) vs Pure Text Grounding
  4. v3b Predicted 3D Contact Affordance Heatmap Inspection
"""
from __future__ import annotations

import copy
import gc
import json
import os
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


def worker_gpu_group(
    gpu_id: int,
    specs: list[dict[str, Any]],
    fixed_pairs: list[dict[str, Any]],
    verb_scenes: list[dict[str, Any]],
    vp_cases: list[dict[str, Any]],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    out_files: list[Path],
):
    for spec, out_f in zip(specs, out_files):
        worker_all_suites(
            gpu_id, spec, fixed_pairs, verb_scenes, vp_cases, embed_map, span_map, out_f
        )
        torch.cuda.empty_cache()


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

    # Optional hook to capture v3b predicted 3D contact heatmaps on first denoising call
    captured_heatmaps: dict[str, Any] = {}
    last_hm_prob: list[torch.Tensor] = []
    denoiser = getattr(model.pipeline, "denoiser", None)
    inject_scale_val = None
    if denoiser is not None and getattr(denoiser, "scene_contact_heatmap_enabled", False) and denoiser.scene_contact_head is not None:
        if hasattr(denoiser, "scene_contact_inject_scale"):
            inject_scale_val = float(denoiser.scene_contact_inject_scale.detach().float().cpu().item())

        def _hm_hook(_mod, _inp, out_logits):
            # out_logits: (B_cfg, N_spatial, 2); index 0 is cond branch
            if not last_hm_prob:
                last_hm_prob.append(torch.sigmoid(out_logits[0].detach().float()).cpu())

        denoiser.scene_contact_head.register_forward_hook(_hm_hook)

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
            if m_name == "no_mano0" and last_hm_prob and pid in {"h2o_310_fixed120", "arctic_notebook_fixed120", "hot3d_desk_fixed120"}:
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
            if m_name == "no_mano0" and last_hm_prob and pid in {"h2o_310_fixed120", "arctic_notebook_fixed120", "hot3d_desk_fixed120"}:
                captured_heatmaps[f"{pid}__B"] = {
                    "prob": last_hm_prob[0],
                    "spatial_sz": sc_cache_1[uid][2],
                    "prompt": pair["text_b"],
                }
            s1_metrics[pid][m_name] = summarize_motion_pair(oa, ob)
            s1_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])
    print(f"[GPU {gpu_id}] Suite 1 (4-dataset fixed120) done at +{time.time() - t0:.1f}s", flush=True)

    # ---- Suite 2: Controlled 4-Verb Same-Object Action Following ----
    sc_cache_2: dict[int, tuple[Any, ...]] = {}
    s2_metrics: dict[str, Any] = {}
    s2_verts: dict[str, dict[str, list[torch.Tensor]]] = {}
    # Target 3D points for checking mid-air pinch vs real 3D contact on Verb scenes!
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
    print(f"[GPU {gpu_id}] Suite 2 (4-verb following) done at +{time.time() - t0:.1f}s", flush=True)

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
                    s3_metrics[cid][mode_key][m_name] = md
                    s3_verts[cid][mode_key][m_name] = (oa["verts_c0"], ob["verts_c0"])
        print(f"[GPU {gpu_id}] Suite 3 (Visual+3D prompt) done at +{time.time() - t0:.1f}s", flush=True)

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
    print(f"[GPU {gpu_id}] ALL SUITES FINISHED for {spec['title']} (step={ckpt_step}) in {time.time() - t0:.1f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def render_v3b_contact_heatmap_panel(
    captured_heatmaps: dict[str, Any],
    fixed_pairs: list[dict[str, Any]],
    vp_cases: list[dict[str, Any]],
    out_png: Path,
):
    if not captured_heatmaps:
        return
    bg_by_key: dict[str, np.ndarray] = {}
    for p in fixed_pairs:
        bg_by_key[p["pair_id"]] = p["sample"]["first_img"].numpy()
    for c in vp_cases:
        if c["case_id"] == "oakink2_pure_visual_target_switch":
            bg_by_key["oakink2_deictic_point"] = c["sample"]["first_img"].numpy()

    rows_img = []
    for base_key in ("h2o_310_fixed120", "arctic_notebook_fixed120", "hot3d_desk_fixed120", "oakink2_deictic_point"):
        ka, kb = f"{base_key}__A", f"{base_key}__B"
        if ka not in captured_heatmaps or kb not in captured_heatmaps or base_key not in bg_by_key:
            continue
        bg = cv2.resize(bg_by_key[base_key], (384, 256), interpolation=cv2.INTER_AREA)
        panels = []
        for k_tag, info in (("Prompt A", captured_heatmaps[ka]), ("Prompt B", captured_heatmaps[kb])):
            prob = info["prob"].numpy()  # (N_spatial, 2) [Left, Right]
            sz = info["spatial_sz"]
            if sz is not None:
                hp, wp = int(sz[0]), int(sz[1])
            else:
                hp = int(round(np.sqrt(prob.shape[0])))
                wp = prob.shape[0] // hp
            if hp * wp != prob.shape[0]:
                continue
            p_l = cv2.resize(prob[:, 0].reshape(hp, wp), (384, 256), interpolation=cv2.INTER_CUBIC)
            p_r = cv2.resize(prob[:, 1].reshape(hp, wp), (384, 256), interpolation=cv2.INTER_CUBIC)
            max_l, max_r = float(p_l.max()), float(p_r.max())
            # Normalize per hand channel for clear visual inspection while printing true peak probability!
            n_l = np.clip(p_l / max(max_l, 1e-4), 0.0, 1.0)
            n_r = np.clip(p_r / max(max_r, 1e-4), 0.0, 1.0)
            # Color code: Left Hand contact = Cyan/Blue, Right Hand contact = Orange/Red
            over = bg.astype(np.float32) * 0.55
            over[..., 0] += n_r * 220.0 + n_l * 30.0
            over[..., 1] += n_r * 90.0 + n_l * 190.0
            over[..., 2] += n_l * 240.0 + n_r * 20.0
            over = np.clip(over, 0, 255).astype(np.uint8)
            banner = np.full((48, 384, 3), 24, dtype=np.uint8)
            cv2.putText(
                banner, f"{base_key} ({k_tag}) | max P(L)={max_l:.2f}, P(R)={max_r:.2f}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1, cv2.LINE_AA,
            )
            cv2.putText(
                banner, info["prompt"][:64],
                (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 225, 185), 1, cv2.LINE_AA,
            )
            panels.append(np.concatenate([banner, over], axis=0))
        if len(panels) == 2:
            rows_img.append(np.concatenate(panels, axis=1))
    if rows_img:
        canvas = np.concatenate(rows_img, axis=0)
        cv2.imwrite(str(out_png), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"[SAVED HEATMAP] {out_png}", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3_40k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    print("[1/4] Loading benchmarks across Suite 1 (4-dataset), Suite 2 (4-verb), Suite 3 (Visual+3D prompt) ...", flush=True)
    fixed_pairs = load_non_taco_120_benchmarks(cfg)
    verb_scenes = load_verb_benchmarks(cfg)
    vp_cases_all = load_visprompt_benchmarks(cfg)
    # Keep the 2 highest-signal visual prompt cases so Suite 3 runs super fast while testing pure deictic target switch + cap twist
    vp_cases = [c for c in vp_cases_all if c["case_id"] in {"oakink2_pure_visual_target_switch", "h2o_milk_slide_and_cap_twist"}]

    print("[2/4] Encoding all unique prompts & referent span masks once with local T5-3B on CPU (0 GPU VRAM) ...", flush=True)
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

    model_specs = [
        {
            "key": "fullbig_scratch_380k",
            "title": "Col 1: FullBig Scratch+Fix (380k)",
            "short_title": "FullBig Scratch (380k)",
            "exp": "full_big_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "full_big_text_bugfix_seed42" / "final_weights_only.ckpt"),
            "run_visprompt": False,
        },
        {
            "key": "new_cont_full16_150k",
            "title": "Col 2: NEW+ Warm+RouteA (150k)",
            "short_title": "NEW+ Warm+RouteA (150k)",
            "exp": "step2a_full_big_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
            "run_visprompt": True,
        },
        {
            "key": "scene_v3a_40k",
            "title": "Col 3: v3a 224+NoLN (Scratch 40k)",
            "short_title": "v3a: 224+NoLN (Scratch 40k)",
            "exp": "pilot_scene_v3a_hi224_noln",
            "ckpt": str(MIRROR_ROOT / "pilot_scene_v3a_hi224_noln_scratch100k_seed42" / "milestones" / "step00040000_weights_only.ckpt"),
            "run_visprompt": True,
        },
        {
            "key": "scene_v3b_40k",
            "title": "Col 4: v3b +Heatmap+DynVerb (40k)",
            "short_title": "v3b: +Heatmap+DynVerb (40k)",
            "exp": "pilot_scene_v3b_hi224_noln_heatmap_dyn",
            "ckpt": str(MIRROR_ROOT / "pilot_scene_v3b_hi224_noln_heatmap_dyn_scratch100k_seed42" / "milestones" / "step00040000_weights_only.ckpt"),
            "run_visprompt": True,
        },
    ]

    print("[3/4] Running remaining models across roomy GPUs 1, 2, 3 (reusing cached .pt files) ...", flush=True)
    out_files = []
    pending_indices = []
    for idx, spec in enumerate(model_specs):
        out_f = tmp_dir / f"v3eval_{spec['key']}.pt"
        out_files.append(out_f)
        if out_f.is_file() and out_f.stat().st_size > 100_000:
            print(f"  [CACHE HIT] {spec['title']} -> {out_f.name} ({out_f.stat().st_size / 1e6:.1f} MB)", flush=True)
        else:
            pending_indices.append(idx)

    roomy_gpus = [3, 2, 1]
    procs = []
    for rank, idx in enumerate(pending_indices):
        g_id = roomy_gpus[rank % len(roomy_gpus)]
        p = mp.Process(
            target=worker_gpu_group,
            args=(g_id, [model_specs[idx]], fixed_pairs, verb_scenes, vp_cases, embed_map, span_map, [out_files[idx]]),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    by_key = {item["key"]: item for item in loaded}

    summary = {
        "models": {
            item["key"]: {
                "title": item["title"],
                "step": item["step"],
                "inject_scale": item["inject_scale"],
                "suite1_fixed120_4datasets": item["s1_metrics"],
                "suite2_4verbs": item["s2_metrics"],
                "suite3_visual_prompt": item["s3_metrics"],
            }
            for item in loaded
        }
    }
    json_out = OUT_VIDEO_DIR / "v3_40k_ablation_full_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED SUMMARY] {json_out}", flush=True)

    # Render v3b contact heatmap diagnostic image
    render_v3b_contact_heatmap_panel(
        by_key["scene_v3b_40k"]["captured_heatmaps"],
        fixed_pairs,
        vp_cases,
        OUT_VIDEO_DIR / "v3b_40k_predicted_contact_heatmaps.png",
    )

    print("[4/4] Rendering H.264 comparison videos & keyframe strips on cuda:3 ...", flush=True)
    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:3")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)

    # ---- Render Suite 1: 4-Dataset 4-Model Videos ----
    col_titles_s1 = [m["title"] for m in model_specs]
    for ds_name in ("h2o", "arctic_test", "oakink2_val", "hot3d_test"):
        ds_pairs = [p for p in fixed_pairs if p["dataset"] == ds_name]
        out_w, out_h = ds_pairs[0]["render_wh"]
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            all_frames = []
            for p_i, pair in enumerate(ds_pairs):
                pid = pair["pair_id"]
                bg = pair["sample"]["first_img"].numpy()
                K_np = pair["sample"]["K_fullimg"].numpy()
                if K_np.ndim == 3:
                    K_np = K_np[0]
                top_p, bot_p = [], []
                for item in loaded:
                    va, vb = item["s1_verts"][pid][m_name]
                    top_p.append(render_clean_16x9_overlay(va, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                    bot_p.append(render_clean_16x9_overlay(vb, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                cframes = assemble_clean_switch_video(
                    top_row_panels=top_p,
                    bot_row_panels=bot_p,
                    col_titles=col_titles_s1,
                    prompt_top=pair["text_a"],
                    prompt_bot=pair["text_b"],
                    dataset_banner=f"{pair['banner']} [{m_lbl}]",
                )
                all_frames.extend(cframes)
                if p_i == 0:
                    strip_p = OUT_VIDEO_DIR / f"v3_40k_fixed120_strip_{ds_name}_{m_name}.png"
                    save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
            mp4_p = OUT_VIDEO_DIR / f"v3_40k_fixed120_{ds_name}_{m_name}.mp4"
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            print(f"[SAVED S1] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)

    # ---- Render Suite 2: 4-Verb Same-Object Videos (v3a vs v3b, and NEW+ 150k vs v3b) ----
    verb_comparisons = [
        ("v3a_vs_v3b", by_key["scene_v3a_40k"], by_key["scene_v3b_40k"]),
        ("new150k_vs_v3b", by_key["new_cont_full16_150k"], by_key["scene_v3b_40k"]),
    ]
    for cmp_tag, top_item, bot_item in verb_comparisons:
        for sc in verb_scenes:
            sid = sc["scene_id"]
            if cmp_tag == "new150k_vs_v3b" and sid == "oakink2_bowl_4verbs":
                continue
            out_w, out_h = sc["render_wh"]
            bg = sc["sample"]["first_img"].numpy()
            K_np = sc["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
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
                    prompt_top=f"Top Row: {top_item['short_title']}  |  [Lift Up | Slide | Tilt/Pour | Twist]",
                    prompt_bot=f"Bot Row: {bot_item['short_title']}  |  [Lift Up | Slide | Tilt/Pour | Twist]",
                    dataset_banner=f"{sc['banner']} [{m_lbl}]",
                )
                strip_p = OUT_VIDEO_DIR / f"v3_40k_verb4_strip_{cmp_tag}_{sid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
                mp4_p = OUT_VIDEO_DIR / f"v3_40k_verb4_{cmp_tag}_{sid}_{m_name}.mp4"
                write_h264_mp4(mp4_p, cframes, fps=24.0)
                print(f"[SAVED S2] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)

    # ---- Render Suite 3: Visual+3D Prompt 4-Column Videos for v3a (40k) and v3b (40k) ----
    vp_modes = [
        ("pure_text", "Col 1: Pure Text (No Point/Box)"),
        ("aligned_point", "Col 2: Noun + 2D Point Click"),
        ("deictic_point", "Col 3: Deictic 'object A' + Point"),
        ("deictic_box", "Col 4: Deictic 'object A' + BBox"),
    ]
    vp_col_titles = [t for _, t in vp_modes]
    for m_tag, m_item in (("v3a", by_key["scene_v3a_40k"]), ("v3b", by_key["scene_v3b_40k"])):
        for case in vp_cases:
            cid = case["case_id"]
            out_w, out_h = case["render_wh"]
            raw_bg = case["sample"]["first_img"].numpy()
            K_np = case["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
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
                    col_titles=vp_col_titles,
                    prompt_top=f"[{m_item['short_title']}] Top: {case['pure_a']}  (Cols 3&4: '{case['deictic_a']}')",
                    prompt_bot=f"[{m_item['short_title']}] Bot: {case['pure_b']}  (Cols 3&4: '{case['deictic_b']}')",
                    dataset_banner=f"{case['banner']} [{m_lbl}]",
                )
                strip_p = OUT_VIDEO_DIR / f"v3_40k_visprompt_strip_{m_tag}_{cid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
                mp4_p = OUT_VIDEO_DIR / f"v3_40k_visprompt_{m_tag}_{cid}_{m_name}.mp4"
                write_h264_mp4(mp4_p, cframes, fps=24.0)
                print(f"[SAVED S3] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
