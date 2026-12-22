#!/usr/bin/env python3
"""Zero-Training Self-Heatmap DDIM Guidance Evaluation on v3c-Full14 (100k).

Tests what happens when v3c-Full14 (100k) actually obeys its OWN predicted 3D scene contact heatmap
during DDIM sampling (zero training, zero ground-truth target leakage):
  - Col 1: v3c 13-Src (100k, Std DDIM)        [cached]
  - Col 2: v3c-Full14 (100k, Std DDIM)        [cached]
  - Col 3: v3c-Full14 + Self-HM Guide (Mild)  [strength=0.28]
  - Col 4: v3c-Full14 + Self-HM Guide (Strong)[strength=0.52]
"""
from __future__ import annotations

import functools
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

import torch
import torch.multiprocessing as mp

from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from script.eval_fixed120_multidataset_notaco import (
    load_non_taco_120_benchmarks,
    summarize_motion_pair,
)
from script.eval_pilot_4way_comparison import (
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    load_eval_model,
    parse_args,
    run_generation_rollout,
)
from script.eval_scene_v3c_full14_ablation import render_worker as base_render_worker
from script.eval_visual_prompt_vs_pure_text_150k import (
    build_benchmarks as load_visprompt_benchmarks,
    lookup_3d_point_from_uv,
    min_hand_dist_to_3d_mm,
    rollout_with_visual_prompt,
)

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def install_self_heatmap_ddim_guidance(model, guide_strength: float, power: float = 8.0):
    """Attach zero-training self-heatmap 3D contact guidance via DDIM `denoised_fn`."""
    diff_mod = model.pipeline.diffusion
    denoiser = diff_mod.denoiser
    endecoder = model.pipeline.endecoder
    gen_diff = diff_mod.test_gen_only_diffusion

    per_hand = int(endecoder.motion_dim_per_hand)
    raw_idx = endecoder.indices_per_hand["transl_c0"]
    if torch.is_tensor(raw_idx):
        sl_l = raw_idx.detach().long().cpu()
        sl_r = sl_l + per_hand
    else:
        sl_l = raw_idx
        sl_r = slice(per_hand + sl_l.start, per_hand + sl_l.stop)
    std_flat = endecoder.std.detach().float().reshape(-1).cpu()
    std_l_cpu = std_flat[sl_l].view(1, 1, 3)
    std_r_cpu = std_flat[sl_r].view(1, 1, 3)

    state: dict[str, Any] = {"target_c0": None, "peaks": None, "step_idx": 0, "total_steps": 30, "inputs": None}

    def _denoiser_post_hook(_mod, args, kwargs, out_dict):
        # Capture ONLY the conditional pass (where has_text_sample is True) on step 0 of each rollout
        if state["target_c0"] is not None:
            return
        y = kwargs.get("y") if isinstance(kwargs, dict) else None
        if y is None and len(args) >= 3 and isinstance(args[2], dict):
            y = args[2]
        if not isinstance(y, dict):
            return
        has_txt = y.get("has_text_sample")
        if torch.is_tensor(has_txt) and not bool(has_txt.any().item()):
            return
        logits = out_dict.get("scene_contact_logits")
        pxyz = out_dict.get("scene_patch_xyz")
        pvalid = out_dict.get("scene_patch_valid")
        if logits is None or pxyz is None or pvalid is None:
            return
        with torch.no_grad():
            vf = pvalid.float().unsqueeze(-1)  # (B, N, 1)
            prob = torch.sigmoid(logits.float()) * vf  # (B, N, 2)
            peaks = prob.amax(dim=1)  # (B, 2)
            w = prob.pow(power) * vf
            w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            c_hat = torch.einsum("bnk,bnc->bkc", w_norm, pxyz.float())  # (B, 2, 3)
            state["target_c0"] = c_hat.detach()
            state["peaks"] = peaks.detach()

    denoiser.register_forward_hook(_denoiser_post_hook, with_kwargs=True)

    orig_loop = gen_diff.ddim_sample_loop_with_aux

    @functools.wraps(orig_loop)
    def _guided_ddim_loop(den_model, shape, *args, **kwargs):
        state["target_c0"] = None
        state["peaks"] = None
        state["step_idx"] = 0
        state["total_steps"] = int(gen_diff.num_timesteps)
        mkw = kwargs.get("model_kwargs") or {}
        state["inputs"] = mkw.get("inputs")

        def _self_hm_denoised_fn(x0_in: torch.Tensor, _t: Any = None) -> torch.Tensor:
            s_idx = state["step_idx"]
            n_tot = max(state["total_steps"], 1)
            state["step_idx"] = s_idx + 1
            c_hat = state["target_c0"]
            peaks = state["peaks"]
            inp = state["inputs"]
            if c_hat is None or peaks is None or inp is None:
                return x0_in
            # Guide during first 80% of DDIM steps; let final 20% free-run for crisp finger contact
            prog = float(s_idx) / float(n_tot)
            if prog >= 0.80:
                return x0_in
            step_decay = 1.0 - 0.5 * (prog / 0.80)

            with torch.no_grad():
                x0_f = x0_in.detach().float().clone()
                B, L, _ = x0_f.shape
                a_l = float(peaks[0, 0].item())
                a_r = float(peaks[0, 1].item())
                g_l = max(0.0, min(1.0, (a_l - 0.48) / 0.25))
                g_r = max(0.0, min(1.0, (a_r - 0.48) / 0.25))
                # Respect single-hand selectivity when heatmap clearly favors one hand by >0.12
                if a_r - a_l > 0.12:
                    g_l = 0.0
                elif a_l - a_r > 0.12:
                    g_r = 0.0
                if g_l <= 1e-4 and g_r <= 1e-4:
                    return x0_in

                dec = endecoder.decode(x0_f)
                pred_c0 = _get_pred_mano_params_in_first_raw_camera(inp, dec, detach_orientation=True)
                if pred_c0 is None:
                    return x0_in
                j3d = endecoder.mano_forward(**pred_c0)["joints"]  # (B, L, 2, 21, 3)
                # Pinch point: thumb tip (4), index tip (8), middle MCP (9)
                pinch = j3d[:, :, :, [4, 8, 9], :].mean(dim=-2)  # (B, L, 2, 3)

                # Smooth temporal ramp: 0 for frames 0..6 (preserves Frame-0!), smoothstep to 1.0 by frame 44
                f_idx = torch.arange(L, device=x0_f.device, dtype=torch.float32)
                u = ((f_idx - 6.0) / 38.0).clamp(0.0, 1.0)
                w_t = (u * u * (3.0 - 2.0 * u)).view(1, L, 1)

                gates = [g_l, g_r]
                slices = [sl_l, sl_r]
                stds = [std_l_cpu.to(x0_f.device), std_r_cpu.to(x0_f.device)]
                for h_i in range(2):
                    gh = gates[h_i]
                    if gh <= 1e-4:
                        continue
                    diff_m = c_hat[:, h_i : h_i + 1, :] - pinch[:, :, h_i, :]  # (B, L, 3)
                    step_m = (guide_strength * step_decay * gh) * w_t * diff_m
                    # Cap per-step shift at 18 cm for smooth DDIM trajectory evolution
                    nrm = step_m.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    step_m = step_m * (0.18 / nrm).clamp_max(1.0)
                    idx_dev = slices[h_i].to(x0_f.device) if torch.is_tensor(slices[h_i]) else slices[h_i]
                    x0_f[:, :, idx_dev] = x0_f[:, :, idx_dev] + step_m / stds[h_i]

                return x0_f.to(dtype=x0_in.dtype)

        kwargs["denoised_fn"] = _self_hm_denoised_fn
        return orig_loop(den_model, shape, *args, **kwargs)

    gen_diff.ddim_sample_loop_with_aux = _guided_ddim_loop


def worker_guided(
    gpu_id: int,
    spec: dict[str, Any],
    fixed_pairs: list[dict[str, Any]],
    vp_cases: list[dict[str, Any]],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    out_f: Path,
):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=30, cfg_scale=3.0)
    install_self_heatmap_ddim_guidance(model, guide_strength=float(spec["guide_strength"]))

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
            oa = run_generation_rollout(
                model, pair["sample"], ea, pair["text_a"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_1, sample_uid=uid,
            )
            ob = run_generation_rollout(
                model, pair["sample"], eb, pair["text_b"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_1, sample_uid=uid,
            )
            s1_metrics[pid][m_name] = summarize_motion_pair(oa, ob)
            s1_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])

    sc_cache_3: dict[int, tuple[Any, ...]] = {}
    s3_metrics: dict[str, Any] = {}
    s3_verts: dict[str, dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]] = {}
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
                oa = rollout_with_visual_prompt(
                    model, case["sample"], embed_map[txt_a], txt_a,
                    uv=uv_a, bbox=bbox_a, span_mask=span_a,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_3, sample_uid=uid,
                )
                ob = rollout_with_visual_prompt(
                    model, case["sample"], embed_map[txt_b], txt_b,
                    uv=uv_b, bbox=bbox_b, span_mask=span_b,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache_3, sample_uid=uid,
                )
                md = summarize_motion_pair(oa, ob)
                md["min_fingertip_dist_to_targetA_mm"] = min_hand_dist_to_3d_mm(oa["verts_c0"], case["hand_a"], p3d_a)
                md["min_fingertip_dist_to_targetB_mm"] = min_hand_dist_to_3d_mm(ob["verts_c0"], case["hand_b"], p3d_b)
                s3_metrics[cid][mode_key][m_name] = md
                s3_verts[cid][mode_key][m_name] = (oa["verts_c0"], ob["verts_c0"])

    torch.save(
        {
            "key": spec["key"],
            "title": spec["title"],
            "short_title": spec["short_title"],
            "step": ckpt_step,
            "s1_metrics": s1_metrics,
            "s1_verts": s1_verts,
            "s2_metrics": {},
            "s2_verts": {},
            "s3_metrics": s3_metrics,
            "s3_verts": s3_verts,
        },
        out_f,
    )
    print(f"[GPU {gpu_id}] FINISHED {spec['title']} in {time.time() - t0:.1f}s", flush=True)


def render_hmguide_worker(gpu_id: int, tasks: list[dict[str, Any]]):
    import nvdiffrast.torch as dr
    from hydra.utils import instantiate
    from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
    from script.eval_visual_prompt_vs_pure_text_150k import draw_subtle_prompt_cue
    from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    r_dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(r_dev)
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = instantiate(cfg.model.pipeline.endecoder).eval().to(r_dev)
    loaded_cache: dict[str, dict[str, Any]] = {}

    def _get_item(p: Path) -> dict[str, Any]:
        k = str(p)
        if k not in loaded_cache:
            loaded_cache[k] = torch.load(p, map_location="cpu", weights_only=False)
        return loaded_cache[k]

    for t in tasks:
        if t["kind"] == "s1":
            items = [_get_item(p) for p in t["pt_files"]]
            ds_name, m_name, m_lbl = t["ds_name"], t["m_name"], t["m_lbl"]
            out_w, out_h = t["ds_pairs"][0]["render_wh"]
            all_frames = []
            for p_i, pair in enumerate(t["ds_pairs"]):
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
                    col_titles=t["col_titles"],
                    prompt_top=pair["text_a"],
                    prompt_bot=pair["text_b"],
                    dataset_banner=f"{pair['banner']} [{m_lbl}]",
                )
                all_frames.extend(cframes)
                strip_p = OUT_VIDEO_DIR / f"full14_hmguide_fixed120_strip_{ds_name}_clip{p_i + 1}_{pid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
            mp4_p = OUT_VIDEO_DIR / f"full14_hmguide_fixed120_{ds_name}_{m_name}.mp4"
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            print(f"[GPU {gpu_id} SAVED] {mp4_p.name}", flush=True)

        elif t["kind"] == "s3_4models_deictic":
            items = [_get_item(p) for p in t["pt_files"]]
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
                col_titles=t["col_titles"],
                prompt_top=f"Top [Deictic Point]: '{case['deictic_a']}' @ green dot",
                prompt_bot=f"Bot [Deictic Point]: '{case['deictic_b']}' @ green dot",
                dataset_banner=f"Self-Heatmap DDIM Guidance — {case['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"full14_hmguide_visprompt_4models_strip_{cid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"full14_hmguide_visprompt_4models_{cid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED] {mp4_p.name}", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    prev_tmp = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3c_full14_tmp")
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_full14_hmguide_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for cached_name in ("v3eval_scene_v3c_100k.pt", "v3eval_scene_v3c_full14_100k.pt"):
        src_p = prev_tmp / cached_name
        dst_p = tmp_dir / cached_name
        if src_p.is_file() and not dst_p.is_file():
            shutil.copy2(src_p, dst_p)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    fixed_pairs = load_non_taco_120_benchmarks(cfg)
    vp_cases = [
        c for c in load_visprompt_benchmarks(cfg)
        if c["case_id"] in {"oakink2_pure_visual_target_switch", "h2o_milk_slide_and_cap_twist"}
    ]

    full14_ckpt = str(
        MIRROR_ROOT
        / "pilot_scene_v3c_full14_xperience_noegodex_warm100k_100k_seed42"
        / "milestones"
        / "step00100000_weights_only.ckpt"
    )
    model_specs = [
        {
            "key": "scene_v3c_100k",
            "title": "Col 1: v3c 13-Src (100k, Std)",
            "short_title": "v3c 13-Src (100k)",
            "exp": "pilot_scene_v3c_hi224_noln_future_heatmap",
            "ckpt": str(MIRROR_ROOT / "pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
            "guide_strength": 0.0,
        },
        {
            "key": "scene_v3c_full14_100k",
            "title": "Col 2: Full14 (100k, Std DDIM)",
            "short_title": "Full14 (100k, Std)",
            "exp": "pilot_scene_v3c_full14_xperience_noegodex",
            "ckpt": full14_ckpt,
            "guide_strength": 0.0,
        },
        {
            "key": "full14_hmguide_mild",
            "title": "Col 3: Full14 + Self-HM Guide (0.28)",
            "short_title": "Full14 + HM-Guide (0.28)",
            "exp": "pilot_scene_v3c_full14_xperience_noegodex",
            "ckpt": full14_ckpt,
            "guide_strength": 0.28,
        },
        {
            "key": "full14_hmguide_strong",
            "title": "Col 4: Full14 + Self-HM Guide (0.52)",
            "short_title": "Full14 + HM-Guide (0.52)",
            "exp": "pilot_scene_v3c_full14_xperience_noegodex",
            "ckpt": full14_ckpt,
            "guide_strength": 0.52,
        },
    ]

    out_files, pending = [], []
    for spec in model_specs:
        out_f = tmp_dir / f"v3eval_{spec['key']}.pt"
        out_files.append(out_f)
        if out_f.is_file() and out_f.stat().st_size > 100_000:
            print(f"  [CACHE HIT] {spec['title']} -> {out_f.name}", flush=True)
        else:
            pending.append((spec, out_f))

    if pending:
        pcache = PromptEncoderCache(device=torch.device("cpu"))
        all_txts: list[str] = []
        for p in fixed_pairs:
            all_txts.extend([p["text_a"], p["text_b"]])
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

        procs = []
        for g_i, (spec, out_f) in enumerate(pending):
            p = mp.Process(
                target=worker_guided,
                args=(g_i % 4, spec, fixed_pairs, vp_cases, embed_map, span_map, out_f),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Guided rollout worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary_models = {}
    for spec, item in zip(model_specs, loaded):
        summary_models[spec["key"]] = {
            "title": spec["title"],
            "suite1_fixed120_4datasets": item["s1_metrics"],
            "suite3_visual_prompt": item["s3_metrics"],
        }
    json_out = OUT_VIDEO_DIR / "full14_hmguide_summary.json"
    json_out.write_text(json.dumps({"models": summary_models}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED SUMMARY] {json_out}", flush=True)
    del loaded
    gc.collect()

    col_titles = [m["title"] for m in model_specs]
    render_tasks: list[dict[str, Any]] = []
    for ds_name in ("h2o", "arctic_test", "oakink2_val", "hot3d_test"):
        ds_pairs = [p for p in fixed_pairs if p["dataset"] == ds_name]
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            render_tasks.append({
                "kind": "s1",
                "pt_files": out_files,
                "col_titles": col_titles,
                "ds_name": ds_name,
                "ds_pairs": ds_pairs,
                "m_name": m_name,
                "m_lbl": m_lbl,
            })
    for case in vp_cases:
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            render_tasks.append({
                "kind": "s3_4models_deictic",
                "pt_files": out_files,
                "col_titles": col_titles,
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
        p = mp.Process(target=render_hmguide_worker, args=(g_i, shards[g_i]))
        p.start()
        r_procs.append(p)
    for p in r_procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Render worker failed with exitcode={p.exitcode}")
    print("[ALL FULL14 HMGUIDE VIDEOS & STRIPS RENDERED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
