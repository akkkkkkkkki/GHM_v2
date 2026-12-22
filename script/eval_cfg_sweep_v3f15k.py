#!/usr/bin/env python3
"""Fast zero-training CFG scale sweep (3, 5, 7, 10) on v3f (15k) for Suite 2 (4 Verbs) & Suite 3 (OakInk2 #1 <TGT>).
Runs 4 scales in parallel across GPUs 0..3 (~90s) and renders direct comparison videos + strips.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["PATH"] = f"/root/miniconda3/envs/genmo/bin:{os.environ.get('PATH', '')}"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault(
    "GENHAND_DATASET_INDEX_CACHE_DIR",
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices",
)
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

REPO = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from script.eval_fixed120_multidataset_notaco import summarize_motion_pair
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
    build_benchmarks as load_vp,
    draw_subtle_prompt_cue,
    lookup_3d_point_from_uv,
    min_hand_dist_to_3d_mm,
    rollout_with_visual_prompt,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

SCALES = [3.0, 5.0, 7.0, 10.0]
EXP = "pilot_scene_v3f_full14_xper02_asym_ungate_drop20"
CKPT = MIRROR_ROOT / "pilot_scene_v3f_full14_xper02_asym_ungate_drop20_warm100k_50k_seed42" / "milestones" / "step00015000_weights_only.ckpt"
TMP = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/cfg_sweep_v3f15k")
OUT_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def worker(gpu: int, scale: float, verb_scenes, vp_cases, embed_map, span_map, out_f: Path):
    dev = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(dev)
    model, _, step = load_eval_model(EXP, CKPT, device=dev, ddim_steps=30, cfg_scale=scale)
    res = {"scale": scale, "step": step, "s2": {}, "s3": {}}
    verts = {"s2": {}, "s3": {}}

    sc2 = {}
    for s_i, sc in enumerate(verb_scenes):
        sid = sc["scene_id"]
        seed, uid = 66000 + (s_i + 1) * 37, 200 + s_i
        outs = [
            run_generation_rollout(
                model, sc["sample"], embed_map[vt], vt, None, None, None,
                seed=seed, device=dev, drop_mano0=True, scene_cache_dict=sc2, sample_uid=uid,
            )
            for vt in sc["verbs"]
        ]
        res["s2"][sid] = analyze_4verbs_kinematics(outs, hand_idx=1)
        verts["s2"][sid] = [o["verts_c0"] for o in outs]

    sc3 = {}
    for c_i, case in enumerate(vp_cases):
        cid = case["case_id"]
        seed, uid = 88000 + (c_i + 1) * 43, 300 + c_i
        pa = lookup_3d_point_from_uv(case["sample"], case["uv_a"])
        pb = lookup_3d_point_from_uv(case["sample"], case["uv_b"])
        ta, tb = case["deictic_a"], case["deictic_b"]
        oa = rollout_with_visual_prompt(
            model, case["sample"], embed_map[ta], ta, uv=case["uv_a"], bbox=None, span_mask=span_map[ta],
            seed=seed, device=dev, drop_mano0=True, scene_cache_dict=sc3, sample_uid=uid,
        )
        ob = rollout_with_visual_prompt(
            model, case["sample"], embed_map[tb], tb, uv=case["uv_b"], bbox=None, span_mask=span_map[tb],
            seed=seed, device=dev, drop_mano0=True, scene_cache_dict=sc3, sample_uid=uid,
        )
        md = summarize_motion_pair(oa, ob)
        md["distA_mm"] = min_hand_dist_to_3d_mm(oa["verts_c0"], case["hand_a"], pa)
        md["distB_mm"] = min_hand_dist_to_3d_mm(ob["verts_c0"], case["hand_b"], pb)
        res["s3"][cid] = md
        verts["s3"][cid] = (oa["verts_c0"], ob["verts_c0"])

    torch.save({"res": res, "verts": verts}, out_f)
    print(f"[GPU {gpu}] scale={scale} done", flush=True)


def render_comparisons(verb_scenes, vp_cases, pt_files):
    import nvdiffrast.torch as dr
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    glctx = dr.RasterizeCudaContext(device=dev)
    endec = instantiate(cfg.model.pipeline.endecoder).eval().to(dev)
    items = [torch.load(p, map_location="cpu", weights_only=False) for p in pt_files]

    # Render H2O #310 4-verbs: Top = CFG 3.0 (baseline), Bot = CFG 7.0 (strong)
    for sc in verb_scenes:
        if sc["scene_id"] != "h2o_milk_4verbs":
            continue
        out_w, out_h = sc["render_wh"]
        bg = sc["sample"]["first_img"].numpy()
        K_np = sc["sample"]["K_fullimg"].numpy()
        if K_np.ndim == 3:
            K_np = K_np[0]
        for bot_idx, bot_tag in ((1, "cfg5"), (2, "cfg7")):
            top_p = [render_clean_16x9_overlay(v, bg, K_np, endec, glctx, dev, out_w=out_w, out_h=out_h) for v in items[0]["verts"]["s2"]["h2o_milk_4verbs"]]
            bot_p = [render_clean_16x9_overlay(v, bg, K_np, endec, glctx, dev, out_w=out_w, out_h=out_h) for v in items[bot_idx]["verts"]["s2"]["h2o_milk_4verbs"]]
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=VERB_COL_TITLES,
                prompt_top="Top Row: v3f (15k) CFG=3.0 (Default)",
                prompt_bot=f"Bottom Row: v3f (15k) CFG={SCALES[bot_idx]:.1f}",
                dataset_banner=f"v3f (15k) CFG Verb Test — {sc['banner']} [No Frame-0 Hand]",
            )
            save_keyframe_strip(cframes, OUT_DIR / f"v3f_15k_cfg3_vs_{bot_tag}_h2o_4verbs_strip.png", indices=(15, 50, 85, 115))
            write_h264_mp4(OUT_DIR / f"v3f_15k_cfg3_vs_{bot_tag}_h2o_4verbs.mp4", cframes, fps=24.0)

    # Render OakInk2 #1 <TGT> 4-column CFG=3/5/7/10
    case = vp_cases[0]
    cid = case["case_id"]
    out_w, out_h = case["render_wh"]
    bg_raw = case["sample"]["first_img"].numpy()
    K_np = case["sample"]["K_fullimg"].numpy()
    if K_np.ndim == 3:
        K_np = K_np[0]
    bg_a = draw_subtle_prompt_cue(bg_raw, "deictic_point", case["uv_a"], case["bbox_a"])
    bg_b = draw_subtle_prompt_cue(bg_raw, "deictic_point", case["uv_b"], case["bbox_b"])
    top_p, bot_p = [], []
    for it in items:
        va, vb = it["verts"]["s3"][cid]
        top_p.append(render_clean_16x9_overlay(va, bg_a, K_np, endec, glctx, dev, out_w=out_w, out_h=out_h))
        bot_p.append(render_clean_16x9_overlay(vb, bg_b, K_np, endec, glctx, dev, out_w=out_w, out_h=out_h))
    cframes = assemble_clean_switch_video(
        top_row_panels=top_p,
        bot_row_panels=bot_p,
        col_titles=[f"Col {i+1}: v3f (15k) CFG={s:.0f}" for i, s in enumerate(SCALES)],
        prompt_top=f"[Deictic Point] {case['deictic_a']}",
        prompt_bot=f"[Deictic Point] {case['deictic_b']}",
        dataset_banner=f"v3f (15k) CFG Sweep (3/5/7/10) — {case['banner']} [No Frame-0 Hand]",
    )
    save_keyframe_strip(cframes, OUT_DIR / "v3f_15k_cfg_sweep_oakink2_tgt_strip.png", indices=(15, 50, 85, 115))
    write_h264_mp4(OUT_DIR / "v3f_15k_cfg_sweep_oakink2_tgt.mp4", cframes, fps=24.0)
    print("[CFG SWEEP RENDER DONE]", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    TMP.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    verb_scenes = load_verb_benchmarks(cfg)
    vp_cases = [c for c in load_vp(cfg) if c["case_id"] == "oakink2_pure_visual_target_switch"]

    txts = []
    for sc in verb_scenes:
        txts.extend(sc["verbs"])
    for c in vp_cases:
        txts.extend([c["deictic_a"], c["deictic_b"]])
    txts = list(dict.fromkeys(txts))
    pc = PromptEncoderCache(device=torch.device("cpu"))
    embs = pc.encode_prompts(txts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(txts)}
    span_map = {
        t: build_referent_span_mask_from_captions(
            pc.tokenizer, [t], num_slots=1, max_text_len=77, device=torch.device("cpu")
        )[0]
        for t in txts
    }
    pc.unload()

    pt_files = [TMP / f"cfg_{s:.1f}.pt" for s in SCALES]
    procs = []
    for g_i, (s, pf) in enumerate(zip(SCALES, pt_files)):
        p = mp.Process(target=worker, args=(g_i, s, verb_scenes, vp_cases, embed_map, span_map, pf))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"worker failed exitcode={p.exitcode}")

    summary = {f"cfg_{s:.1f}": torch.load(pf, map_location="cpu", weights_only=False)["res"] for s, pf in zip(SCALES, pt_files)}
    (OUT_DIR / "v3f_15k_cfg_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    render_comparisons(verb_scenes, vp_cases, pt_files)


if __name__ == "__main__":
    main()
