#!/usr/bin/env python3
"""Full 4-way evaluation of v3h-full (100k from-scratch, CFG=3 & CFG=5) against v3f (50k, CFG=5) and v3h-warm (50k, CFG=5).

Reuses cached rollouts for v3f (50k, CFG=5) and v3h-warm (50k, CFG=5), runs v3h-full (100k) CFG=3 on GPU 0
and CFG=5 on GPU 1 in parallel, then renders Suite 1 (8 MP4s), Suite 2 (6 MP4s: v3h-warm 50k vs v3h-full 100k),
Suite 3 (4 MP4s <TGT>), and 3-model 3D Contact Heatmaps (v3f vs v3h-warm vs v3h-full 100k) across GPUs 0..3.
"""
from __future__ import annotations

import gc
import json
import os
import sys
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

import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from script.eval_fixed120_multidataset_notaco import load_non_taco_120_benchmarks
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    parse_args,
)
from script.eval_pure_verb_following_150k import VERB_COL_TITLES, load_verb_benchmarks
from script.eval_scene_v3c_full14_ablation import (
    OUT_VIDEO_DIR,
    render_3model_heatmaps,
    worker_all_suites,
)
from script.eval_visual_prompt_vs_pure_text_150k import (
    build_benchmarks as load_visprompt_benchmarks,
    draw_subtle_prompt_cue,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4


def render_v3h_full100k_worker(gpu_id: int, tasks: list[dict[str, Any]]) -> None:
    import nvdiffrast.torch as dr
    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    r_dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(r_dev)
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = instantiate(cfg.model.pipeline.endecoder).eval().to(r_dev)
    pt_cache: dict[str, Any] = {}

    def get_pt(path_str: str) -> Any:
        if path_str not in pt_cache:
            pt_cache[path_str] = torch.load(path_str, map_location="cpu", weights_only=False)
        return pt_cache[path_str]

    for t in tasks:
        kind = t["kind"]
        if kind == "s1":
            mp4_p = OUT_VIDEO_DIR / f"v3h_full100k_fixed120_{t['ds_name']}_{t['m_name']}.mp4"
            if mp4_p.is_file() and mp4_p.stat().st_size > 100_000:
                print(f"[GPU {gpu_id} SKIP S1] {mp4_p.name}", flush=True)
                continue
            items = [get_pt(str(p)) for p in t["pt_files"]]
            col_titles = t["col_titles"]
            ds_name = t["ds_name"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            ds_pairs = t["ds_pairs"]
            out_w, out_h = ds_pairs[0]["render_wh"]
            all_frames: list[np.ndarray] = []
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
                strip_p = OUT_VIDEO_DIR / f"v3h_full100k_fixed120_strip_{ds_name}_clip{p_i + 1}_{pid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S1] {mp4_p.name}", flush=True)

        elif kind == "s2":
            sc = t["sc"]
            sid = sc["scene_id"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            mp4_p = OUT_VIDEO_DIR / f"v3h_full100k_4verbs_{sid}_{m_name}.mp4"
            if mp4_p.is_file() and mp4_p.stat().st_size > 100_000:
                print(f"[GPU {gpu_id} SKIP S2] {mp4_p.name}", flush=True)
                continue
            out_w, out_h = sc["render_wh"]
            bg = sc["sample"]["first_img"].numpy()
            K_np = sc["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            top_v = get_pt(str(t["top_pt"]))["s2_verts"][sid][m_name]
            bot_v = get_pt(str(t["bot_pt"]))["s2_verts"][sid][m_name]
            top_p = [render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h) for v in top_v]
            bot_p = [render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h) for v in bot_v]
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=VERB_COL_TITLES,
                prompt_top=f"Top Row: {t['top_label']}",
                prompt_bot=f"Bottom Row: {t['bot_label']}",
                dataset_banner=f"Pure Verb Test — {sc['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"v3h_full100k_4verbs_strip_{sid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S2] {mp4_p.name}", flush=True)

        elif kind == "s3_4models_deictic":
            case = t["case"]
            cid = case["case_id"]
            m_name, m_lbl = t["m_name"], t["m_lbl"]
            mp4_p = OUT_VIDEO_DIR / f"v3h_full100k_visprompt_4models_{cid}_{m_name}.mp4"
            if mp4_p.is_file() and mp4_p.stat().st_size > 100_000:
                print(f"[GPU {gpu_id} SKIP S3] {mp4_p.name}", flush=True)
                continue
            items = [get_pt(str(p)) for p in t["pt_files"]]
            out_w, out_h = case["render_wh"]
            bg_raw = case["sample"]["first_img"].numpy()
            K_np = case["sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            bg_a = draw_subtle_prompt_cue(bg_raw, "deictic_point", case["uv_a"], case["bbox_a"])
            bg_b = draw_subtle_prompt_cue(bg_raw, "deictic_point", case["uv_b"], case["bbox_b"])
            top_p, bot_p = [], []
            for item in items:
                va, vb = item["s3_verts"][cid]["deictic_point"][m_name]
                top_p.append(render_clean_16x9_overlay(va, bg_a, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                bot_p.append(render_clean_16x9_overlay(vb, bg_b, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=t["col_titles"],
                prompt_top=f"[Deictic Point] {case['deictic_a']}",
                prompt_bot=f"[Deictic Point] {case['deictic_b']}",
                dataset_banner=f"v3h-full (100k Scratch) 4-Way <TGT> — {case['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"v3h_full100k_visprompt_4models_strip_{cid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[GPU {gpu_id} SAVED S3-4WAY] {mp4_p.name}", flush=True)


def main() -> None:
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    prev_v3f_tmp = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3f_50k_tmp")
    prev_v3h_tmp = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3h_50k_tmp")
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_v3h_full100k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for src_dir, cname in (
        (prev_v3f_tmp, "v3eval_scene_v3f_50k_cfg5.pt"),
        (prev_v3h_tmp, "v3eval_scene_v3h_50k_cfg5.pt"),
    ):
        src_p = src_dir / cname
        dst_p = tmp_dir / cname
        if src_p.is_file() and not dst_p.is_file():
            os.symlink(src_p, dst_p)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())

    print("[1/4] Loading benchmarks across Suite 1, Suite 2, Suite 3 ...", flush=True)
    fixed_pairs = load_non_taco_120_benchmarks(cfg)
    verb_scenes = load_verb_benchmarks(cfg)
    vp_cases = [
        c for c in load_visprompt_benchmarks(cfg)
        if c["case_id"] in {"oakink2_pure_visual_target_switch", "h2o_milk_slide_and_cap_twist"}
    ]

    v3f_ckpt = str(
        MIRROR_ROOT
        / "pilot_scene_v3f_full14_xper02_asym_ungate_drop20_warm100k_50k_seed42"
        / "milestones"
        / "step00050000_weights_only.ckpt"
    )
    v3h_warm_ckpt = str(
        MIRROR_ROOT
        / "pilot_scene_v3h_token_anchor_all_relabel_warmv3g50k_50k_seed42"
        / "milestones"
        / "step00050000_weights_only.ckpt"
    )
    v3h_full100k_ckpt = str(
        MIRROR_ROOT
        / "pilot_scene_v3h_full400k_scratch_seed42"
        / "milestones"
        / "step00100000_weights_only.ckpt"
    )
    model_specs = [
        {
            "key": "scene_v3f_50k_cfg5",
            "title": "Col 1: v3f (50k, CFG5)",
            "short_title": "v3f (50k, CFG5)",
            "exp": "pilot_scene_v3f_full14_xper02_asym_ungate_drop20",
            "ckpt": v3f_ckpt,
            "run_visprompt": True,
            "cfg_scale": 5.0,
        },
        {
            "key": "scene_v3h_50k_cfg5",
            "title": "Col 2: v3h-warm (50k, CFG5)",
            "short_title": "v3h-warm (50k, CFG5)",
            "exp": "pilot_scene_v3h_token_anchor_all_relabel",
            "ckpt": v3h_warm_ckpt,
            "run_visprompt": True,
            "cfg_scale": 5.0,
        },
        {
            "key": "scene_v3h_full100k_cfg3",
            "title": "Col 3: v3h-full Scratch (100k, CFG3)",
            "short_title": "v3h-full (100k, CFG3)",
            "exp": "pilot_scene_v3h_full400k_scratch",
            "ckpt": v3h_full100k_ckpt,
            "run_visprompt": True,
            "cfg_scale": 3.0,
        },
        {
            "key": "scene_v3h_full100k_cfg5",
            "title": "Col 4: v3h-full Scratch (100k, CFG5)",
            "short_title": "v3h-full (100k, CFG5)",
            "exp": "pilot_scene_v3h_full400k_scratch",
            "ckpt": v3h_full100k_ckpt,
            "run_visprompt": True,
            "cfg_scale": 5.0,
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
        print("[2/4] Encoding prompts & referent span masks on CPU ...", flush=True)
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

        print(f"[3/4] Running {len(pending)} uncached model(s) in parallel ...", flush=True)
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
    json_out = OUT_VIDEO_DIR / "v3h_full100k_ablation_summary.json"
    json_out.write_text(json.dumps({"models": summary_models}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED SUMMARY] {json_out}", flush=True)

    render_3model_heatmaps(
        by_key["scene_v3f_50k_cfg5"].get("captured_heatmaps", {}),
        by_key["scene_v3h_50k_cfg5"].get("captured_heatmaps", {}),
        by_key["scene_v3h_full100k_cfg5"].get("captured_heatmaps", {}),
        fixed_pairs,
        vp_cases,
        OUT_VIDEO_DIR / "v3h_full100k_vs_v3h50k_contact_heatmaps.png",
        labels=("v3f(50k)", "v3h-warm(50k)", "v3h-full(100k)"),
    )
    del loaded, by_key
    gc.collect()

    print("[4/4] Rendering 18 H.264 videos & keyframe strips across 4 GPUs ...", flush=True)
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
    for sc in verb_scenes:
        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            render_tasks.append({
                "kind": "s2",
                "top_pt": pt_by_key["scene_v3h_50k_cfg5"],
                "bot_pt": pt_by_key["scene_v3h_full100k_cfg5"],
                "top_label": lbl_by_key["scene_v3h_50k_cfg5"],
                "bot_label": lbl_by_key["scene_v3h_full100k_cfg5"],
                "sc": sc,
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
                "m_name": m_name,
                "m_lbl": m_lbl,
            })

    shards = [render_tasks[i::4] for i in range(4)]
    r_procs = []
    for g_i in range(4):
        if not shards[g_i]:
            continue
        p = mp.Process(target=render_v3h_full100k_worker, args=(g_i, shards[g_i]))
        p.start()
        r_procs.append(p)
    for p in r_procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Render worker failed with exitcode={p.exitcode}")
    print("[ALL V3H-FULL 100K VIDEOS & STRIPS RENDERED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
