#!/usr/bin/env python3
"""Unseen TACO/test & OakInk2Clip/val pure-text-switching evaluation & native 16:9 videos.

Evaluates 4 mature checkpoints in parallel across GPUs 0..3 on 100% HELD-OUT unseen splits:
  1. Orig v1 (380k)
  2. Exp 1-B: Warm380k+Fix (10k)
  3. Full-Big Scratch+Fix (300k milestone!)
  4. NEW: Warm380k+RouteA+NoWrist (50k)

Datasets:
  - Unseen OakInk2Clip/val (all 5 sequences from mano_hand_transl_v5/oakink2clip/val)
  - Unseen TACO/test (10 sequences from mano_hand_v5_full/taco/test)
"""
from __future__ import annotations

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

import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from script.build_interleaved_prompt_sidecar import COORD_PATTERN
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    build_hand_dataset,
    load_eval_model,
    parse_args,
    run_generation_rollout,
)
from script.eval_step2a_warm380k_50k import (
    compute_gt_j3d_c0,
    compute_in_view_pct,
    compute_motion_path_mm,
    compute_wrist_err_mm,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def strip_coords(text: str) -> str:
    return re.sub(r"\s+", " ", COORD_PATTERN.sub("", str(text))).strip()


def make_unseen_cf_prompt(cap: str, idx: int) -> tuple[str, str]:
    """Create natural contrasting verb/hand prompts (alternating static hold vs active hand role reversal)."""
    low = cap.lower()
    if idx % 2 == 1:
        if "right hand" in low:
            return (
                "The left hand reaches across, lifts the main object high up off the table while the right hand rests completely still.",
                "hand_swap",
            )
        return (
            "The right hand reaches out and lifts the object high up above the table while the left hand stays completely still.",
            "hand_swap",
        )
    return (
        "Both hands rest flat and hold completely still on the table without twisting, cutting, pouring, brushing, or moving any object.",
        "active_vs_static",
    )


def load_unseen_oakink2_val(cfg, endecoder) -> list[dict[str, Any]]:
    ds = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5/oakink2clip/val",
        dataset_name="oakink2clip",
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    custom_cf = {
        0: ("Both hands hold the striped bottle completely still without twisting the cap or moving.", "active_vs_static"),
        1: ("Both hands rest flat and hold completely still on the table without slicing the apple or moving the knife.", "active_vs_static"),
        2: ("The left hand lifts the alcohol burner high up while the right hand stays resting still on the table.", "hand_swap"),
        3: ("Both hands hold completely still without sliding or pushing the microwave oven gate.", "active_vs_static"),
        4: ("The right hand reaches out and lifts the plate high up while the left hand stays completely still.", "hand_swap"),
    }
    cases = []
    for i in range(len(ds)):
        s = ds[i]
        cap = strip_coords(s.get("caption", ""))
        gt_j3d, hv = compute_gt_j3d_c0(s, endecoder)
        seq_id = s.get("meta", {}).get("seq_idx", i)
        cf_text, kind = custom_cf.get(i, make_unseen_cf_prompt(cap, i))
        cases.append({
            "name": f"OakInk2Clip/val seq_{seq_id}",
            "sample": s,
            "text_a": cap,
            "text_b": cf_text,
            "kind": kind,
            "gt_j3d_c0": gt_j3d,
            "hand_valid": hv,
        })
    return cases


def load_unseen_taco_test(cfg, endecoder) -> list[dict[str, Any]]:
    ds = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_v5_full/taco/test",
        dataset_name="taco",
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    # In TACO/test, seq_id % 9 == 0 are the egocentric head-mounted camera views (matching taco_no_mano0_20261111)
    ego_target_ids = [0, 27, 36, 72, 180, 234, 333, 621, 1107, 1728]
    idx_by_seq: dict[int, int] = {}
    for i in range(len(ds)):
        # Fast filename check via dataset file list if available, else sample meta
        h5_list = getattr(ds, "h5_files", None) or getattr(ds, "files", None)
        if h5_list is not None and i < len(h5_list):
            stem = Path(h5_list[i]).stem  # e.g. seq_27
            if stem.startswith("seq_"):
                sid = int(stem.split("_")[1])
                if sid in ego_target_ids:
                    idx_by_seq[sid] = i
    if not idx_by_seq:
        for i in range(len(ds)):
            s = ds[i]
            sid = int(s.get("meta", {}).get("seq_id", -1))
            if sid in ego_target_ids:
                idx_by_seq[sid] = i
                if len(idx_by_seq) == len(ego_target_ids):
                    break

    cases = []
    for k_i, sid in enumerate(ego_target_ids):
        if sid not in idx_by_seq:
            continue
        s = ds[idx_by_seq[sid]]
        cap = strip_coords(s.get("caption", ""))
        gt_j3d, hv = compute_gt_j3d_c0(s, endecoder)
        if gt_j3d is None:
            continue
        if k_i == 0:
            cf_text = "The left hand lifts the black pan high up off the table while the right hand rests completely still."
            kind = "hand_swap"
        elif k_i == 1:
            cf_text = "Both hands rest flat and hold completely still on the table without brushing, scraping, pouring, or moving any object."
            kind = "active_vs_static"
        else:
            cf_text, kind = make_unseen_cf_prompt(cap, k_i)
        cases.append({
            "name": f"TACO/test seq_{sid}",
            "sample": s,
            "text_a": cap,
            "text_b": cf_text,
            "kind": kind,
            "gt_j3d_c0": gt_j3d,
            "hand_valid": hv,
        })
    print(f"[TACO/test ego] Loaded {len(cases)} unseen egocentric TACO/test clips: {[c['name'] for c in cases]}", flush=True)
    return cases


def worker_run(
    gpu_id: int,
    spec: dict[str, Any],
    datasets: list[tuple[str, str, list[dict[str, Any]]]],
    embed_map: dict[str, torch.Tensor],
    out_path: Path,
):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    print(f"[GPU {gpu_id}] Loading {spec['title']} ...", flush=True)
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=25, cfg_scale=2.5)
    sc_cache: dict[int, tuple[Any, ...]] = {}
    uid = 0

    ds_results: dict[str, Any] = {}
    vis_verts: dict[str, dict[str, list[tuple[torch.Tensor, torch.Tensor]]]] = {}

    for ds_k, ds_label, clist in datasets:
        vis_verts[ds_k] = {"with_mano0": [], "no_mano0": []}
        mode_stats: dict[str, list[dict[str, float]]] = {"with_mano0": [], "no_mano0": []}

        for c_i, c in enumerate(clist):
            uid += 1
            ea = embed_map[c["text_a"]]
            eb = embed_map[c["text_b"]]
            seed_val = 77000 + uid * 29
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
                else:
                    # hand_swap: active hand in A is right if "right hand" acts, else left
                    low_b = c["text_b"].lower()
                    if low_b.startswith("the left hand"):
                        adhere = 1.0 if (lb - rb) > (la - ra) else 0.0
                    else:
                        adhere = 1.0 if (rb - lb) > (ra - la) else 0.0

                mode_stats[m_name].append({
                    "in_view_pct": 0.5 * (in_view_a + in_view_b),
                    "gt_err_mm": err_a,
                    "cf_err_mm": err_b,
                    "align_gain_mm": align_gain,
                    "align_win": align_win,
                    "adhere": adhere,
                })
                if c_i < 2:
                    vis_verts[ds_k][m_name].append((oa["verts_c0"], ob["verts_c0"]))

        ds_results[ds_k] = {
            m_name: {
                "in_view_pct": round(float(np.mean([r["in_view_pct"] for r in rows])), 1),
                "gt_err_mm": round(float(np.mean([r["gt_err_mm"] for r in rows])), 1),
                "cf_err_mm": round(float(np.mean([r["cf_err_mm"] for r in rows])), 1),
                "align_gain_mm": round(float(np.mean([r["align_gain_mm"] for r in rows])), 1),
                "align_win_pct": round(100.0 * float(np.mean([r["align_win"] for r in rows])), 1),
                "verb_or_hand_adhere_pct": round(100.0 * float(np.mean([r["adhere"] for r in rows])), 1),
            }
            for m_name, rows in mode_stats.items()
        }

    torch.save({
        "key": spec["key"],
        "title": spec["title"],
        "step": ckpt_step,
        "metrics": ds_results,
        "vis_verts": vis_verts,
    }, out_path)
    print(f"[GPU {gpu_id}] Finished {spec['title']} in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_unseen_test_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "pilot_step2a_warm380k_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder)
    endec_cpu.eval()

    print("[1/4] Loading HELD-OUT UNSEEN egocentric TACO/test (10) ...", flush=True)
    taco_test = load_unseen_taco_test(cfg, endec_cpu)
    datasets = [
        ("taco_test", "Unseen Egocentric TACO/test", taco_test),
    ]

    print("[2/4] Encoding prompts with local T5-3B ...", flush=True)
    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    all_texts = []
    for _, _, clist in datasets:
        for c in clist:
            all_texts.extend([c["text_a"], c["text_b"]])
    uniq_texts = list(dict.fromkeys(all_texts))
    embs = pcache.encode_prompts(uniq_texts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
    pcache.unload()

    model_specs = [
        {
            "key": "orig_380k",
            "title": "Orig v1 (380k)",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": "/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt",
        },
        {
            "key": "exp1b_warm10k",
            "title": "Exp 1-B: Warm380k+Fix (10k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "pilot_clean_text_bugfix_warm380k_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "fullbig_scratch300k",
            "title": "FullBig Scratch+Fix (300k)",
            "exp": "full_big_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "full_big_text_bugfix_seed42" / "milestones" / "step00300000_weights_only.ckpt"),
        },
        {
            "key": "new_warm380k_routea_50k",
            "title": "NEW: Warm380k+RouteA+NoWrist (50k)",
            "exp": "pilot_step2a_warm380k_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_warm380k_puregen_nowrist_50k_seed42" / "final_weights_only.ckpt"),
        },
    ]

    print("[3/4] Running 4 models in parallel on GPUs 0..3 ...", flush=True)
    procs = []
    out_files = []
    for g_i, spec in enumerate(model_specs):
        out_f = tmp_dir / f"unseen_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(target=worker_run, args=(g_i, spec, datasets, embed_map, out_f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    json_out = OUT_VIDEO_DIR / "unseen_taco_test_oakink_val_summary.json"
    prev = json.loads(json_out.read_text(encoding="utf-8")) if json_out.exists() else {"models": {}}
    summary = {"models": {}}
    for item in loaded:
        merged_m = dict(prev.get("models", {}).get(item["key"], {}).get("metrics", {}))
        merged_m.update(item["metrics"])
        summary["models"][item["key"]] = {"title": item["title"], "step": item["step"], "metrics": merged_m}
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(json_out, ARTIFACT_DIR / json_out.name)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    print("[4/4] Rendering clean 16:9 unseen test videos directly to workspace vis dir ...", flush=True)
    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [m["title"] for m in model_specs]

    for ds_k, ds_label, clist in datasets:
        for m_name, m_banner in (("with_mano0", "Normal Demo Mode: Frame-0 Hand Given"), ("no_mano0", "Pure Scene+Text Mode: No Frame-0 Hand")):
            ds_frames = []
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
                    strip_path = OUT_VIDEO_DIR / f"unseen_strip_{ds_k}_{m_name}.png"
                    save_keyframe_strip(clip_frames, strip_path, indices=(12, 48, 84, 114))
                    shutil.copy2(strip_path, ARTIFACT_DIR / strip_path.name)
            out_mp4 = OUT_VIDEO_DIR / f"unseen_{ds_k}_{m_name}.mp4"
            write_h264_mp4(out_mp4, ds_frames, fps=24.0)
            shutil.copy2(out_mp4, ARTIFACT_DIR / out_mp4.name)
            print(f"[SAVED] {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
