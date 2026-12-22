#!/usr/bin/env python3
"""GT-Length-Independent Fixed 120-Frame Generation Benchmark Across 4 Non-TACO Unseen Datasets.

Every clip — regardless of its original GT length (e.g., 55 frames in H2O seq_310 or 113 frames in OakInk2Clip/val) —
is generated at a fixed 120-frame (4.0s) horizon with static frame-0 camera extrinsics (T_w2c[t] = T_w2c[0]).

Datasets (all non-TACO, unseen splits):
  1. Zero-Shot H2O (seq_310, orig_len=55 -> 120 frames; seq_174, red chips can + dark mug -> 120 frames)
  2. Unseen ARCTIC/test (#5 wooden laptop neutral start; #15 blue hardcover notebook neutral start -> 120 frames)
  3. Unseen OakInk2Clip/val (#4 orig_len=113 -> 120 frames white plate + orange cup/spoon; #1 apple + blue bowl + knife -> 120 frames)
  4. Unseen HOT3D/test (#0 neutral start mug vs marker; #200 green pitcher vs wooden box -> 120 frames)

Models compared across GPUs 0..3:
  Col 1: Orig v1 (380k)
  Col 2: FullBig Scratch+Fix (380k FINAL)
  Col 3: NEW: Warm+RouteA+NoWrist (50k)
  Col 4: NEW+: Cont Full16 (50k+50k=100k)
"""
from __future__ import annotations

import copy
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

import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from dataset.runtime.registry import SEQUENCE_CONDITION_MASK_KEYS, SEQUENCE_MASK_KEYS, SEQUENCE_SAMPLE_KEYS
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    build_hand_dataset,
    load_eval_model,
    parse_args,
    resolve_val_sources,
    run_generation_rollout,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def override_sample_to_fixed_120(raw_sample: dict[str, Any], target_len: int = 120) -> dict[str, Any]:
    """Decouple sample completely from GT length & future GT camera motion (T_w2c[t] = T_w2c[0], L = target_len)."""
    s = copy.deepcopy(raw_sample)
    L0 = int(s["length"])
    s["orig_gt_length"] = L0
    s["length"] = int(target_len)

    def _tile_frame0(t: torch.Tensor) -> torch.Tensor:
        return t[0:1].repeat(target_len, *([1] * (t.ndim - 1))).clone()

    for k in ("T_w2c", "T_w2c_raw", "R_c2gv"):
        if k in s and torch.is_tensor(s[k]) and s[k].ndim >= 2 and s[k].shape[0] == L0:
            s[k] = _tile_frame0(s[k])

    for k in ("cam_angvel", "cam_tvel"):
        if k in s and torch.is_tensor(s[k]) and s[k].ndim >= 1 and s[k].shape[0] == L0:
            s[k] = torch.zeros((target_len, *s[k].shape[1:]), dtype=s[k].dtype)

    for k in SEQUENCE_SAMPLE_KEYS:
        if k in {"T_w2c", "T_w2c_raw", "R_c2gv", "cam_angvel", "cam_tvel"}:
            continue
        if k in s and torch.is_tensor(s[k]) and s[k].ndim >= 1 and s[k].shape[0] == L0:
            s[k] = _tile_frame0(s[k])

    for m_key in ("mano_params_c", "mano_params_w"):
        if isinstance(s.get(m_key), dict):
            for pk, pv in list(s[m_key].items()):
                if torch.is_tensor(pv) and pv.ndim >= 2 and pv.shape[0] == L0:
                    s[m_key][pk] = _tile_frame0(pv)

    if isinstance(s.get("mask"), dict):
        for mk, mv in list(s["mask"].items()):
            if (mk in SEQUENCE_MASK_KEYS or mk.startswith("has_")) and torch.is_tensor(mv) and mv.ndim >= 1 and mv.shape[0] == L0:
                s["mask"][mk] = _tile_frame0(mv)

    if isinstance(s.get("condition_mask"), dict):
        for ck, cv in list(s["condition_mask"].items()):
            if (ck in SEQUENCE_CONDITION_MASK_KEYS or ck.startswith("has_")) and torch.is_tensor(cv) and cv.ndim >= 1 and cv.shape[0] == L0:
                s["condition_mask"][ck] = _tile_frame0(cv)

    if isinstance(s.get("image_paths"), (list, tuple)) and len(s["image_paths"]) > 0:
        s["image_paths"] = [s["image_paths"][0]] * target_len

    return s


def load_non_taco_120_benchmarks(cfg) -> list[dict[str, Any]]:
    ds_h2o = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train",
        dataset_name="h2o", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_arctic = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic/test",
        dataset_name="arctic", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_oak2 = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5/oakink2clip/val",
        dataset_name="oakink2clip", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    val_src = resolve_val_sources(cfg)[0]
    ds_hot3d = build_hand_dataset(
        data_dir=val_src.data_dir, dataset_name=val_src.name, cfg=cfg, max_frames=120,
        force_no_text=False, visual_condition=val_src.visual_condition,
        attach_online_hamer_paths=False, is_training_source=False,
    )

    s_h2o_310 = override_sample_to_fixed_120(ds_h2o[236], 120)    # orig 55 -> 120!
    s_h2o_174 = override_sample_to_fixed_120(ds_h2o[84], 120)     # red chips + dark mug -> 120!
    s_arc_lap = override_sample_to_fixed_120(ds_arctic[5], 120)   # wooden laptop neutral start
    s_arc_book = override_sample_to_fixed_120(ds_arctic[15], 120) # blue notebook neutral start
    s_oak_plate = override_sample_to_fixed_120(ds_oak2[4], 120)   # orig 113 -> 120! plate + orange cup/spoon
    s_oak_apple = override_sample_to_fixed_120(ds_oak2[1], 120)   # apple + blue bowl + knife
    s_hot_desk = override_sample_to_fixed_120(ds_hot3d[0], 120)   # neutral desk (zero hands at t=0)
    s_hot_pitch = override_sample_to_fixed_120(ds_hot3d[200], 120)# green pitcher left + wooden box right

    return [
        {
            "pair_id": "h2o_310_fixed120",
            "dataset": "h2o",
            "render_wh": (416, 234),
            "banner": f"Zero-Shot H2O seq_310 (GT={s_h2o_310['orig_gt_length']}f -> Fixed 120f Static Cam)",
            "sample": s_h2o_310,
            "text_a": "The left hand reaches out, grasps the dark gray mug on the left side of the table, and lifts it high up.",
            "text_b": "The right hand reaches out, grasps the blue-and-white carton of milk, and tilts it over the dark mug to pour.",
        },
        {
            "pair_id": "h2o_174_fixed120",
            "dataset": "h2o",
            "render_wh": (416, 234),
            "banner": f"Zero-Shot H2O seq_174 (GT={s_h2o_174['orig_gt_length']}f -> Fixed 120f Static Cam)",
            "sample": s_h2o_174,
            "text_a": "Both hands grip and peel back the top lid to open the red cylindrical chips container.",
            "text_b": "The left hand reaches over to grasp and lift the dark gray mug on the left while the right hand holds the red container.",
        },
        {
            "pair_id": "arctic_laptop_fixed120",
            "dataset": "arctic_test",
            "render_wh": (392, 280),
            "banner": "Unseen ARCTIC/test #5 (Neutral Start Wooden Laptop -> Fixed 120f Static Cam)",
            "sample": s_arc_lap,
            "text_a": "Both hands reach in, lift the wooden laptop lid open, and place fingers on the keyboard to operate it.",
            "text_b": "The right hand reaches in alone, grasps the right side of the wooden laptop, and lifts it up while the left hand stays aside.",
        },
        {
            "pair_id": "arctic_notebook_fixed120",
            "dataset": "arctic_test",
            "render_wh": (392, 280),
            "banner": "Unseen ARCTIC/test #15 (Neutral Start Blue Notebook -> Fixed 120f Static Cam)",
            "sample": s_arc_book,
            "text_a": "The left hand reaches in alone, grasps the blue hardcover notebook from the left side, and lifts it up.",
            "text_b": "The right hand reaches in alone, opens the front cover of the blue hardcover notebook, and flips through the pages.",
        },
        {
            "pair_id": "oakink2_plate_spoon_fixed120",
            "dataset": "oakink2_val",
            "render_wh": (416, 234),
            "banner": f"Unseen OakInk2Clip/val #4 (GT={s_oak_plate['orig_gt_length']}f -> Fixed 120f Static Cam)",
            "sample": s_oak_plate,
            "text_a": "The left hand grasps the white plate rim and slides the plate rightward onto the gray placemat.",
            "text_b": "The right hand reaches in, grasps the wooden spoon from the orange cup on the right, and stirs over the white plate.",
        },
        {
            "pair_id": "oakink2_apple_bowl_fixed120",
            "dataset": "oakink2_val",
            "render_wh": (416, 234),
            "banner": "Unseen OakInk2Clip/val #1 (Apple + Blue Bowl + Knife -> Fixed 120f Static Cam)",
            "sample": s_oak_apple,
            "text_a": "The left hand holds the red apple while the right hand uses the white fruit knife to slice through the apple.",
            "text_b": "Both hands reach to the center, grasp the round blue bowl from opposite sides, and lift it up.",
        },
        {
            "pair_id": "hot3d_desk_fixed120",
            "dataset": "hot3d_test",
            "render_wh": (312, 312),
            "banner": "Unseen HOT3D/test #0 (Neutral Desk -> Fixed 120f Static Cam)",
            "sample": s_hot_desk,
            "text_a": "The right hand reaches forward to pick up the white mug on the right side of the table and lift it up.",
            "text_b": "The left hand reaches forward to pick up the white marker on the left side of the table and lift it up.",
        },
        {
            "pair_id": "hot3d_pitcher_box_fixed120",
            "dataset": "hot3d_test",
            "render_wh": (312, 312),
            "banner": "Unseen HOT3D/test #200 (Green Pitcher + Wooden Box -> Fixed 120f Static Cam)",
            "sample": s_hot_pitch,
            "text_a": "The left hand stays resting on the table while the right hand lifts and rotates the small wooden box in the air.",
            "text_b": "The left hand grasps the handle of the tall green pitcher on the left and lifts it up to pour.",
        },
    ]


def summarize_motion_pair(oa: dict[str, torch.Tensor], ob: dict[str, torch.Tensor]) -> dict[str, Any]:
    wa = oa["j3d_c0"][:, :, 0, :]  # (120, 2, 3)
    wb = ob["j3d_c0"][:, :, 0, :]  # (120, 2, 3)
    diff_L = float((wa[:, 0] - wb[:, 0]).norm(dim=-1).mean().item() * 1000.0)
    diff_R = float((wa[:, 1] - wb[:, 1]).norm(dim=-1).mean().item() * 1000.0)
    reach_La = float((wa[:, 0] - wa[0:1, 0]).norm(dim=-1).max().item() * 1000.0)
    reach_Ra = float((wa[:, 1] - wa[0:1, 1]).norm(dim=-1).max().item() * 1000.0)
    reach_Lb = float((wb[:, 0] - wb[0:1, 0]).norm(dim=-1).max().item() * 1000.0)
    reach_Rb = float((wb[:, 1] - wb[0:1, 1]).norm(dim=-1).max().item() * 1000.0)
    return {
        "frames_generated": int(wa.shape[0]),
        "A_vs_B_left_mm": round(diff_L, 1),
        "A_vs_B_right_mm": round(diff_R, 1),
        "A_vs_B_mean_mm": round(0.5 * (diff_L + diff_R), 1),
        "reach_from_t0_mm": {
            "TextA_L": round(reach_La, 1),
            "TextA_R": round(reach_Ra, 1),
            "TextB_L": round(reach_Lb, 1),
            "TextB_R": round(reach_Rb, 1),
        },
    }


def worker_eval(gpu_id: int, spec: dict[str, Any], pairs: list[dict[str, Any]], embed_map: dict[str, torch.Tensor], out_f: Path):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    print(f"[GPU {gpu_id}] Loading {spec['title']} ...", flush=True)
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=30, cfg_scale=3.0)
    sc_cache: dict[int, tuple[Any, ...]] = {}

    p_metrics: dict[str, Any] = {}
    p_verts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    for p_i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        p_metrics[pid] = {"orig_gt_len": pair["sample"]["orig_gt_length"]}
        p_verts[pid] = {}
        ea = embed_map[pair["text_a"]]
        eb = embed_map[pair["text_b"]]
        seed_val = 55000 + (p_i + 1) * 41
        uid = p_i + 1

        for m_name, drop_m0 in (("with_mano0", False), ("no_mano0", True)):
            oa = run_generation_rollout(
                model, pair["sample"], ea, pair["text_a"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            ob = run_generation_rollout(
                model, pair["sample"], eb, pair["text_b"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            p_metrics[pid][m_name] = summarize_motion_pair(oa, ob)
            p_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])

    torch.save({
        "key": spec["key"],
        "title": spec["title"],
        "step": ckpt_step,
        "pair_metrics": p_metrics,
        "pair_verts": p_verts,
    }, out_f)
    print(f"[GPU {gpu_id}] Finished {spec['title']} in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_fixed120_notaco_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    print("[1/4] Preparing 8 fixed-120-frame pairs across 4 non-TACO unseen datasets (H2O, ARCTIC/test, OakInk2Clip/val, HOT3D/test) ...", flush=True)
    pairs = load_non_taco_120_benchmarks(cfg)

    print("[2/4] Encoding prompts with local T5-3B ...", flush=True)
    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    all_texts = []
    for p in pairs:
        all_texts.extend([p["text_a"], p["text_b"]])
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
            "key": "fullbig_scratch_380k",
            "title": "FullBig Scratch+Fix (380k FINAL)",
            "exp": "full_big_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "full_big_text_bugfix_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "new_warm_50k",
            "title": "NEW: Warm+RouteA+NoWrist (50k)",
            "exp": "pilot_step2a_warm380k_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_warm380k_puregen_nowrist_50k_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "new_cont_full16_100k",
            "title": "NEW+: Cont Full16 (50k+50k=100k)",
            "exp": "step2a_full_big_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00050000_weights_only.ckpt"),
        },
    ]

    print("[3/4] Running 4 models in parallel on GPUs 0..3 ...", flush=True)
    procs = []
    out_files = []
    for g_i, spec in enumerate(model_specs):
        out_f = tmp_dir / f"res_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(target=worker_eval, args=(g_i, spec, pairs, embed_map, out_f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary = {
        "models": {
            item["key"]: {"title": item["title"], "step": item["step"], "pairs": item["pair_metrics"]}
            for item in loaded
        }
    }
    json_out = OUT_VIDEO_DIR / "fixed120_notaco_4datasets_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(json_out, ARTIFACT_DIR / json_out.name)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    print("[4/4] Rendering native-aspect fixed-120f videos for H2O, ARCTIC/test, OakInk2Clip/val, HOT3D/test ...", flush=True)
    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [m["title"] for m in model_specs]

    for ds_name in ("h2o", "arctic_test", "oakink2_val", "hot3d_test"):
        ds_pairs = [p for p in pairs if p["dataset"] == ds_name]
        out_w, out_h = ds_pairs[0]["render_wh"]
        for m_name, m_lbl in (("with_mano0", "Frame-0 Hand Given"), ("no_mano0", "No Frame-0 Hand")):
            all_frames = []
            for p_i, pair in enumerate(ds_pairs):
                pid = pair["pair_id"]
                bg = pair["sample"]["first_img"].numpy()
                K_np = pair["sample"]["K_fullimg"].numpy()
                if K_np.ndim == 3:
                    K_np = K_np[0]
                top_p, bot_p = [], []
                for item in loaded:
                    va, vb = item["pair_verts"][pid][m_name]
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
                if p_i == 0:
                    strip_p = OUT_VIDEO_DIR / f"fixed120_strip_{ds_name}_{m_name}.png"
                    save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
                    shutil.copy2(strip_p, ARTIFACT_DIR / strip_p.name)
            mp4_p = OUT_VIDEO_DIR / f"fixed120_{ds_name}_{m_name}.mp4"
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            shutil.copy2(mp4_p, ARTIFACT_DIR / mp4_p.name)
            print(f"[SAVED] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
