#!/usr/bin/env python3
"""Zero-training-cost diagnostic on Unseen ARCTIC/test (#5 wooden laptop & #15 blue notebook):
Why did left-vs-right hand switching fail on ARCTIC in NEW+ (100k)?

4 Diagnostic Columns (all using NEW+: Cont Full16 100k checkpoint, fixed 120 frames, static cam):
  Col 1: Orig WhiteBoard (CFG=3.0)       — unmodified ARCTIC first_img + xyzmap, default cfg_scale=3.0
  Col 2: Orig WhiteBoard (CFG=7.5)       — unmodified ARCTIC first_img + xyzmap, higher cfg_scale=7.5
  Col 3: Wood Table Bg-Swap (CFG=3.0)    — white ArUco board & frame-0 edge hands replaced with wood table plane, cfg_scale=3.0
  Col 4: Wood Table Bg-Swap (CFG=7.5)    — wood table bg-swap + higher cfg_scale=7.5
"""
from __future__ import annotations

import copy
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

from script.eval_fixed120_multidataset_notaco import override_sample_to_fixed_120, summarize_motion_pair
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    build_hand_dataset,
    load_eval_model,
    parse_args,
    run_generation_rollout,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def build_clean_wood_texture(H: int, W: int, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 1.0, (max(4, H // 6), max(4, W // 24))).astype(np.float32)
    grain1 = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    grain1 = cv2.GaussianBlur(grain1, (61, 9), 0)
    fine = rng.normal(0.0, 1.0, (max(8, H // 2), max(8, W // 8))).astype(np.float32)
    grain2 = cv2.resize(fine, (W, H), interpolation=cv2.INTER_LINEAR)
    grain2 = cv2.GaussianBlur(grain2, (25, 3), 0)
    g = 0.7 * grain1 + 0.3 * grain2
    g = (g - g.mean()) / (g.std() + 1e-6)
    yy = np.linspace(1.06, 0.90, H, dtype=np.float32)[:, None]
    r = np.clip((156.0 + 14.0 * g) * yy, 0, 255)
    gr = np.clip((116.0 + 12.0 * g) * yy, 0, 255)
    b = np.clip((80.0 + 9.0 * g) * yy, 0, 255)
    return np.stack([r, gr, b], axis=-1).astype(np.uint8)


def make_wood_table_swapped_sample(raw_sample: dict[str, Any]) -> dict[str, Any]:
    """Replace ARCTIC white ArUco calibration board + frame-0 peripheral hands with a clean wood table,
    while preserving the central articulated object's RGB appearance and 3D xyzmap + true 3D table plane."""
    s = copy.deepcopy(raw_sample)
    img_rgb = s["first_img"].numpy()
    H, W = img_rgb.shape[:2]

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32)
    val = hsv[..., 2].astype(np.float32)
    is_achromatic = (sat < 34.0) | ((val < 48.0) & (sat < 65.0))

    # Central object workspace only (excludes peripheral raised hands & mocap socks at frame edges)
    yy, xx = np.mgrid[0:H, 0:W]
    center_box = (yy > 0.14 * H) & (yy < 0.78 * H) & (xx > 0.24 * W) & (xx < 0.76 * W)
    obj_fg = ((~is_achromatic) & center_box).astype(np.uint8)
    obj_fg = cv2.morphologyEx(obj_fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    obj_fg = cv2.morphologyEx(obj_fg, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))

    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(obj_fg, connectivity=8)
    clean_fg = np.zeros((H, W), dtype=np.uint8)
    for lid in range(1, num_lbl):
        if stats[lid, cv2.CC_STAT_AREA] >= 2500:
            comp = (lbl == lid).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(clean_fg, contours, -1, 1, thickness=cv2.FILLED)

    alpha_fg = cv2.GaussianBlur(clean_fg.astype(np.float32), (9, 9), 0)[..., None]
    wood = build_clean_wood_texture(H, W, seed=17)
    swapped_rgb = (alpha_fg * img_rgb.astype(np.float32) + (1.0 - alpha_fg) * wood.astype(np.float32)).clip(0, 255).astype(np.uint8)
    s["first_img"] = torch.from_numpy(swapped_rgb)

    # Also flatten peripheral raised-hand 3D bumps in xyzmap onto the fitted 3D table plane
    # while keeping the central object's 3D geometry 100% intact!
    xyz = s["xyzmap"].numpy().copy()  # (Hz, Wz, 3)
    Hz, Wz = xyz.shape[:2]
    fg_low = cv2.resize(clean_fg, (Wz, Hz), interpolation=cv2.INTER_NEAREST) > 0
    # Fit plane to white-board ring around object (table plane)
    yz, xz = np.mgrid[0:Hz, 0:Wz]
    table_ring = (yz > 0.16 * Hz) & (yz < 0.80 * Hz) & (xz > 0.18 * Wz) & (xz < 0.82 * Wz) & (~fg_low)
    valid = (xyz[..., 2] > 0.1) & np.isfinite(xyz).all(axis=-1)
    pts = xyz[valid & table_ring]
    if len(pts) >= 100:
        rng = np.random.default_rng(42)
        sub = pts[rng.choice(len(pts), size=min(4000, len(pts)), replace=False)]
        best_inl, best_n, best_d = -1, None, None
        for _ in range(150):
            tri = sub[rng.choice(len(sub), 3, replace=False)]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            nm = np.linalg.norm(n)
            if nm < 1e-8:
                continue
            n = n / nm
            d = -float(np.dot(n, tri[0]))
            inl = int((np.abs(sub @ n + d) < 0.012).sum())
            if inl > best_inl:
                best_inl, best_n, best_d = inl, n, d
        if best_n is not None:
            # Project non-object pixels' camera rays onto the exact table plane (n·(t*ray) + d = 0 -> t = -d / (n·ray))
            bg_mask = (~fg_low) & valid
            rays = xyz[bg_mask]
            ray_norms = np.linalg.norm(rays, axis=-1, keepdims=True).clip(min=1e-6)
            dirs = rays / ray_norms
            denom = (dirs @ best_n)
            safe = np.abs(denom) > 1e-3
            t_plane = np.where(safe, -best_d / np.where(safe, denom, 1.0), ray_norms[:, 0])
            t_plane = np.clip(t_plane, 0.25, 1.80)
            xyz[bg_mask] = (dirs * t_plane[:, None]).astype(np.float32)
            s["xyzmap"] = torch.from_numpy(xyz)

    return s


def worker_diag(gpu_id: int, col_spec: dict[str, Any], pairs: list[dict[str, Any]], embed_map: dict[str, torch.Tensor], out_f: Path):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    ckpt_path = MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00050000_weights_only.ckpt"
    model, _, ckpt_step = load_eval_model(
        "step2a_full_big_puregen_nowrist",
        ckpt_path,
        device=device,
        ddim_steps=30,
        cfg_scale=float(col_spec["cfg_scale"]),
    )
    sc_cache: dict[int, tuple[Any, ...]] = {}
    p_metrics: dict[str, Any] = {}
    p_verts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    for p_i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        sample_used = pair["wood_sample"] if col_spec["use_wood_bg"] else pair["orig_sample"]
        p_metrics[pid] = {}
        p_verts[pid] = {}
        ea = embed_map[pair["text_a"]]
        eb = embed_map[pair["text_b"]]
        seed_val = 66000 + (p_i + 1) * 37
        uid = p_i + 1 + (100 if col_spec["use_wood_bg"] else 0)

        for m_name, drop_m0 in (("no_mano0", True), ("with_mano0", False)):
            oa = run_generation_rollout(
                model, sample_used, ea, pair["text_a"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            ob = run_generation_rollout(
                model, sample_used, eb, pair["text_b"], None, None, None,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            p_metrics[pid][m_name] = summarize_motion_pair(oa, ob)
            p_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])

    torch.save({
        "key": col_spec["key"],
        "title": col_spec["title"],
        "cfg_scale": col_spec["cfg_scale"],
        "use_wood_bg": col_spec["use_wood_bg"],
        "step": ckpt_step,
        "pair_metrics": p_metrics,
        "pair_verts": p_verts,
    }, out_f)
    print(f"[GPU {gpu_id}] Done {col_spec['title']} in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/arctic_diag_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    ds_arctic = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic/test",
        dataset_name="arctic", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    s_lap_orig = override_sample_to_fixed_120(ds_arctic[5], 120)
    s_book_orig = override_sample_to_fixed_120(ds_arctic[15], 120)
    s_lap_wood = make_wood_table_swapped_sample(s_lap_orig)
    s_book_wood = make_wood_table_swapped_sample(s_book_orig)

    pairs = [
        {
            "pair_id": "arctic_laptop_lr_switch",
            "banner": "ARCTIC/test #5 Wooden Laptop: Left Hand Only vs Right Hand Only (Fixed 120f)",
            "orig_sample": s_lap_orig,
            "wood_sample": s_lap_wood,
            "text_a": "The left hand reaches forward to grasp the left side of the wooden laptop and lift it up.",
            "text_b": "The right hand reaches forward to grasp the right side of the wooden laptop and lift it up.",
        },
        {
            "pair_id": "arctic_notebook_lr_switch",
            "banner": "ARCTIC/test #15 Blue Notebook: Left Hand Only vs Right Hand Only (Fixed 120f)",
            "orig_sample": s_book_orig,
            "wood_sample": s_book_wood,
            "text_a": "The left hand reaches forward to grasp the blue hardcover notebook from the left side and lift it up.",
            "text_b": "The right hand reaches forward to open the front cover of the blue hardcover notebook and flip the pages.",
        },
    ]

    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    uniq_texts = list(dict.fromkeys([t for p in pairs for t in (p["text_a"], p["text_b"])]))
    embs = pcache.encode_prompts(uniq_texts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
    pcache.unload()

    col_specs = [
        {"key": "orig_cfg3", "title": "Orig WhiteBoard (CFG=3.0)", "cfg_scale": 3.0, "use_wood_bg": False},
        {"key": "orig_cfg75", "title": "Orig WhiteBoard (CFG=7.5)", "cfg_scale": 7.5, "use_wood_bg": False},
        {"key": "wood_cfg3", "title": "Wood Table Swap (CFG=3.0)", "cfg_scale": 3.0, "use_wood_bg": True},
        {"key": "wood_cfg75", "title": "Wood Table Swap (CFG=7.5)", "cfg_scale": 7.5, "use_wood_bg": True},
    ]

    procs, out_files = [], []
    for g_i, spec in enumerate(col_specs):
        out_f = tmp_dir / f"diag_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(target=worker_diag, args=(g_i, spec, pairs, embed_map, out_f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary = {
        "diagnostic_columns": {
            item["key"]: {
                "title": item["title"],
                "cfg_scale": item["cfg_scale"],
                "use_wood_bg": item["use_wood_bg"],
                "pairs": item["pair_metrics"],
            }
            for item in loaded
        }
    }
    json_out = OUT_VIDEO_DIR / "arctic_prior_diagnostic_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [c["title"] for c in col_specs]
    out_w, out_h = 392, 280

    for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
        all_frames = []
        for p_i, pair in enumerate(pairs):
            pid = pair["pair_id"]
            K_np = pair["orig_sample"]["K_fullimg"].numpy()
            if K_np.ndim == 3:
                K_np = K_np[0]
            top_p, bot_p = [], []
            for item in loaded:
                bg = (pair["wood_sample"] if item["use_wood_bg"] else pair["orig_sample"])["first_img"].numpy()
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
            strip_p = OUT_VIDEO_DIR / f"arctic_diag_strip_pair{p_i+1}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 115))
        mp4_p = OUT_VIDEO_DIR / f"arctic_diag_cfg_and_bgswap_{m_name}.mp4"
        write_h264_mp4(mp4_p, all_frames, fps=24.0)
        print(f"[SAVED] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
