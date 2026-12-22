#!/usr/bin/env python3
"""Clean, star-free multi-dataset (H2O, OakInk2Clip, TACO) text-switching evaluation & native 16:9 overlay videos."""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ["PATH"] = f"/root/miniconda3/envs/genmo/bin:{os.environ.get('PATH', '')}"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

REPO_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from dataset.hand_dataset import load_data
from demo.common import normalize_sample_inplace
from demo.render import render_frame
from script.build_interleaved_prompt_sidecar import COORD_PATTERN
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    build_hand_dataset,
    load_eval_model,
    parse_args,
    resolve_train_sources,
    run_generation_rollout,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def strip_coords(text: str) -> str:
    return re.sub(r"\s+", " ", COORD_PATTERN.sub("", str(text))).strip()


def render_clean_16x9_overlay(
    verts_c0: torch.Tensor,  # (L, 2, 778, 3)
    bg_rgb: np.ndarray,      # (H, W, 3) uint8
    K: np.ndarray,           # (3, 3)
    endecoder: Any,
    glctx: Any,
    device: torch.device,
    out_w: int = 416,
    out_h: int = 234,
) -> list[np.ndarray]:
    """Pure, clean 16:9 widescreen MANO mesh overlay onto first_img — no stars, no trails, no boxes."""
    H_orig, W_orig, _ = bg_rgb.shape
    sx = out_w / float(W_orig)
    sy = out_h / float(H_orig)
    bg_resized = cv2.resize(bg_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    K_scaled = K.copy().astype(np.float32)
    K_scaled[0, :] *= sx
    K_scaled[1, :] *= sy

    L = int(verts_c0.shape[0])
    verts_np = verts_c0.numpy()
    frames: list[np.ndarray] = []
    for t in range(L):
        vh_t = np.array([True, True], dtype=bool)
        for h_i in (0, 1):
            vz = verts_np[t, h_i, :, 2]
            if not (np.isfinite(vz).all() and float(vz.mean()) > 0.05):
                vh_t[h_i] = False
        if vh_t.any():
            ro = render_frame(
                verts_frame=verts_np[t],
                valid_hands=vh_t,
                endecoder=endecoder,
                K=K_scaled,
                height=out_h,
                width=out_w,
                render_device=device,
                background_rgb=bg_resized,
                glctx=glctx,
            )
            canvas = ro.overlay if ro.overlay is not None else bg_resized.copy()
        else:
            canvas = bg_resized.copy()
        frames.append(canvas)
    return frames


def assemble_clean_switch_video(
    top_row_panels: list[list[np.ndarray]],
    bot_row_panels: list[list[np.ndarray]],
    col_titles: list[str],
    prompt_top: str,
    prompt_bot: str,
    dataset_banner: str,
) -> list[np.ndarray]:
    n_cols = len(col_titles)
    L = min(len(top_row_panels[0]), len(bot_row_panels[0]))
    cell_h, cell_w, _ = top_row_panels[0][0].shape
    pad = 4
    header_h = 84
    col_h = 30
    row_banner_h = 28

    total_w = n_cols * (cell_w + pad) + pad
    total_h = header_h + col_h + 2 * (row_banner_h + cell_h + pad) + pad
    font = cv2.FONT_HERSHEY_SIMPLEX

    out: list[np.ndarray] = []
    for t in range(L):
        canvas = np.full((total_h, total_w, 3), (20, 22, 27), dtype=np.uint8)
        cv2.putText(canvas, f"{dataset_banner}  |  Frame {t + 1:03d}/{L:03d}", (14, 28), font, 0.60, (248, 248, 250), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Row 1 Text: {prompt_top[:125]}", (14, 52), font, 0.43, (175, 225, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Row 2 Text: {prompt_bot[:125]}", (14, 73), font, 0.43, (255, 205, 145), 1, cv2.LINE_AA)

        for c_i, ct in enumerate(col_titles):
            x0 = pad + c_i * (cell_w + pad)
            cv2.rectangle(canvas, (x0, header_h), (x0 + cell_w, header_h + col_h - 2), (36, 40, 50), -1)
            cv2.putText(canvas, ct, (x0 + 8, header_h + 20), font, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # Top row (Prompt 1)
        y_top_lbl = header_h + col_h
        cv2.rectangle(canvas, (pad, y_top_lbl), (total_w - pad, y_top_lbl + row_banner_h - 2), (28, 44, 58), -1)
        cv2.putText(canvas, f"[Text A] {prompt_top[:135]}", (12, y_top_lbl + 19), font, 0.43, (190, 235, 255), 1, cv2.LINE_AA)
        y_top = y_top_lbl + row_banner_h
        for c_i in range(n_cols):
            x0 = pad + c_i * (cell_w + pad)
            canvas[y_top: y_top + cell_h, x0: x0 + cell_w] = top_row_panels[c_i][t]

        # Bottom row (Prompt 2)
        y_bot_lbl = y_top + cell_h + pad
        cv2.rectangle(canvas, (pad, y_bot_lbl), (total_w - pad, y_bot_lbl + row_banner_h - 2), (56, 40, 26), -1)
        cv2.putText(canvas, f"[Text B] {prompt_bot[:135]}", (12, y_bot_lbl + 19), font, 0.43, (255, 215, 160), 1, cv2.LINE_AA)
        y_bot = y_bot_lbl + row_banner_h
        for c_i in range(n_cols):
            x0 = pad + c_i * (cell_w + pad)
            canvas[y_bot: y_bot + cell_h, x0: x0 + cell_w] = bot_row_panels[c_i][t]

        out.append(canvas)
    return out


def load_h2o_cases(cfg) -> list[dict[str, Any]]:
    """Load 4 real zero-shot H2O clips from the exact November H2O benchmark."""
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
    # Find clips matching milk / book / cappuccino / lotion or crisp tabletop scenes
    specs = [
        (
            7,
            "The right hand tilts the carton of milk over the mug to pour while the left hand stays nearby.",
            "Both hands hold the carton of milk and lift it high up above the table.",
        ),
        (
            2,
            "Both hands grasp and pull out the brown box of cappuccino, lifting it up onto the table.",
            "The right hand holds and rotates the brown box of cappuccino in place while the left hand rests.",
        ),
        (
            11,
            "Both hands hold and open the blue book on the table while the right hand traces along the page.",
            "The left hand pushes the blue book forward across the table while the right hand stays still.",
        ),
        (
            15,
            "The right hand holds and squeezes the white lotion bottle over the left hand's open palm.",
            "The left hand picks up the white lotion bottle and moves it to the left side of the table.",
        ),
    ]
    # Map seq_idx to dataset index
    idx_by_seq: dict[int, int] = {}
    for i in range(min(len(ds_h2o), 120)):
        s = ds_h2o[i]
        seq_id = int(s.get("meta", {}).get("seq_idx", -1))
        if seq_id in {7, 2, 11, 15}:
            idx_by_seq[seq_id] = i
    cases = []
    for seq_id, text_a, text_b in specs:
        ds_i = idx_by_seq.get(seq_id, seq_id % len(ds_h2o))
        s = ds_h2o[ds_i]
        cases.append({"name": f"H2O seq_{seq_id}", "sample": s, "text_a": text_a, "text_b": text_b})
    return cases


def load_source_cases(cfg, source_name: str, label_prefix: str, custom_b_fn) -> list[dict[str, Any]]:
    src = next(s for s in resolve_train_sources(cfg) if s.name == source_name)
    ds = build_hand_dataset(
        data_dir=src.data_dir,
        dataset_name=src.name,
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,  # Pure natural language without <u,v> coords!
        sliding_window=src.sliding_window,
        external_scene_root=src.external_scene_root,
        external_scene_required=src.external_scene_required,
        visual_condition=src.visual_condition,
        coordinate_sidecar_root=None,
        coordinate_text_mode="off",
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    cases = []
    stride = max(1, len(ds) // 40)
    for i in range(5, len(ds), stride):
        if len(cases) >= 4:
            break
        s = ds[i]
        cap = strip_coords(s.get("caption", ""))
        if len(cap) < 20:
            continue
        cases.append({
            "name": f"{label_prefix} #{i}",
            "sample": s,
            "text_a": cap,
            "text_b": custom_b_fn(cap),
        })
    return cases


def make_contrasting_prompt(cap: str) -> str:
    """Create a clear, natural counterfactual verb/hand instruction without any coordinates."""
    low = cap.lower()
    if "right hand" in low and "left hand" not in low:
        return "The left hand reaches out, grasps the object on the table, and lifts it high up."
    if "left hand" in low and "right hand" not in low:
        return "The right hand pushes the object away toward the back of the table."
    if "pour" in low or "tilt" in low or "wipe" in low or "brush" in low:
        return "Both hands hold the objects steady on the table without tilting or moving them."
    return "The right hand slides the object to the far right side of the table while the left hand rests."


def main():
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=device)

    sys.argv = ["train_minimal.py", "--exp", "pilot_step2a_sinkfree_interleaved", "--no-load-llm"]
    cfg = build_cfg(parse_args())

    h2o_cases = load_h2o_cases(cfg)
    oak_cases = load_source_cases(cfg, "text120_ego_oakink2clip", "OakInk2Clip", make_contrasting_prompt)
    taco_cases = load_source_cases(cfg, "text120_ego_taco", "TACO", make_contrasting_prompt)

    all_datasets = [
        ("h2o", "Zero-Shot Unseen H2O", h2o_cases),
        ("oakink2clip", "OakInk2Clip Manipulation", oak_cases),
        ("taco", "TACO Tool-Object Interaction", taco_cases),
    ]

    prompt_cache = PromptEncoderCache(device=device)
    all_texts = []
    for _, _, clist in all_datasets:
        for c in clist:
            all_texts.extend([c["text_a"], c["text_b"]])
    prompt_cache.encode_prompts(all_texts)
    prompt_cache.unload()

    model_specs = [
        {
            "key": "orig_380k",
            "title": "Orig v1 380k",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": Path("/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt"),
        },
        {
            "key": "exp1b_warm380k",
            "title": "Exp 1-B: Warm380k+Fix (10k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_warm380k_seed42" / "final_weights_only.ckpt",
        },
        {
            "key": "exp1a_scratch20k",
            "title": "Exp 1-A: Scratch+Fix (20k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_seed42" / "final_weights_only.ckpt",
        },
        {
            "key": "exp2a_routea20k",
            "title": "Exp 2-A: RouteA+Fix (20k)",
            "exp": "pilot_step2a_sinkfree_interleaved",
            "ckpt": MIRROR_ROOT / "pilot_step2a_sinkfree_interleaved_seed42" / "final_weights_only.ckpt",
        },
    ]

    # Store metrics & rendered frames for first 2 clips of each dataset
    metrics_by_ds: dict[str, dict[str, Any]] = {ds_k: {} for ds_k, _, _ in all_datasets}
    vis_panels: dict[str, dict[str, list[tuple[list[np.ndarray], list[np.ndarray]]]]] = {
        ds_k: {m["key"]: [] for m in model_specs} for ds_k, _, _ in all_datasets
    }

    for spec in model_specs:
        mk = spec["key"]
        print(f"\n=== [Multi-Dataset Clean Text-Switch] {spec['title']} ===", flush=True)
        model, _, _ = load_eval_model(spec["exp"], spec["ckpt"], device=device, ddim_steps=30, cfg_scale=2.5)
        endec = model.pipeline.endecoder
        sc_cache: dict[int, tuple[Any, ...]] = {}
        uid_counter = 0

        for ds_k, ds_label, clist in all_datasets:
            shifts_no_m0 = []
            shifts_with_m0 = []
            for c_i, c in enumerate(clist):
                uid_counter += 1
                ea = prompt_cache._cache[c["text_a"]]
                eb = prompt_cache._cache[c["text_b"]]
                seed_val = 80000 + uid_counter * 19

                # Pure plain-text switch (coord_uv=None, coord_mask=None -> zero stars, pure text!)
                oa = run_generation_rollout(
                    model, c["sample"], ea, c["text_a"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=uid_counter,
                )
                ob = run_generation_rollout(
                    model, c["sample"], eb, c["text_b"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=uid_counter,
                )
                sh_no = (oa["j3d_c0"] - ob["j3d_c0"]).norm(dim=-1).mean().item() * 1000.0
                shifts_no_m0.append(sh_no)

                # Also with mano0 supplied (matching November H2O protocol!)
                oa_m0 = run_generation_rollout(
                    model, c["sample"], ea, c["text_a"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=False, scene_cache_dict=sc_cache, sample_uid=uid_counter,
                )
                ob_m0 = run_generation_rollout(
                    model, c["sample"], eb, c["text_b"], None, None, None,
                    seed=seed_val, device=device, drop_mano0=False, scene_cache_dict=sc_cache, sample_uid=uid_counter,
                )
                sh_m0 = (oa_m0["j3d_c0"] - ob_m0["j3d_c0"]).norm(dim=-1).mean().item() * 1000.0
                shifts_with_m0.append(sh_m0)

                # Render clean 16:9 overlays for first 2 clips of each dataset (using mano0=False so pure text-to-motion is 100% clear, plus we log both!)
                if c_i < 2:
                    bg = c["sample"]["first_img"].numpy()
                    K_np = c["sample"]["K_fullimg"].numpy()
                    if K_np.ndim == 3:
                        K_np = K_np[0]
                    pa = render_clean_16x9_overlay(oa["verts_c0"], bg, K_np, endec, glctx, device)
                    pb = render_clean_16x9_overlay(ob["verts_c0"], bg, K_np, endec, glctx, device)
                    vis_panels[ds_k][mk].append((pa, pb))

            metrics_by_ds[ds_k][mk] = {
                "title": spec["title"],
                "plain_text_switch_no_mano0_mm": round(float(np.mean(shifts_no_m0)), 2),
                "plain_text_switch_with_mano0_mm": round(float(np.mean(shifts_with_m0)), 2),
            }
            print(f"  [{ds_k}] {metrics_by_ds[ds_k][mk]}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    json_path = ARTIFACT_DIR / "multi_dataset_clean_text_switch.json"
    json_path.write_text(json.dumps(metrics_by_ds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    col_titles = [m["title"] for m in model_specs]
    mkeys = [m["key"] for m in model_specs]
    for ds_k, ds_label, clist in all_datasets:
        ds_frames: list[np.ndarray] = []
        for c_i in range(2):
            c = clist[c_i]
            top_p = [vis_panels[ds_k][mk][c_i][0] for mk in mkeys]
            bot_p = [vis_panels[ds_k][mk][c_i][1] for mk in mkeys]
            clip_frames = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=col_titles,
                prompt_top=c["text_a"],
                prompt_bot=c["text_b"],
                dataset_banner=f"{ds_label} - {c['name']} (Pure Text Switch, No Coord Stars)",
            )
            ds_frames.extend(clip_frames)
            if c_i == 0:
                save_keyframe_strip(clip_frames, ARTIFACT_DIR / f"clean_strip_{ds_k}.png", indices=(10, 45, 80, 112))
        out_mp4 = OUT_VIDEO_DIR / f"clean_{ds_k}_text_switch.mp4"
        write_h264_mp4(out_mp4, ds_frames, fps=24.0)
        shutil.copy2(out_mp4, ARTIFACT_DIR / out_mp4.name)
        print(f"[SAVED] {out_mp4} ({out_mp4.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
