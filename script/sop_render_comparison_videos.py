#!/usr/bin/env python3
"""CPU-Native Shaded 3D MANO Counterfactual Comparison Video & Keyframe Strip Renderer (`gen_hand_v2`).

Obeys `AGENT.md` execution policy: runs 100% on CPU (`CUDA_VISIBLE_DEVICES=""`) with zero GPU occupancy,
using exact camera-intrinsics 3D painter's-algorithm Lambertian+headlight triangle rasterization,
fingertip motion trails, 3D target stars, and PyAV H.264 (`yuv420p`) MP4 output.

Renders 4 side-by-side diagnostic videos + keyframe strips (`with_mano0` primary contract):
  1. `sop_vis1_visprompt_target_switch_4models.{mp4,png}`:
     OakInk2 multi-object table — Deictic `"object A"` + `<TGT>` Point click on White Bottle (★ Red)
     vs click on Red Apple (★ Cyan) across:
       [NEW+ 150k | Scene v3a 100k | v3a(75k)+Reproj 12k | Scratch+Reproj 12k]
  2. `sop_vis2_four_verbs_comparison_4models.{mp4,png}`:
     HOT3D tabletop mug — Same scene & hand across 4 pure-text verbs:
       Row 1: Lift Straight Up | Row 2: Slide Rightward | Row 3: Tilt to Pour | Row 4: Hold Still
  3. `sop_vis3_handedness_and_arctic_antiprior_4models.{mp4,png}`:
     Part A (H2O Milk/Mug): Left Hand Only vs Right Hand Only
     Part B (ARCTIC Wooden Laptop): Break 100%-bimanual prior (Right Hand Only vs Left Hand Only)
  4. `sop_vis4_local_l40s_rebal50_ablation_3models.{mp4,png}`:
     Local L40S ablation `[NEW+ 150k | Strip XP/EgoDex Coarse Text 7.5k | Keep Coarse Text 7.5k]`:
     Shows WHY stripping coarse text hit 75% L/R hand switching (Row 1-2) while hijacking CFG uncond
     on pure-text multi-object target reaching (Row 3-4).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PATH"] = f"/root/miniconda3/envs/genmo/bin:{os.environ.get('PATH', '')}"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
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
from hydra.utils import instantiate

from demo.render import LEFT_COLOR, RIGHT_COLOR, _mano_faces
from script.sop_eval_text_effectiveness import (
    FINGERTIP_VERT_INDICES,
    MIRROR_ROOT,
    batched_counterfactual_rollout_on_scene,
    build_cfg,
    build_sop_benchmark_suite,
    collect_all_benchmark_prompts,
    load_model_for_sop_eval,
    load_or_encode_prompt_bank,
    lookup_3d_point_from_uv,
    parse_args,
    wrist_max_disp_mm,
)

OUT_VIS_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos/sop_comparisons_20261210")

MAIN_4_MODELS = [
    {
        "key": "new_plus_150k",
        "col_title": "NEW+ (150k, Old 112px)",
        "sub_score": "Score: 62.7",
        "exp": "step2a_full_big_puregen_nowrist",
        "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
    },
    {
        "key": "scene_v3a_100k",
        "col_title": "Scene v3a (100k, 224px)",
        "sub_score": "Score: 56.4 (Best Base)",
        "exp": "pilot_scene_v3a_hi224_noln",
        "ckpt": str(MIRROR_ROOT / "pilot_scene_v3a_hi224_noln_scratch100k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
    },
    {
        "key": "canary_from_v3a75k_12k",
        "col_title": "v3a(75k)+Reproj+OldTxt 12k",
        "sub_score": "Score: 48.5 (72ep Shrink)",
        "exp": "sop_canary_b_visprompt_3state_v3",
        "ckpt": str(MIRROR_ROOT / "sop_canary_b_from_v3a75k_reproj_12k_seed42" / "final_weights_only.ckpt"),
    },
    {
        "key": "canary_scratch_reproj_12k",
        "col_title": "Scratch+Reproj 12k (2h)",
        "sub_score": "Score: 45.6 (<TGT> 98/100!)",
        "exp": "sop_canary_b_visprompt_3state_v3",
        "ckpt": str(MIRROR_ROOT / "sop_canary_b_reproj_v3a_12k_seed42" / "final_weights_only.ckpt"),
    },
]

LOCAL_3_MODELS = [
    MAIN_4_MODELS[0],
    {
        "key": "rebal50_strip_7k5",
        "col_title": "L40S #1: Strip XP/Ego Txt (7.5k)",
        "sub_score": "Score: 42.5 (Hand 75%!, CFG Bias)",
        "exp": "step2a_stage2_rebal50_notext_coarse",
        "ckpt": "/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/step2a_stage2_rebal50_notext_coarse_30k_seed42/runs/step2a_stage2_rebal50_notext_coarse_20261208_164325/checkpoints/recovery/step00007500.ckpt",
    },
    {
        "key": "rebal50_keep_7k5",
        "col_title": "L40S #2: Keep XP/Ego Txt (7.5k)",
        "sub_score": "Score: 56.8 (Hand 50%)",
        "exp": "step2a_stage2_rebal50_keeptext_coarse",
        "ckpt": "/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs/step2a_stage2_rebal50_keeptext_coarse_30k_seed42/runs/step2a_stage2_rebal50_keeptext_coarse_20261208_164325/checkpoints/recovery/step00007500.ckpt",
    },
]


def write_h264_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float = 24.0) -> None:
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    H, W, _ = frames_rgb[0].shape
    He, We = H + (H % 2), W + (W % 2)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width = We
    stream.height = He
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "20", "preset": "fast"}
    for f in frames_rgb:
        if f.shape[0] != He or f.shape[1] != We:
            pad = np.zeros((He, We, 3), dtype=np.uint8)
            pad[: f.shape[0], : f.shape[1]] = f
            f = pad
        vf = av.VideoFrame.from_ndarray(f, format="rgb24")
        for packet in stream.encode(vf):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def draw_badge(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    fg: tuple[int, int, int] = (255, 255, 255),
    bg: tuple[int, int, int] = (18, 22, 30),
    scale: float = 0.44,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x2 = min(img.shape[1] - 2, x + tw + 10)
    y2 = min(img.shape[0] - 2, y + th + base + 7)
    y1 = max(0, y)
    x1 = max(0, x)
    roi = img[y1:y2, x1:x2]
    if roi.size > 0:
        bg_arr = np.full_like(roi, bg, dtype=np.uint8)
        img[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.22, bg_arr, 0.78, 0)
    cv2.putText(img, text, (x1 + 5, y1 + th + 3), font, scale, fg, thickness, cv2.LINE_AA)


def draw_star(
    img: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color_rgb: tuple[int, int, int],
    outline_rgb: tuple[int, int, int] = (255, 255, 255),
) -> None:
    pts = []
    for i in range(10):
        ang = -np.pi / 2 + i * np.pi / 5
        r = radius if i % 2 == 0 else radius * 0.44
        pts.append([int(round(cx + r * np.cos(ang))), int(round(cy + r * np.sin(ang)))])
    pts_np = np.array([pts], dtype=np.int32)
    cv2.fillPoly(img, pts_np, color_rgb, lineType=cv2.LINE_AA)
    cv2.polylines(img, pts_np, True, outline_rgb, thickness=2, lineType=cv2.LINE_AA)


def render_cpu_mano_frame(
    bg_resized: np.ndarray,
    verts_2h: np.ndarray,           # (2, 778, 3) in camera-0 meters
    faces_l: np.ndarray,            # (F, 3)
    faces_r: np.ndarray,            # (F, 3)
    K_scaled: np.ndarray,           # (3, 3)
) -> np.ndarray:
    """Fast, pure-CPU 3D depth-sorted Lambertian-shaded MANO hand mesh renderer (Left=Teal, Right=Coral)."""
    H, W, _ = bg_resized.shape
    mesh_layer = bg_resized.copy()
    mask_layer = np.zeros((H, W), dtype=np.uint8)

    tri_pts_2d_list = []
    tri_depth_list = []
    tri_rgb_list = []

    light_dir = np.array([-0.28, -0.38, -0.88], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    for h_idx, faces, base_col in ((0, faces_l, LEFT_COLOR), (1, faces_r, RIGHT_COLOR)):
        v = verts_2h[h_idx]  # (778, 3)
        if not np.isfinite(v).all() or float(v[:, 2].mean()) <= 0.06:
            continue
        z_safe = np.maximum(v[:, 2:3], 0.03)
        uv_px = (v / z_safe) @ K_scaled.T  # (778, 3)
        pts2 = np.round(uv_px[:, :2]).astype(np.int32)

        tri3 = v[faces]  # (F, 3, 3)
        tri_z = tri3[:, :, 2].mean(axis=1)
        valid_f = (
            (tri3[:, :, 2].min(axis=1) > 0.05)
            & (pts2[faces, 0].max(axis=1) >= 0)
            & (pts2[faces, 0].min(axis=1) < W)
            & (pts2[faces, 1].max(axis=1) >= 0)
            & (pts2[faces, 1].min(axis=1) < H)
        )
        if not np.any(valid_f):
            continue

        tri3_v = tri3[valid_f]
        n = np.cross(tri3_v[:, 1] - tri3_v[:, 0], tri3_v[:, 2] - tri3_v[:, 0])
        n_norm = np.linalg.norm(n, axis=1, keepdims=True)
        n_unit = n / np.maximum(n_norm, 1e-8)

        # Backface cull triangles pointing strictly away from camera (+Z) with small margin
        front = n_unit[:, 2] < 0.25
        if not np.any(front):
            continue

        n_f = n_unit[front]
        diff = np.clip((n_f * light_dir[None, :]).sum(axis=1), 0.0, 1.0)
        headlight = np.clip(-n_f[:, 2], 0.0, 1.0)
        intensity = np.clip(0.26 + 0.54 * diff + 0.24 * headlight, 0.20, 1.08)
        cols = np.clip(base_col[None, :] * intensity[:, None] * 255.0, 0, 255).astype(np.uint8)

        f_idx = faces[valid_f][front]
        tri_pts_2d_list.append(pts2[f_idx])
        tri_depth_list.append(tri_z[valid_f][front])
        tri_rgb_list.append(cols)

    if not tri_depth_list:
        return bg_resized.copy()

    all_pts2 = np.concatenate(tri_pts_2d_list, axis=0)
    all_z = np.concatenate(tri_depth_list, axis=0)
    all_cols = np.concatenate(tri_rgb_list, axis=0)

    # Painter's algorithm: farthest Z first, closest Z last
    order = np.argsort(-all_z)
    for idx in order:
        c = (int(all_cols[idx, 0]), int(all_cols[idx, 1]), int(all_cols[idx, 2]))
        poly = all_pts2[idx]
        cv2.fillConvexPoly(mesh_layer, poly, c, lineType=cv2.LINE_AA)
        cv2.fillConvexPoly(mask_layer, poly, 255)

    out = bg_resized.copy()
    m = mask_layer > 0
    if np.any(m):
        out[m] = np.clip(0.88 * mesh_layer[m].astype(np.float32) + 0.12 * bg_resized[m].astype(np.float32), 0, 255).astype(np.uint8)
    return out


def render_sequence_panel(
    sample: dict[str, Any],
    rollout: dict[str, torch.Tensor],
    faces_l: np.ndarray,
    faces_r: np.ndarray,
    *,
    panel_w: int = 320,
    panel_h: int = 240,
    trail_hand_idx: int | None = 1,
    trail_color: tuple[int, int, int] = (255, 110, 80),
    star_a: tuple[float, float] | None = None,
    star_b: tuple[float, float] | None = None,
    active_star: str | None = None,
    target_p3d: torch.Tensor | None = None,
    top_right_note: str = "",
) -> list[np.ndarray]:
    bg_rgb = sample["first_img"].numpy().astype(np.uint8)
    H0, W0, _ = bg_rgb.shape
    K0 = sample["K_fullimg"].numpy().astype(np.float32)
    if K0.ndim == 3:
        K0 = K0[0]

    bg_resized = cv2.resize(bg_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    K_scaled = K0.copy()
    K_scaled[0, :] *= panel_w / float(W0)
    K_scaled[1, :] *= panel_h / float(H0)

    verts_np = rollout["verts_c0"].numpy()  # (120, 2, 778, 3)
    j3d_np = rollout["j3d_c0"].numpy()      # (120, 2, 21, 3)
    L = verts_np.shape[0]

    tip_px = None
    if trail_hand_idx is not None:
        tip3 = j3d_np[:, trail_hand_idx, 8, :]  # index fingertip (120, 3)
        z_s = np.maximum(tip3[:, 2:3], 0.03)
        tip_px = (tip3 / z_s) @ K_scaled.T

    disp_l_cm = wrist_max_disp_mm(rollout["j3d_c0"], 0) / 10.0
    disp_r_cm = wrist_max_disp_mm(rollout["j3d_c0"], 1) / 10.0

    frames = []
    for t in range(L):
        canvas = render_cpu_mano_frame(bg_resized, verts_np[t], faces_l, faces_r, K_scaled)

        if tip_px is not None and t >= 1:
            cur_seg: list[list[int]] = []
            for tau in range(max(0, t - 45), t + 1):
                z_val = float(tip3[tau, 2])
                px_x, px_y = int(round(tip_px[tau, 0])), int(round(tip_px[tau, 1]))
                if z_val > 0.12 and 0 <= px_x < panel_w and 0 <= px_y < panel_h:
                    if cur_seg and (abs(px_x - cur_seg[-1][0]) + abs(px_y - cur_seg[-1][1]) > 65):
                        if len(cur_seg) >= 2:
                            cv2.polylines(canvas, [np.array(cur_seg, dtype=np.int32)], False, trail_color, 2, cv2.LINE_AA)
                        cur_seg = [[px_x, px_y]]
                    else:
                        cur_seg.append([px_x, px_y])
                else:
                    if len(cur_seg) >= 2:
                        cv2.polylines(canvas, [np.array(cur_seg, dtype=np.int32)], False, trail_color, 2, cv2.LINE_AA)
                    cur_seg = []
            if len(cur_seg) >= 2:
                cv2.polylines(canvas, [np.array(cur_seg, dtype=np.int32)], False, trail_color, 2, cv2.LINE_AA)

        if star_a is not None:
            ax, ay = int(round(star_a[0] * (panel_w - 1))), int(round(star_a[1] * (panel_h - 1)))
            draw_star(canvas, ax, ay, 11 if active_star == "A" else 7, (255, 55, 45), (255, 255, 255))
            if active_star == "A":
                cv2.circle(canvas, (ax, ay), 15, (255, 90, 80), 1, cv2.LINE_AA)
        if star_b is not None:
            bx, by = int(round(star_b[0] * (panel_w - 1))), int(round(star_b[1] * (panel_h - 1)))
            draw_star(canvas, bx, by, 11 if active_star == "B" else 7, (0, 220, 255), (20, 20, 20))
            if active_star == "B":
                cv2.circle(canvas, (bx, by), 15, (0, 220, 255), 1, cv2.LINE_AA)

        if target_p3d is not None and trail_hand_idx is not None:
            tips_t = rollout["verts_c0"][t, trail_hand_idx, FINGERTIP_VERT_INDICES, :]
            d_cm = float((tips_t - target_p3d[None, :]).norm(dim=-1).min().item() * 100.0)
            fg_c = (115, 255, 140) if d_cm < 10.0 else ((255, 230, 110) if d_cm < 20.0 else (255, 175, 165))
            draw_badge(canvas, f"3D tip->tgt: {d_cm:4.1f}cm", 5, 5, fg=fg_c, scale=0.41)
        else:
            draw_badge(canvas, f"L:{disp_l_cm:4.1f}cm  R:{disp_r_cm:4.1f}cm", 5, 5, fg=(225, 245, 255), scale=0.40)

        if top_right_note:
            draw_badge(canvas, top_right_note, 5, panel_h - 24, fg=(245, 240, 190), scale=0.39)

        frames.append(canvas)
    return frames


def compose_grid_video_and_strip(
    title_banner: str,
    col_headers: list[tuple[str, str]],
    row_labels: list[str],
    grid_panels: list[list[list[np.ndarray]]],  # [num_rows][num_cols][L]
    out_mp4: Path,
    out_png: Path,
    keyframe_indices: tuple[int, ...] = (0, 35, 75, 115),
) -> None:
    num_rows = len(grid_panels)
    num_cols = len(col_headers)
    L = len(grid_panels[0][0])
    ph, pw, _ = grid_panels[0][0][0].shape

    left_label_w = 195
    top_header_h = 74
    total_w = left_label_w + num_cols * pw
    total_h = top_header_h + num_rows * ph

    full_frames: list[np.ndarray] = []
    for t in range(L):
        canvas = np.full((total_h, total_w, 3), (18, 21, 28), dtype=np.uint8)
        # Banner + frame counter
        cv2.putText(
            canvas,
            f"{title_banner}   [Frame {t:03d}/119 | Teal=Left Hand, Coral=Right Hand]",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (255, 245, 200),
            1,
            cv2.LINE_AA,
        )
        # Column headers
        for c_idx, (c_title, c_sub) in enumerate(col_headers):
            cx = left_label_w + c_idx * pw + 8
            cv2.putText(canvas, c_title, (cx, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, c_sub, (cx, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (140, 225, 255), 1, cv2.LINE_AA)

        for r_idx in range(num_rows):
            ry = top_header_h + r_idx * ph
            cv2.line(canvas, (0, ry), (total_w, ry), (55, 62, 75), 1)
            # Multi-line row label on left gutter
            for l_i, line_str in enumerate(row_labels[r_idx].split("\n")):
                cv2.putText(
                    canvas,
                    line_str,
                    (8, ry + 26 + l_i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (235, 240, 248) if l_i == 0 else (180, 205, 230),
                    1,
                    cv2.LINE_AA,
                )
            for c_idx in range(num_cols):
                cx = left_label_w + c_idx * pw
                canvas[ry : ry + ph, cx : cx + pw] = grid_panels[r_idx][c_idx][t]
                cv2.rectangle(canvas, (cx, ry), (cx + pw - 1, ry + ph - 1), (48, 54, 66), 1)

        full_frames.append(canvas)

    write_h264_mp4(out_mp4, full_frames, fps=24.0)

    # Build keyframe summary strip PNG (stacking selected frames vertically or pick representative t=85 + t=115)
    # Better yet: show t=0 (left small reference) + 3 action keyframes (t=40, t=80, t=115) or full grid at peak action t=55 & t=105!
    kf_imgs = []
    for kf_t in keyframe_indices:
        kf_t = min(max(kf_t, 0), L - 1)
        kf_imgs.append(full_frames[kf_t])
    # Arrange 2x2 grid of keyframes so the PNG is super crisp and readable!
    if len(kf_imgs) == 4:
        top_pair = np.concatenate([kf_imgs[0], kf_imgs[1]], axis=1)
        bot_pair = np.concatenate([kf_imgs[2], kf_imgs[3]], axis=1)
        strip = np.concatenate([top_pair, bot_pair], axis=0)
    else:
        strip = np.concatenate(kf_imgs, axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def collect_rollouts_for_model(
    spec: dict[str, str],
    suite: dict[str, Any],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[SOP-Vis] Rolling out {spec['col_title']} ...", flush=True)
    model, _, _ = load_model_for_sop_eval(
        spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=10, cfg_scale=3.0
    )
    scene_cache: dict[str, tuple[Any, ...]] = {}
    out: dict[str, Any] = {}

    # 1) OakInk2_1 visual prompt target switch (Deictic Point A vs Deictic Point B + Pure Text A vs B)
    c_sp = suite["axis2_spatial"][0]  # oak2_1_bottle_vs_apple
    out["oak2_spatial"] = batched_counterfactual_rollout_on_scene(
        model,
        suite["scenes"]["oak2_1"],
        [
            {"text": c_sp["deictic_a"], "uv": c_sp["uv_a"], "use_span": True},
            {"text": c_sp["deictic_b"], "uv": c_sp["uv_b"], "use_span": True},
            {"text": c_sp["pure_a"]},
            {"text": c_sp["pure_b"]},
        ],
        embed_map=embed_map,
        span_map=span_map,
        seed=c_sp["seed"],
        device=device,
        drop_mano0=False,
        scene_cache=scene_cache,
        scene_key="oak2_1",
        cfg_scale=3.0,
    )

    # 2) HOT3D_0 4 verbs (Lift Up, Slide Right, Tilt Pour, Static Hold)
    c_vb = suite["axis3_verbs"][0]  # hot3d_0_mug_5verbs
    out["hot3d_verbs"] = batched_counterfactual_rollout_on_scene(
        model,
        suite["scenes"]["hot3d_0"],
        [
            {"text": c_vb["prompts"]["lift_up"]},
            {"text": c_vb["prompts"]["slide_right"]},
            {"text": c_vb["prompts"]["tilt_pour"]},
            {"text": c_vb["prompts"]["static_hold"]},
        ],
        embed_map=embed_map,
        span_map=span_map,
        seed=c_vb["seed"],
        device=device,
        drop_mano0=False,
        scene_cache=scene_cache,
        scene_key="hot3d_0",
        cfg_scale=3.0,
    )

    # 3) H2O_236 Left Hand vs Right Hand
    c_h2o = suite["axis1_handedness"][2]  # h2o_236_lr
    out["h2o_lr"] = batched_counterfactual_rollout_on_scene(
        model,
        suite["scenes"]["h2o_236"],
        [{"text": c_h2o["left_prompt"]}, {"text": c_h2o["right_prompt"]}],
        embed_map=embed_map,
        span_map=span_map,
        seed=c_h2o["seed"],
        device=device,
        drop_mano0=False,
        scene_cache=scene_cache,
        scene_key="h2o_236",
        cfg_scale=3.0,
    )

    # 4) ARCTIC_5 Wooden Laptop Unimanual Override (Right Only vs Left Only)
    c_arc = suite["axis4_antiprior"][0]  # arctic_5_unimanual_override
    out["arctic_lr"] = batched_counterfactual_rollout_on_scene(
        model,
        suite["scenes"]["arctic_5"],
        [{"text": c_arc["prompt_a"]}, {"text": c_arc["prompt_b"]}],
        embed_map=embed_map,
        span_map=span_map,
        seed=c_arc["seed"],
        device=device,
        drop_mano0=False,
        scene_cache=scene_cache,
        scene_key="arctic_5",
        cfg_scale=3.0,
    )

    del model
    gc.collect()
    print(f"[SOP-Vis] Finished {spec['col_title']} in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-threads", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=OUT_VIS_DIR)
    ap.add_argument("--artifact-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/cache/vis_rollouts"))
    ap.add_argument("--only-keys", nargs="*", default=None, help="If set, only compute & cache rollouts for these model keys and exit")
    ap.add_argument("--with-canary-d", action="store_true", help="Replace column 3 with Canary D (pure in-text, 20k)")
    args = ap.parse_args()
    if args.with_canary_d:
        MAIN_4_MODELS[2] = {
            "key": "canary_d_pure_intext_20k",
            "col_title": "Pure In-Text (No Side-CA) 20k",
            "sub_score": "Score: 33.9 (Deictic +57mm)",
            "exp": "sop_canary_d_pure_intext_interleaved_v3",
            "ckpt": str(MIRROR_ROOT / "sop_canary_d_pure_intext_v3a_20k_seed42" / "final_weights_only.ckpt"),
        }
        MAIN_4_MODELS[2], MAIN_4_MODELS[3] = MAIN_4_MODELS[3], MAIN_4_MODELS[2]

    torch.set_num_threads(int(args.cpu_threads))
    device = torch.device("cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "pilot_scene_v3a_hi224_noln", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec = instantiate(cfg.model.pipeline.endecoder).eval()
    faces_l = _mano_faces(endec.mano_layer_left)
    faces_r = _mano_faces(endec.mano_layer_right)

    suite = build_sop_benchmark_suite(cfg)
    prompts = collect_all_benchmark_prompts(suite)
    cache_p = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/cache/t5_sop_benchmark_bank_v1.pt")
    embed_map, span_map = load_or_encode_prompt_bank(prompts, cache_path=cache_p, device=device)

    # Deduplicate model rollouts across MAIN_4_MODELS + LOCAL_3_MODELS (6 unique checkpoints total)
    unique_specs = {m["key"]: m for m in (MAIN_4_MODELS + LOCAL_3_MODELS)}
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if args.only_keys:
        for k in args.only_keys:
            cp = args.cache_dir / f"{k}.pt"
            if not cp.is_file():
                ro_k = collect_rollouts_for_model(unique_specs[k], suite, embed_map, span_map, device)
                torch.save(ro_k, cp)
        return 0

    rollouts_by_key: dict[str, dict[str, Any]] = {}
    for k, sp in unique_specs.items():
        cp = args.cache_dir / f"{k}.pt"
        if cp.is_file():
            rollouts_by_key[k] = torch.load(cp, map_location="cpu", weights_only=False)
            print(f"[SOP-Vis] Loaded cached rollouts for {k} from {cp.name}", flush=True)
        else:
            ro_k = collect_rollouts_for_model(sp, suite, embed_map, span_map, device)
            torch.save(ro_k, cp)
            rollouts_by_key[k] = ro_k

    # ---- Render Video & Strip 1: <TGT> Visual Prompt Target Switch (4 Main Models) ----
    c_sp = suite["axis2_spatial"][0]
    sc_oak = suite["scenes"]["oak2_1"]
    p3d_a = lookup_3d_point_from_uv(sc_oak, c_sp["uv_a"])
    p3d_b = lookup_3d_point_from_uv(sc_oak, c_sp["uv_b"])

    v1_rows = [[], []]
    for m in MAIN_4_MODELS:
        ro = rollouts_by_key[m["key"]]["oak2_spatial"]
        v1_rows[0].append(
            render_sequence_panel(
                sc_oak, ro[0], faces_l, faces_r,
                trail_hand_idx=1, trail_color=(255, 75, 65),
                star_a=c_sp["uv_a"], star_b=c_sp["uv_b"], active_star="A",
                target_p3d=p3d_a, top_right_note="Prompt: Grasp object A (Red Star)",
            )
        )
        v1_rows[1].append(
            render_sequence_panel(
                sc_oak, ro[1], faces_l, faces_r,
                trail_hand_idx=1, trail_color=(0, 220, 255),
                star_a=c_sp["uv_a"], star_b=c_sp["uv_b"], active_star="B",
                target_p3d=p3d_b, top_right_note="Prompt: Grasp object A (Cyan Star)",
            )
        )

    p_v1_mp4 = args.out_dir / "sop_vis1_visprompt_target_switch_4models.mp4"
    p_v1_png = args.out_dir / "sop_vis1_visprompt_target_switch_4models.png"
    compose_grid_video_and_strip(
        "Vis 1: <TGT> Visual Point Target Switch (OakInk2 Table, Same Noise & MANO0)",
        [(m["col_title"], m["sub_score"]) for m in MAIN_4_MODELS],
        [
            "Click Top Bottle\n(Red Star *)\n\"grasps object A\nand lifts it up\"",
            "Click Lower Apple\n(Cyan Star *)\n\"grasps object A\nand lifts it up\"",
        ],
        v1_rows,
        p_v1_mp4,
        p_v1_png,
    )

    # ---- Render Video & Strip 2: 4 Verbs on Same Scene & Object (4 Main Models) ----
    sc_hot = suite["scenes"]["hot3d_0"]
    verb_notes = [
        ("Lift Straight Up\n\"grasps white mug\nand lifts straight\nup high\"", "Lift Up", (90, 255, 130)),
        ("Slide Rightward\n\"grasps white mug\nand slides right\nacross table\"", "Slide Right", (0, 215, 255)),
        ("Tilt to Pour\n\"grasps white mug\nand tilts steeply\nto pour\"", "Tilt / Pour", (255, 180, 60)),
        ("Hold Still\n\"Both hands rest\ncompletely still\nwithout moving\"", "Static Hold", (190, 190, 200)),
    ]
    v2_rows = [[] for _ in range(4)]
    for m in MAIN_4_MODELS:
        ro = rollouts_by_key[m["key"]]["hot3d_verbs"]
        for r_i, (_, short_n, t_col) in enumerate(verb_notes):
            v2_rows[r_i].append(
                render_sequence_panel(
                    sc_hot, ro[r_i], faces_l, faces_r,
                    trail_hand_idx=1, trail_color=t_col,
                    top_right_note=f"Verb: {short_n}",
                )
            )

    p_v2_mp4 = args.out_dir / "sop_vis2_four_verbs_comparison_4models.mp4"
    p_v2_png = args.out_dir / "sop_vis2_four_verbs_comparison_4models.png"
    compose_grid_video_and_strip(
        "Vis 2: Pure-Text 4 Verbs on Same Mug (HOT3D, Same Noise & MANO0)",
        [(m["col_title"], m["sub_score"]) for m in MAIN_4_MODELS],
        [vn[0] for vn in verb_notes],
        v2_rows,
        p_v2_mp4,
        p_v2_png,
    )

    # ---- Render Video & Strip 3: Handedness Switch (H2O) + ARCTIC Bimanual-Prior Override ----
    sc_h2o = suite["scenes"]["h2o_236"]
    sc_arc = suite["scenes"]["arctic_5"]
    v3_rows = [[], [], [], []]
    for m in MAIN_4_MODELS:
        ro_h = rollouts_by_key[m["key"]]["h2o_lr"]
        ro_a = rollouts_by_key[m["key"]]["arctic_lr"]
        v3_rows[0].append(render_sequence_panel(sc_h2o, ro_h[0], faces_l, faces_r, trail_hand_idx=0, trail_color=(40, 235, 210), top_right_note="H2O: LEFT hand only (Right still)"))
        v3_rows[1].append(render_sequence_panel(sc_h2o, ro_h[1], faces_l, faces_r, trail_hand_idx=1, trail_color=(255, 120, 80), top_right_note="H2O: RIGHT hand only (Left still)"))
        v3_rows[2].append(render_sequence_panel(sc_arc, ro_a[0], faces_l, faces_r, trail_hand_idx=1, trail_color=(255, 120, 80), top_right_note="ARCTIC: RIGHT hand only (Left still)"))
        v3_rows[3].append(render_sequence_panel(sc_arc, ro_a[1], faces_l, faces_r, trail_hand_idx=0, trail_color=(40, 235, 210), top_right_note="ARCTIC: LEFT hand only (Right still)"))

    p_v3_mp4 = args.out_dir / "sop_vis3_handedness_and_arctic_antiprior_4models.mp4"
    p_v3_png = args.out_dir / "sop_vis3_handedness_and_arctic_antiprior_4models.png"
    compose_grid_video_and_strip(
        "Vis 3: Left/Right Hand Switch (H2O) & Breaking ARCTIC Bimanual Prior",
        [(m["col_title"], m["sub_score"]) for m in MAIN_4_MODELS],
        [
            "H2O: Left Hand\n\"left hand grasps\ndark mug; right\nhand stays still\"",
            "H2O: Right Hand\n\"right hand grasps\nmilk carton; left\nhand stays still\"",
            "ARCTIC: Right Only\n\"right hand lifts\nlaptop; left hand\nrests still\"",
            "ARCTIC: Left Only\n\"left hand lifts\nlaptop; right hand\nrests still\"",
        ],
        v3_rows,
        p_v3_mp4,
        p_v3_png,
    )

    # ---- Render Video & Strip 4: Local L40S Rebal50 Ablation (Strip vs Keep Coarse Text) ----
    v4_rows = [[], [], [], []]
    for m in LOCAL_3_MODELS:
        ro_h = rollouts_by_key[m["key"]]["h2o_lr"]
        ro_sp = rollouts_by_key[m["key"]]["oak2_spatial"]
        v4_rows[0].append(render_sequence_panel(sc_h2o, ro_h[0], faces_l, faces_r, trail_hand_idx=0, trail_color=(40, 235, 210), top_right_note="LEFT hand only (75% win on Strip!)"))
        v4_rows[1].append(render_sequence_panel(sc_h2o, ro_h[1], faces_l, faces_r, trail_hand_idx=1, trail_color=(255, 120, 80), top_right_note="RIGHT hand only (Left stays still!)"))
        v4_rows[2].append(render_sequence_panel(sc_oak, ro_sp[2], faces_l, faces_r, trail_hand_idx=1, trail_color=(255, 75, 65), star_a=c_sp["uv_a"], star_b=c_sp["uv_b"], active_star="A", target_p3d=p3d_a, top_right_note="Pure Text: White Bottle (Top)"))
        v4_rows[3].append(render_sequence_panel(sc_oak, ro_sp[3], faces_l, faces_r, trail_hand_idx=1, trail_color=(0, 220, 255), star_a=c_sp["uv_a"], star_b=c_sp["uv_b"], active_star="B", target_p3d=p3d_b, top_right_note="Pure Text: Red Apple (Lower-Left)"))

    p_v4_mp4 = args.out_dir / "sop_vis4_local_l40s_rebal50_ablation_3models.mp4"
    p_v4_png = args.out_dir / "sop_vis4_local_l40s_rebal50_ablation_3models.png"
    compose_grid_video_and_strip(
        "Vis 4: Local L40S Ablation -- Strip vs Keep XP/EgoDex Coarse Text (7.5k)",
        [(m["col_title"], m["sub_score"]) for m in LOCAL_3_MODELS],
        [
            "Row 1: H2O Left\n\"left hand grasps\ndark mug; right\nhand rests still\"",
            "Row 2: H2O Right\n\"right hand grasps\nmilk carton; left\nhand rests still\"",
            "Row 3: Pure Text A\n\"right hand grasps\nwhite bottle at\ntop of table\"",
            "Row 4: Pure Text B\n\"right hand grasps\nred apple on\nlower-left mat\"",
        ],
        v4_rows,
        p_v4_mp4,
        p_v4_png,
    )

    if args.artifact_dir is not None:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
        for p_png in (p_v1_png, p_v2_png, p_v3_png, p_v4_png):
            shutil.copy2(p_png, args.artifact_dir / p_png.name)

    print(f"[SOP-Vis DONE] Saved 4 MP4 videos + 4 keyframe PNGs -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
