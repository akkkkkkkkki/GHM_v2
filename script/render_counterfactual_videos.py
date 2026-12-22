#!/usr/bin/env python3
"""Render side-by-side 3D MANO mesh counterfactual comparison MP4 videos & keyframe strips."""
from __future__ import annotations

import gc
import os
import shutil
import sys
from pathlib import Path
from typing import Any

# Ensure conda bin (with ffmpeg) is on PATH for H.264 encoding
os.environ["PATH"] = f"/root/miniconda3/envs/genmo/bin:{os.environ.get('PATH', '')}"

REPO_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
os.chdir(REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch

from demo.common import write_browser_compatible_rgb_video
from demo.render import render_frame
from model.conditioning.target_extractor import (
    build_referent_span_mask_from_captions,
    normalize_inline_target_tags_for_t5,
)
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    FINGERTIP_VERT_INDICES,
    MIRROR_ROOT,
    PromptEncoderCache,
    build_cfg,
    extract_hot3d_test_cases,
    extract_taco_two_object_cases,
    load_eval_model,
    parse_args,
    project_3d_to_uv,
    run_generation_rollout,
)

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def write_h264_mp4(path: Path, frames_rgb: list[np.ndarray], fps: float = 24.0) -> None:
    """Write universally playable H.264 yuv420p MP4 using PyAV (or demo.common fallback)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    H, W, _ = frames_rgb[0].shape
    H_even = H + (H % 2)
    W_even = W + (W % 2)
    try:
        import av

        container = av.open(str(path), mode="w")
        stream = container.add_stream("libx264", rate=int(round(fps)))
        stream.width = W_even
        stream.height = H_even
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for f in frames_rgb:
            if f.shape[0] != H_even or f.shape[1] != W_even:
                pad = np.zeros((H_even, W_even, 3), dtype=np.uint8)
                pad[: f.shape[0], : f.shape[1]] = f
                f = pad
            vf = av.VideoFrame.from_ndarray(f, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        return
    except Exception as exc:
        print(f"[PyAV fallback] {exc}; trying write_browser_compatible_rgb_video", flush=True)
        write_browser_compatible_rgb_video(path, frames_rgb, fps=fps)


def draw_star(img: np.ndarray, cx: int, cy: int, radius: int, color_rgb: tuple[int, int, int], outline_rgb: tuple[int, int, int] = (255, 255, 255)) -> None:
    pts = []
    for i in range(10):
        ang = -np.pi / 2 + i * np.pi / 5
        r = radius if i % 2 == 0 else radius * 0.44
        pts.append([int(round(cx + r * np.cos(ang))), int(round(cy + r * np.sin(ang)))])
    pts_np = np.array([pts], dtype=np.int32)
    cv2.fillPoly(img, pts_np, color_rgb, lineType=cv2.LINE_AA)
    cv2.polylines(img, pts_np, True, outline_rgb, thickness=2, lineType=cv2.LINE_AA)


def draw_badge(img: np.ndarray, text: str, x: int, y: int, fg=(255, 255, 255), bg=(18, 22, 28), scale: float = 0.46, thickness: int = 1) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x2 = min(img.shape[1] - 2, x + tw + 10)
    y2 = min(img.shape[0] - 2, y + th + base + 8)
    roi = img[y:y2, x:x2]
    if roi.size > 0:
        bg_arr = np.full_like(roi, bg, dtype=np.uint8)
        img[y:y2, x:x2] = cv2.addWeighted(roi, 0.25, bg_arr, 0.75, 0)
    cv2.putText(img, text, (x + 5, y + th + 3), font, scale, fg, thickness, cv2.LINE_AA)


def render_rollout_panels(
    verts_c0: torch.Tensor,          # (L, 2, 778, 3)
    j3d_c0: torch.Tensor,            # (L, 2, 21, 3)
    bg_rgb: np.ndarray,              # (H, W, 3) uint8
    K: np.ndarray,                   # (3, 3)
    endecoder: Any,
    glctx: Any,
    device: torch.device,
    out_size: int = 320,
    valid_hands: tuple[bool, bool] = (True, True),
    star_A_uv: np.ndarray | None = None,
    star_B_uv: np.ndarray | None = None,
    active_target: str | None = None,  # "A", "B", or None
    target_p3d: torch.Tensor | None = None,
    active_hand_idx: int = 1,
    trail_color: tuple[int, int, int] = (255, 90, 70),
    bottom_caption: str = "",
) -> list[np.ndarray]:
    """Render L frames of shaded 3D MANO meshes + target stars + 3D distance readout."""
    H_orig, W_orig, _ = bg_rgb.shape
    scale_x = out_size / float(W_orig)
    scale_y = out_size / float(H_orig)
    bg_resized = cv2.resize(bg_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
    K_scaled = K.copy().astype(np.float32)
    K_scaled[0, :] *= scale_x
    K_scaled[1, :] *= scale_y

    L = int(verts_c0.shape[0])
    vh_arr = np.array(valid_hands, dtype=bool)
    verts_np = verts_c0.numpy()

    # Pre-project index fingertip trajectory for smooth motion trail
    idx_tip_uv = project_3d_to_uv(j3d_c0[:, active_hand_idx, 8], torch.as_tensor(K), H_orig, W_orig)

    frames: list[np.ndarray] = []
    for t in range(L):
        # Check that at least one hand has finite positive-Z vertices in front of camera
        vh_t = vh_arr.copy()
        for h_i in (0, 1):
            if vh_t[h_i]:
                vz = verts_np[t, h_i, :, 2]
                if not (np.isfinite(vz).all() and float(vz.mean()) > 0.06):
                    vh_t[h_i] = False
        if vh_t.any():
            ro = render_frame(
                verts_frame=verts_np[t],
                valid_hands=vh_t,
                endecoder=endecoder,
                K=K_scaled,
                height=out_size,
                width=out_size,
                render_device=device,
                background_rgb=bg_resized,
                glctx=glctx,
            )
            # Soft alpha blend (88% mesh + 12% background) so tabletop context stays visible beneath hand
            canvas = bg_resized.copy()
            m = ro.mask
            if m.any():
                canvas[m] = np.clip(0.88 * ro.rgb[m].astype(np.float32) + 0.12 * bg_resized[m].astype(np.float32), 0, 255).astype(np.uint8)
        else:
            canvas = bg_resized.copy()

        # Draw fingertip trail up to frame t
        if t >= 1:
            pts_trail = []
            for tau in range(max(0, t - 45), t + 1):
                u_p, v_p = float(idx_tip_uv[tau, 0]), float(idx_tip_uv[tau, 1])
                if 0.0 <= u_p <= 1.0 and 0.0 <= v_p <= 1.0:
                    pts_trail.append([int(round(u_p * (out_size - 1))), int(round(v_p * (out_size - 1)))])
            if len(pts_trail) >= 2:
                cv2.polylines(canvas, [np.array(pts_trail, dtype=np.int32)], False, trail_color, 2, cv2.LINE_AA)

        # Draw target stars
        if star_A_uv is not None:
            ax_x = int(round(float(star_A_uv[0]) * (out_size - 1)))
            ax_y = int(round(float(star_A_uv[1]) * (out_size - 1)))
            rad_a = 12 if active_target == "A" else 8
            draw_star(canvas, ax_x, ax_y, rad_a, (255, 55, 45), (255, 255, 255))
            if active_target == "A":
                cv2.circle(canvas, (ax_x, ax_y), 16, (255, 80, 70), 1, cv2.LINE_AA)
        if star_B_uv is not None:
            bx_x = int(round(float(star_B_uv[0]) * (out_size - 1)))
            bx_y = int(round(float(star_B_uv[1]) * (out_size - 1)))
            rad_b = 12 if active_target == "B" else 8
            draw_star(canvas, bx_x, bx_y, rad_b, (0, 215, 255), (15, 15, 15))
            if active_target == "B":
                cv2.circle(canvas, (bx_x, bx_y), 16, (0, 215, 255), 1, cv2.LINE_AA)

        # Live 3D metric fingertip-to-target distance badge
        if target_p3d is not None:
            tips_t = verts_c0[t, active_hand_idx, FINGERTIP_VERT_INDICES, :]  # (5, 3)
            d_cm = float((tips_t - target_p3d[None, :]).norm(dim=-1).min().item() * 100.0)
            col_fg = (120, 255, 140) if d_cm < 10.0 else ((255, 230, 110) if d_cm < 20.0 else (255, 175, 165))
            draw_badge(canvas, f"3D tip->tgt: {d_cm:4.1f}cm", 6, 6, fg=col_fg, scale=0.43)

        if bottom_caption:
            draw_badge(canvas, bottom_caption, 6, out_size - 26, fg=(245, 245, 245), scale=0.41)

        frames.append(canvas)
    return frames


def assemble_grid_video(
    grid_panels: list[list[list[np.ndarray]]],  # [row][col][frame]
    col_titles: list[str],
    row_titles: list[str],
    top_banner: str,
) -> list[np.ndarray]:
    n_rows = len(grid_panels)
    n_cols = len(grid_panels[0])
    L = len(grid_panels[0][0])
    cell_h, cell_w, _ = grid_panels[0][0][0].shape

    top_h = 66
    col_h = 34
    left_w = 175
    pad = 4

    total_h = top_h + col_h + n_rows * (cell_h + pad) + pad
    total_w = left_w + n_cols * (cell_w + pad) + pad

    out_frames: list[np.ndarray] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for t in range(L):
        frame = np.full((total_h, total_w, 3), (18, 20, 25), dtype=np.uint8)
        # Top banner + frame progress bar
        cv2.putText(frame, top_banner, (16, 28), font, 0.62, (250, 250, 252), 2, cv2.LINE_AA)
        sub = f"Frame {t + 1:03d}/{L:03d} ({t / 24.0:4.1f}s) | Teal Mesh = Left Hand, Coral Mesh = Right Hand | Pure S0 Scene + Prompt Generation (No HaMeR/Wrist Leak)"
        cv2.putText(frame, sub, (16, 52), font, 0.43, (185, 195, 210), 1, cv2.LINE_AA)

        # Column headers
        for c_i, ctitle in enumerate(col_titles):
            x0 = left_w + pad + c_i * (cell_w + pad)
            cv2.rectangle(frame, (x0, top_h), (x0 + cell_w, top_h + col_h - 3), (34, 39, 48), -1)
            cv2.putText(frame, ctitle, (x0 + 8, top_h + 22), font, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # Row headers + cells
        for r_i in range(n_rows):
            y0 = top_h + col_h + r_i * (cell_h + pad)
            cv2.rectangle(frame, (4, y0), (left_w - 2, y0 + cell_h), (28, 32, 40), -1)
            for l_i, line in enumerate(row_titles[r_i].split("\n")):
                col_txt = (255, 115, 105) if "RED" in line or "Target A" in line else (
                    (80, 225, 255) if "CYAN" in line or "Target B" in line else (235, 240, 245)
                )
                cv2.putText(
                    frame, line, (10, y0 + 36 + l_i * 22),
                    font, 0.44, col_txt, 1, cv2.LINE_AA,
                )
            for c_i in range(n_cols):
                x0 = left_w + pad + c_i * (cell_w + pad)
                frame[y0: y0 + cell_h, x0: x0 + cell_w] = grid_panels[r_i][c_i][t]
        out_frames.append(frame)
    return out_frames


def save_keyframe_strip(frames: list[np.ndarray], out_png: Path, indices: tuple[int, ...] = (0, 35, 75, 115)) -> None:
    """Save vertical stack of 4 keyframes so static inspection sees start -> approach -> contact -> end."""
    picks = [frames[min(i, len(frames) - 1)] for i in indices]
    # Downscale slightly if very wide so PNG stays crisp and compact
    strip = np.concatenate(picks, axis=0)
    max_w = 1900
    if strip.shape[1] > max_w:
        sc = max_w / float(strip.shape[1])
        strip = cv2.resize(strip, (max_w, int(round(strip.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def main():
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=device)

    sys.argv = ["train_minimal.py", "--exp", "pilot_step2a_sinkfree_interleaved", "--no-load-llm"]
    base_cfg = build_cfg(parse_args())
    hot3d_cases = extract_hot3d_test_cases(base_cfg, max_cases=6)
    taco_cases = extract_taco_two_object_cases(base_cfg, max_cases=4)

    # Pick 2 visually clear tabletop HOT3D test scenes: #1 (multi-object tabletop) & #2 (close-up desk mug vs glasses)
    scene_A = hot3d_cases[1]
    scene_B = hot3d_cases[2]
    taco_scene = taco_cases[0]

    # Encode all needed prompts once with local T5-3B
    prompt_cache = PromptEncoderCache(device=device)
    prompts_all: list[str] = []
    for sc in (scene_A, scene_B):
        hw = sc["hand_word"]
        u_gt, v_gt = float(sc["gt_uv"][0]), float(sc["gt_uv"][1])
        u_al, v_al = float(sc["alt_uv"][0]), float(sc["alt_uv"][1])
        sc["legacy_gt_prompt"] = f"The {hw} reaches for and picks up the object <{u_gt:.4f},{v_gt:.4f}>."
        sc["legacy_alt_prompt"] = f"The {hw} reaches for and picks up the object <{u_al:.4f},{v_al:.4f}>."
        sc["interleaved_prompt"] = f"The {hw} reaches for and picks up object A."
        sc["verbs_legacy"] = [
            f"The {hw} grasps the object <{u_gt:.4f},{v_gt:.4f}> and lifts it high up.",
            f"The {hw} pushes the object <{u_gt:.4f},{v_gt:.4f}> forward away from the body.",
            f"The {hw} slides the object <{u_gt:.4f},{v_gt:.4f}> to the left across the table.",
            f"Both the left hand and the right hand hold the object <{u_gt:.4f},{v_gt:.4f}> together.",
        ]
        sc["verbs_interleaved"] = [
            f"The {hw} grasps object A and lifts it high up.",
            f"The {hw} pushes object A forward away from the body.",
            f"The {hw} slides object A to the left across the table.",
            "Both the left hand and the right hand hold object A together.",
        ]
        prompts_all.extend([sc["legacy_gt_prompt"], sc["legacy_alt_prompt"], sc["interleaved_prompt"]] + sc["verbs_legacy"] + sc["verbs_interleaved"])

    u0, v0 = float(taco_scene["sample"]["coord_ratio"][0, 0]), float(taco_scene["sample"]["coord_ratio"][0, 1])
    u1, v1 = float(taco_scene["sample"]["coord_ratio"][1, 0]), float(taco_scene["sample"]["coord_ratio"][1, 1])
    taco_scene["legacy_ab"] = taco_scene["caption_deictic"].replace("object A", f"the tool <{u0:.4f},{v0:.4f}>").replace("object B", f"the target <{u1:.4f},{v1:.4f}>")
    taco_scene["legacy_ba"] = taco_scene["caption_deictic"].replace("object A", f"the tool <{u1:.4f},{v1:.4f}>").replace("object B", f"the target <{u0:.4f},{v0:.4f}>")
    prompts_all.extend([taco_scene["caption_deictic"], taco_scene["legacy_ab"], taco_scene["legacy_ba"]])

    prompt_cache.encode_prompts(prompts_all)
    tok = prompt_cache.tokenizer
    prompt_cache.unload()

    model_specs = [
        {
            "key": "v0_orig_380k",
            "short": "Orig v1 380k (Pre-Fix)",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": Path("/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt"),
            "is_interleaved": False,
        },
        {
            "key": "exp1b_warm380k",
            "short": "Exp 1-B: Warm380k+Fix",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_warm380k_seed42" / "final_weights_only.ckpt",
            "is_interleaved": False,
        },
        {
            "key": "exp1a_scratch",
            "short": "Exp 1-A: Scratch+Fix 20k",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_seed42" / "final_weights_only.ckpt",
            "is_interleaved": False,
        },
        {
            "key": "exp2a_route_a",
            "short": "Exp 2-A: RouteA <TGT> 20k",
            "exp": "pilot_step2a_sinkfree_interleaved",
            "ckpt": MIRROR_ROOT / "pilot_step2a_sinkfree_interleaved_seed42" / "final_weights_only.ckpt",
            "is_interleaved": True,
        },
        {
            "key": "exp2b_route_b",
            "short": "Exp 2-B: RouteB MMDiT 20k",
            "exp": "pilot_step2b_mmdit_interleaved",
            "ckpt": MIRROR_ROOT / "pilot_step2b_mmdit_interleaved_seed42" / "final_weights_only.ckpt",
            "is_interleaved": True,
        },
    ]

    # Collect rendered panels across models using full 50-step DDIM sampling!
    rendered_store: dict[str, dict[str, Any]] = {}
    gt_rendered_store: dict[str, Any] = {}

    for m_idx, spec in enumerate(model_specs):
        mkey = spec["key"]
        print(f"\n[Render] Loading {spec['short']} (50-step DDIM)...", flush=True)
        model, _, _ = load_eval_model(spec["exp"], spec["ckpt"], device=device, ddim_steps=50, cfg_scale=2.5)
        endec = model.pipeline.endecoder
        is_inter = spec["is_interleaved"]
        sc_cache: dict[int, tuple[Any, ...]] = {}
        rendered_store[mkey] = {"short": spec["short"]}

        # Render GT panels once on first loaded endecoder
        if m_idx == 0:
            for tag, sc in (("sceneA", scene_A), ("sceneB", scene_B)):
                bg = sc["sample"]["first_img"].numpy()
                K_np = sc["sample"]["K_fullimg"].numpy()
                vh_gt = (bool(sc["hand_valid"][:, 0].any()), bool(sc["hand_valid"][:, 1].any()))
                gt_rendered_store[tag] = render_rollout_panels(
                    sc["gt_verts_c0"], sc["gt_j3d_c0"], bg, K_np, endec, glctx, device,
                    out_size=296, valid_hands=vh_gt,
                    star_A_uv=sc["gt_uv"].numpy(), star_B_uv=sc["alt_uv"].numpy(),
                    active_target="A", target_p3d=sc["gt_p3d"], active_hand_idx=sc["active_hand"],
                    trail_color=(90, 255, 120), bottom_caption="Real Human GT (-> RED A)",
                )

        cm_1 = torch.ones((1,), dtype=torch.bool)
        # 1) Unseen HOT3D Scene A & Scene B (no mano0) + Scene B (with mano0)
        for uid, (tag, sc) in enumerate((("sceneA", scene_A), ("sceneB", scene_B))):
            p_gt = sc["interleaved_prompt"] if is_inter else sc["legacy_gt_prompt"]
            p_al = sc["interleaved_prompt"] if is_inter else sc["legacy_alt_prompt"]
            sp_1 = (
                build_referent_span_mask_from_captions(tok, [p_gt], num_slots=1, max_text_len=77, device=torch.device("cpu"))[0]
                if is_inter else None
            )
            e_gt = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_gt])[0]]
            e_al = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_al])[0]]
            seed_sc = 50000 + (uid + 1) * 17
            bg = sc["sample"]["first_img"].numpy()
            K_np = sc["sample"]["K_fullimg"].numpy()

            o_A = run_generation_rollout(
                model, sc["sample"], e_gt, p_gt, sc["gt_uv"].view(1, 2), cm_1, sp_1,
                seed=seed_sc, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            o_B = run_generation_rollout(
                model, sc["sample"], e_al, p_al, sc["alt_uv"].view(1, 2), cm_1, sp_1,
                seed=seed_sc, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            rendered_store[mkey][f"{tag}_toA"] = render_rollout_panels(
                o_A["verts_c0"], o_A["j3d_c0"], bg, K_np, endec, glctx, device,
                out_size=296, star_A_uv=sc["gt_uv"].numpy(), star_B_uv=sc["alt_uv"].numpy(),
                active_target="A", target_p3d=sc["gt_p3d"], active_hand_idx=sc["active_hand"],
                trail_color=(255, 75, 65), bottom_caption="Click RED Star A",
            )
            rendered_store[mkey][f"{tag}_toB"] = render_rollout_panels(
                o_B["verts_c0"], o_B["j3d_c0"], bg, K_np, endec, glctx, device,
                out_size=296, star_A_uv=sc["gt_uv"].numpy(), star_B_uv=sc["alt_uv"].numpy(),
                active_target="B", target_p3d=sc["alt_p3d"], active_hand_idx=sc["active_hand"],
                trail_color=(0, 215, 255), bottom_caption="Click CYAN Star B",
            )

            # With mano0 retained on Scene B (close-up desk where real resting hands are visible at frame 0!)
            if tag == "sceneB":
                o_Am0 = run_generation_rollout(
                    model, sc["sample"], e_gt, p_gt, sc["gt_uv"].view(1, 2), cm_1, sp_1,
                    seed=seed_sc, device=device, drop_mano0=False, scene_cache_dict=sc_cache, sample_uid=uid,
                )
                o_Bm0 = run_generation_rollout(
                    model, sc["sample"], e_al, p_al, sc["alt_uv"].view(1, 2), cm_1, sp_1,
                    seed=seed_sc, device=device, drop_mano0=False, scene_cache_dict=sc_cache, sample_uid=uid,
                )
                rendered_store[mkey]["sceneB_m0_toA"] = render_rollout_panels(
                    o_Am0["verts_c0"], o_Am0["j3d_c0"], bg, K_np, endec, glctx, device,
                    out_size=310, star_A_uv=sc["gt_uv"].numpy(), star_B_uv=sc["alt_uv"].numpy(),
                    active_target="A", target_p3d=sc["gt_p3d"], active_hand_idx=sc["active_hand"],
                    trail_color=(255, 75, 65), bottom_caption="With mano0 -> RED Star A",
                )
                rendered_store[mkey]["sceneB_m0_toB"] = render_rollout_panels(
                    o_Bm0["verts_c0"], o_Bm0["j3d_c0"], bg, K_np, endec, glctx, device,
                    out_size=310, star_A_uv=sc["gt_uv"].numpy(), star_B_uv=sc["alt_uv"].numpy(),
                    active_target="B", target_p3d=sc["alt_p3d"], active_hand_idx=sc["active_hand"],
                    trail_color=(0, 215, 255), bottom_caption="With mano0 -> CYAN Star B",
                )

            # 4 counterfactual verbs on Scene B (close-up desk mug)
            if tag == "sceneB":
                v_list = sc["verbs_interleaved"] if is_inter else sc["verbs_legacy"]
                v_short = ["Grasp & LIFT HIGH", "PUSH FORWARD", "SLIDE LEFT", "BOTH HANDS HOLD"]
                v_panels = []
                for v_i, v_str in enumerate(v_list):
                    v_emb = prompt_cache._cache[normalize_inline_target_tags_for_t5([v_str])[0]]
                    v_sp = (
                        build_referent_span_mask_from_captions(tok, [v_str], num_slots=1, max_text_len=77, device=torch.device("cpu"))[0]
                        if is_inter else None
                    )
                    vo = run_generation_rollout(
                        model, sc["sample"], v_emb, v_str, sc["gt_uv"].view(1, 2), cm_1, v_sp,
                        seed=seed_sc + 5, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=uid,
                    )
                    v_panels.append(
                        render_rollout_panels(
                            vo["verts_c0"], vo["j3d_c0"], bg, K_np, endec, glctx, device,
                            out_size=288, star_A_uv=sc["gt_uv"].numpy(), star_B_uv=None,
                            active_target="A", target_p3d=sc["gt_p3d"], active_hand_idx=sc["active_hand"],
                            trail_color=(255, 195, 50), bottom_caption=v_short[v_i],
                        )
                    )
                rendered_store[mkey]["verbs"] = v_panels

        # 2) TACO 2-Object Role Swap (Object A <-> Object B)
        s_t = taco_scene["sample"]
        uv_ab = s_t["coord_ratio"][:2].clone()
        uv_ba = uv_ab[[1, 0]].clone()
        cm_2 = torch.ones((2,), dtype=torch.bool)
        p_ab = taco_scene["caption_deictic"] if is_inter else taco_scene["legacy_ab"]
        p_ba = taco_scene["caption_deictic"] if is_inter else taco_scene["legacy_ba"]
        sp_2 = s_t["target_token_span_mask"][:2].clone() if is_inter else None
        e_ab = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_ab])[0]]
        e_ba = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_ba])[0]]
        bg_t = s_t["first_img"].numpy()
        K_t = s_t["K_fullimg"].numpy()
        o_ab = run_generation_rollout(
            model, s_t, e_ab, p_ab, uv_ab, cm_2, sp_2,
            seed=70013, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=99,
        )
        o_ba = run_generation_rollout(
            model, s_t, e_ba, p_ba, uv_ba, cm_2, sp_2,
            seed=70013, device=device, drop_mano0=True, scene_cache_dict=sc_cache, sample_uid=99,
        )
        rendered_store[mkey]["taco_ab"] = render_rollout_panels(
            o_ab["verts_c0"], o_ab["j3d_c0"], bg_t, K_t, endec, glctx, device,
            out_size=300, star_A_uv=uv_ab[0].numpy(), star_B_uv=uv_ab[1].numpy(),
            active_target="A", target_p3d=taco_scene["p3d_A"], active_hand_idx=1,
            trail_color=(255, 85, 65), bottom_caption="Normal: Use RED A on CYAN B",
        )
        rendered_store[mkey]["taco_ba"] = render_rollout_panels(
            o_ba["verts_c0"], o_ba["j3d_c0"], bg_t, K_t, endec, glctx, device,
            out_size=300, star_A_uv=uv_ab[0].numpy(), star_B_uv=uv_ab[1].numpy(),
            active_target="B", target_p3d=taco_scene["p3d_B"], active_hand_idx=1,
            trail_color=(0, 215, 255), bottom_caption="Swapped: Use CYAN B on RED A",
        )

        del model
        gc.collect()
        torch.cuda.empty_cache()

    mkeys = [s["key"] for s in model_specs]
    mshorts = [s["short"] for s in model_specs]

    # --- Assemble Video 1: Unseen HOT3D/test Target Click Switching (2 scenes concatenated, 240 frames = 10s) ---
    v1_frames: list[np.ndarray] = []
    for tag, scene_label in (("sceneB", "Unseen HOT3D/test Desk Scene #2"), ("sceneA", "Unseen HOT3D/test Tabletop Scene #1")):
        # For Row 2 GT reference, keep GT panel with clear note that GT video only has one true target (RED A)
        row_A = [gt_rendered_store[tag]] + [rendered_store[mk][f"{tag}_toA"] for mk in mkeys]
        row_B = [gt_rendered_store[tag]] + [rendered_store[mk][f"{tag}_toB"] for mk in mkeys]
        v1_part = assemble_grid_video(
            grid_panels=[row_A, row_B],
            col_titles=["Real Human GT (Ref)"] + mshorts,
            row_titles=[
                "Prompt 1:\nPick up Object A\n(RED Star)\n[Same Noise]",
                "Prompt 2:\nPick up Object B\n(CYAN Star)\n[Same Noise]",
            ],
            top_banner=f"Counterfactual Target Click Switch (No mano0) — {scene_label}",
        )
        v1_frames.extend(v1_part)

    p_v1 = OUT_VIDEO_DIR / "video1_hot3d_target_switch_no_mano0.mp4"
    write_h264_mp4(p_v1, v1_frames, fps=24.0)
    shutil.copy2(p_v1, ARTIFACT_DIR / p_v1.name)
    save_keyframe_strip(v1_frames[:120], ARTIFACT_DIR / "strip1_hot3d_target_switch_scene2.png", indices=(5, 45, 85, 115))

    # --- Assemble Video 2: Target Click Switching WITH Initial Hand Pose `mano0` Enabled ---
    v2_frames = assemble_grid_video(
        grid_panels=[
            [rendered_store[mk]["sceneB_m0_toA"] for mk in mkeys],
            [rendered_store[mk]["sceneB_m0_toB"] for mk in mkeys],
        ],
        col_titles=mshorts,
        row_titles=[
            "With Frame-0 Hand\n(mano0 ON)\n-> Click RED Star A",
            "With Frame-0 Hand\n(mano0 ON)\n-> Click CYAN Star B",
        ],
        top_banner="Realistic Deployment WITH Initial Hand Pose (mano0=ON): Does Model Ignore Click Due to Pose Inertia?",
    )
    p_v2 = OUT_VIDEO_DIR / "video2_hot3d_target_switch_with_mano0.mp4"
    write_h264_mp4(p_v2, v2_frames, fps=24.0)
    shutil.copy2(p_v2, ARTIFACT_DIR / p_v2.name)
    save_keyframe_strip(v2_frames, ARTIFACT_DIR / "strip2_hot3d_with_mano0.png", indices=(0, 45, 85, 115))

    # --- Assemble Video 3: Same Scene + Same Target A, 4 Counterfactual Action Verbs ---
    v3_frames = assemble_grid_video(
        grid_panels=[rendered_store[mk]["verbs"] for mk in mkeys],
        col_titles=[
            "Verb 1: Grasp & LIFT HIGH UP",
            "Verb 2: PUSH FORWARD away",
            "Verb 3: SLIDE LEFT on table",
            "Verb 4: BOTH HANDS hold",
        ],
        row_titles=[
            "Orig v1 380k\n(Pre-Bugfix)",
            "Exp 1-B (10k)\nWarm380k+Fix",
            "Exp 1-A (20k)\nScratch TextFix",
            "Exp 2-A (20k)\nRouteA <TGT>",
            "Exp 2-B (20k)\nRouteB MMDiT",
        ],
        top_banner="Counterfactual Verb Switching (Same Unseen Scene + Same RED Star Target + Same Noise, Only Verb Changes)",
    )
    p_v3 = OUT_VIDEO_DIR / "video3_hot3d_verb_switching_4actions.mp4"
    write_h264_mp4(p_v3, v3_frames, fps=24.0)
    shutil.copy2(p_v3, ARTIFACT_DIR / p_v3.name)
    save_keyframe_strip(v3_frames, ARTIFACT_DIR / "strip3_verb_switching.png", indices=(20, 60, 95, 118))

    # --- Assemble Video 4: 2-Object TACO Role Swapping (Object A <-> Object B) ---
    v4_frames = assemble_grid_video(
        grid_panels=[
            [rendered_store[mk]["taco_ab"] for mk in mkeys],
            [rendered_store[mk]["taco_ba"] for mk in mkeys],
        ],
        col_titles=mshorts,
        row_titles=[
            "Order 1 (Normal):\nUse Object A (RED)\non Object B (CYAN)",
            "Order 2 (Swapped):\nUse Object B (CYAN)\non Object A (RED)",
        ],
        top_banner=f"2-Object TACO Role Swap Test: \"{taco_scene['caption_deictic'][:78]}\"",
    )
    p_v4 = OUT_VIDEO_DIR / "video4_taco_2object_role_swap.mp4"
    write_h264_mp4(p_v4, v4_frames, fps=24.0)
    shutil.copy2(p_v4, ARTIFACT_DIR / p_v4.name)
    save_keyframe_strip(v4_frames, ARTIFACT_DIR / "strip4_taco_role_swap.png", indices=(10, 50, 85, 115))

    print("\n[ALL 4 VIDEOS RENDERED SUCCESSFULLY]", flush=True)
    for p in (p_v1, p_v2, p_v3, p_v4):
        print(f"  {p} ({p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
