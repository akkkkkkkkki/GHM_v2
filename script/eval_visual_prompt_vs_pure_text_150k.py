#!/usr/bin/env python3
"""Direct 4-Column Comparison on NEW+ 150k: Pure Text vs Interleaved Visual+3D Prompts (Point & BBox).

Columns (all using NEW+: Cont Full16 150k checkpoint, fixed 120 frames, static cam):
  Col 1: Pure Text Only (No Point/Box)
  Col 2: Aligned Noun + 2D Point ("... the <noun> (object A) ..." + click (u, v))
  Col 3: Deictic "object A" + 2D Point ("... object A ..." + click (u, v), zero object class noun!)
  Col 4: Deictic "object A" + 2D BBox  ("... object A ..." + [u1, v1, u2, v2] box, zero object class noun!)
"""
from __future__ import annotations

import copy
import contextlib
import io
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

from dataset.runtime.batching import collate_by_dataset_and_length
from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from script.eval_fixed120_multidataset_notaco import override_sample_to_fixed_120, summarize_motion_pair
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    FINGERTIP_VERT_INDICES,
    MIRROR_ROOT,
    PromptEncoderCache,
    _to_device,
    build_cfg,
    build_hand_dataset,
    load_eval_model,
    parse_args,
    resolve_val_sources,
)
from script.render_counterfactual_videos import save_keyframe_strip, write_h264_mp4

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")


def lookup_3d_point_from_uv(sample: dict[str, Any], uv: tuple[float, float]) -> torch.Tensor:
    xyz = sample["xyzmap"].float()  # (Hz, Wz, 3)
    Hz, Wz, _ = xyz.shape
    u_px = int(round(min(max(uv[0], 0.0), 1.0) * (Wz - 1)))
    v_px = int(round(min(max(uv[1], 0.0), 1.0) * (Hz - 1)))
    patch = xyz[max(0, v_px - 4): min(Hz, v_px + 5), max(0, u_px - 4): min(Wz, u_px + 5)].reshape(-1, 3)
    ok = torch.isfinite(patch).all(dim=-1) & (patch[:, 2] > 0.1)
    if bool(ok.any()):
        return patch[ok].median(dim=0).values
    return torch.zeros(3, dtype=torch.float32)


def min_hand_dist_to_3d_mm(verts_c0: torch.Tensor, hand_idx: int, p3d: torch.Tensor) -> float:
    if float(p3d.norm().item()) < 1e-3:
        return -1.0
    tips = verts_c0[15:, hand_idx, FINGERTIP_VERT_INDICES, :]  # (L-15, 5, 3)
    return round(float((tips - p3d[None, None, :]).norm(dim=-1).min().item() * 1000.0), 1)


@torch.no_grad()
def rollout_with_visual_prompt(
    model,
    raw_sample: dict[str, Any],
    text_embed: torch.Tensor,
    caption_str: str,
    *,
    uv: tuple[float, float] | None,
    bbox: tuple[float, float, float, float] | None,
    span_mask: torch.Tensor | None,
    seed: int,
    device: torch.device,
    drop_mano0: bool,
    scene_cache_dict: dict[int, tuple[Any, ...]],
    sample_uid: int,
) -> dict[str, torch.Tensor]:
    s = copy.deepcopy(raw_sample)
    s["caption"] = caption_str
    s["has_text"] = True
    s["text_embed"] = text_embed.clone()
    s.setdefault("mask", {})["has_text"] = True

    if uv is not None:
        s["coord_ratio"] = torch.tensor([[uv[0], uv[1]]], dtype=torch.float32)
        s["coord_mask"] = torch.tensor([True], dtype=torch.bool)
        s["has_coord"] = True
    else:
        s["coord_ratio"] = torch.zeros((1, 2), dtype=torch.float32)
        s["coord_mask"] = torch.zeros((1,), dtype=torch.bool)
        s["has_coord"] = False

    if span_mask is not None:
        s["target_token_span_mask"] = span_mask.clone().bool()
    else:
        s.pop("target_token_span_mask", None)

    batch = collate_by_dataset_and_length([s])
    batch = _to_device(batch, device)
    batch["mode"] = "generation"
    batch.pop("wrist", None)
    if "has_wrist_mask" in batch.get("mask", {}):
        batch["mask"]["has_wrist_mask"] = torch.zeros_like(batch["mask"]["has_wrist_mask"])
    if "has_f_imgseq_mask" in batch.get("mask", {}):
        batch["mask"]["has_f_imgseq_mask"] = torch.zeros_like(batch["mask"]["has_f_imgseq_mask"])

    if bbox is not None:
        batch["target_bbox"] = torch.tensor([[[bbox[0], bbox[1], bbox[2], bbox[3]]]], dtype=torch.float32, device=device)
        batch["target_bbox_mask"] = torch.tensor([[True]], dtype=torch.bool, device=device)

    if sample_uid in scene_cache_dict:
        st_tok, st_xyz, st_sz = scene_cache_dict[sample_uid]
        batch["_scene_tokens_unmasked"] = st_tok
        batch["_scene_xyz_resized_unmasked"] = st_xyz
        batch["_scene_spatial_size_cached"] = st_sz

    with contextlib.redirect_stdout(io.StringIO()):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model.prepare_batch(batch, mode=None)
    if sample_uid not in scene_cache_dict:
        scene_cache_dict[sample_uid] = (
            batch.get("_scene_tokens_unmasked"),
            batch.get("_scene_xyz_resized_unmasked"),
            batch.get("_scene_spatial_size_cached"),
        )

    cond_cfg = model.model_cfg.get("condition_mask", {})
    batch = model.create_condition_mask(batch, cond_mask_cfg=cond_cfg, mode=None, train=False)
    if bbox is not None:
        batch["target_bbox"] = torch.tensor([[[bbox[0], bbox[1], bbox[2], bbox[3]]]], dtype=torch.float32, device=device)
        batch["target_bbox_mask"] = torch.tensor([[True]], dtype=torch.bool, device=device)
    if drop_mano0 and batch.get("mano0_tokens") is not None:
        batch["mano0_tokens"] = model.mano0_empty_token.expand(int(batch["B"]), -1, -1).to(
            device=device, dtype=batch["mano0_tokens"].dtype
        )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model.pipeline.forward(batch, train=False)

    decode_dict = outputs["decode_dict"]
    pred_c0 = _get_pred_mano_params_in_first_raw_camera(batch, decode_dict, detach_orientation=False)
    geom_c0 = model.pipeline.endecoder.mano_forward(**pred_c0)
    return {
        "j3d_c0": geom_c0["joints"][0].detach().cpu(),
        "verts_c0": geom_c0["verts"][0].detach().cpu(),
        "transl_c0": pred_c0["transl"][0].detach().cpu(),
    }


def draw_subtle_prompt_cue(bg_rgb: np.ndarray, mode_key: str, uv: tuple[float, float], bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Draw a very subtle, thin green indicator ONLY on Point/Box columns so the viewer sees where the click/box is without covering the object."""
    if mode_key == "pure_text":
        return bg_rgb
    im = bg_rgb.copy()
    H, W = im.shape[:2]
    if "box" in mode_key:
        x1, y1 = int(round(bbox[0] * (W - 1))), int(round(bbox[1] * (H - 1)))
        x2, y2 = int(round(bbox[2] * (W - 1))), int(round(bbox[3] * (H - 1)))
        cv2.rectangle(im, (x1, y1), (x2, y2), (40, 235, 120), 2, lineType=cv2.LINE_AA)
    else:
        cx, cy = int(round(uv[0] * (W - 1))), int(round(uv[1] * (H - 1)))
        cv2.circle(im, (cx, cy), 6, (40, 235, 120), 2, lineType=cv2.LINE_AA)
        cv2.circle(im, (cx, cy), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    return im


def build_benchmarks(cfg) -> list[dict[str, Any]]:
    val_src = resolve_val_sources(cfg)[0]
    ds_hot = build_hand_dataset(
        data_dir=val_src.data_dir, dataset_name=val_src.name, cfg=cfg, max_frames=120,
        force_no_text=False, visual_condition=val_src.visual_condition,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_h2o = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train",
        dataset_name="h2o", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_oak = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5/oakink2clip/val",
        dataset_name="oakink2clip", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )

    return [
        {
            "case_id": "oakink2_pure_visual_target_switch",
            "render_wh": (416, 234),
            "banner": "OakInk2Clip/val #1: Same Right Hand -> Top White Bottle vs Lower-Left Red Apple (Fixed 120f)",
            "sample": override_sample_to_fixed_120(ds_oak[1], 120),
            "hand_a": 1,
            "uv_a": (0.50, 0.19),
            "bbox_a": (0.46, 0.12, 0.54, 0.27),
            "pure_a": "The right hand reaches forward, grasps the white bottle at the top of the table, and lifts it up.",
            "aligned_a": "The right hand reaches forward, grasps the white bottle (object A), and lifts it up.",
            "deictic_a": "The right hand reaches forward, grasps object A, and lifts it up.",
            "hand_b": 1,
            "uv_b": (0.39, 0.66),
            "bbox_b": (0.34, 0.59, 0.43, 0.73),
            "pure_b": "The right hand reaches forward, grasps the red apple on the mat, and lifts it up.",
            "aligned_b": "The right hand reaches forward, grasps the red apple (object A), and lifts it up.",
            "deictic_b": "The right hand reaches forward, grasps object A, and lifts it up.",
        },
        {
            "case_id": "h2o_milk_slide_and_cap_twist",
            "render_wh": (416, 234),
            "banner": "Zero-Shot H2O #310: Milk Carton Slide vs Cap Twist (Does Visual Prompt Fix Hesitation / Mid-Air Pinch?)",
            "sample": override_sample_to_fixed_120(ds_h2o[236], 120),
            "hand_a": 1,
            "uv_a": (0.51, 0.45),
            "bbox_a": (0.45, 0.33, 0.58, 0.60),
            "pure_a": "The right hand reaches out, grasps the blue-and-white milk carton, and slides it horizontally rightward across the table.",
            "aligned_a": "The right hand reaches out, grasps the blue-and-white milk carton (object A), and slides it horizontally rightward across the table.",
            "deictic_a": "The right hand reaches out, grasps object A, and slides it horizontally rightward across the table.",
            "hand_b": 1,
            "uv_b": (0.50, 0.37),
            "bbox_b": (0.47, 0.34, 0.54, 0.41),
            "pure_b": "The right hand reaches out, pinches the small cap on top of the blue-and-white milk carton, and twists it to unscrew.",
            "aligned_b": "The right hand reaches out, pinches the small cap (object A), and twists it to unscrew.",
            "deictic_b": "The right hand reaches out, pinches object A, and twists it to unscrew.",
        },
        {
            "case_id": "hot3d_far_mug_pour_vs_left_marker",
            "render_wh": (312, 312),
            "banner": "HOT3D/test #0: Far Back-Right Mug Tilt/Pour vs Left White Marker Lift (Fixed 120f)",
            "sample": override_sample_to_fixed_120(ds_hot[0], 120),
            "hand_a": 1,
            "uv_a": (0.85, 0.91),
            "bbox_a": (0.80, 0.85, 0.91, 0.97),
            "pure_a": "The right hand reaches forward, grasps the white bowl on the right corner of the table, and tilts it sideways to pour.",
            "aligned_a": "The right hand reaches forward, grasps the white bowl (object A), and tilts it sideways to pour.",
            "deictic_a": "The right hand reaches forward, grasps object A, and tilts it sideways to pour.",
            "hand_b": 0,
            "uv_b": (0.60, 0.73),
            "bbox_b": (0.58, 0.71, 0.64, 0.75),
            "pure_b": "The left hand reaches forward, picks up the white marker on the left side of the table, and lifts it up.",
            "aligned_b": "The left hand reaches forward, picks up the white marker (object A), and lifts it up.",
            "deictic_b": "The left hand reaches forward, picks up object A, and lifts it up.",
        },
        {
            "case_id": "oakink2_plate_vs_outoffov_spoon",
            "render_wh": (416, 234),
            "banner": "OakInk2Clip/val #4: Left Hand Slide Plate vs Out-of-FOV Right Hand Grab Spoon in Orange Cup",
            "sample": override_sample_to_fixed_120(ds_oak[4], 120),
            "hand_a": 0,
            "uv_a": (0.60, 0.50),
            "bbox_a": (0.50, 0.37, 0.69, 0.63),
            "pure_a": "The left hand grasps the white plate rim and slides the plate rightward onto the gray placemat.",
            "aligned_a": "The left hand grasps the white plate (object A) and slides it rightward onto the gray placemat.",
            "deictic_a": "The left hand grasps object A and slides it rightward onto the gray placemat.",
            "hand_b": 1,
            "uv_b": (0.89, 0.64),
            "bbox_b": (0.84, 0.56, 0.96, 0.74),
            "pure_b": "The right hand reaches in, grasps the wooden spoon from the orange cup on the right, and stirs over the plate.",
            "aligned_b": "The right hand reaches in, grasps the wooden spoon (object A), and stirs over the plate.",
            "deictic_b": "The right hand reaches in, grasps object A, and stirs over the plate.",
        },
    ]


def worker_col(
    gpu_id: int,
    col_spec: dict[str, Any],
    cases: list[dict[str, Any]],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    out_f: Path,
):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    ckpt_path = MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"
    model, _, ckpt_step = load_eval_model("step2a_full_big_puregen_nowrist", ckpt_path, device=device, ddim_steps=30, cfg_scale=3.0)
    sc_cache: dict[int, tuple[Any, ...]] = {}
    c_metrics: dict[str, Any] = {}
    c_verts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    mode_key = col_spec["key"]
    for c_i, case in enumerate(cases):
        cid = case["case_id"]
        c_metrics[cid] = {}
        c_verts[cid] = {}
        seed_val = 88000 + (c_i + 1) * 43
        uid = c_i + 1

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
        elif mode_key == "deictic_box":
            txt_a, txt_b = case["deictic_a"], case["deictic_b"]
            uv_a, uv_b = case["uv_a"], case["uv_b"]
            bbox_a, bbox_b = case["bbox_a"], case["bbox_b"]
            span_a, span_b = span_map[txt_a], span_map[txt_b]
        else:
            raise ValueError(mode_key)

        p3d_a = lookup_3d_point_from_uv(case["sample"], case["uv_a"])
        p3d_b = lookup_3d_point_from_uv(case["sample"], case["uv_b"])

        for m_name, drop_m0 in (("with_mano0", False), ("no_mano0", True)):
            oa = rollout_with_visual_prompt(
                model, case["sample"], embed_map[txt_a], txt_a,
                uv=uv_a, bbox=bbox_a, span_mask=span_a,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            ob = rollout_with_visual_prompt(
                model, case["sample"], embed_map[txt_b], txt_b,
                uv=uv_b, bbox=bbox_b, span_mask=span_b,
                seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
            )
            m_dict = summarize_motion_pair(oa, ob)
            m_dict["min_fingertip_dist_to_targetA_mm"] = min_hand_dist_to_3d_mm(oa["verts_c0"], case["hand_a"], p3d_a)
            m_dict["min_fingertip_dist_to_targetB_mm"] = min_hand_dist_to_3d_mm(ob["verts_c0"], case["hand_b"], p3d_b)
            c_metrics[cid][m_name] = m_dict
            c_verts[cid][m_name] = (oa["verts_c0"], ob["verts_c0"])

    torch.save({
        "key": col_spec["key"],
        "title": col_spec["title"],
        "step": ckpt_step,
        "case_metrics": c_metrics,
        "case_verts": c_verts,
    }, out_f)
    print(f"[GPU {gpu_id}] Finished {col_spec['title']} in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/visprompt_vs_pure_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    cases = build_benchmarks(cfg)

    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    all_txts = []
    for c in cases:
        all_txts.extend([c["pure_a"], c["pure_b"], c["aligned_a"], c["aligned_b"], c["deictic_a"], c["deictic_b"]])
    uniq_texts = list(dict.fromkeys(all_txts))
    embs = pcache.encode_prompts(uniq_texts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
    span_map = {}
    for t in uniq_texts:
        sm = build_referent_span_mask_from_captions(
            pcache.tokenizer, [t], num_slots=1, max_text_len=77, device=torch.device("cpu")
        )[0]  # (1, 77)
        span_map[t] = sm
    pcache.unload()

    col_specs = [
        {"key": "pure_text", "title": "Col 1: Pure Text (No Point/Box)"},
        {"key": "aligned_point", "title": "Col 2: Noun + 2D Point Click"},
        {"key": "deictic_point", "title": "Col 3: Deictic 'object A' + Point"},
        {"key": "deictic_box", "title": "Col 4: Deictic 'object A' + BBox"},
    ]

    procs, out_files = [], []
    for g_i, spec in enumerate(col_specs):
        out_f = tmp_dir / f"vp_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(target=worker_col, args=(g_i, spec, cases, embed_map, span_map, out_f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary = {
        "columns": {
            item["key"]: {"title": item["title"], "cases": item["case_metrics"]}
            for item in loaded
        }
    }
    json_out = OUT_VIDEO_DIR / "visprompt_vs_puretext_150k_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [c["title"] for c in col_specs]

    for case in cases:
        cid = case["case_id"]
        out_w, out_h = case["render_wh"]
        raw_bg = case["sample"]["first_img"].numpy()
        K_np = case["sample"]["K_fullimg"].numpy()
        if K_np.ndim == 3:
            K_np = K_np[0]

        for m_name, m_lbl in (("with_mano0", "Frame-0 Hand Given"), ("no_mano0", "No Frame-0 Hand")):
            top_p, bot_p = [], []
            for item in loaded:
                bg_a = draw_subtle_prompt_cue(raw_bg, item["key"], case["uv_a"], case["bbox_a"])
                bg_b = draw_subtle_prompt_cue(raw_bg, item["key"], case["uv_b"], case["bbox_b"])
                va, vb = item["case_verts"][cid][m_name]
                top_p.append(render_clean_16x9_overlay(va, bg_a, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
                bot_p.append(render_clean_16x9_overlay(vb, bg_b, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h))
            cframes = assemble_clean_switch_video(
                top_row_panels=top_p,
                bot_row_panels=bot_p,
                col_titles=col_titles,
                prompt_top=f"Top: {case['pure_a']}  (Cols 3&4 text = '{case['deictic_a']}')",
                prompt_bot=f"Bot: {case['pure_b']}  (Cols 3&4 text = '{case['deictic_b']}')",
                dataset_banner=f"{case['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"visprompt_strip_{cid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"visprompt_{cid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[SAVED] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
