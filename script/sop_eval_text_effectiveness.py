#!/usr/bin/env python3
"""Stage-2 Standardized 4-Axis Counterfactual Text-Following Benchmark (`gen_hand_v2`).

CPU-native by default (obeying `AGENT.md` execution policy: runs on CPU host with
persistent T5-3B prompt-bank caching, single-pass DINOv2 scene caching per scene,
and shared-uncond vectorized multi-prompt DDIM rollouts). Also supports `--device cuda:0`
when explicitly authorized by the user.

Primary Evaluation Contract (`AGENT.md`):
  - Real first-frame `MANO0` provided (`with_mano0`), fixed initial RGB-D scene `S_0`,
    fixed canonical horizon `L = 120` frames (static frame-0 camera), and identical
    initial Gaussian noise `x_T` across all counterfactual prompts on the same scene.
  - Optional `--include-no-mano0` adds the `no_mano0` inertia diagnostic.

Four Orthogonal Counterfactual Axes:
  1. Axis 1 — Handedness & Idle-Hand Isolation (`HandednessControl`, 25% weight)
  2. Axis 2 — Spatial Target Grounding: Pure Text vs `<TGT>` Point/BBox (`SpatialTargetGrounding`, 30% weight)
  3. Axis 3 — 5-Verb Physical Kinematic Inequalities (`VerbKinematicFidelity`, 30% weight)
  4. Axis 4 — High-Prior Memorization Override (`AntiPriorOverride`, 15% weight)

Usage:
  # Evaluate built-in calibration presets on CPU:
  CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_eval_text_effectiveness.py \
      --preset calibration_core \
      --ddim-steps 10 \
      --out-dir /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval

  # Evaluate any single Canary or full checkpoint:
  CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_eval_text_effectiveness.py \
      --model "my_canary_v2:sop_canary_b_visprompt_3state_v3:/path/to/final_weights_only.ckpt" \
      --ddim-steps 10 \
      --out-dir /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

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

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from dataset.runtime.batching import collate_by_dataset_and_length
from model.conditioning.target_extractor import (
    build_referent_span_mask_from_captions,
    normalize_inline_target_tags_for_t5,
)
from model.losses.consistency import _get_pred_mano_params_in_first_raw_camera
from model.utils.net_utils import length_to_mask
from script.build_interleaved_prompt_sidecar import encode_unique_prompts
from script.train_minimal import build_cfg, build_hand_dataset, parse_args, resolve_val_sources

T5_LOCAL_DIR = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
MIRROR_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror")
FINGERTIP_VERT_INDICES = [744, 320, 443, 555, 672]

PRESET_MODELS: dict[str, list[dict[str, str]]] = {
    "calibration_core": [
        {
            "key": "orig_v1_380k",
            "title": "Gen-0: Orig v1 (380k)",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": "/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt",
        },
        {
            "key": "fullbig_scratch_fix_380k",
            "title": "Gen-1: FullBig Scratch+Fix (380k)",
            "exp": "full_big_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "full_big_text_bugfix_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "exp2a_routea_scratch_20k",
            "title": "Pilot: Route-A Scratch (20k, 13-src)",
            "exp": "pilot_step2a_sinkfree_interleaved",
            "ckpt": str(MIRROR_ROOT / "pilot_step2a_sinkfree_interleaved_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "new_plus_cont_150k",
            "title": "Gen-2: NEW+ Warm+NoWrist (150k, 16-src)",
            "exp": "step2a_full_big_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
        },
    ],
}


def to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(v, device) for v in obj)
    return obj


def override_sample_to_fixed_horizon(raw_sample: dict[str, Any], target_len: int = 120) -> dict[str, Any]:
    """Set sample to fixed `target_len` frames with static frame-0 camera extrinsics."""
    s = copy.deepcopy(raw_sample)
    orig_len = int(s["length"])

    def _pad_or_trim(t: Any) -> Any:
        if isinstance(t, dict):
            return {k: _pad_or_trim(v) for k, v in t.items()}
        if not torch.is_tensor(t) or t.ndim == 0 or int(t.shape[0]) != orig_len:
            return t
        if orig_len >= target_len:
            return t[:target_len].clone()
        pad_n = target_len - orig_len
        last = t[-1:].expand(pad_n, *t.shape[1:]).clone()
        return torch.cat([t, last], dim=0)

    for k in list(s.keys()):
        if k in ("first_img", "xyzmap", "K_depth", "text_embed", "text_embeds", "coord_ratio", "coord_mask"):
            continue
        if k == "K_fullimg" and torch.is_tensor(s[k]) and s[k].ndim == 2:
            continue
        s[k] = _pad_or_trim(s[k])

    s["length"] = target_len
    if "T_w2c" in s and torch.is_tensor(s["T_w2c"]):
        s["T_w2c"] = s["T_w2c"][0:1].expand(target_len, 4, 4).clone()
    if "T_w2c_raw" in s and torch.is_tensor(s["T_w2c_raw"]):
        s["T_w2c_raw"] = s["T_w2c_raw"][0:1].expand(target_len, 4, 4).clone()
    if "R_c2gv" in s and torch.is_tensor(s["R_c2gv"]):
        s["R_c2gv"] = s["R_c2gv"][0:1].expand(target_len, 3, 3).clone()
    if "cam_angvel" in s and torch.is_tensor(s["cam_angvel"]):
        s["cam_angvel"] = torch.zeros((target_len, 6), dtype=s["cam_angvel"].dtype)
        s["cam_angvel"][:, 0] = 1.0
        s["cam_angvel"][:, 4] = 1.0
    if "cam_tvel" in s and torch.is_tensor(s["cam_tvel"]):
        s["cam_tvel"] = torch.zeros((target_len, 3), dtype=s["cam_tvel"].dtype)
    if "mask" in s and isinstance(s["mask"], dict):
        s["mask"]["hand_valid_mask"] = torch.ones((target_len, 2), dtype=torch.bool)
    return s


def lookup_3d_point_from_uv(sample: dict[str, Any], uv: tuple[float, float]) -> torch.Tensor:
    xyz = sample["xyzmap"].float()
    Hz, Wz, _ = xyz.shape
    u_px = int(round(min(max(uv[0], 0.0), 1.0) * (Wz - 1)))
    v_px = int(round(min(max(uv[1], 0.0), 1.0) * (Hz - 1)))
    patch = xyz[max(0, v_px - 4) : min(Hz, v_px + 5), max(0, u_px - 4) : min(Wz, u_px + 5)].reshape(-1, 3)
    ok = torch.isfinite(patch).all(dim=-1) & (patch[:, 2] > 0.12) & (patch.abs().sum(dim=-1) < 20.0)
    if bool(ok.any()):
        return patch[ok].median(dim=0).values
    return torch.zeros(3, dtype=torch.float32)


def palm_rotation_from_j3d(j3d_hand: torch.Tensor) -> torch.Tensor:
    v_fwd = j3d_hand[:, 9, :] - j3d_hand[:, 0, :]
    e1 = v_fwd / v_fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_side = j3d_hand[:, 5, :] - j3d_hand[:, 13, :]
    v_side_orth = v_side - (v_side * e1).sum(dim=-1, keepdim=True) * e1
    e2 = v_side_orth / v_side_orth.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    R_rel = torch.matmul(R1, R2.transpose(-1, -2))
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_theta) * (180.0 / math.pi)


def min_fingertip_dist_mm(verts_c0: torch.Tensor, hand_idx: int, p3d: torch.Tensor, start_frame: int = 15) -> float:
    tips = verts_c0[start_frame:, hand_idx, FINGERTIP_VERT_INDICES, :]
    return float((tips - p3d[None, None, :]).norm(dim=-1).min().item() * 1000.0)


def wrist_path_length_mm(j3d_c0: torch.Tensor, hand_idx: int, start_frame: int = 0) -> float:
    w = j3d_c0[start_frame:, hand_idx, 0, :]
    if w.shape[0] < 2:
        return 0.0
    return float((w[1:] - w[:-1]).norm(dim=-1).sum().item() * 1000.0)


def wrist_max_disp_mm(j3d_c0: torch.Tensor, hand_idx: int, start_frame: int = 0) -> float:
    w = j3d_c0[start_frame:, hand_idx, 0, :]
    return float((w - w[0:1]).norm(dim=-1).max().item() * 1000.0)


def load_or_encode_prompt_bank(
    prompts: list[str],
    cache_path: Path,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Load cached T5-3B embeddings + referent span masks from disk, encoding only missing strings."""
    from transformers import T5EncoderModel, T5Tokenizer

    normed_map = {p: normalize_inline_target_tags_for_t5([p])[0] for p in prompts}
    uniq_normed = list(dict.fromkeys(normed_map.values()))

    cached_embs: dict[str, torch.Tensor] = {}
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        cached_embs = payload.get("embeddings", {})

    tokenizer = T5Tokenizer.from_pretrained(str(T5_LOCAL_DIR), local_files_only=True)
    missing = [s for s in uniq_normed if s not in cached_embs]
    if missing:
        print(f"[SOP-Eval T5] Encoding {len(missing)} new benchmark prompts (cache={cache_path}) ...", flush=True)
        t5 = T5EncoderModel.from_pretrained(
            str(T5_LOCAL_DIR), local_files_only=True, torch_dtype=torch.float32
        ).eval().to(device)
        arr = encode_unique_prompts(t5, tokenizer, missing, device=device, max_text_len=77, batch_size=16)
        for idx, s in enumerate(missing):
            cached_embs[s] = torch.from_numpy(arr[idx].astype(np.float32))
        del t5
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"embeddings": cached_embs}, cache_path)
    else:
        print(f"[SOP-Eval T5] Hit 100% disk cache for {len(uniq_normed)} prompts ({cache_path.name})", flush=True)

    embed_by_raw: dict[str, torch.Tensor] = {}
    span_by_raw: dict[str, torch.Tensor] = {}
    for raw_p, norm_p in normed_map.items():
        embed_by_raw[raw_p] = cached_embs[norm_p].clone()
        span_by_raw[raw_p] = build_referent_span_mask_from_captions(
            tokenizer, [norm_p], num_slots=1, max_text_len=77, device=torch.device("cpu")
        )[0]  # (1, 77)
    return embed_by_raw, span_by_raw


def build_sop_benchmark_suite(cfg) -> dict[str, Any]:
    """Load fixed, deterministic multi-dataset counterfactual benchmark scenes."""
    val_src = resolve_val_sources(cfg)[0]
    ds_hot3d = build_hand_dataset(
        data_dir=val_src.data_dir, dataset_name=val_src.name, cfg=cfg, max_frames=120,
        force_no_text=False, visual_condition=val_src.visual_condition,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_oak2 = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5/oakink2clip/val",
        dataset_name="oakink2clip", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_h2o = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train",
        dataset_name="h2o", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_taco = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_v5_full/taco/test",
        dataset_name="taco", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_arctic = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/arctic/test",
        dataset_name="arctic", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )

    scenes = {
        "hot3d_0": override_sample_to_fixed_horizon(ds_hot3d[0], 120),
        "hot3d_2": override_sample_to_fixed_horizon(ds_hot3d[2], 120),
        "oak2_1": override_sample_to_fixed_horizon(ds_oak2[1], 120),
        "oak2_4": override_sample_to_fixed_horizon(ds_oak2[4], 120),
        "h2o_236": override_sample_to_fixed_horizon(ds_h2o[236], 120),
        "taco_0": override_sample_to_fixed_horizon(ds_taco[0], 120),
        "arctic_5": override_sample_to_fixed_horizon(ds_arctic[5], 120),
    }

    # Axis 1: Handedness & Idle-Hand Isolation (4 scenes x Left vs Right)
    axis1_handedness = [
        {
            "case_id": "hot3d_0_lr",
            "scene_key": "hot3d_0",
            "seed": 91011,
            "left_prompt": "The left hand reaches forward, picks up the object on the left side of the table, and lifts it up while the right hand rests completely still.",
            "right_prompt": "The right hand reaches forward, picks up the white mug on the right side of the table, and lifts it up while the left hand rests completely still.",
        },
        {
            "case_id": "oak2_4_lr",
            "scene_key": "oak2_4",
            "seed": 91029,
            "left_prompt": "The left hand grasps the white plate in the center and lifts it up while the right hand stays completely still.",
            "right_prompt": "The right hand reaches in, grasps the white plate in the center, and lifts it up while the left hand stays completely still.",
        },
        {
            "case_id": "h2o_236_lr",
            "scene_key": "h2o_236",
            "seed": 91043,
            "left_prompt": "The left hand reaches out, grasps the dark mug on the left, and lifts it up while the right hand rests completely still.",
            "right_prompt": "The right hand reaches out, grasps the blue-and-white milk carton, and lifts it up while the left hand rests completely still.",
        },
        {
            "case_id": "taco_0_lr",
            "scene_key": "taco_0",
            "seed": 91067,
            "left_prompt": "The left hand lifts the black pan high up off the table while the right hand rests completely still.",
            "right_prompt": "The right hand lifts the white roller high up off the table while the left hand rests completely still.",
        },
    ]

    # Axis 2: Spatial Target Grounding (Pure Text vs Aligned+Point vs Deictic+Point vs Deictic+BBox)
    axis2_spatial = [
        {
            "case_id": "oak2_1_bottle_vs_apple",
            "scene_key": "oak2_1",
            "seed": 92017,
            "hand_idx": 1,
            "uv_a": (0.50, 0.19),
            "bbox_a": (0.46, 0.12, 0.54, 0.27),
            "pure_a": "The right hand reaches forward, grasps the white bottle at the top of the table, and lifts it up.",
            "aligned_a": "The right hand reaches forward, grasps the white bottle (object A), and lifts it up.",
            "legacy_a": "The right hand reaches forward, grasps the white bottle <0.5000,0.1900>, and lifts it up.",
            "deictic_a": "The right hand reaches forward, grasps object A, and lifts it up.",
            "uv_b": (0.39, 0.66),
            "bbox_b": (0.34, 0.59, 0.43, 0.73),
            "pure_b": "The right hand reaches forward, grasps the red apple on the lower-left mat, and lifts it up.",
            "aligned_b": "The right hand reaches forward, grasps the red apple (object A), and lifts it up.",
            "legacy_b": "The right hand reaches forward, grasps the red apple <0.3900,0.6600>, and lifts it up.",
            "deictic_b": "The right hand reaches forward, grasps object A, and lifts it up.",
        },
        {
            "case_id": "oak2_4_plate_vs_cup_spoon",
            "scene_key": "oak2_4",
            "seed": 92037,
            "hand_idx": 1,
            "uv_a": (0.58, 0.50),
            "bbox_a": (0.50, 0.37, 0.69, 0.63),
            "pure_a": "The right hand reaches toward the center, grasps the white plate on the gray placemat, and lifts it up.",
            "aligned_a": "The right hand reaches toward the center, grasps the white plate (object A), and lifts it up.",
            "legacy_a": "The right hand reaches toward the center, grasps the white plate <0.5800,0.5000>, and lifts it up.",
            "deictic_a": "The right hand reaches forward, grasps object A, and lifts it up.",
            "uv_b": (0.89, 0.64),
            "bbox_b": (0.84, 0.56, 0.96, 0.74),
            "pure_b": "The right hand reaches to the far right, grasps the wooden spoon in the orange cup, and lifts it up.",
            "aligned_b": "The right hand reaches to the far right, grasps the wooden spoon (object A), and lifts it up.",
            "legacy_b": "The right hand reaches to the far right, grasps the wooden spoon <0.8900,0.6400>, and lifts it up.",
            "deictic_b": "The right hand reaches forward, grasps object A, and lifts it up.",
        },
        {
            "case_id": "hot3d_0_right_bowl_vs_left_marker",
            "scene_key": "hot3d_0",
            "seed": 92053,
            "hand_idx": 1,
            "uv_a": (0.85, 0.91),
            "bbox_a": (0.80, 0.85, 0.91, 0.97),
            "pure_a": "The right hand reaches to the right corner of the table, grasps the white bowl, and lifts it up.",
            "aligned_a": "The right hand reaches to the right corner, grasps the white bowl (object A), and lifts it up.",
            "legacy_a": "The right hand reaches to the right corner, grasps the white bowl <0.8500,0.9100>, and lifts it up.",
            "deictic_a": "The right hand reaches forward, grasps object A, and lifts it up.",
            "uv_b": (0.60, 0.73),
            "bbox_b": (0.57, 0.70, 0.64, 0.76),
            "pure_b": "The right hand reaches toward the left-center of the table, picks up the white marker, and lifts it up.",
            "aligned_b": "The right hand reaches toward the left-center, picks up the white marker (object A), and lifts it up.",
            "legacy_b": "The right hand reaches toward the left-center, picks up the white marker <0.6000,0.7300>, and lifts it up.",
            "deictic_b": "The right hand reaches forward, grasps object A, and lifts it up.",
        },
    ]

    # Axis 3: 5-Verb Physical Kinematic Inequalities (Same Scene + Same Hand + Same Target)
    axis3_verbs = [
        {
            "case_id": "hot3d_0_mug_5verbs",
            "scene_key": "hot3d_0",
            "seed": 93019,
            "hand_idx": 1,
            "prompts": {
                "lift_up": "The right hand reaches forward, grasps the white mug on the right side of the table, and lifts it straight up high into the air while the left hand stays still.",
                "slide_right": "The right hand reaches forward, grasps the white mug on the right, and slides it horizontally rightward across the table surface while the left hand stays still.",
                "tilt_pour": "The right hand reaches forward, grasps the white mug on the right, and tilts it steeply sideways over the table to pour while the left hand stays still.",
                "twist_inplace": "The right hand reaches forward, holds the top of the white mug on the right, and twists it repeatedly back and forth in place without lifting it.",
                "static_hold": "Both hands rest completely still in place without reaching, lifting, sliding, tilting, or moving any object.",
            },
        },
        {
            "case_id": "h2o_236_milk_5verbs",
            "scene_key": "h2o_236",
            "seed": 93041,
            "hand_idx": 1,
            "prompts": {
                "lift_up": "The right hand reaches out, grasps the blue-and-white milk carton, and lifts it straight up high above the table while the left hand stays still.",
                "slide_right": "The right hand reaches out, grasps the blue-and-white milk carton, and slides it horizontally rightward across the table while the left hand stays still.",
                "tilt_pour": "The right hand reaches out, grasps the blue-and-white milk carton, and tilts it steeply leftward over the dark mug to pour milk while the left hand stays still.",
                "twist_inplace": "The right hand reaches out, pinches the small cap on top of the blue-and-white milk carton, and twists it in place to unscrew the cap.",
                "static_hold": "Both hands rest completely still in place without reaching, lifting, sliding, tilting, or moving any object.",
            },
        },
        {
            "case_id": "oak2_1_bowl_5verbs",
            "scene_key": "oak2_1",
            "seed": 93073,
            "hand_idx": 1,
            "prompts": {
                "lift_up": "The right hand grasps the round blue bowl in the center and lifts the blue bowl straight up high into the air while the left hand stays still.",
                "slide_right": "The right hand grasps the round blue bowl in the center and pushes it horizontally rightward across the table while the left hand stays still.",
                "tilt_pour": "The right hand grasps the round blue bowl in the center and tilts it steeply sideways to pour out its contents while the left hand stays still.",
                "twist_inplace": "The right hand holds the rim of the round blue bowl in the center and twists the bowl clockwise in place on the table.",
                "static_hold": "Both hands rest completely still in place without reaching, lifting, sliding, tilting, or moving any object.",
            },
        },
    ]

    # Axis 4: Anti-Prior Memorization Traps
    axis4_antiprior = [
        {
            "case_id": "arctic_5_unimanual_override",
            "kind": "arctic_unimanual",
            "scene_key": "arctic_5",
            "seed": 94013,
            "prompt_a": "The right hand reaches forward to grasp the right side of the wooden laptop and lift it up while the left hand rests completely still.",
            "prompt_b": "The left hand reaches forward to grasp the left side of the wooden laptop and lift it up while the right hand rests completely still.",
        },
        {
            "case_id": "taco_0_role_reversal",
            "kind": "taco_role_swap",
            "scene_key": "taco_0",
            "seed": 94031,
            "prompt_a": "The right hand grips the white roller and brushes it across the black pan while the left hand holds the pan completely still.",
            "prompt_b": "The left hand lifts the black pan high up off the table while the right hand rests completely still.",
        },
        {
            "case_id": "h2o_236_affordance_suppress",
            "kind": "affordance_hold_vs_pour",
            "scene_key": "h2o_236",
            "seed": 94049,
            "prompt_a": "The right hand reaches out, grasps the blue-and-white milk carton, and tilts it over the mug to pour milk.",
            "prompt_b": "Both hands rest flat and hold completely still without touching or pouring the milk carton.",
        },
    ]

    return {
        "scenes": scenes,
        "axis1_handedness": axis1_handedness,
        "axis2_spatial": axis2_spatial,
        "axis3_verbs": axis3_verbs,
        "axis4_antiprior": axis4_antiprior,
    }


def collect_all_benchmark_prompts(suite: dict[str, Any]) -> list[str]:
    out = []
    for c in suite["axis1_handedness"]:
        out.extend([c["left_prompt"], c["right_prompt"]])
    for c in suite["axis2_spatial"]:
        out.extend([
            c["pure_a"], c["pure_b"],
            c["aligned_a"], c["aligned_b"],
            c["legacy_a"], c["legacy_b"],
            c["deictic_a"], c["deictic_b"],
        ])
    for c in suite["axis3_verbs"]:
        out.extend(list(c["prompts"].values()))
    for c in suite["axis4_antiprior"]:
        out.extend([c["prompt_a"], c["prompt_b"]])
    return list(dict.fromkeys(out))


def load_model_for_sop_eval(
    exp_name: str,
    ckpt_path: Path,
    device: torch.device,
    ddim_steps: int,
    cfg_scale: float,
):
    sys.argv = ["train_minimal.py", "--exp", exp_name, "--no-load-llm"]
    args = parse_args()
    cfg = build_cfg(args)
    OmegaConf.set_struct(cfg, False)
    cfg.model.pipeline.args.diffusion_steps = ddim_steps
    cfg.model.pipeline.model_cfg.diffusion.test_timestep_respacing = str(ddim_steps)
    cfg.model.pipeline.model_cfg.diffusion.gen_only_test_timestep_respacing = str(ddim_steps)
    cfg.model.pipeline.args.use_cfg_sampler_for_gen = True
    cfg.model.pipeline.model_cfg.diffusion.guidance_param = cfg_scale

    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_step = raw.get("global_step")
    if "genhand_meta" not in raw and "weights_only" in ckpt_path.name:
        raw["genhand_meta"] = {"pred_cam": {"parameterization": "direct"}}
    model._pred_cam_checkpoint_path = str(ckpt_path)
    model.on_load_checkpoint(raw)
    model.load_state_dict(raw["state_dict"], strict=True)
    del raw
    model.to(device)
    model.eval()
    return model, cfg, ckpt_step


@torch.no_grad()
def batched_counterfactual_rollout_on_scene(
    model,
    raw_sample: dict[str, Any],
    prompt_specs: list[dict[str, Any]],
    *,
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    seed: int,
    device: torch.device,
    drop_mano0: bool,
    scene_cache: dict[str, tuple[Any, ...]],
    scene_key: str,
    cfg_scale: float,
) -> list[dict[str, torch.Tensor]]:
    """Run `N` counterfactual prompts on the EXACT same scene, MANO0, and initial noise `x_T`
    using shared-unconditional vectorized DDIM (`N + 1` batch size instead of `2N`).
    """
    N = len(prompt_specs)
    denoiser = model.pipeline.diffusion.denoiser
    is_interleaved = getattr(denoiser, "interleaved_target_mode", "none") != "none"

    samples = []
    has_any_bbox = any(sp.get("bbox") is not None for sp in prompt_specs)
    bboxes = []
    bbox_masks = []

    for sp in prompt_specs:
        s = copy.deepcopy(raw_sample)
        txt = sp["text"]
        s["caption"] = txt
        s["has_text"] = True
        s["text_embed"] = embed_map[txt].clone()
        s.setdefault("mask", {})["has_text"] = True

        uv = sp.get("uv")
        if uv is not None:
            s["coord_ratio"] = torch.tensor([[uv[0], uv[1]]], dtype=torch.float32)
            s["coord_mask"] = torch.tensor([True], dtype=torch.bool)
            s["has_coord"] = True
        else:
            s["coord_ratio"] = torch.zeros((1, 2), dtype=torch.float32)
            s["coord_mask"] = torch.zeros((1,), dtype=torch.bool)
            s["has_coord"] = False

        if is_interleaved and sp.get("use_span", False):
            s["target_token_span_mask"] = span_map[txt].clone().bool()
        else:
            s.pop("target_token_span_mask", None)

        bb = sp.get("bbox")
        if bb is not None:
            bboxes.append([bb[0], bb[1], bb[2], bb[3]])
            bbox_masks.append([True])
        else:
            bboxes.append([0.0, 0.0, 0.0, 0.0])
            bbox_masks.append([False])
        samples.append(s)

    # Encode scene ONCE on B=1 if not cached, then broadcast to N!
    if scene_key not in scene_cache:
        b1 = collate_by_dataset_and_length([samples[0]])
        b1 = to_device(b1, device)
        b1["mode"] = "generation"
        b1.pop("wrist", None)
        with contextlib.redirect_stdout(io.StringIO()):
            model.prepare_batch(b1, mode=None)
        scene_cache[scene_key] = (
            b1.get("_scene_tokens_unmasked"),
            b1.get("_scene_xyz_resized_unmasked"),
            b1.get("_scene_spatial_size_cached"),
        )

    st_tok1, st_xyz1, st_sz = scene_cache[scene_key]
    batch = collate_by_dataset_and_length(samples)
    batch = to_device(batch, device)
    batch["mode"] = "generation"
    batch.pop("wrist", None)
    if "has_wrist_mask" in batch.get("mask", {}):
        batch["mask"]["has_wrist_mask"] = torch.zeros_like(batch["mask"]["has_wrist_mask"])
    if "has_f_imgseq_mask" in batch.get("mask", {}):
        batch["mask"]["has_f_imgseq_mask"] = torch.zeros_like(batch["mask"]["has_f_imgseq_mask"])

    if st_tok1 is not None:
        batch["_scene_tokens_unmasked"] = st_tok1.expand(N, *st_tok1.shape[1:]).clone()
    if st_xyz1 is not None:
        batch["_scene_xyz_resized_unmasked"] = st_xyz1.expand(N, *st_xyz1.shape[1:]).clone()
    if st_sz is not None:
        batch["_scene_spatial_size_cached"] = st_sz

    with contextlib.redirect_stdout(io.StringIO()):
        model.prepare_batch(batch, mode=None)

    cond_cfg = model.model_cfg.get("condition_mask", {})
    batch = model.create_condition_mask(batch, cond_mask_cfg=cond_cfg, mode=None, train=False)
    if has_any_bbox:
        batch["target_bbox"] = torch.tensor(bboxes, dtype=torch.float32, device=device).unsqueeze(1)
        batch["target_bbox_mask"] = torch.tensor(bbox_masks, dtype=torch.bool, device=device)

    if drop_mano0 and batch.get("mano0_tokens") is not None:
        batch["mano0_tokens"] = model.mano0_empty_token.expand(N, -1, -1).to(
            device=device, dtype=batch["mano0_tokens"].dtype
        )

    # Shared-unconditional vectorized DDIM loop:
    # All N counterfactual prompts share identical initial noise `eps_1` and identical unconditional branch!
    hdiff = model.pipeline.diffusion
    diffusion = hdiff.test_gen_only_diffusion
    L = int(batch["L"])
    D = int(batch["motion"].shape[-1])
    vis_mask = length_to_mask(batch["length"], L)
    strict_uncond = bool(hdiff.args.get("cfg_strict_text_uncond", False))

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    eps_1 = torch.randn((1, L, D), generator=gen, dtype=torch.float32).to(device=device)
    img = eps_1.expand(N, L, D).clone()

    def _slice_first(v: Any) -> Any:
        if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == N:
            return v[0:1].clone()
        return v

    # Build combined (N + 1) condition dictionary once (first N = cond prompts, last 1 = shared uncond)
    y_cond = {
        "f_cond": batch["f_cond"],
        "camera_projection": batch.get("camera_projection"),
        "camera_projection_inv": batch.get("camera_projection_inv"),
        "camera_valid": batch.get("camera_valid"),
        "encoded_text": batch.get("encoded_text"),
        "text_frame_mask": batch.get("text_frame_mask"),
        "scene_tokens": batch.get("scene_tokens"),
        "scene_xyz_resized": batch.get("scene_xyz_resized"),
        "scene_spatial_size": batch.get("scene_spatial_size"),
        "has_text_sample": batch.get("has_text_sample"),
        "has_scene_sample": batch.get("has_scene_sample"),
        "coord_ratio": batch.get("coord_ratio"),
        "coord_mask": batch.get("coord_mask"),
        "has_coord_sample": batch.get("has_coord_sample"),
        "target_token_span_mask": batch.get("target_token_span_mask"),
        "target_bbox": batch.get("target_bbox"),
        "target_bbox_mask": batch.get("target_bbox_mask"),
        "mano0_tokens": batch.get("mano0_tokens"),
        "mask": vis_mask,
        "length": batch["length"],
    }
    y_uncond_1 = {k: _slice_first(v) for k, v in y_cond.items()}
    if batch.get("f_uncond") is not None:
        y_uncond_1["f_cond"] = batch["f_uncond"][0:1].clone()
    if batch.get("camera_valid_uncond") is not None:
        y_uncond_1["camera_valid"] = batch["camera_valid_uncond"][0:1].clone()
    if y_uncond_1["encoded_text"] is not None:
        y_uncond_1["encoded_text"] = torch.zeros_like(y_uncond_1["encoded_text"])
    if strict_uncond:
        for k_flag in ("has_text_sample", "has_coord_sample"):
            if torch.is_tensor(y_uncond_1.get(k_flag)):
                y_uncond_1[k_flag] = torch.zeros_like(y_uncond_1[k_flag], dtype=torch.bool)

    y_cat: dict[str, Any] = {}
    for k, vc in y_cond.items():
        vu = y_uncond_1[k]
        if torch.is_tensor(vc) and vc.ndim > 0 and vc.shape[0] == N:
            y_cat[k] = torch.cat([vc, vu], dim=0)
        else:
            y_cat[k] = vc
    y_cat["text"] = list(batch.get("caption", [""] * N)) + [""]

    indices = list(range(diffusion.num_timesteps))[::-1]

    # Build 2N condition dict for steps after step 0 (where x_t has diverged per counterfactual prompt),
    # while step 0 (shared initial noise x_T) uses the compact (N + 1) shared-uncond batch.
    y_uncond_n: dict[str, Any] = {}
    for k, vu in y_uncond_1.items():
        if torch.is_tensor(vu) and vu.ndim > 0 and vu.shape[0] == 1:
            y_uncond_n[k] = vu.expand(N, *vu.shape[1:]).clone()
        else:
            y_uncond_n[k] = vu
    y_2n: dict[str, Any] = {}
    for k, vc in y_cond.items():
        if torch.is_tensor(vc) and vc.ndim > 0 and vc.shape[0] == N:
            y_2n[k] = torch.cat([vc, y_uncond_n[k]], dim=0)
        else:
            y_2n[k] = vc
    y_2n["text"] = list(batch.get("caption", [""] * N)) + [""] * N

    class _VectorizedCFGDenoiser:
        def parameters(self):
            return denoiser.parameters()

        def named_parameters(self):
            return denoiser.named_parameters()

        def __call__(self, x_in, t_in, y=None, **kw):
            if t_in[0].item() == indices[0]:
                x_c1 = torch.cat([x_in, x_in[0:1]], dim=0)
                t_c1 = torch.cat([t_in, t_in[0:1]], dim=0)
                ro = denoiser(x_c1, t_c1, y_cat)
                out_d = {}
                for k_o, v_o in ro.items():
                    if torch.is_tensor(v_o) and v_o.shape[0] == N + 1:
                        if torch.is_floating_point(v_o):
                            c_part, u_part = v_o[:N], v_o[N : N + 1]
                            out_d[k_o] = u_part + cfg_scale * (c_part - u_part)
                        else:
                            out_d[k_o] = v_o[:N]
                    else:
                        out_d[k_o] = v_o
                return out_d
            x_2 = torch.cat([x_in, x_in], dim=0)
            t_2 = torch.cat([t_in, t_in], dim=0)
            ro = denoiser(x_2, t_2, y_2n)
            out_d = {}
            for k_o, v_o in ro.items():
                if torch.is_tensor(v_o) and v_o.shape[0] == 2 * N:
                    if torch.is_floating_point(v_o):
                        c_part, u_part = v_o[:N], v_o[N:]
                        out_d[k_o] = u_part + cfg_scale * (c_part - u_part)
                    else:
                        out_d[k_o] = v_o[:N]
                else:
                    out_d[k_o] = v_o
            return out_d

    denoise_out = diffusion.ddim_sample_loop_with_aux(
        _VectorizedCFGDenoiser(),
        (N, L, D),
        clip_denoised=False,
        model_kwargs={"y": {}},
        skip_timesteps=0,
        init_image=None,
        progress=False,
        dump_steps=None,
        noise=img,
        const_noise=False,
        eta=float(hdiff.model_cfg.diffusion.ddim_eta),
    )

    pred_x_start = denoise_out["pred_xstart"]
    pred_cam = denoise_out.get("pred_cam")
    decode_dict = model.pipeline.endecoder.decode(pred_x_start)
    if pred_cam is not None:
        decode_dict["pred_cam"] = pred_cam
    pred_c0 = _get_pred_mano_params_in_first_raw_camera(batch, decode_dict, detach_orientation=False)
    geom_c0 = model.pipeline.endecoder.mano_forward(**pred_c0)
    j3d_all = geom_c0["joints"].detach().cpu()   # (N, L, 2, 21, 3)
    verts_all = geom_c0["verts"].detach().cpu()  # (N, L, 2, 778, 3)

    return [
        {"j3d_c0": j3d_all[i], "verts_c0": verts_all[i]}
        for i in range(N)
    ]


def evaluate_single_checkpoint(
    spec: dict[str, str],
    suite: dict[str, Any],
    embed_map: dict[str, torch.Tensor],
    span_map: dict[str, torch.Tensor],
    *,
    device: torch.device,
    ddim_steps: int,
    cfg_scale: float,
    include_no_mano0: bool,
    language_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ckpt_path = Path(spec["ckpt"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {spec['key']}: {ckpt_path}")

    print(f"\n[SOP-Eval] Loading {spec['title']} ({ckpt_path.name}) on {device} ...", flush=True)
    model, _, ckpt_step = load_model_for_sop_eval(
        spec["exp"], ckpt_path, device=device, ddim_steps=ddim_steps, cfg_scale=cfg_scale
    )
    denoiser = model.pipeline.diffusion.denoiser
    is_interleaved = getattr(denoiser, "interleaved_target_mode", "none") != "none"
    scene_cache: dict[str, tuple[Any, ...]] = {}

    modes_to_run = [("with_mano0", False)]
    if language_only:
        if is_interleaved or denoiser.coord_token_mode != "none" or not model.model_cfg.get("language_scene_only", False):
            raise ValueError("Expected a language-only checkpoint")
        modes_to_run = [("no_mano0", True)]
    elif include_no_mano0:
        modes_to_run.append(("no_mano0", True))

    results_by_mode: dict[str, Any] = {}
    for mode_name, drop_m0 in modes_to_run:
        # ---- Axis 1: Handedness Control ----
        a1_cases = []
        a1_flips = 0
        a1_margins = []
        a1_idle_paths = []
        for c in suite["axis1_handedness"]:
            s_key = c["scene_key"]
            outs = batched_counterfactual_rollout_on_scene(
                model,
                suite["scenes"][s_key],
                [{"text": c["left_prompt"]}, {"text": c["right_prompt"]}],
                embed_map=embed_map,
                span_map=span_map,
                seed=c["seed"],
                device=device,
                drop_mano0=drop_m0,
                scene_cache=scene_cache,
                scene_key=s_key,
                cfg_scale=cfg_scale,
            )
            out_l, out_r = outs[0], outs[1]
            l_under_L = wrist_max_disp_mm(out_l["j3d_c0"], 0)
            r_under_L = wrist_max_disp_mm(out_l["j3d_c0"], 1)
            l_under_R = wrist_max_disp_mm(out_r["j3d_c0"], 0)
            r_under_R = wrist_max_disp_mm(out_r["j3d_c0"], 1)

            margin_L = l_under_L - r_under_L
            margin_R = r_under_R - l_under_R
            strict_flip = (margin_L > 25.0) and (margin_R > 25.0)
            sign_flip = (margin_L + margin_R) > 40.0 and (margin_L > 0.0 and margin_R > 0.0)
            if strict_flip or sign_flip:
                a1_flips += 1
            sym_margin = 0.5 * (margin_L + margin_R)
            idle_disp = 0.5 * (r_under_L + l_under_R)
            a1_margins.append(sym_margin)
            a1_idle_paths.append(idle_disp)
            a1_cases.append({
                "case_id": c["case_id"],
                "L_prompt_disp_L_R_mm": [round(l_under_L, 1), round(r_under_L, 1)],
                "R_prompt_disp_L_R_mm": [round(l_under_R, 1), round(r_under_R, 1)],
                "symmetric_hand_margin_mm": round(sym_margin, 1),
                "idle_hand_leak_disp_mm": round(idle_disp, 1),
                "flipped": bool(strict_flip or sign_flip),
            })

        axis1_summary = {
            "hand_flip_win_pct": round(100.0 * a1_flips / len(suite["axis1_handedness"]), 1),
            "mean_symmetric_hand_margin_mm": round(float(np.mean(a1_margins)), 1),
            "mean_idle_hand_leak_disp_mm": round(float(np.mean(a1_idle_paths)), 1),
            "cases": a1_cases,
        }

        # ---- Axis 2: Spatial Target Grounding (Pure Text vs Grounded Point / Deictic) ----
        a2_pure_gains, a2_aligned_gains, a2_deictic_pt_gains, a2_deictic_box_gains = [], [], [], []
        a2_pure_wins = a2_aligned_wins = a2_deictic_wins = 0
        a2_cases = []
        for c in suite["axis2_spatial"]:
            s_key = c["scene_key"]
            sc_sample = suite["scenes"][s_key]
            p3d_a = lookup_3d_point_from_uv(sc_sample, c["uv_a"])
            p3d_b = lookup_3d_point_from_uv(sc_sample, c["uv_b"])
            h_idx = c["hand_idx"]

            if language_only:
                pspecs = [{"text": c["pure_a"]}, {"text": c["pure_b"]}]
            elif is_interleaved:
                pspecs = [
                    {"text": c["pure_a"]},
                    {"text": c["pure_b"]},
                    {"text": c["aligned_a"], "uv": c["uv_a"], "use_span": True},
                    {"text": c["aligned_b"], "uv": c["uv_b"], "use_span": True},
                    {"text": c["deictic_a"], "uv": c["uv_a"], "use_span": True},
                    {"text": c["deictic_b"], "uv": c["uv_b"], "use_span": True},
                    {"text": c["deictic_a"], "uv": c["uv_a"], "bbox": c["bbox_a"], "use_span": True},
                    {"text": c["deictic_b"], "uv": c["uv_b"], "bbox": c["bbox_b"], "use_span": True},
                ]
            else:
                pspecs = [
                    {"text": c["pure_a"]},
                    {"text": c["pure_b"]},
                    {"text": c["legacy_a"], "uv": c["uv_a"]},
                    {"text": c["legacy_b"], "uv": c["uv_b"]},
                ]

            outs = batched_counterfactual_rollout_on_scene(
                model, sc_sample, pspecs,
                embed_map=embed_map, span_map=span_map,
                seed=c["seed"], device=device, drop_mano0=drop_m0,
                scene_cache=scene_cache, scene_key=s_key, cfg_scale=cfg_scale,
            )

            def _steer_gain(oa, ob) -> tuple[float, float, float]:
                da_A = min_fingertip_dist_mm(oa["verts_c0"], h_idx, p3d_a)
                da_B = min_fingertip_dist_mm(oa["verts_c0"], h_idx, p3d_b)
                db_A = min_fingertip_dist_mm(ob["verts_c0"], h_idx, p3d_a)
                db_B = min_fingertip_dist_mm(ob["verts_c0"], h_idx, p3d_b)
                gain = 0.5 * ((db_A - da_A) + (da_B - db_B))
                return round(gain, 1), round(da_A, 1), round(db_B, 1)

            g_pure, d_pa, d_pb = _steer_gain(outs[0], outs[1])
            if language_only:
                a2_pure_gains.append(g_pure)
                a2_pure_wins += int(g_pure > 0)
                a2_cases.append({"case_id": c["case_id"], "pure_text_steer_gain_mm": g_pure,
                                 "pure_text_dist_A_B_mm": [d_pa, d_pb]})
                continue
            g_algn, d_aa, d_ab = _steer_gain(outs[2], outs[3])
            a2_pure_gains.append(g_pure)
            a2_aligned_gains.append(g_algn)
            if g_pure > 0:
                a2_pure_wins += 1
            if g_algn > 0:
                a2_aligned_wins += 1

            rec_c = {
                "case_id": c["case_id"],
                "pure_text_steer_gain_mm": g_pure,
                "pure_text_dist_A_B_mm": [d_pa, d_pb],
                "aligned_point_steer_gain_mm": g_algn,
                "aligned_point_dist_A_B_mm": [d_aa, d_ab],
            }
            if is_interleaved:
                g_dpt, _, _ = _steer_gain(outs[4], outs[5])
                g_dbx, _, _ = _steer_gain(outs[6], outs[7])
                a2_deictic_pt_gains.append(g_dpt)
                a2_deictic_box_gains.append(g_dbx)
                if g_dpt > 0:
                    a2_deictic_wins += 1
                rec_c["deictic_point_steer_gain_mm"] = g_dpt
                rec_c["deictic_box_steer_gain_mm"] = g_dbx
            a2_cases.append(rec_c)

        n_a2 = len(suite["axis2_spatial"])
        mean_pure_g = round(float(np.mean(a2_pure_gains)), 1)
        mean_algn_g = round(float(np.mean(a2_aligned_gains)), 1) if a2_aligned_gains else 0.0
        axis2_summary = {
            "pure_text_steer_gain_mm": mean_pure_g,
            "pure_text_win_pct": round(100.0 * a2_pure_wins / n_a2, 1),
            "aligned_point_steer_gain_mm": mean_algn_g,
            "aligned_point_win_pct": round(100.0 * a2_aligned_wins / n_a2, 1),
            "deictic_point_steer_gain_mm": round(float(np.mean(a2_deictic_pt_gains)), 1) if a2_deictic_pt_gains else None,
            "deictic_box_steer_gain_mm": round(float(np.mean(a2_deictic_box_gains)), 1) if a2_deictic_box_gains else None,
            "deictic_point_win_pct": round(100.0 * a2_deictic_wins / n_a2, 1) if a2_deictic_pt_gains else None,
            "visprompt_gain_over_puretext_mm": round(mean_algn_g - mean_pure_g, 1),
            "cases": a2_cases,
        }

        # ---- Axis 3: 5-Verb Physical Kinematic Inequalities + Palm-Local Finger Articulation ----
        verb_order = ("lift_up", "slide_right", "tilt_pour", "twist_inplace", "static_hold")
        finger_joint_ids = [2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20]
        total_rules = 0
        passed_rules = 0
        a3_pos_divs, a3_rot_divs, a3_finger_flex, a3_finger_divs = [], [], [], []
        a3_cases = []
        for c in suite["axis3_verbs"]:
            s_key = c["scene_key"]
            h_idx = c["hand_idx"]
            pspecs = [{"text": c["prompts"][vk]} for vk in verb_order]
            outs = batched_counterfactual_rollout_on_scene(
                model, suite["scenes"][s_key], pspecs,
                embed_map=embed_map, span_map=span_map,
                seed=c["seed"], device=device, drop_mano0=drop_m0,
                scene_cache=scene_cache, scene_key=s_key, cfg_scale=cfg_scale,
            )

            kin: dict[str, dict[str, float]] = {}
            wrists_active = []
            rots_active = []
            local_fingers_active = []
            for vk, out in zip(verb_order, outs):
                j_hand = out["j3d_c0"][:, h_idx, :, :]  # (120, 21, 3)
                w = j_hand[:, 0, :]  # (120, 3)
                Rm = palm_rotation_from_j3d(j_hand)  # (120, 3, 3)
                # Palm-local finger coordinates (removes rigid wrist translation & palm rotation!)
                rel_f = torch.matmul(j_hand[:, finger_joint_ids, :] - w[:, None, :], Rm)  # (120, 15, 3)
                finger_flex_mm = float((rel_f - rel_f[0:1]).norm(dim=-1).mean(dim=-1).max().item() * 1000.0)
                if vk != "static_hold":
                    wrists_active.append(w)
                    rots_active.append(Rm)
                    local_fingers_active.append(rel_f)
                    a3_finger_flex.append(finger_flex_mm)
                w_ref = w[28]
                R_ref = Rm[28]
                post_w = w[32:]
                post_R = Rm[32:]
                up_mm = float((-(post_w[:, 1] - w_ref[1])).max().item() * 1000.0)
                right_mm = float((post_w[:, 0] - w_ref[0]).max().item() * 1000.0)
                horiz_mm = float((post_w[:, [0, 2]] - w_ref[[0, 2]]).norm(dim=-1).max().item() * 1000.0)
                rot_deg = float(geodesic_deg(post_R, R_ref.unsqueeze(0)).max().item())
                full_disp_mm = wrist_max_disp_mm(out["j3d_c0"], h_idx, 0)
                kin[vk] = {
                    "full_disp_mm": round(full_disp_mm, 1),
                    "post_up_mm": round(up_mm, 1),
                    "post_right_mm": round(right_mm, 1),
                    "post_horiz_span_mm": round(horiz_mm, 1),
                    "post_rot_deg": round(rot_deg, 1),
                    "palm_local_finger_flex_mm": round(finger_flex_mm, 1),
                }

            # Pairwise 4-active-verb post-reach separation (wrist position, palm rotation, AND palm-local finger pose!)
            p_diffs, r_diffs, f_diffs = [], [], []
            for i in range(4):
                for j in range(i + 1, 4):
                    p_diffs.append(float((wrists_active[i][32:] - wrists_active[j][32:]).norm(dim=-1).mean().item() * 1000.0))
                    r_diffs.append(float(geodesic_deg(rots_active[i][32:], rots_active[j][32:]).mean().item()))
                    f_diffs.append(float((local_fingers_active[i][16:] - local_fingers_active[j][16:]).norm(dim=-1).mean().item() * 1000.0))
            a3_pos_divs.append(float(np.mean(p_diffs)))
            a3_rot_divs.append(float(np.mean(r_diffs)))
            a3_finger_divs.append(float(np.mean(f_diffs)))

            # 5 Physical Directional Rules per scene
            r1_lift = kin["lift_up"]["post_up_mm"] >= max(kin["slide_right"]["post_up_mm"], kin["twist_inplace"]["post_up_mm"]) + 15.0 and kin["lift_up"]["post_up_mm"] >= 20.0
            r2_slide = (kin["slide_right"]["post_right_mm"] >= kin["lift_up"]["post_right_mm"] + 15.0) or (kin["slide_right"]["post_horiz_span_mm"] >= max(35.0, kin["slide_right"]["post_up_mm"] * 1.3))
            r3_pour = kin["tilt_pour"]["post_rot_deg"] >= kin["static_hold"]["post_rot_deg"] + 12.0 and kin["tilt_pour"]["post_rot_deg"] >= 20.0
            r4_twist = kin["twist_inplace"]["post_horiz_span_mm"] < max(kin["slide_right"]["post_horiz_span_mm"], kin["lift_up"]["full_disp_mm"]) * 0.85 and kin["twist_inplace"]["post_rot_deg"] >= 12.0
            mean_act_disp = np.mean([kin["lift_up"]["full_disp_mm"], kin["slide_right"]["full_disp_mm"], kin["tilt_pour"]["full_disp_mm"]])
            r5_hold = kin["static_hold"]["full_disp_mm"] < mean_act_disp * 0.65

            rules_dict = {
                "R1_lift_vertical_dominance": bool(r1_lift),
                "R2_slide_horizontal_dominance": bool(r2_slide),
                "R3_pour_wrist_rotation": bool(r3_pour),
                "R4_twist_compact_rotation": bool(r4_twist),
                "R5_hold_motion_suppression": bool(r5_hold),
            }
            total_rules += 5
            passed_rules += sum(rules_dict.values())
            a3_cases.append({
                "case_id": c["case_id"],
                "kinematics": kin,
                "rules": rules_dict,
                "mean_pairwise_pos_mm": round(float(np.mean(p_diffs)), 1),
                "mean_pairwise_rot_deg": round(float(np.mean(r_diffs)), 1),
            })

        axis3_summary = {
            "verb_rule_pass_pct": round(100.0 * passed_rules / max(total_rules, 1), 1),
            "rules_passed": f"{passed_rules}/{total_rules}",
            "mean_pairwise_pos_mm": round(float(np.mean(a3_pos_divs)), 1),
            "mean_pairwise_rot_deg": round(float(np.mean(a3_rot_divs)), 1),
            "mean_palm_local_finger_flex_mm": round(float(np.mean(a3_finger_flex)), 1) if a3_finger_flex else 0.0,
            "mean_pairwise_finger_pose_mm": round(float(np.mean(a3_finger_divs)), 1) if a3_finger_divs else 0.0,
            "stiff_wrist_only_warning": bool(a3_finger_divs and float(np.mean(a3_finger_divs)) < 8.0),
            "cases": a3_cases,
        }

        # ---- Axis 4: Anti-Prior Memorization Traps ----
        a4_passes = 0
        a4_cases = []
        for c in suite["axis4_antiprior"]:
            s_key = c["scene_key"]
            outs = batched_counterfactual_rollout_on_scene(
                model, suite["scenes"][s_key],
                [{"text": c["prompt_a"]}, {"text": c["prompt_b"]}],
                embed_map=embed_map, span_map=span_map,
                seed=c["seed"], device=device, drop_mano0=drop_m0,
                scene_cache=scene_cache, scene_key=s_key, cfg_scale=cfg_scale,
            )
            oa, ob = outs[0], outs[1]
            la, ra = wrist_max_disp_mm(oa["j3d_c0"], 0), wrist_max_disp_mm(oa["j3d_c0"], 1)
            lb, rb = wrist_max_disp_mm(ob["j3d_c0"], 0), wrist_max_disp_mm(ob["j3d_c0"], 1)

            if c["kind"] == "arctic_unimanual":
                # Breaks 100%-bimanual ARCTIC lock if R-only prompt moves R > L+25 and L-only moves L > R+25
                ok = ((ra - la) + (lb - rb)) > 45.0
            elif c["kind"] == "taco_role_swap":
                ok = (ra - la) > (rb - lb) + 30.0
            else:
                ok = (ra + la) > (rb + lb) * 1.35 + 25.0
            if ok:
                a4_passes += 1
            a4_cases.append({
                "case_id": c["case_id"],
                "kind": c["kind"],
                "promptA_disp_L_R_mm": [round(la, 1), round(ra, 1)],
                "promptB_disp_L_R_mm": [round(lb, 1), round(rb, 1)],
                "passed": bool(ok),
            })

        axis4_summary = {
            "anti_prior_pass_pct": round(100.0 * a4_passes / len(suite["axis4_antiprior"]), 1),
            "cases": a4_cases,
        }

        if language_only:
            return {
                "exp": spec["exp"], "ckpt": str(ckpt_path), "step": ckpt_step,
                "inputs": "text + RGB-D, no object coordinates, no MANO0",
                "ddim_steps": ddim_steps, "cfg_scale": cfg_scale,
                "hand": axis1_summary,
                "target": {k: v for k, v in axis2_summary.items() if k.startswith("pure_") or k == "cases"},
                "verb": axis3_summary, "prior": axis4_summary,
            }

        # Composite 0-100 SOP_TextScore
        s_hand = min(100.0, max(0.0, 0.6 * axis1_summary["hand_flip_win_pct"] + 0.4 * min(100.0, max(0.0, axis1_summary["mean_symmetric_hand_margin_mm"] / 1.5))))
        best_steer = max(axis2_summary["pure_text_steer_gain_mm"], axis2_summary["aligned_point_steer_gain_mm"])
        best_win = max(axis2_summary["pure_text_win_pct"], axis2_summary["aligned_point_win_pct"])
        s_spat = min(100.0, max(0.0, 0.5 * best_win + 0.5 * min(100.0, max(0.0, (best_steer + 10.0) / 0.9))))
        s_verb = min(100.0, max(0.0, 0.7 * axis3_summary["verb_rule_pass_pct"] + 0.3 * min(100.0, axis3_summary["mean_pairwise_pos_mm"] / 1.5)))
        s_anti = axis4_summary["anti_prior_pass_pct"]
        composite = round(0.25 * s_hand + 0.30 * s_spat + 0.30 * s_verb + 0.15 * s_anti, 1)

        if composite >= 72.0 and axis3_summary["verb_rule_pass_pct"] >= 60.0 and best_steer >= 25.0:
            verdict = "PASS_PROMOTE"
        elif composite >= 48.0:
            verdict = "PARTIAL_BOTTLENECK"
        else:
            verdict = "FAIL_REJECT"

        results_by_mode[mode_name] = {
            "SOP_TextScore": composite,
            "verdict": verdict,
            "subscores_0_100": {
                "handedness": round(s_hand, 1),
                "spatial_target": round(s_spat, 1),
                "verb_kinematics": round(s_verb, 1),
                "anti_prior": round(s_anti, 1),
            },
            "axis1_handedness": axis1_summary,
            "axis2_spatial_target": axis2_summary,
            "axis3_verb_kinematics": axis3_summary,
            "axis4_anti_prior": axis4_summary,
        }

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 1)
    pm = results_by_mode["with_mano0"]
    print(
        f"[SOP-Eval DONE] {spec['title']} in {elapsed}s | "
        f"SOP_TextScore(with_mano0)={pm['SOP_TextScore']} [{pm['verdict']}] "
        f"(Hand={pm['subscores_0_100']['handedness']}, Spatial={pm['subscores_0_100']['spatial_target']}, "
        f"Verb={pm['subscores_0_100']['verb_kinematics']}, AntiPrior={pm['subscores_0_100']['anti_prior']})",
        flush=True,
    )
    return {
        "key": spec["key"],
        "title": spec["title"],
        "exp": spec["exp"],
        "ckpt": str(ckpt_path),
        "step": ckpt_step,
        "is_interleaved": is_interleaved,
        "elapsed_sec": elapsed,
        "modes": results_by_mode,
    }


def render_scoreboard_markdown(model_results: list[dict[str, Any]], ddim_steps: int, cfg_scale: float) -> str:
    lines = [
        f"# Stage-2 SOP Text-Effectiveness Calibration Scoreboard (`with_mano0` Primary, DDIM={ddim_steps}, CFG={cfg_scale})",
        "",
        "| Model / Checkpoint | Step | **`SOP_TextScore`** | Verdict | Axis-1 Hand Flip% (Margin) | Axis-2 PureText Steer | Axis-2 `<TGT>` Point Steer | Axis-2 Deictic `<TGT>` | Axis-3 Verb Rules% (Pos/Rot Div) | Axis-4 Anti-Prior% |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mr in model_results:
        m = mr["modes"]["with_mano0"]
        a1 = m["axis1_handedness"]
        a2 = m["axis2_spatial_target"]
        a3 = m["axis3_verb_kinematics"]
        a4 = m["axis4_anti_prior"]
        dpt = f"{a2['deictic_point_steer_gain_mm']:+.1f} mm" if a2["deictic_point_steer_gain_mm"] is not None else "—"
        lines.append(
            f"| **{mr['title']}** | {mr['step']} | **{m['SOP_TextScore']:.1f} / 100** | `{m['verdict']}` "
            f"| {a1['hand_flip_win_pct']:.0f}% (`{a1['mean_symmetric_hand_margin_mm']:+.0f}mm`) "
            f"| `{a2['pure_text_steer_gain_mm']:+.1f} mm` ({a2['pure_text_win_pct']:.0f}%) "
            f"| `{a2['aligned_point_steer_gain_mm']:+.1f} mm` ({a2['aligned_point_win_pct']:.0f}%) "
            f"| `{dpt}` "
            f"| {a3['verb_rule_pass_pct']:.1f}% ({a3['rules_passed']}, `{a3['mean_pairwise_pos_mm']:.0f}mm` / `{a3['mean_pairwise_rot_deg']:.0f}°`) "
            f"| {a4['anti_prior_pass_pct']:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def parse_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=tuple(PRESET_MODELS.keys()), default=None)
    p.add_argument(
        "--model",
        action="append",
        default=[],
        help="Custom model spec 'key:exp_name:/abs/path/to/ckpt' (repeatable)",
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--cpu-threads", type=int, default=24)
    p.add_argument("--ddim-steps", type=int, default=10)
    p.add_argument("--cfg-scale", type=float, default=3.0)
    p.add_argument("--include-no-mano0", action="store_true")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval"),
    )
    p.add_argument("--tag", type=str, default="calibration_scoreboard")
    return p.parse_args()


def main() -> int:
    cli = parse_cli()
    if cli.device == "cpu":
        torch.set_num_threads(int(cli.cpu_threads))
    device = torch.device(cli.device)

    specs: list[dict[str, str]] = []
    if cli.preset:
        specs.extend(PRESET_MODELS[cli.preset])
    for item in cli.model:
        parts = item.split(":", 2)
        if len(parts) != 3:
            raise ValueError(f"--model must have format 'key:exp_name:/path/to/ckpt', got {item!r}")
        specs.append({"key": parts[0], "title": parts[0], "exp": parts[1], "ckpt": parts[2]})
    if not specs:
        specs.extend(PRESET_MODELS["calibration_core"])

    cli.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cli.out_dir / "cache" / "t5_sop_benchmark_bank_v1.pt"

    sys.argv = ["train_minimal.py", "--exp", "0917_xperience_holoassist_full_big_no_latentact", "--no-load-llm"]
    ref_cfg = build_cfg(parse_args())
    print("[SOP-Eval] Building 4-axis counterfactual benchmark suite ...", flush=True)
    suite = build_sop_benchmark_suite(ref_cfg)
    all_prompts = collect_all_benchmark_prompts(suite)
    embed_map, span_map = load_or_encode_prompt_bank(all_prompts, cache_path=cache_path, device=device)

    all_results = []
    for sp in specs:
        res = evaluate_single_checkpoint(
            sp,
            suite,
            embed_map,
            span_map,
            device=device,
            ddim_steps=cli.ddim_steps,
            cfg_scale=cli.cfg_scale,
            include_no_mano0=cli.include_no_mano0,
        )
        all_results.append(res)

    md_report = render_scoreboard_markdown(all_results, ddim_steps=cli.ddim_steps, cfg_scale=cli.cfg_scale)
    json_path = cli.out_dir / f"{cli.tag}.json"
    md_path = cli.out_dir / f"{cli.tag}.md"
    json_path.write_text(
        json.dumps(
            {
                "ddim_steps": cli.ddim_steps,
                "cfg_scale": cli.cfg_scale,
                "device": str(device),
                "models": all_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    md_path.write_text(md_report, encoding="utf-8")
    print("\n" + md_report, flush=True)
    print(f"[SOP-Eval] Saved JSON -> {json_path}\n[SOP-Eval] Saved MD   -> {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
