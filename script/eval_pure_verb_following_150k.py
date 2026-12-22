#!/usr/bin/env python3
"""Controlled Pure Verb-Following Benchmark (Fixed Scene + Fixed Hand + Fixed Target Object, 4 Distinct Verbs).

Grid Layout per video (2 rows x 4 columns):
  - Top Row   : FullBig Scratch+Fix (380k FINAL)
  - Bottom Row: NEW+: Cont Full16 (150k = 50k + 100k milestone, step00100000_weights_only.ckpt)
  - Columns   :
      Col 1: Verb 1 — LIFT UP       (vertical upward translation)
      Col 2: Verb 2 — SLIDE / PUSH  (horizontal planar translation on table)
      Col 3: Verb 3 — TILT & POUR   (large wrist orientation roll/pitch)
      Col 4: Verb 4 — TWIST / CAP   (in-place wrist/finger rotation at top of object)

Datasets tested (all fixed 120 frames, static frame-0 camera):
  1. HOT3D/test #0       : right hand + white mug on the right
  2. Zero-Shot H2O #310  : right hand + blue-and-white milk carton (tests affordance lock vs verb!)
  3. OakInk2Clip/val #1  : right hand + round blue bowl in the center
"""
from __future__ import annotations

import json
import math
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

import numpy as np
import torch
import torch.multiprocessing as mp
from hydra.utils import instantiate

from script.eval_fixed120_multidataset_notaco import override_sample_to_fixed_120
from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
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


def palm_rotation_from_j3d(j3d_hand: torch.Tensor) -> torch.Tensor:
    """Compute rigid orthonormal 3D palm orientation SO(3) (T, 3, 3) from MANO 21 joints (0=wrist, 5=index_mcp, 9=mid_mcp, 13=ring_mcp)."""
    v_fwd = j3d_hand[:, 9, :] - j3d_hand[:, 0, :]
    e1 = v_fwd / v_fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v_side = j3d_hand[:, 5, :] - j3d_hand[:, 13, :]
    v_side_orth = v_side - (v_side * e1).sum(dim=-1, keepdim=True) * e1
    e2 = v_side_orth / v_side_orth.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)

OUT_VIDEO_DIR = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos")

VERB_COL_TITLES = [
    "Verb 1: LIFT STRAIGHT UP",
    "Verb 2: SLIDE ON TABLE",
    "Verb 3: TILT TO POUR",
    "Verb 4: TWIST / UNSCREW",
]


def geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """Geodesic angle in degrees between batches of SO(3) matrices (..., 3, 3)."""
    R_rel = torch.matmul(R1, R2.transpose(-1, -2))
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_theta = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos_theta) * (180.0 / math.pi)


def analyze_4verbs_kinematics(outs: list[dict[str, torch.Tensor]], hand_idx: int = 1) -> dict[str, Any]:
    """Compute physical 3D wrist translation & orientation separation across 4 verbs for target hand_idx (1=Right)."""
    # In camera-0 coordinates (OpenCV camera: +X right, +Y down, +Z forward/depth):
    #   upward lift = -delta_Y, rightward = +delta_X, forward = +delta_Z
    per_verb = {}
    wrists = []
    rots = []
    verb_keys = ("lift_up", "slide_table", "tilt_pour", "twist_cap")
    for vk, out in zip(verb_keys, outs):
        w = out["j3d_c0"][:, hand_idx, 0, :]  # (120, 3)
        other_w = out["j3d_c0"][:, 1 - hand_idx, 0, :]
        Rm = palm_rotation_from_j3d(out["j3d_c0"][:, hand_idx, :, :])  # (120, 3, 3)
        wrists.append(w)
        rots.append(Rm)

        # Reference contact window ~ frame 30 (after initial reach) vs frames 35..119
        w_ref = w[30]
        R_ref = Rm[30]
        post_w = w[35:]
        post_R = Rm[35:]
        dx_mm = (post_w[:, 0] - w_ref[0]) * 1000.0
        up_mm = -(post_w[:, 1] - w_ref[1]) * 1000.0  # + means lifted UP in camera view
        dz_mm = (post_w[:, 2] - w_ref[2]) * 1000.0
        rot_from_contact_deg = geodesic_deg(post_R, R_ref.unsqueeze(0))
        reach_r_mm = float((w - w[0:1]).norm(dim=-1).max().item() * 1000.0)
        reach_l_mm = float((other_w - other_w[0:1]).norm(dim=-1).max().item() * 1000.0)

        per_verb[vk] = {
            "right_reach_from_t0_mm": round(reach_r_mm, 1),
            "left_reach_from_t0_mm": round(reach_l_mm, 1),
            "post_frame30_max_upward_mm": round(float(up_mm.max().item()), 1),
            "post_frame30_net_dx_range_mm": [round(float(dx_mm.min().item()), 1), round(float(dx_mm.max().item()), 1)],
            "post_frame30_max_horiz_span_mm": round(float((post_w[:, [0, 2]] - w_ref[[0, 2]]).norm(dim=-1).max().item() * 1000.0), 1),
            "post_frame30_max_wrist_rot_deg": round(float(rot_from_contact_deg.max().item()), 1),
        }

    pairwise_pos_mm = {}
    pairwise_rot_deg = {}
    for i in range(4):
        for j in range(i + 1, 4):
            pair_name = f"{verb_keys[i]}__vs__{verb_keys[j]}"
            # Measure post-reach (frames 35..119) trajectory & wrist rotation difference!
            p_diff = float((wrists[i][35:] - wrists[j][35:]).norm(dim=-1).mean().item() * 1000.0)
            r_diff = float(geodesic_deg(rots[i][35:], rots[j][35:]).mean().item())
            pairwise_pos_mm[pair_name] = round(p_diff, 1)
            pairwise_rot_deg[pair_name] = round(r_diff, 1)

    return {
        "per_verb": per_verb,
        "post_reach_pairwise_wrist_pos_mm": pairwise_pos_mm,
        "post_reach_pairwise_wrist_rot_deg": pairwise_rot_deg,
        "mean_pairwise_pos_mm": round(float(np.mean(list(pairwise_pos_mm.values()))), 1),
        "mean_pairwise_rot_deg": round(float(np.mean(list(pairwise_rot_deg.values()))), 1),
    }


def load_verb_benchmarks(cfg) -> list[dict[str, Any]]:
    val_src = resolve_val_sources(cfg)[0]
    ds_hot3d = build_hand_dataset(
        data_dir=val_src.data_dir, dataset_name=val_src.name, cfg=cfg, max_frames=120,
        force_no_text=False, visual_condition=val_src.visual_condition,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_h2o = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train",
        dataset_name="h2o", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )
    ds_oak2 = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5/oakink2clip/val",
        dataset_name="oakink2clip", cfg=cfg, max_frames=120, force_no_text=False, text_stripped_prob=1.0,
        attach_online_hamer_paths=False, is_training_source=False,
    )

    return [
        {
            "scene_id": "hot3d_mug_4verbs",
            "render_wh": (312, 312),
            "banner": "HOT3D/test #0 (Same Right Hand + Same White Mug -> 4 Different Verbs, Fixed 120f)",
            "sample": override_sample_to_fixed_120(ds_hot3d[0], 120),
            "verbs": [
                "The right hand reaches forward, grasps the white mug on the right side of the table, and lifts it straight up high into the air.",
                "The right hand reaches forward, grasps the white mug on the right, and slides it horizontally leftward across the table surface.",
                "The right hand reaches forward, grasps the white mug on the right, and tilts it sideways over the center of the table to pour.",
                "The right hand reaches forward, holds the top of the white mug on the right, and twists it repeatedly back and forth in place.",
            ],
        },
        {
            "scene_id": "h2o_milk_4verbs",
            "render_wh": (416, 234),
            "banner": "Zero-Shot H2O #310 (Same Right Hand + Same Milk Carton -> 4 Different Verbs, Fixed 120f)",
            "sample": override_sample_to_fixed_120(ds_h2o[236], 120),
            "verbs": [
                "The right hand reaches out, grasps the blue-and-white milk carton, and lifts it straight up high above the table.",
                "The right hand reaches out, grasps the blue-and-white milk carton, and slides it horizontally rightward across the wooden table.",
                "The right hand reaches out, grasps the blue-and-white milk carton, and tilts it leftward over the dark mug to pour milk.",
                "The right hand reaches out, pinches the small cap on top of the blue-and-white milk carton, and twists it to unscrew the cap.",
            ],
        },
        {
            "scene_id": "oakink2_bowl_4verbs",
            "render_wh": (416, 234),
            "banner": "OakInk2Clip/val #1 (Same Right Hand + Same Blue Bowl -> 4 Different Verbs, Fixed 120f)",
            "sample": override_sample_to_fixed_120(ds_oak2[1], 120),
            "verbs": [
                "The right hand grasps the rim of the round blue bowl in the center and lifts the blue bowl straight up high.",
                "The right hand grasps the round blue bowl in the center and pushes it horizontally rightward across the table.",
                "The right hand grasps the round blue bowl in the center and tilts it steeply sideways to pour out its contents.",
                "The right hand holds the rim of the round blue bowl in the center and rotates the bowl clockwise on the table.",
            ],
        },
    ]


def worker_model(gpu_id: int, spec: dict[str, Any], scenes: list[dict[str, Any]], embed_map: dict[str, torch.Tensor], out_f: Path):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=30, cfg_scale=3.0)
    sc_cache: dict[int, tuple[Any, ...]] = {}
    s_metrics: dict[str, Any] = {}
    s_verts: dict[str, dict[str, list[torch.Tensor]]] = {}

    for s_i, sc in enumerate(scenes):
        sid = sc["scene_id"]
        s_metrics[sid] = {}
        s_verts[sid] = {}
        seed_val = 77000 + (s_i + 1) * 53
        uid = s_i + 1

        for m_name, drop_m0 in (("no_mano0", True), ("with_mano0", False)):
            outs = []
            for v_txt in sc["verbs"]:
                out = run_generation_rollout(
                    model, sc["sample"], embed_map[v_txt], v_txt, None, None, None,
                    seed=seed_val, device=device, drop_mano0=drop_m0, scene_cache_dict=sc_cache, sample_uid=uid,
                )
                outs.append(out)
            s_metrics[sid][m_name] = analyze_4verbs_kinematics(outs, hand_idx=1)
            s_verts[sid][m_name] = [o["verts_c0"] for o in outs]

    torch.save({
        "key": spec["key"],
        "title": spec["title"],
        "step": ckpt_step,
        "scene_metrics": s_metrics,
        "scene_verts": s_verts,
    }, out_f)
    print(f"[GPU {gpu_id}] Finished {spec['title']} (step={ckpt_step}) in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/verb_eval_150k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    scenes = load_verb_benchmarks(cfg)

    pcache = PromptEncoderCache(device=torch.device("cuda:0"))
    uniq_texts = list(dict.fromkeys([t for sc in scenes for t in sc["verbs"]]))
    embs = pcache.encode_prompts(uniq_texts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(uniq_texts)}
    pcache.unload()

    model_specs = [
        {
            "key": "fullbig_scratch_380k",
            "title": "Row 1: FullBig Scratch+Fix (380k FINAL)",
            "exp": "full_big_text_bugfix",
            "ckpt": str(MIRROR_ROOT / "full_big_text_bugfix_seed42" / "final_weights_only.ckpt"),
        },
        {
            "key": "new_cont_full16_150k",
            "title": "Row 2: NEW+ Cont Full16 (50k+100k=150k)",
            "exp": "step2a_full_big_puregen_nowrist",
            "ckpt": str(MIRROR_ROOT / "step2a_cont50k_fullbig_150k_seed42" / "milestones" / "step00100000_weights_only.ckpt"),
        },
    ]

    procs, out_files = [], []
    for g_i, spec in enumerate(model_specs):
        out_f = tmp_dir / f"verb_{spec['key']}.pt"
        if out_f.exists():
            out_f.unlink()
        out_files.append(out_f)
        p = mp.Process(target=worker_model, args=(g_i, spec, scenes, embed_map, out_f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker failed with exitcode={p.exitcode}")

    loaded = [torch.load(f, map_location="cpu", weights_only=False) for f in out_files]
    summary = {
        "models": {
            item["key"]: {"title": item["title"], "step": item["step"], "scenes": item["scene_metrics"]}
            for item in loaded
        }
    }
    json_out = OUT_VIDEO_DIR / "verb_following_4verbs_150k_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)

    row_top_item, row_bot_item = loaded[0], loaded[1]
    for sc in scenes:
        sid = sc["scene_id"]
        out_w, out_h = sc["render_wh"]
        bg = sc["sample"]["first_img"].numpy()
        K_np = sc["sample"]["K_fullimg"].numpy()
        if K_np.ndim == 3:
            K_np = K_np[0]

        for m_name, m_lbl in (("no_mano0", "No Frame-0 Hand"), ("with_mano0", "Frame-0 Hand Given")):
            top_panels = [
                render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h)
                for v in row_top_item["scene_verts"][sid][m_name]
            ]
            bot_panels = [
                render_clean_16x9_overlay(v, bg, K_np, endec_gpu, glctx, r_dev, out_w=out_w, out_h=out_h)
                for v in row_bot_item["scene_verts"][sid][m_name]
            ]
            cframes = assemble_clean_switch_video(
                top_row_panels=top_panels,
                bot_row_panels=bot_panels,
                col_titles=VERB_COL_TITLES,
                prompt_top=f"{row_top_item['title']}  |  Cols = [Lift Up | Slide | Tilt/Pour | Twist]",
                prompt_bot=f"{row_bot_item['title']}  |  Cols = [Lift Up | Slide | Tilt/Pour | Twist]",
                dataset_banner=f"{sc['banner']} [{m_lbl}]",
            )
            strip_p = OUT_VIDEO_DIR / f"verb4_strip_{sid}_{m_name}.png"
            save_keyframe_strip(cframes, strip_p, indices=(15, 50, 85, 115))
            mp4_p = OUT_VIDEO_DIR / f"verb4_{sid}_{m_name}.mp4"
            write_h264_mp4(mp4_p, cframes, fps=24.0)
            print(f"[SAVED] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
