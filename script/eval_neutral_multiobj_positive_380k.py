#!/usr/bin/env python3
"""Definitive Neutral-Start, Multi-Object, Positive-Prompt Evaluation on Unseen TACO/test & H2O.

Compares 4 full-scale mature models side-by-side across 4 GPUs:
  Col 1: Orig v1 (380k)
  Col 2: FullBig Scratch+Fix (380k FINAL!)
  Col 3: NEW: Warm380k+RouteA+NoWrist (50k)
  Col 4: NEW+: Cont Full16 RouteA+NoWrist (50k+50k = 100k!)

Scenes (all 100% UNSEEN, with NEUTRAL frame-0 hands touching ZERO objects & 2 distinct tabletop objects):
  1. TACO/test seq_1251 (Orange kettle left + White kettle right) — Pair 1: Pour White->Orange vs Pour Orange->White
  2. TACO/test seq_1251 (Orange kettle left + White kettle right) — Pair 2: Left hand lifts Orange kettle vs Right hand lifts White kettle
  3. TACO/test seq_108  (Dark round plate left-center + Wooden spatula right) — Pair 3: Right hand stir-fries with spatula vs Both hands lift dark plate
  4. H2O seq_310        (Dark mug left + Blue-white milk carton center) — Pair 4: Left hand picks up dark mug vs Right hand picks up milk carton
  5. H2O seq_310        (Dark mug left + Blue-white milk carton center) — Pair 5: Right hand tilts milk carton to pour into mug vs Both hands lift milk carton straight up
"""
from __future__ import annotations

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

from script.eval_multi_dataset_clean_text_switch import assemble_clean_switch_video, render_clean_16x9_overlay
from script.eval_pilot_4way_comparison import (
    ARTIFACT_DIR,
    FINGERTIP_VERT_INDICES,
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


def sample_3d_point_at_uv(xyzmap: torch.Tensor, u_norm: float, v_norm: float) -> torch.Tensor:
    """Lookup median valid 3D point in cam0 around normalized (u, v) in xyzmap."""
    xyz = xyzmap.float()
    H, W, _ = xyz.shape
    u = int(round(u_norm * (W - 1)))
    v = int(round(v_norm * (H - 1)))
    for rad in (5, 10, 18):
        patch = xyz[max(0, v - rad): min(H, v + rad + 1), max(0, u - rad): min(W, u + rad + 1)].reshape(-1, 3)
        ok = torch.isfinite(patch).all(dim=-1) & (patch.norm(dim=-1) > 0.10) & (patch[:, 2] > 0.15)
        if bool(ok.any()):
            return patch[ok].median(dim=0).values.cpu()
    return torch.zeros(3)


def load_5_neutral_positive_pairs(cfg) -> list[dict[str, Any]]:
    ds_taco = build_hand_dataset(
        data_dir="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_v5_full/taco/test",
        dataset_name="taco",
        cfg=cfg,
        max_frames=120,
        force_no_text=False,
        text_stripped_prob=1.0,
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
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

    s_kettle = ds_taco[268]   # TACO/test seq_1251: orange kettle (left ~0.46, 0.48) + white kettle (right ~0.70, 0.53)
    s_spatula = ds_taco[90]   # TACO/test seq_108: dark round plate (center-left ~0.47, 0.62) + wooden spatula (right ~0.63, 0.63)
    s_milk_mug = ds_h2o[236]  # H2O seq_310: dark mug (left ~0.29, 0.40) + milk carton (center ~0.51, 0.45)

    p_orange_kettle = sample_3d_point_at_uv(s_kettle["xyzmap"], 0.46, 0.48)
    p_white_kettle = sample_3d_point_at_uv(s_kettle["xyzmap"], 0.70, 0.53)
    p_plate = sample_3d_point_at_uv(s_spatula["xyzmap"], 0.47, 0.62)
    p_spatula = sample_3d_point_at_uv(s_spatula["xyzmap"], 0.63, 0.63)
    p_mug = sample_3d_point_at_uv(s_milk_mug["xyzmap"], 0.29, 0.40)
    p_milk = sample_3d_point_at_uv(s_milk_mug["xyzmap"], 0.51, 0.45)

    return [
        {
            "pair_id": "taco_kettle_pour_swap",
            "group": "taco_neutral",
            "banner": "Unseen TACO/test seq_1251 (Neutral Start: 2 Kettles - Role Swap)",
            "sample": s_kettle,
            "text_a": "The right hand grips the white kettle by its handle and pours into the orange kettle while the left hand holds the orange kettle.",
            "text_b": "The left hand grips the orange kettle by its handle and pours into the white kettle while the right hand holds the white kettle.",
            "obj_left_name": "orange_kettle",
            "obj_left_p3d": p_orange_kettle,
            "obj_right_name": "white_kettle",
            "obj_right_p3d": p_white_kettle,
        },
        {
            "pair_id": "taco_kettle_hand_pick",
            "group": "taco_neutral",
            "banner": "Unseen TACO/test seq_1251 (Neutral Start: Pick Left Orange vs Right White Kettle)",
            "sample": s_kettle,
            "text_a": "The left hand reaches forward, grasps the orange kettle on the left, and lifts it up off the table.",
            "text_b": "The right hand reaches forward, grasps the white kettle on the right, and lifts it up off the table.",
            "obj_left_name": "orange_kettle",
            "obj_left_p3d": p_orange_kettle,
            "obj_right_name": "white_kettle",
            "obj_right_p3d": p_white_kettle,
        },
        {
            "pair_id": "taco_spatula_vs_plate",
            "group": "taco_neutral",
            "banner": "Unseen TACO/test seq_108 (Neutral Start: Right Stir-Fry Spatula vs Both Lift Plate)",
            "sample": s_spatula,
            "text_a": "The right hand picks up the wooden spatula and stir-fries over the dark plate while the left hand steadies the plate.",
            "text_b": "Both hands grasp the opposite sides of the dark round plate and lift the plate up above the table.",
            "obj_left_name": "dark_plate",
            "obj_left_p3d": p_plate,
            "obj_right_name": "wooden_spatula",
            "obj_right_p3d": p_spatula,
        },
        {
            "pair_id": "h2o_mug_vs_milk",
            "group": "h2o_neutral",
            "banner": "Zero-Shot H2O seq_310 (Neutral Start: Left Hand Dark Mug vs Right Hand Milk Carton)",
            "sample": s_milk_mug,
            "text_a": "The left hand reaches out, grasps the dark gray mug on the left side of the table, and lifts it up.",
            "text_b": "The right hand reaches out, grasps the blue-and-white carton of milk in the center, and lifts it up.",
            "obj_left_name": "dark_mug",
            "obj_left_p3d": p_mug,
            "obj_right_name": "milk_carton",
            "obj_right_p3d": p_milk,
        },
        {
            "pair_id": "h2o_pour_vs_bimanual_lift",
            "group": "h2o_neutral",
            "banner": "Zero-Shot H2O seq_310 (Neutral Start: Right Hand Pour Milk vs Both Hands Lift Milk)",
            "sample": s_milk_mug,
            "text_a": "The right hand grasps the blue-and-white carton of milk and tilts it over the dark mug to pour.",
            "text_b": "Both hands reach forward together, grasp the blue-and-white carton of milk, and lift it straight up.",
            "obj_left_name": "dark_mug",
            "obj_left_p3d": p_mug,
            "obj_right_name": "milk_carton",
            "obj_right_p3d": p_milk,
        },
    ]


def analyze_pair_geometry(oa: dict[str, torch.Tensor], ob: dict[str, torch.Tensor], pair: dict[str, Any]) -> dict[str, Any]:
    ja, jb = oa["j3d_c0"], ob["j3d_c0"]          # (L, 2, 21, 3)
    va, vb = oa["verts_c0"], ob["verts_c0"]      # (L, 2, 778, 3)
    wa, wb = ja[:, :, 0, :], jb[:, :, 0, :]      # (L, 2, 3)

    # Exact 3D trajectory separation between Prompt A and Prompt B (left wrist, right wrist, overall)
    diff_left_mm = float((wa[:, 0] - wb[:, 0]).norm(dim=-1).mean().item() * 1000.0)
    diff_right_mm = float((wa[:, 1] - wb[:, 1]).norm(dim=-1).mean().item() * 1000.0)
    diff_mean_mm = 0.5 * (diff_left_mm + diff_right_mm)

    # Max reach displacement from frame 0 for each hand under Prompt A vs Prompt B
    reach_L_a = float((wa[:, 0] - wa[0:1, 0]).norm(dim=-1).max().item() * 1000.0)
    reach_R_a = float((wa[:, 1] - wa[0:1, 1]).norm(dim=-1).max().item() * 1000.0)
    reach_L_b = float((wb[:, 0] - wb[0:1, 0]).norm(dim=-1).max().item() * 1000.0)
    reach_R_b = float((wb[:, 1] - wb[0:1, 1]).norm(dim=-1).max().item() * 1000.0)

    # Closest fingertip approach (t >= 15) to Object Left vs Object Right
    pL = pair["obj_left_p3d"].view(1, 1, 3)
    pR = pair["obj_right_p3d"].view(1, 1, 3)
    tips_La = va[15:, 0, FINGERTIP_VERT_INDICES, :]
    tips_Ra = va[15:, 1, FINGERTIP_VERT_INDICES, :]
    tips_Lb = vb[15:, 0, FINGERTIP_VERT_INDICES, :]
    tips_Rb = vb[15:, 1, FINGERTIP_VERT_INDICES, :]

    return {
        "A_vs_B_left_wrist_mm": round(diff_left_mm, 1),
        "A_vs_B_right_wrist_mm": round(diff_right_mm, 1),
        "A_vs_B_mean_wrist_mm": round(diff_mean_mm, 1),
        "max_reach_from_t0_mm": {
            "TextA_Left": round(reach_L_a, 1),
            "TextA_Right": round(reach_R_a, 1),
            "TextB_Left": round(reach_L_b, 1),
            "TextB_Right": round(reach_R_b, 1),
        },
        "min_fingertip_dist_to_objects_mm": {
            f"TextA_L_to_{pair['obj_left_name']}": round(float((tips_La - pL).norm(dim=-1).min().item() * 1000.0), 1),
            f"TextA_R_to_{pair['obj_right_name']}": round(float((tips_Ra - pR).norm(dim=-1).min().item() * 1000.0), 1),
            f"TextB_L_to_{pair['obj_left_name']}": round(float((tips_Lb - pL).norm(dim=-1).min().item() * 1000.0), 1),
            f"TextB_R_to_{pair['obj_right_name']}": round(float((tips_Rb - pR).norm(dim=-1).min().item() * 1000.0), 1),
        },
    }


def worker_eval(gpu_id: int, spec: dict[str, Any], pairs: list[dict[str, Any]], embed_map: dict[str, torch.Tensor], out_f: Path):
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    t0 = time.time()
    print(f"[GPU {gpu_id}] Loading {spec['title']} ...", flush=True)
    model, _, ckpt_step = load_eval_model(spec["exp"], Path(spec["ckpt"]), device=device, ddim_steps=30, cfg_scale=3.0)
    sc_cache: dict[int, tuple[Any, ...]] = {}

    pair_metrics: dict[str, Any] = {}
    pair_verts: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    for p_i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        pair_metrics[pid] = {}
        pair_verts[pid] = {}
        ea = embed_map[pair["text_a"]]
        eb = embed_map[pair["text_b"]]
        seed_val = 66000 + (p_i + 1) * 37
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
            pair_metrics[pid][m_name] = analyze_pair_geometry(oa, ob, pair)
            pair_verts[pid][m_name] = (oa["verts_c0"], ob["verts_c0"])

    torch.save({
        "key": spec["key"],
        "title": spec["title"],
        "step": ckpt_step,
        "pair_metrics": pair_metrics,
        "pair_verts": pair_verts,
    }, out_f)
    print(f"[GPU {gpu_id}] Finished {spec['title']} in {time.time() - t0:.1f}s", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/eval_neutral380k_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    endec_cpu = instantiate(cfg.model.pipeline.endecoder).eval()

    print("[1/4] Loading 5 neutral-start multi-object unseen pairs (TACO/test + H2O) ...", flush=True)
    pairs = load_5_neutral_positive_pairs(cfg)

    print("[2/4] Encoding positive prompts with local T5-3B ...", flush=True)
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
    json_out = OUT_VIDEO_DIR / "neutral_multiobj_positive_380k_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(json_out, ARTIFACT_DIR / json_out.name)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    print("[4/4] Rendering clean 16:9 neutral-start positive-prompt videos ...", flush=True)
    import nvdiffrast.torch as dr
    r_dev = torch.device("cuda:0")
    glctx = dr.RasterizeCudaContext(device=r_dev)
    endec_gpu = endec_cpu.to(r_dev)
    col_titles = [m["title"] for m in model_specs]

    for grp, grp_pairs in (
        ("taco_neutral", [p for p in pairs if p["group"] == "taco_neutral"]),
        ("h2o_neutral", [p for p in pairs if p["group"] == "h2o_neutral"]),
    ):
        for m_name, m_lbl in (("with_mano0", "Frame-0 Hand Given"), ("no_mano0", "No Frame-0 Hand")):
            all_frames = []
            for p_i, pair in enumerate(grp_pairs):
                pid = pair["pair_id"]
                bg = pair["sample"]["first_img"].numpy()
                K_np = pair["sample"]["K_fullimg"].numpy()
                if K_np.ndim == 3:
                    K_np = K_np[0]
                top_p, bot_p = [], []
                for item in loaded:
                    va, vb = item["pair_verts"][pid][m_name]
                    top_p.append(render_clean_16x9_overlay(va, bg, K_np, endec_gpu, glctx, r_dev))
                    bot_p.append(render_clean_16x9_overlay(vb, bg, K_np, endec_gpu, glctx, r_dev))
                cframes = assemble_clean_switch_video(
                    top_row_panels=top_p,
                    bot_row_panels=bot_p,
                    col_titles=col_titles,
                    prompt_top=pair["text_a"],
                    prompt_bot=pair["text_b"],
                    dataset_banner=f"{pair['banner']} [{m_lbl}]",
                )
                all_frames.extend(cframes)
                strip_p = OUT_VIDEO_DIR / f"neutral380k_strip_{pid}_{m_name}.png"
                save_keyframe_strip(cframes, strip_p, indices=(12, 48, 84, 114))
                shutil.copy2(strip_p, ARTIFACT_DIR / strip_p.name)
            mp4_p = OUT_VIDEO_DIR / f"neutral380k_{grp}_{m_name}.mp4"
            write_h264_mp4(mp4_p, all_frames, fps=24.0)
            shutil.copy2(mp4_p, ARTIFACT_DIR / mp4_p.name)
            print(f"[SAVED] {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)


if __name__ == "__main__":
    main()
