#!/usr/bin/env python3
"""Zero-training CFG scale sweep on v3c 100k (uncond = scene kept, text+coord dropped).
Targets the two user-reported failures: OakInk2 same-trend retraction (text + deictic <TGT>) and H2O seq_174.
One GPU per scale. Saves metrics JSON + verts for later rendering."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("GENHAND_DATASET_INDEX_CACHE_DIR",
                      "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
REPO = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch
import torch.multiprocessing as mp

from model.conditioning.target_extractor import build_referent_span_mask_from_captions
from script.eval_fixed120_multidataset_notaco import load_non_taco_120_benchmarks, summarize_motion_pair
from script.eval_pilot_4way_comparison import MIRROR_ROOT, PromptEncoderCache, build_cfg, load_eval_model, parse_args, run_generation_rollout
from script.eval_visual_prompt_vs_pure_text_150k import (
    build_benchmarks as load_vp, lookup_3d_point_from_uv, min_hand_dist_to_3d_mm, rollout_with_visual_prompt)

SCALES = [float(s) for s in os.environ.get("SWEEP_SCALES", "3,5,7,10").split(",")]
CKPT_STEP = os.environ.get("SWEEP_STEP", "00100000")
TAG = os.environ.get("SWEEP_TAG", f"v3c{int(CKPT_STEP)//1000}k")
EXP = os.environ.get("SWEEP_EXP", "pilot_scene_v3c_hi224_noln_future_heatmap")
CKPT = Path(os.environ.get(
    "SWEEP_CKPT",
    str(MIRROR_ROOT / "pilot_scene_v3c_hi224_noln_future_heatmap_scratch100k_seed42" / "milestones" / f"step{CKPT_STEP}_weights_only.ckpt"),
))
TMP = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe/scratch/cfg_sweep")
OUT_JSON = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_vis_videos") / f"cfg_sweep_{TAG}_summary.json"


def worker(gpu, scale, pairs, vp_cases, embed_map, span_map, out_f):
    dev = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(dev)
    model, _, step = load_eval_model(EXP, CKPT, device=dev, ddim_steps=30, cfg_scale=scale)
    res, verts = {"scale": scale, "step": step, "s1": {}, "s3": {}}, {"s1": {}, "s3": {}}
    sc1 = {}
    for p_i, pair in enumerate(pairs):
        pid = pair["pair_id"]
        res["s1"][pid], verts["s1"][pid] = {}, {}
        seed, uid = 55000 + (p_i + 1) * 41, 100 + p_i
        for m, d0 in (("no_mano0", True), ("with_mano0", False)):
            oa = run_generation_rollout(model, pair["sample"], embed_map[pair["text_a"]], pair["text_a"], None, None, None,
                                        seed=seed, device=dev, drop_mano0=d0, scene_cache_dict=sc1, sample_uid=uid)
            ob = run_generation_rollout(model, pair["sample"], embed_map[pair["text_b"]], pair["text_b"], None, None, None,
                                        seed=seed, device=dev, drop_mano0=d0, scene_cache_dict=sc1, sample_uid=uid)
            res["s1"][pid][m] = summarize_motion_pair(oa, ob)
            verts["s1"][pid][m] = (oa["verts_c0"], ob["verts_c0"])
    sc3 = {}
    for c_i, case in enumerate(vp_cases):
        cid = case["case_id"]
        res["s3"][cid], verts["s3"][cid] = {}, {}
        seed, uid = 88000 + (c_i + 1) * 43, 300 + c_i
        pa, pb = lookup_3d_point_from_uv(case["sample"], case["uv_a"]), lookup_3d_point_from_uv(case["sample"], case["uv_b"])
        for mk in ("pure_text", "deictic_point"):
            ta, tb = (case["pure_a"], case["pure_b"]) if mk == "pure_text" else (case["deictic_a"], case["deictic_b"])
            ua, ub = (None, None) if mk == "pure_text" else (case["uv_a"], case["uv_b"])
            sa, sb = (None, None) if mk == "pure_text" else (span_map[ta], span_map[tb])
            res["s3"][cid][mk], verts["s3"][cid][mk] = {}, {}
            for m, d0 in (("no_mano0", True), ("with_mano0", False)):
                oa = rollout_with_visual_prompt(model, case["sample"], embed_map[ta], ta, uv=ua, bbox=None, span_mask=sa,
                                                seed=seed, device=dev, drop_mano0=d0, scene_cache_dict=sc3, sample_uid=uid)
                ob = rollout_with_visual_prompt(model, case["sample"], embed_map[tb], tb, uv=ub, bbox=None, span_mask=sb,
                                                seed=seed, device=dev, drop_mano0=d0, scene_cache_dict=sc3, sample_uid=uid)
                md = summarize_motion_pair(oa, ob)
                md["distA_mm"] = min_hand_dist_to_3d_mm(oa["verts_c0"], case["hand_a"], pa)
                md["distB_mm"] = min_hand_dist_to_3d_mm(ob["verts_c0"], case["hand_b"], pb)
                res["s3"][cid][mk][m] = md
                verts["s3"][cid][mk][m] = (oa["verts_c0"], ob["verts_c0"])
    torch.save({"res": res, "verts": verts}, out_f)
    print(f"[GPU {gpu}] scale={scale} done", flush=True)


def main():
    mp.set_start_method("spawn", force=True)
    mp.set_sharing_strategy("file_system")
    TMP.mkdir(parents=True, exist_ok=True)
    sys.argv = ["train_minimal.py", "--exp", "step2a_full_big_puregen_nowrist", "--no-load-llm"]
    cfg = build_cfg(parse_args())
    pairs = [p for p in load_non_taco_120_benchmarks(cfg) if p["pair_id"].startswith(("h2o", "oakink2"))]
    vp_cases = [c for c in load_vp(cfg) if c["case_id"] == "oakink2_pure_visual_target_switch"]
    print("pairs:", [p["pair_id"] for p in pairs], flush=True)
    txts = []
    for p in pairs:
        txts += [p["text_a"], p["text_b"]]
    for c in vp_cases:
        txts += [c["pure_a"], c["pure_b"], c["deictic_a"], c["deictic_b"]]
    txts = list(dict.fromkeys(txts))
    pc = PromptEncoderCache(device=torch.device("cpu"))
    embs = pc.encode_prompts(txts)
    embed_map = {t: embs[i].cpu() for i, t in enumerate(txts)}
    span_map = {t: build_referent_span_mask_from_captions(pc.tokenizer, [t], num_slots=1, max_text_len=77,
                                                          device=torch.device("cpu"))[0] for t in txts}
    pc.unload()
    files, procs = [], []
    for i, s in enumerate(SCALES):
        f = TMP / f"{TAG}_cfg{s:g}.pt"
        files.append(f)
        if f.is_file():
            continue
        p = mp.Process(target=worker, args=(i % 4, s, pairs, vp_cases, embed_map, span_map, f))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    summary = {f.stem: torch.load(f, map_location="cpu", weights_only=False)["res"] for f in files}
    OUT_JSON.write_text(json.dumps(summary, indent=1, default=float))
    print(f"[SAVED] {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
