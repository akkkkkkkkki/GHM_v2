#!/usr/bin/env python3
"""Stage-0.5 VLM Window-3D-Fact Exporter & Plug-and-Play Custom Text Sidecar Compiler.

Bridges newly labeled text annotations (or automated window-phase / coordinate repairs)
directly into `gen_hand_v2` Stage-1 Canary training with ZERO heavy H5 data duplication
and ZERO core codebase mutations.

Subcommands:
  1. `export-window-facts`:
     Exports per-window ground-truth 3D MANO kinematics (active L/R/bimanual hand,
     cm travel, upward/horizontal/depth motion vector, palm geodesic rotation deg,
     kinematic phase hint, and 3D-reprojected window-start `<u, v>` object targets)
     as JSONL to ground future VLM re-annotation prompts with zero hallucination.

  2. `compile-jsonl`:
     Compiles a user-labeled `annotations.jsonl` into a complete, self-contained
     experiment data bundle (`<out_bundle>/`):
       - `coord_sidecar/`        (`SlidingCoordinateStore` format)
       - `interleaved_sidecar/`  (`SlidingInterleavedPromptStore` format + T5-3B fp16 bank)
       - `h5_overlay/`           (4KB zero-copy `h5py.ExternalLink` overlays with new
                                  `text_options` & `text_embeds` so pure-text & fallback
                                  paths have 0% legacy H5 text leakage!)

Usage examples:
  # 1) Export 3D window facts for VLM labeling on HOT3D & TACO:
  CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_build_custom_text_sidecar.py \
      export-window-facts --datasets hot3d taco --max-files 50 \
      --out-jsonl /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/window_3d_facts_sample.jsonl

  # 2) Compile newly labeled JSONL into a plug-and-play Canary training bundle:
  /root/miniconda3/envs/genmo/bin/python script/sop_build_custom_text_sidecar.py \
      compile-jsonl --jsonl /path/to/my_new_text_v2.jsonl \
      --out-bundle /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/bundles/text_v2 \
      --prompt-style 3state --device cpu
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
import torch

from script.build_interleaved_prompt_sidecar import (
    COORD_PATTERN,
    encode_unique_prompts,
    find_referent_token_mask,
    rewrite_caption_variants,
)

CANONICAL_DATA_DIRS: dict[str, Path] = {
    "hot3d": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d/train"),
    "oakink2clip": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/oakink2clip/train"),
    "taco": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/taco/train"),
    "hoi4d": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/hoi4d/train"),
    "h2o": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train"),
    "arctic": Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/arctic_abs40_min60_20260807/ego/arctic/train"),
}

DEFAULT_COORD_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v2_reproj")
DEFAULT_INTERLEAVED_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v2_reproj")
DEFAULT_T5_PATH = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
TEXT_OVERRIDE_KEYS = {"text_options", "text_embeds", "text_option_coord_state", "text_option_group_id"}


def axis_angle_to_rotmat_np(aa: np.ndarray) -> np.ndarray:
    """Convert `(..., 3)` axis-angle vectors (radians) to `(..., 3, 3)` SO(3) matrices."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    safe_theta = np.where(theta > 1e-7, theta, 1.0)
    k = np.where(theta > 1e-7, aa / safe_theta, 0.0)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zeros = np.zeros_like(kx)
    K = np.stack(
        [
            np.stack([zeros, -kz, ky], axis=-1),
            np.stack([kz, zeros, -kx], axis=-1),
            np.stack([-ky, kx, zeros], axis=-1),
        ],
        axis=-2,
    )
    I = np.broadcast_to(np.eye(3, dtype=np.float32), K.shape)
    s = np.sin(theta)[..., None]
    c = (1.0 - np.cos(theta))[..., None]
    return I + s * K + c * (K @ K)


def geodesic_span_deg_np(aa_seq: np.ndarray) -> float:
    """Max geodesic wrist rotation angle (deg) from initial frame across `(L, 3)` axis-angle sequence."""
    if aa_seq.shape[0] < 2:
        return 0.0
    R = axis_angle_to_rotmat_np(aa_seq.astype(np.float32))
    R0_T = np.swapaxes(R[0:1], -1, -2)
    R_rel = R @ R0_T
    tr = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]
    cos_t = np.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return round(float(np.max(np.arccos(cos_t)) * (180.0 / math.pi)), 1)


def lookup_xyz_patch_median(xyzmap: np.ndarray, u: float, v: float, radius: int = 4) -> np.ndarray | None:
    H, W, _ = xyzmap.shape
    px = int(round(min(max(u, 0.0), 1.0) * (W - 1)))
    py = int(round(min(max(v, 0.0), 1.0) * (H - 1)))
    patch = xyzmap[max(0, py - radius) : min(H, py + radius + 1), max(0, px - radius) : min(W, px + radius + 1)].reshape(-1, 3)
    ok = np.isfinite(patch).all(axis=-1) & (patch[:, 2] > 0.12) & (np.abs(patch).sum(axis=-1) < 20.0)
    if not np.any(ok):
        return None
    return np.median(patch[ok], axis=0).astype(np.float32)


def reproject_cam0_point_to_window(
    p_c0: np.ndarray,
    T_w2c_raw: np.ndarray,
    K_fullimg: np.ndarray,
    img_hw: tuple[int, int],
    window_start: int,
) -> tuple[tuple[float, float], np.ndarray] | None:
    """Project static 3D point `p_c0` from frame-0 camera into `window_start` camera `(u_w, v_w)`."""
    if window_start <= 0:
        H, W = img_hw
        K0 = K_fullimg[0] if K_fullimg.ndim == 3 else K_fullimg
        if p_c0[2] <= 0.12:
            return None
        hom = K0 @ (p_c0 / p_c0[2])
        u = float(hom[0] / max(W - 1, 1))
        v = float(hom[1] / max(H - 1, 1))
        return (round(u, 4), round(v, 4)), p_c0

    if T_w2c_raw.shape[0] <= window_start:
        return None
    T0_inv = np.linalg.inv(T_w2c_raw[0].astype(np.float64))
    Tw = T_w2c_raw[window_start].astype(np.float64)
    T_0_to_w = Tw @ T0_inv
    p_hom = np.array([p_c0[0], p_c0[1], p_c0[2], 1.0], dtype=np.float64)
    pw = (T_0_to_w @ p_hom)[:3].astype(np.float32)
    if pw[2] <= 0.12:
        return None
    Kw = K_fullimg[window_start] if K_fullimg.ndim == 3 else K_fullimg
    H, W = img_hw
    uv_px = Kw @ (pw / pw[2])
    u = float(uv_px[0] / max(W - 1, 1))
    v = float(uv_px[1] / max(H - 1, 1))
    if not (0.01 <= u <= 0.99 and 0.01 <= v <= 0.99):
        return None
    return (round(u, 4), round(v, 4)), np.round(pw, 4)


def classify_window_phase(
    disp_l_cm: float,
    disp_r_cm: float,
    up_cm: float,
    horiz_cm: float,
    rot_deg: float,
) -> str:
    max_d = max(disp_l_cm, disp_r_cm)
    if max_d < 5.0 and rot_deg < 15.0:
        return "idle_or_hold_steady"
    if rot_deg >= 32.0 and up_cm < 8.0:
        return "tilt_pour_or_twist_rotation"
    if up_cm >= 7.0 and up_cm >= horiz_cm * 0.65:
        return "reach_and_lift_up"
    if up_cm <= -7.0 and abs(up_cm) >= horiz_cm * 0.65:
        return "lower_and_place_down"
    if horiz_cm >= 8.0:
        return "planar_slide_or_push_across"
    return "in_place_fine_manipulation"


def build_sliding_starts(T: int, window_size: int = 120, stride: int = 10) -> list[int]:
    if T <= window_size:
        return [0]
    starts = list(range(0, T - window_size + 1, stride))
    if starts[-1] != T - window_size:
        starts.append(T - window_size)
    return sorted(set(starts))


def cmd_export_window_facts(args: argparse.Namespace) -> int:
    records: list[dict[str, Any]] = []
    for ds_name in args.datasets:
        data_dir = CANONICAL_DATA_DIRS.get(ds_name)
        if data_dir is None or not data_dir.is_dir():
            raise FileNotFoundError(f"Unknown or missing dataset directory for {ds_name!r}")
        files = sorted(data_dir.glob("*.h5"))[: args.max_files]
        coord_dir = args.coord_root / "sources" / ds_name / "train"

        for fp in files:
            stem = fp.stem
            coord_npz = coord_dir / f"{stem}.npz"
            c_ratio = c_valid = None
            if coord_npz.is_file():
                with np.load(coord_npz, allow_pickle=False) as cd:
                    c_ratio = np.asarray(cd["coord_ratio"], dtype=np.float32)
                    c_valid = np.asarray(cd["coord_valid"], dtype=bool)

            with h5py.File(fp, "r") as f:
                first_img = np.asarray(f["first_img"][()])
                img_hw = (int(first_img.shape[0]), int(first_img.shape[1]))
                xyz0 = np.asarray(f["xyzmap"][()], dtype=np.float32)
                K_full = np.asarray(f["K_fullimg"][()], dtype=np.float32)
                T_w2c_raw = np.asarray(f["T_w2c_raw"][()], dtype=np.float32)

                mano_c = f["mano_params_c"]
                tr_c = np.asarray(mano_c["transl"][()], dtype=np.float32)  # (T, 2, 3)
                go_c = np.asarray(mano_c["global_orient"][()], dtype=np.float32)  # (T, 2, 3)
                T = int(tr_c.shape[0])
                hv = (
                    np.asarray(f["mask/hand_valid_mask"][()], dtype=bool)
                    if "mask" in f and "hand_valid_mask" in f["mask"]
                    else (np.abs(tr_c).sum(axis=-1) > 1e-5)
                )

                raw_caps = []
                if "text_options" in f:
                    for item in np.asarray(f["text_options"][()]).reshape(-1):
                        s = item.decode("utf-8", "ignore") if isinstance(item, (bytes, np.bytes_)) else str(item)
                        if s.strip():
                            raw_caps.append(s.strip())
                existing_cap = COORD_PATTERN.sub("", raw_caps[0]).strip() if raw_caps else ""

                # Precompute frame-0 3D points for any slots valid at frame 0
                slot_p3d_c0: dict[int, np.ndarray] = {}
                if c_ratio is not None and c_valid is not None and c_ratio.shape[0] > 0:
                    for k_slot in range(c_ratio.shape[1]):
                        if bool(c_valid[0, k_slot]):
                            p3 = lookup_xyz_patch_median(xyz0, float(c_ratio[0, k_slot, 0]), float(c_ratio[0, k_slot, 1]))
                            if p3 is not None:
                                slot_p3d_c0[k_slot] = p3

                starts = build_sliding_starts(T, window_size=120, stride=args.window_stride)
                for w_start in starts:
                    w_end = min(w_start + 120, T)
                    # Transform window hand translations into window-start camera frame (cam_w)
                    Tw = T_w2c_raw[w_start].astype(np.float64)
                    tr_cw = np.zeros((w_end - w_start, 2, 3), dtype=np.float32)
                    for t_rel, t_abs in enumerate(range(w_start, w_end)):
                        T_t_to_w = Tw @ np.linalg.inv(T_w2c_raw[t_abs].astype(np.float64))
                        for h_i in (0, 1):
                            p_h = np.array([tr_c[t_abs, h_i, 0], tr_c[t_abs, h_i, 1], tr_c[t_abs, h_i, 2], 1.0], dtype=np.float64)
                            tr_cw[t_rel, h_i] = (T_t_to_w @ p_h)[:3].astype(np.float32)

                    seg_hv = hv[w_start:w_end]
                    dl_cm = round(float(np.linalg.norm(tr_cw[seg_hv[:, 0], 0] - tr_cw[seg_hv[:, 0], 0][0], axis=-1).max() * 100.0), 1) if seg_hv[:, 0].sum() > 3 else 0.0
                    dr_cm = round(float(np.linalg.norm(tr_cw[seg_hv[:, 1], 1] - tr_cw[seg_hv[:, 1], 1][0], axis=-1).max() * 100.0), 1) if seg_hv[:, 1].sum() > 3 else 0.0

                    if dl_cm >= 6.0 and dr_cm >= 6.0:
                        act_hand = "bimanual"
                    elif dl_cm >= 6.0:
                        act_hand = "left_only"
                    elif dr_cm >= 6.0:
                        act_hand = "right_only"
                    else:
                        act_hand = "idle_hold"

                    dom_h = 1 if dr_cm >= dl_cm else 0
                    ref_idx = min(25, (w_end - w_start) // 3)
                    post_tr = tr_cw[ref_idx:, dom_h] - tr_cw[ref_idx : ref_idx + 1, dom_h]
                    up_cm = round(float((-post_tr[:, 1]).max() * 100.0), 1) if len(post_tr) > 0 else 0.0
                    down_cm = round(float((post_tr[:, 1]).max() * 100.0), 1) if len(post_tr) > 0 else 0.0
                    net_up_cm = up_cm if up_cm >= down_cm else -down_cm
                    right_cm = round(float(post_tr[-1, 0] * 100.0), 1) if len(post_tr) > 0 else 0.0
                    fwd_cm = round(float(post_tr[-1, 2] * 100.0), 1) if len(post_tr) > 0 else 0.0
                    horiz_span_cm = round(float(np.linalg.norm(post_tr[:, [0, 2]], axis=-1).max() * 100.0), 1) if len(post_tr) > 0 else 0.0
                    rot_deg = geodesic_span_deg_np(go_c[w_start:w_end, dom_h]) if seg_hv[:, dom_h].sum() > 3 else 0.0

                    targets_out = []
                    if c_ratio is not None and c_valid is not None:
                        for k_slot in range(c_ratio.shape[1]):
                            if w_start < c_valid.shape[0] and bool(c_valid[w_start, k_slot]):
                                uv = [round(float(c_ratio[w_start, k_slot, 0]), 4), round(float(c_ratio[w_start, k_slot, 1]), 4)]
                                targets_out.append({"slot": k_slot, "uv": uv, "source": "tracked_coord_v1"})
                            elif k_slot in slot_p3d_c0:
                                rep = reproject_cam0_point_to_window(
                                    slot_p3d_c0[k_slot], T_w2c_raw, K_full, img_hw, w_start
                                )
                                if rep is not None:
                                    uv_rep, pw_rep = rep
                                    targets_out.append({
                                        "slot": k_slot,
                                        "uv": [uv_rep[0], uv_rep[1]],
                                        "p3d_cam_w_m": pw_rep.tolist(),
                                        "source": "reprojected_from_cam0_3d",
                                    })

                    records.append({
                        "dataset": ds_name,
                        "package_stem": stem,
                        "window_start": int(w_start),
                        "window_end": int(w_end),
                        "source_length": T,
                        "active_hand_gt": act_hand,
                        "left_travel_cm": dl_cm,
                        "right_travel_cm": dr_cm,
                        "dominant_hand": "right" if dom_h == 1 else "left",
                        "post_reach_net_up_cm": net_up_cm,
                        "post_reach_net_right_cm": right_cm,
                        "post_reach_net_forward_cm": fwd_cm,
                        "post_reach_horiz_span_cm": horiz_span_cm,
                        "wrist_rot_span_deg": rot_deg,
                        "suggested_kinematic_phase": classify_window_phase(
                            dl_cm, dr_cm, net_up_cm, horiz_span_cm, rot_deg
                        ),
                        "candidate_targets": targets_out,
                        "existing_clip_caption": existing_cap,
                    })

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as out_f:
        for r in records:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[export-window-facts] Exported {len(records)} window 3D fact records -> {args.out_jsonl}", flush=True)
    return 0


def create_h5_text_overlay(
    src_h5: Path,
    dst_h5: Path,
    text_options: list[str],
    text_embeds_fp32: np.ndarray,
    coord_states: list[str],
) -> None:
    """Create a ~4KB zero-copy ExternalLink HDF5 overlay replacing ONLY text datasets."""
    dst_h5.parent.mkdir(parents=True, exist_ok=True)
    if dst_h5.exists() or dst_h5.is_symlink():
        dst_h5.unlink()

    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(src_h5, "r") as sf, h5py.File(dst_h5, "w") as df:
        for attr_k, attr_v in sf.attrs.items():
            df.attrs[attr_k] = attr_v
        for key in sf.keys():
            if key in TEXT_OVERRIDE_KEYS:
                continue
            df[key] = h5py.ExternalLink(str(src_h5.resolve()), f"/{key}")

        df.create_dataset("text_options", data=np.asarray(text_options, dtype=object), dtype=str_dt)
        df.create_dataset("text_embeds", data=text_embeds_fp32.astype(np.float32))
        df.create_dataset("text_option_coord_state", data=np.asarray(coord_states, dtype=object), dtype=str_dt)
        df.create_dataset("text_option_group_id", data=np.zeros((len(text_options),), dtype=np.int64))


def parse_record_targets(caption: str, explicit_targets: list[dict[str, Any]] | None) -> tuple[str, list[tuple[float, float]]]:
    """Ensure caption has inline `<u,v>` tags matching `(K, 2)` targets if targets are provided."""
    matches = list(COORD_PATTERN.finditer(caption))
    if matches:
        uvs: list[tuple[float, float]] = []
        slot_ids: list[int] = []
        for m in matches:
            uv = (float(m.group(1)), float(m.group(2)))
            best_idx = -1
            for idx_e, prev in enumerate(uvs):
                if math.hypot(prev[0] - uv[0], prev[1] - uv[1]) <= 0.015:
                    best_idx = idx_e
                    break
            if best_idx < 0:
                best_idx = len(uvs)
                uvs.append(uv)
            slot_ids.append(best_idx)
        return caption, uvs

    if explicit_targets:
        uvs = [
            (float(t["uv"][0]), float(t["uv"][1]))
            for t in explicit_targets
            if "uv" in t and len(t["uv"]) == 2
        ]
        # Replace `object A` / `<target_0>` with `object <u,v>` so rewrite_caption_variants works uniformly
        rewritten = caption
        letters = "ABCDEFGH"
        for idx_t, (u, v) in enumerate(uvs):
            tag = f"<{u:.4f},{v:.4f}>"
            pat = re.compile(rf"\bobject\s+{letters[idx_t]}\b|<\s*(?:target|tgt|obj|object)[_\s]*{idx_t}\s*>", re.IGNORECASE)
            if pat.search(rewritten):
                rewritten = pat.sub(f"the target object {tag}", rewritten)
            elif idx_t == 0:
                rewritten = rewritten.rstrip(".") + f" {tag}."
        return rewritten, uvs

    return caption, []


def cmd_compile_jsonl(args: argparse.Namespace) -> int:
    from transformers import T5EncoderModel, T5Tokenizer

    rows = [
        json.loads(line)
        for line in args.jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"No records found in {args.jsonl}")

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ds = str(r["dataset"])
        stem = Path(str(r["package_stem"])).stem
        grouped[ds][stem].append(r)

    device = torch.device(args.device)
    print(f"[compile-jsonl] Loading frozen T5 from {args.t5_path} onto {device} ...", flush=True)
    tokenizer = T5Tokenizer.from_pretrained(str(args.t5_path), local_files_only=True)
    t5_model = T5EncoderModel.from_pretrained(str(args.t5_path), local_files_only=True).eval().to(device)
    for p in t5_model.parameters():
        p.requires_grad = False

    out_bundle = Path(args.out_bundle).resolve()
    coord_out_root = out_bundle / "coord_sidecar"
    inter_out_root = out_bundle / "interleaved_sidecar"
    overlay_out_root = out_bundle / "h5_overlay"
    manifest_datasets = []

    for ds_name, pkg_map in sorted(grouped.items()):
        src_data_dir = Path(args.source_data_dir) if args.source_data_dir else CANONICAL_DATA_DIRS[ds_name]
        split = args.split
        c_dir = coord_out_root / "sources" / ds_name / split
        i_dir = inter_out_root / "sources" / ds_name / split
        o_dir = overlay_out_root / ds_name / split
        c_dir.mkdir(parents=True, exist_ok=True)
        i_dir.mkdir(parents=True, exist_ok=True)
        o_dir.mkdir(parents=True, exist_ok=True)

        unique_prompts: list[str] = []
        prompt_to_id: dict[str, int] = {}

        def intern(s: str) -> int:
            idx = prompt_to_id.get(s)
            if idx is None:
                idx = len(unique_prompts)
                prompt_to_id[s] = idx
                unique_prompts.append(s)
            return idx

        pkg_payloads = []
        overlay_jobs = []
        matched_win = 0
        total_win = 0

        for stem, w_rows in sorted(pkg_map.items()):
            src_h5 = src_data_dir / f"{stem}.h5"
            if not src_h5.is_file():
                raise FileNotFoundError(f"Source H5 package not found: {src_h5}")
            with h5py.File(src_h5, "r") as sf:
                T = int(sf["T_w2c_raw"].shape[0])

            all_starts = build_sliding_starts(T, window_size=120, stride=10)
            by_start = {int(r.get("window_start", 0)): r for r in w_rows}
            # Allow nearest-window propagation if user labeled stride-30 / clip-level (start=0)
            labeled_starts = sorted(by_start.keys())

            parsed_per_w = []
            max_slots = 1
            for ws in all_starts:
                nearest_s = min(labeled_starts, key=lambda s_k: abs(s_k - ws))
                rec = by_start[nearest_s]
                tagged_cap, uvs = parse_record_targets(str(rec["caption"]), rec.get("targets"))
                max_slots = max(max_slots, len(uvs))
                parsed_per_w.append((ws, tagged_cap, uvs))

            coord_ratio = np.zeros((T, max_slots, 2), dtype=np.float32)
            coord_valid = np.zeros((T, max_slots), dtype=bool)

            W = len(all_starts)
            deictic_bank_rows = np.full((W, 1), -1, dtype=np.int32)
            aligned_bank_rows = np.full((W, 1), -1, dtype=np.int32)
            local_row_index = np.full((W, 1), -1, dtype=np.int32)
            local_d_masks, local_a_masks = [], []
            local_d_texts, local_a_texts = [], []

            pure_cap_w0 = COORD_PATTERN.sub("", parsed_per_w[0][1]).strip()
            pure_cap_w0 = re.sub(r"\s{2,}", " ", pure_cap_w0)
            tagged_cap_w0 = parsed_per_w[0][1]
            p_id_w0 = intern(pure_cap_w0)
            t_id_w0 = intern(tagged_cap_w0)

            for w_idx, (ws, tagged_cap, uvs) in enumerate(parsed_per_w):
                total_win += 1
                if args.prompt_style == "pure_text" or not uvs:
                    continue
                for k_s, (u_val, v_val) in enumerate(uvs):
                    coord_ratio[ws, k_s, 0] = min(max(float(u_val), 0.0), 0.9999)
                    coord_ratio[ws, k_s, 1] = min(max(float(v_val), 0.0), 0.9999)
                    coord_valid[ws, k_s] = True

                # Match occurrences to `uvs`
                matches = list(COORD_PATTERN.finditer(tagged_cap))
                if not matches:
                    continue
                slot_occ = []
                for m in matches:
                    uv_m = np.array([float(m.group(1)), float(m.group(2))], dtype=np.float32)
                    dists = [float(np.linalg.norm(uv_m - np.array(u_ref, dtype=np.float32))) for u_ref in uvs]
                    slot_occ.append(int(np.argmin(dists)))

                aligned_txt, deictic_txt, slot_to_letter = rewrite_caption_variants(tagged_cap, slot_occ)
                a_mask = find_referent_token_mask(tokenizer, aligned_txt, slot_to_letter, max_slots, 77)
                d_mask = find_referent_token_mask(tokenizer, deictic_txt, slot_to_letter, max_slots, 77)

                if args.prompt_style == "aligned_only":
                    deictic_txt, d_mask = aligned_txt, a_mask
                elif args.prompt_style == "deictic_only":
                    aligned_txt, a_mask = deictic_txt, d_mask

                d_id = intern(deictic_txt)
                a_id = intern(aligned_txt)
                loc_id = len(local_d_masks)
                deictic_bank_rows[w_idx, 0] = d_id
                aligned_bank_rows[w_idx, 0] = a_id
                local_row_index[w_idx, 0] = loc_id
                local_d_masks.append(d_mask)
                local_a_masks.append(a_mask)
                local_d_texts.append(deictic_txt)
                local_a_texts.append(aligned_txt)
                matched_win += 1

            np.savez_compressed(
                c_dir / f"{stem}.npz",
                source_frame_ids=np.arange(T, dtype=np.int64),
                coord_ratio=coord_ratio,
                coord_valid=coord_valid,
                instance_ids=np.asarray([f"slot_{i}" for i in range(max_slots)], dtype=str),
                coordinate_kind=np.asarray(["sop_custom"] * max_slots, dtype=str),
                meta_json=np.asarray(json.dumps({"package_stem": stem, "length": T})),
            )

            d_arr = np.stack(local_d_masks, axis=0) if local_d_masks else np.zeros((0, max_slots, 77), dtype=bool)
            a_arr = np.stack(local_a_masks, axis=0) if local_a_masks else np.zeros((0, max_slots, 77), dtype=bool)
            pkg_payloads.append((
                i_dir / f"{stem}.interleaved.npz",
                {
                    "window_starts": np.asarray(all_starts, dtype=np.int64),
                    "window_frame_ids": np.asarray(all_starts, dtype=np.int64),
                    "option_indices": np.asarray([0], dtype=np.int64),
                    "fallback_option_indices": np.asarray([1], dtype=np.int64),
                    "option_slot_mask": np.ones((1, max_slots), dtype=bool),
                    "deictic_bank_rows": deictic_bank_rows,
                    "aligned_bank_rows": aligned_bank_rows,
                    "local_row_index": local_row_index,
                    "deictic_span_masks": d_arr,
                    "aligned_span_masks": a_arr,
                    "deictic_texts": np.asarray(local_d_texts, dtype=str),
                    "aligned_texts": np.asarray(local_a_texts, dtype=str),
                },
            ))
            overlay_jobs.append((src_h5, o_dir / f"{stem}.h5", tagged_cap_w0, pure_cap_w0, t_id_w0, p_id_w0))

        print(f"[{ds_name}] Encoding {len(unique_prompts)} unique prompts with frozen T5 ...", flush=True)
        bank_fp16 = encode_unique_prompts(
            model=t5_model,
            tokenizer=tokenizer,
            prompts=unique_prompts,
            device=device,
            max_text_len=77,
            batch_size=args.batch_size,
        )
        np.save(i_dir / "_bank_embeddings.fp16.npy", bank_fp16)
        meta_obj = {
            "schema": "sliding_interleaved_prompt_v1",
            "dataset": ds_name,
            "split": split,
            "prompt_style": args.prompt_style,
            "num_packages": len(pkg_payloads),
            "num_unique_prompts": len(unique_prompts),
            "embedding_file": "_bank_embeddings.fp16.npy",
            "embedding_shape": list(bank_fp16.shape),
            "embedding_dtype": "float16",
            "max_text_len": 77,
            "matched_window_options": matched_win,
            "total_valid_window_options": total_win,
        }
        (i_dir / "_bank_meta.json").write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
        (i_dir / "_bank_prompts.json").write_text(json.dumps(unique_prompts, indent=2) + "\n", encoding="utf-8")
        for npz_p, payload in pkg_payloads:
            np.savez_compressed(npz_p, **payload)

        for src_h5, dst_h5, t_cap, p_cap, t_id, p_id in overlay_jobs:
            embs_pair = np.stack([bank_fp16[t_id].astype(np.float32), bank_fp16[p_id].astype(np.float32)], axis=0)
            states = ["with_coord" if COORD_PATTERN.search(t_cap) else "without_coord", "without_coord"]
            create_h5_text_overlay(src_h5, dst_h5, [t_cap, p_cap], embs_pair, states)

        manifest_datasets.append(meta_obj)
        print(
            f"[{ds_name}] Compiled {len(pkg_payloads)} packages ({matched_win}/{total_win} grounded windows) -> {out_bundle}",
            flush=True,
        )

    # Symlink un-overridden canonical dataset sidecar directories so partial-dataset bundles
    # work seamlessly alongside canonical datasets in mixed Canary training.
    for base_root, dst_root in (
        (DEFAULT_COORD_ROOT, coord_out_root),
        (DEFAULT_INTERLEAVED_ROOT, inter_out_root),
    ):
        src_sources = base_root / "sources"
        dst_sources = dst_root / "sources"
        dst_sources.mkdir(parents=True, exist_ok=True)
        if src_sources.is_dir():
            for child in sorted(src_sources.iterdir()):
                target_slot = dst_sources / child.name
                if not target_slot.exists() and not target_slot.is_symlink():
                    target_slot.symlink_to(child.resolve())

    bundle_manifest = {
        "bundle_root": str(out_bundle),
        "coord_sidecar_root": str(coord_out_root),
        "interleaved_sidecar_root": str(inter_out_root),
        "h5_overlay_root": str(overlay_out_root),
        "prompt_style": args.prompt_style,
        "datasets": manifest_datasets,
    }
    (out_bundle / "bundle_manifest.json").write_text(
        json.dumps(bundle_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[compile-jsonl] SUCCESS! Bundle manifest written to {out_bundle / 'bundle_manifest.json'}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-window-facts", help="Export ground-truth per-window 3D MANO facts for VLM labeling")
    p_exp.add_argument("--datasets", nargs="+", default=["hot3d", "taco", "oakink2clip", "h2o"])
    p_exp.add_argument("--max-files", type=int, default=30)
    p_exp.add_argument("--window-stride", type=int, default=30)
    p_exp.add_argument("--coord-root", type=Path, default=DEFAULT_COORD_ROOT)
    p_exp.add_argument("--out-jsonl", type=Path, required=True)

    p_cmp = sub.add_parser("compile-jsonl", help="Compile newly annotated JSONL into sidecars + zero-copy H5 overlay")
    p_cmp.add_argument("--jsonl", type=Path, required=True)
    p_cmp.add_argument("--out-bundle", type=Path, required=True)
    p_cmp.add_argument(
        "--prompt-style",
        choices=("3state", "aligned_only", "deictic_only", "pure_text"),
        default="3state",
    )
    p_cmp.add_argument("--source-data-dir", type=Path, default=None)
    p_cmp.add_argument("--split", type=str, default="train")
    p_cmp.add_argument("--t5-path", type=Path, default=DEFAULT_T5_PATH)
    p_cmp.add_argument("--device", type=str, default="cpu")
    p_cmp.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args()
    if args.cmd == "export-window-facts":
        return cmd_export_window_facts(args)
    if args.cmd == "compile-jsonl":
        return cmd_compile_jsonl(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
