#!/usr/bin/env python3
"""Stage-0 Pre-Flight Text & Sidecar Quality Gatekeeper for GHM (`gen_hand_v2`).

Audits existing H5 datasets + coordinate/interleaved sidecars OR a candidate
new text annotation JSONL file BEFORE spending any GPU training hours.

Evaluates 6 orthogonal text-effectiveness readiness gates:
  1. Explicit Handedness Specificity (`left hand` / `right hand` / `both hands`)
  2. Kinematic & Contact Verb Specificity vs Vague / Visual-Bloat Ratio
  3. T5-77 Subword Truncation & Length Budget Audit
  4. Sliding-Window `<TGT>` Coordinate Coverage (`window_start == 0` vs `window_start > 0`)
  5. Window-Trajectory Kinematic Contradiction Rate (idle `<5cm` motion windows,
     handedness-trajectory mismatch, and early-vs-late 3D direction reversal under identical caption)
  6. Conditional Handedness Entropy `H(ActiveHand | Dataset)` (flags 0-bit scene/dataset shortcuts)

Usage (CPU-only, ~15-30s):
  CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_preflight_text_audit.py \
      --mode workspace \
      --max-files-per-source 100 \
      --out-json /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/preflight_workspace_audit.json \
      --out-md   /inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_sop_eval/preflight_workspace_audit.md

  # Or audit a newly labeled JSONL before compiling/training:
  CUDA_VISIBLE_DEVICES="" /root/miniconda3/envs/genmo/bin/python script/sop_preflight_text_audit.py \
      --mode jsonl \
      --jsonl /path/to/new_annotations.jsonl \
      --out-json /tmp/new_text_preflight.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np

COORD_RE = re.compile(
    r"<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*>"
)
DEICTIC_OBJ_RE = re.compile(r"\bobject\s+[A-H]\b|<\s*(?:target|tgt|obj|object)[_\s]*\d+\s*>", re.IGNORECASE)

KINEMATIC_VERBS = {
    "lift", "lifts", "lifting", "raise", "raises", "raising",
    "pick", "picks", "picking",
    "place", "places", "placing", "put", "puts", "putting", "set", "sets", "setting", "lower", "lowers", "lowering",
    "slide", "slides", "sliding", "push", "pushes", "pushing", "pull", "pulls", "pulling", "drag", "drags",
    "tilt", "tilts", "tilting", "pour", "pours", "pouring", "empty", "empties",
    "twist", "twists", "twisting", "screw", "screws", "screwing", "unscrew", "unscrews", "unscrewing",
    "rotate", "rotates", "rotating", "turn", "turns", "turning", "flip", "flips", "flipping",
    "open", "opens", "opening", "close", "closes", "closing",
    "press", "presses", "pressing", "squeeze", "squeezes", "squeezing", "tap", "taps", "type", "types",
    "wipe", "wipes", "wiping", "brush", "brushes", "brushing", "dust", "dusts", "dusting",
    "scrape", "scrapes", "scraping", "stir", "stirs", "stirring", "scoop", "scoops", "scooping",
    "cut", "cuts", "cutting", "slice", "slices", "slicing", "insert", "inserts", "remove", "removes",
}
CONTACT_GRIP_VERBS = {
    "grasp", "grasps", "grasping", "grip", "grips", "gripping", "grab", "grabs", "grabbing",
    "pinch", "pinches", "pinching", "hold", "holds", "holding", "support", "supports", "supporting",
    "stabilize", "stabilizes", "steady", "steadies", "touch", "touches", "release", "releases",
}
VAGUE_VERBS = {
    "use", "uses", "using", "manipulate", "manipulates", "manipulating",
    "interact", "interacts", "interacting", "handle", "handles", "handling",
    "operate", "operates", "operating", "do", "does", "doing", "work", "works",
}
DIRECTION_WORDS = {
    "up", "upward", "down", "downward", "left", "leftward", "right", "rightward",
    "forward", "backward", "sideways", "clockwise", "counterclockwise", "horizontally",
    "vertically", "across", "over", "into", "onto", "off", "out", "inward", "outward",
}
IDLE_HAND_PHRASES = (
    "stays still", "rests", "resting", "remains still", "stays nearby",
    "hovers nearby", "out of view", "inactive", "without moving", "holds steady",
)
COLOR_MATERIAL_WORDS = {
    "white", "black", "red", "blue", "green", "yellow", "brown", "gray", "grey", "silver",
    "orange", "pink", "purple", "tan", "wooden", "plastic", "ceramic", "metal", "metallic",
    "glass", "porcelain", "cylindrical", "rectangular", "round", "translucent", "transparent",
    "patterned", "striped", "multicolored", "colorful", "decorated", "matte", "shiny",
}

DEFAULT_WORKSPACE_SOURCES = [
    ("hot3d", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d/train", True),
    ("oakink2clip", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/oakink2clip/train", True),
    ("taco", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/taco/train", True),
    ("hoi4d", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/hoi4d/train", True),
    ("h2o", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego/h2o/train", False),
    ("arctic", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/arctic_abs40_min60_20260807/ego/arctic/train", True),
    ("holoassist", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915/holoassist/train", False),
    ("egodex", "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6/egodex/train", True),
    ("xperience", "/inspire/hdd/global_user/ky26130/xperience/main/train", True),
]

T5_SNAPSHOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)


def load_t5_tokenizer():
    if T5_SNAPSHOT.is_dir():
        from transformers import T5Tokenizer
        return T5Tokenizer.from_pretrained(str(T5_SNAPSHOT), local_files_only=True)
    return None


def analyze_caption_linguistics(caption: str, tokenizer=None) -> dict[str, Any]:
    clean = COORD_RE.sub("", caption).strip()
    low = clean.lower()
    words = re.findall(r"[a-z]+", low)
    word_set = set(words)

    has_left = bool(re.search(r"\bleft\s+hand\b", low))
    has_right = bool(re.search(r"\bright\s+hand\b", low))
    has_both = bool(re.search(r"\bboth\s+hands\b|\bleft\s+hand\s+and\s+(?:the\s+)?right\s+hand\b|\bright\s+hand\s+and\s+(?:the\s+)?left\s+hand\b", low))
    explicit_hand = has_left or has_right or has_both
    if has_both or (has_left and has_right):
        text_hand_mode = "bimanual_or_dual_role"
    elif has_left:
        text_hand_mode = "left_only"
    elif has_right:
        text_hand_mode = "right_only"
    else:
        text_hand_mode = "unspecified"

    has_kinematic = bool(word_set & KINEMATIC_VERBS)
    has_contact = bool(word_set & CONTACT_GRIP_VERBS)
    has_vague = bool(word_set & VAGUE_VERBS)
    vague_only = has_vague and not has_kinematic
    has_direction = bool(word_set & DIRECTION_WORDS)
    has_idle_constraint = any(p in low for p in IDLE_HAND_PHRASES)
    has_inline_coord = bool(COORD_RE.search(caption))
    has_deictic_slot = bool(DEICTIC_OBJ_RE.search(caption))

    # Multi-phase compound check (e.g., "repeatedly ... twice", "then ... before ... while ...")
    phase_connectors = len(re.findall(r"\b(?:then|before|after|repeatedly|twice|three\s+times|throughout)\b", low))
    adj_count = sum(1 for w in words if w in COLOR_MATERIAL_WORDS)

    if tokenizer is not None:
        tok_ids = tokenizer.encode(clean, truncation=False)
        t5_len = len(tok_ids)
    else:
        t5_len = int(round(len(words) * 1.35)) + 1

    return {
        "word_count": len(words),
        "t5_token_len": t5_len,
        "truncated_at_77": t5_len > 77,
        "explicit_hand": explicit_hand,
        "text_hand_mode": text_hand_mode,
        "has_kinematic_verb": has_kinematic,
        "has_contact_verb": has_contact,
        "vague_only": vague_only,
        "has_direction": has_direction,
        "has_idle_constraint": has_idle_constraint,
        "has_grounding_tag": has_inline_coord or has_deictic_slot,
        "compound_phase_markers": phase_connectors,
        "visual_adj_count": adj_count,
    }


def shannon_entropy_bits(counts: dict[str, int]) -> float:
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / tot
            ent -= p * math.log2(p)
    return round(ent, 3)


def extract_h5_captions(f: h5py.File) -> list[str]:
    for tk in ("text_options", "text", "caption", "captions"):
        if tk in f:
            raw = f[tk][()]
            if isinstance(raw, (bytes, str)):
                return [raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else raw]
            out = []
            for item in np.asarray(raw).reshape(-1):
                s = item.decode("utf-8", "ignore") if isinstance(item, (bytes, np.bytes_)) else str(item)
                if s.strip():
                    out.append(s.strip())
            return out
    return []


def score_gate(
    *,
    explicit_hand_pct: float,
    kinematic_verb_pct: float,
    vague_only_pct: float,
    trunc_77_pct: float,
    low_motion_contradiction_pct: float,
    dir_reversal_cos: float | None,
    hand_mismatch_pct: float,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    status = "PASS"

    def downgrade(level: str, msg: str):
        nonlocal status
        reasons.append(msg)
        if level == "FAIL":
            status = "FAIL"
        elif level == "WARN" and status == "PASS":
            status = "WARN"

    if explicit_hand_pct < 70.0:
        downgrade("FAIL", f"explicit_hand_pct={explicit_hand_pct:.1f}% (<70% causes severe L/R ambiguity)")
    elif explicit_hand_pct < 90.0:
        downgrade("WARN", f"explicit_hand_pct={explicit_hand_pct:.1f}% (<90% target)")

    if kinematic_verb_pct < 70.0:
        downgrade("FAIL", f"kinematic_verb_pct={kinematic_verb_pct:.1f}% (<70% physical action verbs)")
    elif kinematic_verb_pct < 85.0:
        downgrade("WARN", f"kinematic_verb_pct={kinematic_verb_pct:.1f}% (<85% target)")

    if vague_only_pct > 10.0:
        downgrade("WARN", f"vague_only_pct={vague_only_pct:.1f}% (>10% vague 'use/manipulate' without kinematics)")

    if trunc_77_pct > 2.0:
        downgrade("FAIL", f"trunc_77_pct={trunc_77_pct:.1f}% (>2% captions truncated by T5 max_len=77)")
    elif trunc_77_pct > 0.2:
        downgrade("WARN", f"trunc_77_pct={trunc_77_pct:.1f}% (>0.2% T5 truncation)")

    if low_motion_contradiction_pct > 12.0:
        downgrade("FAIL", f"idle_window_contradiction={low_motion_contradiction_pct:.1f}% (>12% windows have <5cm motion under active caption)")
    elif low_motion_contradiction_pct > 5.0:
        downgrade("WARN", f"idle_window_contradiction={low_motion_contradiction_pct:.1f}% (>5% idle sliding windows)")

    if dir_reversal_cos is not None and dir_reversal_cos < 0.15:
        downgrade("WARN", f"early_vs_late_window_cos={dir_reversal_cos:+.3f} (<+0.15 means sliding-10 windows move in orthogonal/opposite directions under same clip caption)")

    if hand_mismatch_pct > 15.0:
        downgrade("FAIL", f"window_hand_mismatch={hand_mismatch_pct:.1f}% (>15% windows contradict text L/R active hand)")
    elif hand_mismatch_pct > 7.0:
        downgrade("WARN", f"window_hand_mismatch={hand_mismatch_pct:.1f}% (>7% window L/R hand mismatch)")

    return status, reasons


def audit_h5_source(
    name: str,
    data_dir: Path,
    uses_sliding10: bool,
    max_files: int,
    tokenizer,
    interleaved_root: Path,
    coord_root: Path,
) -> dict[str, Any]:
    files = sorted(data_dir.glob("*.h5"))
    if not files:
        files = sorted(data_dir.rglob("*.h5"))
    total_files = len(files)
    sampled_files = files[:max_files] if max_files > 0 else files

    ling_rows: list[dict[str, Any]] = []
    seq_lens: list[int] = []
    gt_hand_counts = Counter()

    total_windows = 0
    low_motion_active_text_windows = 0
    hand_mismatch_windows = 0
    hand_checked_windows = 0
    early_late_cos: list[float] = []

    for fp in sampled_files:
        try:
            with h5py.File(fp, "r") as f:
                caps = extract_h5_captions(f)
                # Prefer first option (usually WITH_COORD if pairs exist) so grounding tags are detected
                primary_cap = caps[0] if caps else ""
                ling = analyze_caption_linguistics(primary_cap, tokenizer=tokenizer) if primary_cap else None
                if ling is not None:
                    ling_rows.append(ling)

                tr_grp = f["mano_params_w"] if "mano_params_w" in f else f.get("mano_params_c")
                if tr_grp is None or "transl" not in tr_grp:
                    continue
                tr = np.asarray(tr_grp["transl"][()], dtype=np.float32)  # (T, 2, 3)
                T = int(tr.shape[0])
                seq_lens.append(T)
                if "mask" in f and "hand_valid_mask" in f["mask"]:
                    hv = np.asarray(f["mask/hand_valid_mask"][()], dtype=bool)
                else:
                    hv = np.abs(tr).sum(axis=-1) > 1e-5

                disp_l = float(np.linalg.norm(tr[hv[:, 0], 0] - tr[hv[:, 0], 0][0], axis=-1).max()) if hv[:, 0].sum() > 4 else 0.0
                disp_r = float(np.linalg.norm(tr[hv[:, 1], 1] - tr[hv[:, 1], 1][0], axis=-1).max()) if hv[:, 1].sum() > 4 else 0.0
                if disp_l >= 0.07 and disp_r >= 0.07:
                    gt_hand_counts["bimanual"] += 1
                elif disp_l >= 0.07:
                    gt_hand_counts["left_only"] += 1
                elif disp_r >= 0.07:
                    gt_hand_counts["right_only"] += 1
                else:
                    gt_hand_counts["low_motion"] += 1

                if uses_sliding10 and T > 120:
                    starts = list(range(0, T - 120 + 1, 10))
                    if starts[-1] != T - 120:
                        starts.append(T - 120)
                else:
                    starts = [0]

                win_dirs = []
                for s in starts:
                    e = min(s + 120, T)
                    seg = tr[s:e]
                    seg_hv = hv[s:e]
                    dl = float(np.linalg.norm(seg[seg_hv[:, 0], 0] - seg[seg_hv[:, 0], 0][0], axis=-1).max()) if seg_hv[:, 0].sum() > 3 else 0.0
                    dr = float(np.linalg.norm(seg[seg_hv[:, 1], 1] - seg[seg_hv[:, 1], 1][0], axis=-1).max()) if seg_hv[:, 1].sum() > 3 else 0.0
                    total_windows += 1

                    if ling is not None and ling["has_kinematic_verb"] and max(dl, dr) < 0.05:
                        low_motion_active_text_windows += 1

                    if ling is not None and ling["text_hand_mode"] in ("left_only", "right_only") and max(dl, dr) >= 0.05:
                        hand_checked_windows += 1
                        if ling["text_hand_mode"] == "right_only" and dl > dr * 1.8 and dr < 0.05:
                            hand_mismatch_windows += 1
                        elif ling["text_hand_mode"] == "left_only" and dr > dl * 1.8 and dl < 0.05:
                            hand_mismatch_windows += 1

                    h_act = 1 if dr >= dl else 0
                    mid = min(60, e - s - 1)
                    if mid > 5:
                        v = seg[mid, h_act] - seg[0, h_act]
                        nv = float(np.linalg.norm(v))
                        if nv > 0.035:
                            win_dirs.append(v / nv)

                if len(win_dirs) >= 3:
                    v0 = win_dirs[0]
                    for vk in win_dirs[len(win_dirs) // 2 :]:
                        early_late_cos.append(float(np.dot(v0, vk)))
        except Exception:
            continue

    # Sidecar window coverage audit (full fast scan over interleaved sidecar if present)
    inter_dir = interleaved_root / "sources" / name / "train"
    sidecar_info: dict[str, Any] = {"has_interleaved_sidecar": inter_dir.is_dir()}
    if inter_dir.is_dir():
        inter_files = sorted(inter_dir.glob("*.interleaved.npz"))[: max(max_files * 3, 200)]
        w0_ok = w0_tot = wgt_ok = wgt_tot = 0
        for p in inter_files:
            with np.load(p, allow_pickle=False) as d:
                ws = d["window_starts"]
                ok = (d["deictic_bank_rows"] >= 0).any(axis=1)
                for idx_w, s_val in enumerate(ws):
                    if int(s_val) == 0:
                        w0_tot += 1
                        if ok[idx_w]:
                            w0_ok += 1
                    else:
                        wgt_tot += 1
                        if ok[idx_w]:
                            wgt_ok += 1
        all_tot = w0_tot + wgt_tot
        all_ok = w0_ok + wgt_ok
        sidecar_info.update({
            "start0_coord_valid_pct": round(100.0 * w0_ok / max(w0_tot, 1), 1),
            "start_gt0_coord_valid_pct": round(100.0 * wgt_ok / max(wgt_tot, 1), 1) if wgt_tot > 0 else None,
            "overall_window_coord_valid_pct": round(100.0 * all_ok / max(all_tot, 1), 1),
        })

    n_l = max(len(ling_rows), 1)
    explicit_hand_pct = round(100.0 * sum(r["explicit_hand"] for r in ling_rows) / n_l, 1)
    kinematic_verb_pct = round(100.0 * sum(r["has_kinematic_verb"] for r in ling_rows) / n_l, 1)
    contact_verb_pct = round(100.0 * sum(r["has_contact_verb"] for r in ling_rows) / n_l, 1)
    vague_only_pct = round(100.0 * sum(r["vague_only"] for r in ling_rows) / n_l, 1)
    direction_word_pct = round(100.0 * sum(r["has_direction"] for r in ling_rows) / n_l, 1)
    idle_constraint_pct = round(100.0 * sum(r["has_idle_constraint"] for r in ling_rows) / n_l, 1)
    trunc_77_pct = round(100.0 * sum(r["truncated_at_77"] for r in ling_rows) / n_l, 2)
    compound_multi_phase_pct = round(100.0 * sum(r["compound_phase_markers"] > 0 for r in ling_rows) / n_l, 1)
    mean_t5_tokens = round(float(np.mean([r["t5_token_len"] for r in ling_rows])) if ling_rows else 0.0, 1)
    mean_visual_adjs = round(float(np.mean([r["visual_adj_count"] for r in ling_rows])) if ling_rows else 0.0, 2)

    low_motion_pct = round(100.0 * low_motion_active_text_windows / max(total_windows, 1), 1)
    hand_mismatch_pct = round(100.0 * hand_mismatch_windows / max(hand_checked_windows, 1), 1) if hand_checked_windows > 0 else 0.0
    dir_cos = round(float(np.mean(early_late_cos)), 3) if early_late_cos else None
    hand_entropy = shannon_entropy_bits({k: v for k, v in gt_hand_counts.items() if k != "low_motion"})

    status, reasons = score_gate(
        explicit_hand_pct=explicit_hand_pct,
        kinematic_verb_pct=kinematic_verb_pct,
        vague_only_pct=vague_only_pct,
        trunc_77_pct=trunc_77_pct,
        low_motion_contradiction_pct=low_motion_pct,
        dir_reversal_cos=dir_cos,
        hand_mismatch_pct=hand_mismatch_pct,
    )
    if sidecar_info.get("has_interleaved_sidecar") and (sidecar_info.get("overall_window_coord_valid_pct", 100.0) < 50.0):
        reasons.append(
            f"overall_window_coord_valid_pct={sidecar_info['overall_window_coord_valid_pct']:.1f}% "
            f"(start>0 coord blackout dilutes <TGT> visual prompt supervision)"
        )
        if status == "PASS":
            status = "WARN"
    if hand_entropy < 0.35:
        reasons.append(
            f"gt_hand_entropy={hand_entropy:.2f} bits (dataset-ID handedness shortcut: {dict(gt_hand_counts)})"
        )
        if status == "PASS":
            status = "WARN"

    return {
        "source": name,
        "total_h5_files": total_files,
        "audited_files": len(sampled_files),
        "audited_sliding_windows": total_windows,
        "median_seq_frames": int(np.median(seq_lens)) if seq_lens else 0,
        "avg_windows_per_clip": round(total_windows / max(len(seq_lens), 1), 1),
        "explicit_hand_pct": explicit_hand_pct,
        "kinematic_verb_pct": kinematic_verb_pct,
        "contact_verb_pct": contact_verb_pct,
        "direction_word_pct": direction_word_pct,
        "idle_hand_constraint_pct": idle_constraint_pct,
        "vague_only_pct": vague_only_pct,
        "compound_multi_phase_pct": compound_multi_phase_pct,
        "mean_visual_adjs": mean_visual_adjs,
        "mean_t5_tokens": mean_t5_tokens,
        "trunc_77_pct": trunc_77_pct,
        "idle_window_contradiction_pct": low_motion_pct,
        "window_hand_mismatch_pct": hand_mismatch_pct,
        "early_vs_late_window_dir_cos": dir_cos,
        "gt_hand_distribution": dict(gt_hand_counts),
        "gt_hand_entropy_bits": hand_entropy,
        "sidecar": sidecar_info,
        "gate_status": status,
        "gate_findings": reasons,
    }


def audit_jsonl_annotations(jsonl_path: Path, tokenizer) -> dict[str, Any]:
    rows = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty JSONL file: {jsonl_path}")

    ling_rows = [analyze_caption_linguistics(str(r.get("caption", "")), tokenizer=tokenizer) for r in rows]
    has_targets = sum(
        1 for r, l in zip(rows, ling_rows)
        if l["has_grounding_tag"] or bool(r.get("targets"))
    )
    n_l = len(ling_rows)
    explicit_hand_pct = round(100.0 * sum(r["explicit_hand"] for r in ling_rows) / n_l, 1)
    kinematic_verb_pct = round(100.0 * sum(r["has_kinematic_verb"] for r in ling_rows) / n_l, 1)
    vague_only_pct = round(100.0 * sum(r["vague_only"] for r in ling_rows) / n_l, 1)
    trunc_77_pct = round(100.0 * sum(r["truncated_at_77"] for r in ling_rows) / n_l, 2)
    direction_word_pct = round(100.0 * sum(r["has_direction"] for r in ling_rows) / n_l, 1)
    idle_constraint_pct = round(100.0 * sum(r["has_idle_constraint"] for r in ling_rows) / n_l, 1)
    target_grounded_pct = round(100.0 * has_targets / n_l, 1)
    hand_mode_counts = Counter(r["text_hand_mode"] for r in ling_rows)

    status, reasons = score_gate(
        explicit_hand_pct=explicit_hand_pct,
        kinematic_verb_pct=kinematic_verb_pct,
        vague_only_pct=vague_only_pct,
        trunc_77_pct=trunc_77_pct,
        low_motion_contradiction_pct=0.0,
        dir_reversal_cos=None,
        hand_mismatch_pct=0.0,
    )
    return {
        "mode": "jsonl",
        "jsonl_path": str(jsonl_path),
        "num_records": n_l,
        "explicit_hand_pct": explicit_hand_pct,
        "kinematic_verb_pct": kinematic_verb_pct,
        "direction_word_pct": direction_word_pct,
        "idle_hand_constraint_pct": idle_constraint_pct,
        "vague_only_pct": vague_only_pct,
        "target_grounded_pct": target_grounded_pct,
        "mean_t5_tokens": round(float(np.mean([r["t5_token_len"] for r in ling_rows])), 1),
        "trunc_77_pct": trunc_77_pct,
        "text_hand_mode_distribution": dict(hand_mode_counts),
        "text_hand_entropy_bits": shannon_entropy_bits(dict(hand_mode_counts)),
        "gate_status": status,
        "gate_findings": reasons,
    }


def render_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage-0 Pre-Flight Text & Sidecar Quality Audit",
        "",
        "| Source | Clips | Med Frames | Win/Clip | Explicit L/R% | Kinematic Verb% | Dir Word% | `<TGT>` Win Cov% | Idle-Win Conflict% | Early/Late Cos | Hand Entropy (bits) | Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        sc = r.get("sidecar", {})
        cov_str = f"{sc['overall_window_coord_valid_pct']:.1f}%" if sc.get("has_interleaved_sidecar") else "—"
        cos_v = r.get("early_vs_late_window_dir_cos")
        cos_str = f"{cos_v:+.3f}" if cos_v is not None else "—"
        lines.append(
            f"| `{r['source']}` | {r['total_h5_files']} | {r['median_seq_frames']} | {r['avg_windows_per_clip']:.1f} "
            f"| {r['explicit_hand_pct']:.1f}% | {r['kinematic_verb_pct']:.1f}% | {r['direction_word_pct']:.1f}% "
            f"| {cov_str} | {r['idle_window_contradiction_pct']:.1f}% | {cos_str} | {r['gt_hand_entropy_bits']:.2f} | **{r['gate_status']}** |"
        )
    lines.append("")
    lines.append("## Per-Source Diagnostic Findings")
    for r in results:
        findings = r.get("gate_findings") or ["All pre-flight checks within target thresholds."]
        lines.append(f"- **`{r['source']}` ({r['gate_status']})**: " + "; ".join(findings))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("workspace", "jsonl"), default="workspace")
    parser.add_argument("--jsonl", type=Path, default=None)
    parser.add_argument("--max-files-per-source", type=int, default=100)
    parser.add_argument(
        "--interleaved-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v1"),
    )
    parser.add_argument(
        "--coord-root",
        type=Path,
        default=Path("/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_coord_v1"),
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    tokenizer = load_t5_tokenizer()
    if args.mode == "jsonl":
        if args.jsonl is None:
            raise ValueError("--jsonl is required when --mode=jsonl")
        payload = audit_jsonl_annotations(args.jsonl, tokenizer=tokenizer)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    results = []
    for name, ddir, sliding10 in DEFAULT_WORKSPACE_SOURCES:
        p = Path(ddir)
        if not p.is_dir():
            continue
        res = audit_h5_source(
            name=name,
            data_dir=p,
            uses_sliding10=sliding10,
            max_files=args.max_files_per_source,
            tokenizer=tokenizer,
            interleaved_root=args.interleaved_root,
            coord_root=args.coord_root,
        )
        results.append(res)

    md_text = render_markdown_report(results)
    payload = {"mode": "workspace", "sources": results}
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
