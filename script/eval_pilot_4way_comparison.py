"""Comprehensive counterfactual evaluation & visualization across pilot models.

Evaluates:
  1. Unseen HOT3D/test grounded 3D generation & counterfactual spatial target clicking
     (clicking Object A vs Object B >= 22 cm apart on the same RGB-D tabletop scene,
      testing both `no_mano0` pure scene+prompt generation and `with_mano0`).
  2. Counterfactual verb switching on identical initial scene + identical target + identical noise
     (Lift vs Push vs Slide-Left vs Bimanual-Hold, plus CFG=2.5 vs Uncond=0.0 responsiveness).
  3. Multi-object role swapping (`object A <-> object B`) on real 2-object TACO manipulation scenes.
  4. Generates 3 multi-panel comparison figures (training/val curves, 2D RGB target-switch overlays,
     and 3D metric verb-switch trajectories) + JSON summary.
"""
from __future__ import annotations

import copy
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import T5EncoderModel, T5Tokenizer

from dataset.batching import collate_by_dataset_and_length
from model.conditioning.target_extractor import (
    build_referent_span_mask_from_captions,
    normalize_inline_target_tags_for_t5,
)
from model.losses.consistency import (
    _get_gt_mano_params_in_first_raw_camera,
    _get_pred_mano_params_in_first_raw_camera,
)
from script.build_interleaved_prompt_sidecar import COORD_PATTERN, encode_unique_prompts
from script.train_minimal import (
    build_cfg,
    build_hand_dataset,
    parse_args,
    resolve_train_sources,
    resolve_val_sources,
)


T5_LOCAL_DIR = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
MIRROR_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_pilot_mirror")
PERSIST_OUT_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/gen_hand_v2_outputs")
ARTIFACT_DIR = Path("/root/.gemini/antigravity-cli/brain/21bcb399-9de7-4883-b50b-1d91db8910fe")

FINGERTIP_VERT_INDICES = [744, 320, 443, 555, 672]  # thumb, index, middle, ring, pinky tips


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


def _strip_coord_tags(text: str) -> str:
    cleaned = COORD_PATTERN.sub("", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


class PromptEncoderCache:
    """Single shared T5-3B encoder so we encode all counterfactual prompts once."""

    def __init__(self, device: torch.device, max_text_len: int = 77):
        print(f"[T5] Loading local T5-3B from {T5_LOCAL_DIR} ...", flush=True)
        self.device = device
        self.max_text_len = max_text_len
        self.tokenizer = T5Tokenizer.from_pretrained(str(T5_LOCAL_DIR), local_files_only=True)
        self.model = T5EncoderModel.from_pretrained(
            str(T5_LOCAL_DIR),
            local_files_only=True,
            torch_dtype=torch.float32,
        ).to(device)
        self.model.eval()
        self._cache: dict[str, torch.Tensor] = {}

    def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        normed = normalize_inline_target_tags_for_t5(prompts)
        missing = [p for p in dict.fromkeys(normed) if p not in self._cache]
        if missing:
            arr = encode_unique_prompts(
                model=self.model,
                tokenizer=self.tokenizer,
                prompts=missing,
                device=self.device,
                max_text_len=self.max_text_len,
                batch_size=32,
            )
            for idx, p in enumerate(missing):
                self._cache[p] = torch.from_numpy(arr[idx].astype(np.float32))
        return torch.stack([self._cache[p] for p in normed], dim=0)

    def build_span_mask(self, prompts: list[str], num_slots: int) -> torch.Tensor:
        normed = normalize_inline_target_tags_for_t5(prompts)
        return build_referent_span_mask_from_captions(
            self.tokenizer,
            normed,
            num_slots=num_slots,
            max_text_len=self.max_text_len,
            device=torch.device("cpu"),
        )

    def unload(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def extract_hot3d_test_cases(cfg, max_cases: int = 20) -> list[dict[str, Any]]:
    """Select unseen HOT3D/test clips with clear 3D tabletop contact + separated alt 3D object."""
    val_src = resolve_val_sources(cfg)[0]
    ds_val = build_hand_dataset(
        data_dir=val_src.data_dir,
        dataset_name=val_src.name,
        cfg=cfg,
        max_frames=val_src.max_frames,
        force_no_text=False,
        visual_condition=val_src.visual_condition,
        attach_online_hamer_paths=False,
        is_training_source=False,
    )
    # Build dummy endecoder on CPU once for exact GT MANO FK in cam0
    from hydra.utils import instantiate
    endecoder = instantiate(cfg.model.pipeline.endecoder)
    endecoder.eval()

    cases: list[dict[str, Any]] = []
    for idx in range(len(ds_val)):
        if len(cases) >= max_cases:
            break
        s = ds_val[idx]
        xyz = s["xyzmap"].float()  # (H_xyz, W_xyz, 3)
        H_xyz, W_xyz, _ = xyz.shape
        valid_xyz = (
            torch.isfinite(xyz).all(dim=-1)
            & (xyz.norm(dim=-1) > 0.15)
            & (xyz[..., 2] > 0.22)
            & (xyz[..., 2] < 1.05)
        )
        # Keep interior image region [0.14, 0.86]
        ys = torch.linspace(0.0, 1.0, H_xyz)[:, None].expand(H_xyz, W_xyz)
        xs = torch.linspace(0.0, 1.0, W_xyz)[None, :].expand(H_xyz, W_xyz)
        interior = (xs >= 0.14) & (xs <= 0.86) & (ys >= 0.16) & (ys <= 0.86)
        valid_interior = valid_xyz & interior
        if int(valid_interior.sum().item()) < 800:
            continue

        batch1 = collate_by_dataset_and_length([s])
        ref_t = torch.zeros(1, int(s["length"]), 2, 45)
        gt_c0 = _get_gt_mano_params_in_first_raw_camera(batch1, ref_t)
        if gt_c0 is None:
            continue
        with torch.no_grad():
            gt_geom = endecoder.mano_forward(**gt_c0)
        gt_j3d = gt_geom["joints"][0]    # (L, 2, 21, 3)
        gt_verts = gt_geom["verts"][0]   # (L, 2, 778, 3)
        hand_valid = s["mask"]["hand_valid_mask"].bool()  # (L, 2)

        # Find active hand (more motion or right hand if active)
        best_hand = -1
        best_contact_dist = 999.0
        best_uv = None
        best_p3d = None
        pts_flat = xyz[valid_interior]  # (M, 3)
        uv_flat = torch.stack([xs[valid_interior], ys[valid_interior]], dim=-1)  # (M, 2)
        # Subsample surface cloud for fast nearest-surface lookup
        step_sub = max(1, pts_flat.shape[0] // 2500)
        pts_sub = pts_flat[::step_sub]
        uv_sub = uv_flat[::step_sub]

        for h_idx in (1, 0):  # check right hand (1), then left hand (0)
            v_frames = hand_valid[:, h_idx]
            if int(v_frames.sum().item()) < 30:
                continue
            tips = gt_verts[:, h_idx, FINGERTIP_VERT_INDICES, :]  # (L, 5, 3)
            # Ignore first 10 frames so we capture the reached target, not resting start
            search_mask = v_frames.clone()
            search_mask[:10] = False
            if not bool(search_mask.any()):
                search_mask = v_frames
            tips_valid = tips[search_mask].reshape(-1, 3)  # (T*5, 3)
            dists = torch.cdist(tips_valid, pts_sub)  # (T*5, M_sub)
            min_val, flat_arg = torch.min(dists.view(-1), dim=0)
            if float(min_val.item()) < best_contact_dist:
                surf_idx = int(flat_arg.item()) % pts_sub.shape[0]
                best_contact_dist = float(min_val.item())
                best_hand = h_idx
                best_uv = uv_sub[surf_idx].clone()
                best_p3d = pts_sub[surf_idx].clone()

        if best_hand < 0 or best_contact_dist > 0.055 or best_p3d is None or best_uv is None:
            continue

        # Pick counterfactual alt target on the tabletop surface:
        # same depth band (|Z - Z_gt| < 0.18m), lateral 3D distance in [0.24m, 0.48m], and 2D separation >= 0.22
        d3_all = (pts_sub - best_p3d[None, :]).norm(dim=-1)
        dz_all = (pts_sub[:, 2] - best_p3d[2]).abs()
        duv_all = (uv_sub - best_uv[None, :]).norm(dim=-1)
        alt_cand = (d3_all >= 0.24) & (d3_all <= 0.48) & (dz_all <= 0.18) & (duv_all >= 0.22)
        if not bool(alt_cand.any()):
            continue
        # Pick candidate maximizing lateral X separation
        cand_indices = torch.nonzero(alt_cand, as_tuple=False).squeeze(-1)
        dx_scores = (pts_sub[cand_indices, 0] - best_p3d[0]).abs()
        best_alt_idx = int(cand_indices[int(torch.argmax(dx_scores).item())].item())
        alt_uv = uv_sub[best_alt_idx].clone()
        alt_p3d = pts_sub[best_alt_idx].clone()

        hand_word = "right hand" if best_hand == 1 else "left hand"
        clean_cap = _strip_coord_tags(s.get("caption", f"The {hand_word} picks up the object."))
        if not clean_cap:
            clean_cap = f"The {hand_word} picks up the object."

        cases.append(
            {
                "val_idx": idx,
                "join_key": s.get("join_key", f"hot3d_{idx}"),
                "sample": s,
                "active_hand": best_hand,
                "hand_word": hand_word,
                "clean_caption": clean_cap,
                "gt_uv": best_uv,       # (2,)
                "gt_p3d": best_p3d,     # (3,)
                "alt_uv": alt_uv,       # (2,)
                "alt_p3d": alt_p3d,     # (3,)
                "gt_j3d_c0": gt_j3d,    # (L, 2, 21, 3)
                "gt_verts_c0": gt_verts,# (L, 2, 778, 3)
                "hand_valid": hand_valid,
            }
        )
    print(f"[HOT3D/test] Selected {len(cases)} unseen tabletop test scenes with verified 3D dual targets.", flush=True)
    return cases


def extract_taco_two_object_cases(cfg, max_cases: int = 16) -> list[dict[str, Any]]:
    """Select real 2-object TACO manipulation scenes where Object A & Object B are >= 15 cm apart in 3D."""
    taco_src = next(s for s in resolve_train_sources(cfg) if s.name == "text120_ego_taco")
    ds_taco = build_hand_dataset(
        data_dir=taco_src.data_dir,
        dataset_name=taco_src.name,
        cfg=cfg,
        max_frames=taco_src.max_frames,
        force_no_text=False,
        text_stripped_prob=0.0,
        sliding_window=taco_src.sliding_window,
        external_scene_root=taco_src.external_scene_root,
        external_scene_required=taco_src.external_scene_required,
        visual_condition=taco_src.visual_condition,
        coordinate_sidecar_root=taco_src.coordinate_sidecar_root,
        coordinate_sidecar_missing_policy=taco_src.coordinate_sidecar_missing_policy,
        coordinate_text_mode="interleaved_3state",
        coordinate_text_sidecar_root="/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/sliding_interleaved_prompt_v1",
        coordinate_text_sidecar_missing_policy="disable_coord",
        attach_online_hamer_paths=False,
        is_training_source=True,
    )
    cases: list[dict[str, Any]] = []
    stride = max(1, len(ds_taco) // 300)
    for idx in range(0, len(ds_taco), stride):
        if len(cases) >= max_cases:
            break
        torch.manual_seed(9000 + idx)
        s = ds_taco[idx]
        cmask = s.get("coord_mask")
        cratio = s.get("coord_ratio")
        cap = str(s.get("caption", ""))
        if cmask is None or cratio is None or cmask.shape[0] < 2:
            continue
        if not (bool(cmask[0].item()) and bool(cmask[1].item())):
            continue
        if "object A" not in cap or "object B" not in cap:
            continue
        xyz = s["xyzmap"].float()
        H, W, _ = xyz.shape
        pts_3d = []
        valid_both = True
        for k in (0, 1):
            u = int(round(float(cratio[k, 0].clamp(0, 1).item()) * (W - 1)))
            v = int(round(float(cratio[k, 1].clamp(0, 1).item()) * (H - 1)))
            patch = xyz[max(0, v - 3): min(H, v + 4), max(0, u - 3): min(W, u + 4)].reshape(-1, 3)
            ok = torch.isfinite(patch).all(dim=-1) & (patch.norm(dim=-1) > 0.1) & (patch[:, 2] > 0.15)
            if not bool(ok.any()):
                valid_both = False
                break
            pts_3d.append(patch[ok].median(dim=0).values)
        if not valid_both:
            continue
        sep_m = float((pts_3d[0] - pts_3d[1]).norm().item())
        if sep_m < 0.15:
            continue
        cases.append(
            {
                "taco_idx": idx,
                "sample": s,
                "caption_deictic": cap,
                "p3d_A": pts_3d[0],
                "p3d_B": pts_3d[1],
                "sep_m": sep_m,
            }
        )
    print(f"[TACO 2-Obj] Selected {len(cases)} 2-object tool/recipient scenes (mean 3D sep >= 15 cm).", flush=True)
    return cases


def load_eval_model(
    exp_name: str,
    ckpt_path: Path,
    device: torch.device,
    ddim_steps: int = 20,
    cfg_scale: float = 2.5,
):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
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
def run_generation_rollout(
    model,
    raw_sample: dict[str, Any],
    text_embed: torch.Tensor,          # (77, 1024)
    caption_str: str,
    coord_uv: torch.Tensor | None,     # (K, 2) or None
    coord_mask: torch.Tensor | None,   # (K,) or None
    span_mask: torch.Tensor | None,    # (K, 77) or None
    seed: int,
    device: torch.device,
    drop_mano0: bool = True,
    cfg_scale_override: float | None = None,
    scene_cache_dict: dict[int, tuple[Any, ...]] | None = None,
    sample_uid: int | None = None,
) -> dict[str, torch.Tensor]:
    s = copy.deepcopy(raw_sample)
    s["caption"] = caption_str
    s["has_text"] = True
    s["text_embed"] = text_embed.clone()
    s.setdefault("mask", {})["has_text"] = True
    if coord_uv is not None and coord_mask is not None:
        s["coord_ratio"] = coord_uv.clone().float()
        s["coord_mask"] = coord_mask.clone().bool()
        s["has_coord"] = bool(coord_mask.any().item())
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
    # Remove wrist & f_imgseq to test pure initial-scene + prompt generation
    batch.pop("wrist", None)
    if "has_wrist_mask" in batch.get("mask", {}):
        batch["mask"]["has_wrist_mask"] = torch.zeros_like(batch["mask"]["has_wrist_mask"])
    if "has_f_imgseq_mask" in batch.get("mask", {}):
        batch["mask"]["has_f_imgseq_mask"] = torch.zeros_like(batch["mask"]["has_f_imgseq_mask"])

    if scene_cache_dict is not None and sample_uid is not None and sample_uid in scene_cache_dict:
        st_tok, st_xyz, st_sz = scene_cache_dict[sample_uid]
        batch["_scene_tokens_unmasked"] = st_tok
        batch["_scene_xyz_resized_unmasked"] = st_xyz
        batch["_scene_spatial_size_cached"] = st_sz

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            model.prepare_batch(batch, mode=None)
    if scene_cache_dict is not None and sample_uid is not None and sample_uid not in scene_cache_dict:
        scene_cache_dict[sample_uid] = (
            batch.get("_scene_tokens_unmasked"),
            batch.get("_scene_xyz_resized_unmasked"),
            batch.get("_scene_spatial_size_cached"),
        )

    cond_cfg = model.model_cfg.get("condition_mask", {})
    batch = model.create_condition_mask(batch, cond_mask_cfg=cond_cfg, mode=None, train=False)
    if drop_mano0 and batch.get("mano0_tokens") is not None:
        batch["mano0_tokens"] = model.mano0_empty_token.expand(int(batch["B"]), -1, -1).to(
            device=device, dtype=batch["mano0_tokens"].dtype
        )

    old_scale = float(model.pipeline.diffusion.model_cfg.diffusion.guidance_param)
    if cfg_scale_override is not None:
        model.pipeline.diffusion.model_cfg.diffusion.guidance_param = float(cfg_scale_override)
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with contextlib.redirect_stdout(io.StringIO()):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model.pipeline.forward(batch, train=False)
    finally:
        model.pipeline.diffusion.model_cfg.diffusion.guidance_param = old_scale

    decode_dict = outputs["decode_dict"]
    pred_c0 = _get_pred_mano_params_in_first_raw_camera(batch, decode_dict, detach_orientation=False)
    geom_c0 = model.pipeline.endecoder.mano_forward(**pred_c0)
    return {
        "j3d_c0": geom_c0["joints"][0].detach().cpu(),    # (L, 2, 21, 3)
        "verts_c0": geom_c0["verts"][0].detach().cpu(),   # (L, 2, 778, 3)
        "transl_c0": pred_c0["transl"][0].detach().cpu(), # (L, 2, 3)
    }


def min_tip_dist_to_point_mm(verts_c0: torch.Tensor, hand_idx: int, p3d: torch.Tensor) -> float:
    tips = verts_c0[10:, hand_idx, FINGERTIP_VERT_INDICES, :]  # (L-10, 5, 3)
    d = (tips - p3d[None, None, :]).norm(dim=-1)
    return float(d.min().item() * 1000.0)


def project_3d_to_uv(pts_c0: torch.Tensor, K: torch.Tensor, H_img: int, W_img: int) -> np.ndarray:
    """Project `(T, 3)` cam0 3D points into `[0, 1]` `(T, 2)` image UV."""
    z = pts_c0[:, 2:3].clamp_min(1e-4)
    xy_hom = (pts_c0 / z) @ K.T
    u = xy_hom[:, 0] / max(W_img - 1, 1)
    v = xy_hom[:, 1] / max(H_img - 1, 1)
    return torch.stack([u, v], dim=-1).numpy()


def plot_training_curves(out_path: Path):
    """Plot 4-pilot validation loss progression & epoch wall-clock speed."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)

    epochs_1a = [5, 10, 15, 20, 24]
    val_1a = [0.138, 0.122, 0.136, 0.121, 0.121]

    epochs_2a = [5, 15, 20, 24]
    val_2a = [0.135, 0.112, 0.117, 0.117]

    epochs_2b = [5, 10, 15, 20, 24]
    val_2b = [0.132, 0.117, 0.110, 0.0949, 0.0949]

    ax1.plot([e * 802 / 1000 for e in epochs_1a], val_1a, "o--", lw=2.2, color="#6c757d", label="Exp 1-A: Pure-Text Bugfix Baseline (0.1210)")
    ax1.plot([e * 802 / 1000 for e in epochs_2a], val_2a, "s-", lw=2.4, color="#2b8cbe", label="Exp 2-A: Route A Interleaved + SinkFree CA (0.1170)")
    ax1.plot([e * 802 / 1000 for e in epochs_2b], val_2b, "D-", lw=2.8, color="#d94801", label="Exp 2-B: Route B Interleaved + Tri-Stream MMDiT (0.0949)")
    ax1.set_xlabel("Training Steps (×1,000, Global Batch = 128)", fontsize=11)
    ax1.set_ylabel("Deterministic Validation Loss (val_loss/total ↓)", fontsize=11)
    ax1.set_title("From-Scratch 20k-Step Validation Convergence (Same 13 Clean Sources, Seed=42)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9.2)
    ax1.annotate(
        "-21.6% vs Baseline!",
        xy=(19.25, 0.0949),
        xytext=(13.5, 0.0985),
        arrowprops=dict(arrowstyle="->", color="#d94801", lw=1.6),
        fontsize=10,
        fontweight="bold",
        color="#d94801",
    )

    names = [
        "Exp 1-B\nWarm380k Bugfix\n(10k steps)",
        "Exp 1-A\nScratch Bugfix\n(20k steps)",
        "Exp 2-A\nRoute A SinkFree\n(20k steps)",
        "Exp 2-B\nRoute B MMDiT\n(20k steps)",
    ]
    speeds = [1.34, 1.34, 1.05, 1.36]
    colors = ["#74a9cf", "#6c757d", "#2b8cbe", "#d94801"]
    bars = ax2.bar(names, speeds, color=colors, width=0.55, edgecolor="#222222", linewidth=0.8)
    for bar, spd in zip(bars, speeds):
        ax2.text(bar.get_x() + bar.get_width() / 2, spd + 0.03, f"{spd:.2f} it/s", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 1.62)
    ax2.set_ylabel("8×H100 Training Throughput (steps / sec ↑)", fontsize=11)
    ax2.set_title("Training Throughput Comparison (8×H100, BF16)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Running on device={device}", flush=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves(ARTIFACT_DIR / "pilot_4way_training_curves.png")

    # Build reference cfg to load datasets once
    sys.argv = ["train_minimal.py", "--exp", "pilot_step2a_sinkfree_interleaved", "--no-load-llm"]
    ref_cfg = build_cfg(parse_args())

    hot3d_cases = extract_hot3d_test_cases(ref_cfg, max_cases=16)
    taco_cases = extract_taco_two_object_cases(ref_cfg, max_cases=14)

    # Pre-encode all prompts once with frozen local T5-3B
    prompt_cache = PromptEncoderCache(device=device, max_text_len=77)
    all_prompts_to_encode: list[str] = []

    for c in hot3d_cases:
        hw = c["hand_word"]
        u_gt, v_gt = float(c["gt_uv"][0]), float(c["gt_uv"][1])
        u_al, v_al = float(c["alt_uv"][0]), float(c["alt_uv"][1])
        c["legacy_gt_prompt"] = f"The {hw} reaches for and picks up the object <{u_gt:.4f},{v_gt:.4f}>."
        c["legacy_alt_prompt"] = f"The {hw} reaches for and picks up the object <{u_al:.4f},{v_al:.4f}>."
        c["interleaved_prompt"] = f"The {hw} reaches for and picks up object A."
        c["verbs_legacy"] = [
            f"The {hw} grasps the object <{u_gt:.4f},{v_gt:.4f}> and lifts it high up.",
            f"The {hw} pushes the object <{u_gt:.4f},{v_gt:.4f}> forward away from the body.",
            f"The {hw} slides the object <{u_gt:.4f},{v_gt:.4f}> to the left across the table.",
            f"Both the left hand and the right hand hold the object <{u_gt:.4f},{v_gt:.4f}> together.",
        ]
        c["verbs_interleaved"] = [
            f"The {hw} grasps object A and lifts it high up.",
            f"The {hw} pushes object A forward away from the body.",
            f"The {hw} slides object A to the left across the table.",
            "Both the left hand and the right hand hold object A together.",
        ]
        all_prompts_to_encode.extend(
            [c["legacy_gt_prompt"], c["legacy_alt_prompt"], c["interleaved_prompt"]]
            + c["verbs_legacy"]
            + c["verbs_interleaved"]
        )

    for tc in taco_cases:
        u0, v0 = float(tc["sample"]["coord_ratio"][0, 0]), float(tc["sample"]["coord_ratio"][0, 1])
        u1, v1 = float(tc["sample"]["coord_ratio"][1, 0]), float(tc["sample"]["coord_ratio"][1, 1])
        # Legacy representation uses inline <u,v> tags
        leg_ab = tc["caption_deictic"].replace("object A", f"the tool <{u0:.4f},{v0:.4f}>").replace("object B", f"the target <{u1:.4f},{v1:.4f}>")
        leg_ba = tc["caption_deictic"].replace("object A", f"the tool <{u1:.4f},{v1:.4f}>").replace("object B", f"the target <{u0:.4f},{v0:.4f}>")
        tc["legacy_ab"] = leg_ab
        tc["legacy_ba"] = leg_ba
        all_prompts_to_encode.extend([tc["caption_deictic"], leg_ab, leg_ba])

    prompt_cache.encode_prompts(all_prompts_to_encode)
    tokenizer_ref = prompt_cache.tokenizer
    prompt_cache.unload()

    # Discover models to evaluate
    model_specs = [
        {
            "key": "v0_orig_380k",
            "title": "Orig v1 380k (Pre-Bugfix)",
            "exp": "0917_xperience_holoassist_full_big_no_latentact",
            "ckpt": Path("/inspire/hdd/global_user/ky26130/outputs/film_study_20261116/initialization/step00380000.ckpt"),
            "is_interleaved": False,
        },
        {
            "key": "exp1b_warm380k_bugfix",
            "title": "Exp 1-B: Warm380k + Bugfix (10k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_warm380k_seed42" / "final_weights_only.ckpt",
            "is_interleaved": False,
        },
        {
            "key": "exp1a_scratch_bugfix",
            "title": "Exp 1-A: Scratch + Bugfix (20k)",
            "exp": "pilot_clean_text_bugfix",
            "ckpt": MIRROR_ROOT / "pilot_clean_text_bugfix_seed42" / "final_weights_only.ckpt",
            "is_interleaved": False,
        },
        {
            "key": "exp2a_route_a_sinkfree",
            "title": "Exp 2-A: Route A Interleaved + SinkFree (20k)",
            "exp": "pilot_step2a_sinkfree_interleaved",
            "ckpt": MIRROR_ROOT / "pilot_step2a_sinkfree_interleaved_seed42" / "final_weights_only.ckpt",
            "is_interleaved": True,
        },
    ]
    step2b_final_ckpt = (
        PERSIST_OUT_ROOT
        / "pilot_step2b_mmdit_interleaved_ckpt_seed42"
        / "runs"
        / "pilot_step2b_mmdit_interleaved_20261203_103420"
        / "checkpoints"
        / "final.ckpt"
    )
    step2b_slim_mirror = MIRROR_ROOT / "pilot_step2b_mmdit_interleaved_ckpt_seed42" / "final_weights_only.ckpt"
    step2b_canon_mirror = MIRROR_ROOT / "pilot_step2b_mmdit_interleaved_seed42" / "final_weights_only.ckpt"
    if step2b_slim_mirror.is_file() and not step2b_canon_mirror.is_file():
        import shutil
        step2b_canon_mirror.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(step2b_slim_mirror, step2b_canon_mirror)

    ckpt_2b = step2b_canon_mirror if step2b_canon_mirror.is_file() else (
        step2b_slim_mirror if step2b_slim_mirror.is_file() else step2b_final_ckpt
    )
    model_specs.append(
        {
            "key": "exp2b_route_b_mmdit",
            "title": "Exp 2-B: Route B Interleaved + MMDiT (20k)",
            "exp": "pilot_step2b_mmdit_interleaved",
            "ckpt": ckpt_2b,
            "is_interleaved": True,
        }
    )

    json_out = ARTIFACT_DIR / "eval_4way_counterfactual_summary.json"
    cached_summary: dict[str, Any] = {}
    if json_out.is_file():
        cached_summary = json.loads(json_out.read_text(encoding="utf-8"))
        if "exp2b_route_b_mmdit" in cached_summary and "live" in str(cached_summary["exp2b_route_b_mmdit"].get("title", "")):
            (ARTIFACT_DIR / "eval_step2b_5k_snapshot.json").write_text(
                json.dumps(cached_summary["exp2b_route_b_mmdit"], indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    summary_metrics: dict[str, Any] = {}
    vis_records: dict[str, dict[int, Any]] = {}
    vis_case_indices = [0, 1, 2]

    for spec in model_specs:
        mkey = spec["key"]
        reuse_metrics = (
            mkey in cached_summary
            and mkey != "exp2b_route_b_mmdit"
            and "hot3d_gt_mpjpe_c0_mm" in cached_summary[mkey]
        )
        print(
            f"\n=== Evaluating {spec['title']} ({spec['ckpt'].name}) [vis_only={reuse_metrics}] ===",
            flush=True,
        )
        t_start = time.perf_counter()
        model, _, ckpt_step = load_eval_model(spec["exp"], spec["ckpt"], device=device, ddim_steps=14, cfg_scale=2.5)
        vis_records[mkey] = {"title": spec["title"], "hot3d": {}, "verbs": {}}
        is_inter = spec["is_interleaved"]
        scene_cache: dict[int, tuple[Any, ...]] = {}

        mpjpe_gt_list = []
        wrist_gt_list = []
        tip2tgt_gt_list = []
        target_shift_mm_list = []
        target_steer_gain_mm_list = []
        target_steer_wins = 0

        # Also evaluate with mano0 retained on target switch
        target_shift_with_mano0_list = []
        target_wins_with_mano0 = 0

        verb_div_mm_list = []
        cfg_shift_mm_list = []
        role_swap_shift_mm_list = []
        role_swap_gain_mm_list = []
        role_swap_wins = 0

        # --- Suite 1: Unseen HOT3D/test Grounded Generation & Target Switching ---
        for c_idx, c in enumerate(hot3d_cases):
            if reuse_metrics and c_idx not in vis_case_indices:
                continue
            h_idx = c["active_hand"]
            valid_f = c["hand_valid"][:, h_idx]
            seed_base = 50000 + c_idx * 17

            if is_inter:
                p_gt_str = c["interleaved_prompt"]
                p_alt_str = c["interleaved_prompt"]
                span_1 = build_referent_span_mask_from_captions(
                    tokenizer_ref, [p_gt_str], num_slots=1, max_text_len=77, device=torch.device("cpu")
                )[0]
            else:
                p_gt_str = c["legacy_gt_prompt"]
                p_alt_str = c["legacy_alt_prompt"]
                span_1 = None

            emb_gt = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_gt_str])[0]]
            emb_alt = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_alt_str])[0]]
            cmask_1 = torch.ones((1,), dtype=torch.bool)

            out_gt = run_generation_rollout(
                model, c["sample"], emb_gt, p_gt_str,
                c["gt_uv"].view(1, 2), cmask_1, span_1,
                seed=seed_base, device=device, drop_mano0=True,
                scene_cache_dict=scene_cache, sample_uid=c_idx,
            )
            out_alt = run_generation_rollout(
                model, c["sample"], emb_alt, p_alt_str,
                c["alt_uv"].view(1, 2), cmask_1, span_1,
                seed=seed_base, device=device, drop_mano0=True,
                scene_cache_dict=scene_cache, sample_uid=c_idx,
            )

            # Metrics vs GT when given true target
            j_err = (out_gt["j3d_c0"][valid_f, h_idx] - c["gt_j3d_c0"][valid_f, h_idx]).norm(dim=-1).mean().item() * 1000.0
            w_err = (out_gt["j3d_c0"][valid_f, h_idx, 0] - c["gt_j3d_c0"][valid_f, h_idx, 0]).norm(dim=-1).mean().item() * 1000.0
            tip_d_gt = min_tip_dist_to_point_mm(out_gt["verts_c0"], h_idx, c["gt_p3d"])
            mpjpe_gt_list.append(j_err)
            wrist_gt_list.append(w_err)
            tip2tgt_gt_list.append(tip_d_gt)

            # Counterfactual Target Shift & 3D Steering Gain
            shift_j = (out_gt["j3d_c0"][:, h_idx] - out_alt["j3d_c0"][:, h_idx]).norm(dim=-1).mean().item() * 1000.0
            target_shift_mm_list.append(shift_j)

            d_gt_to_A = min_tip_dist_to_point_mm(out_gt["verts_c0"], h_idx, c["gt_p3d"])
            d_gt_to_B = min_tip_dist_to_point_mm(out_gt["verts_c0"], h_idx, c["alt_p3d"])
            d_alt_to_A = min_tip_dist_to_point_mm(out_alt["verts_c0"], h_idx, c["gt_p3d"])
            d_alt_to_B = min_tip_dist_to_point_mm(out_alt["verts_c0"], h_idx, c["alt_p3d"])
            # Symmetric steering gain: how much switching click A->B pulls hand from A toward B
            steer_gain = 0.5 * ((d_alt_to_A - d_gt_to_A) + (d_gt_to_B - d_alt_to_B))
            target_steer_gain_mm_list.append(steer_gain)
            if steer_gain > 0.0:
                target_steer_wins += 1

            # Also check with mano0 enabled on first 8 clips
            if not reuse_metrics and c_idx < 8:
                out_gt_m0 = run_generation_rollout(
                    model, c["sample"], emb_gt, p_gt_str,
                    c["gt_uv"].view(1, 2), cmask_1, span_1,
                    seed=seed_base, device=device, drop_mano0=False,
                    scene_cache_dict=scene_cache, sample_uid=c_idx,
                )
                out_alt_m0 = run_generation_rollout(
                    model, c["sample"], emb_alt, p_alt_str,
                    c["alt_uv"].view(1, 2), cmask_1, span_1,
                    seed=seed_base, device=device, drop_mano0=False,
                    scene_cache_dict=scene_cache, sample_uid=c_idx,
                )
                sh_m0 = (out_gt_m0["j3d_c0"][:, h_idx] - out_alt_m0["j3d_c0"][:, h_idx]).norm(dim=-1).mean().item() * 1000.0
                target_shift_with_mano0_list.append(sh_m0)
                g_m0 = 0.5 * (
                    (min_tip_dist_to_point_mm(out_alt_m0["verts_c0"], h_idx, c["gt_p3d"]) - min_tip_dist_to_point_mm(out_gt_m0["verts_c0"], h_idx, c["gt_p3d"]))
                    + (min_tip_dist_to_point_mm(out_gt_m0["verts_c0"], h_idx, c["alt_p3d"]) - min_tip_dist_to_point_mm(out_alt_m0["verts_c0"], h_idx, c["alt_p3d"]))
                )
                if g_m0 > 0.0:
                    target_wins_with_mano0 += 1

            if c_idx in vis_case_indices:
                vis_records[mkey]["hot3d"][c_idx] = {
                    "wrist_gt_target": out_gt["j3d_c0"][:, h_idx, 0],
                    "index_gt_target": out_gt["j3d_c0"][:, h_idx, 8],
                    "wrist_alt_target": out_alt["j3d_c0"][:, h_idx, 0],
                    "index_alt_target": out_alt["j3d_c0"][:, h_idx, 8],
                }

            # --- Suite 2: Counterfactual Verb Switching (first 10 clips) ---
            if not reuse_metrics and c_idx < 10:
                v_strs = c["verbs_interleaved"] if is_inter else c["verbs_legacy"]
                v_trajs = []
                for v_s in v_strs:
                    v_emb = prompt_cache._cache[normalize_inline_target_tags_for_t5([v_s])[0]]
                    v_span = (
                        build_referent_span_mask_from_captions(
                            tokenizer_ref, [v_s], num_slots=1, max_text_len=77, device=torch.device("cpu")
                        )[0]
                        if is_inter else None
                    )
                    v_out = run_generation_rollout(
                        model, c["sample"], v_emb, v_s,
                        c["gt_uv"].view(1, 2), cmask_1, v_span,
                        seed=seed_base + 3, device=device, drop_mano0=True,
                        scene_cache_dict=scene_cache, sample_uid=c_idx,
                    )
                    v_trajs.append(v_out["j3d_c0"])  # (L, 2, 21, 3)

                pair_diffs = []
                for i in range(len(v_trajs)):
                    for j in range(i + 1, len(v_trajs)):
                        pair_diffs.append(
                            (v_trajs[i][:, h_idx] - v_trajs[j][:, h_idx]).norm(dim=-1).mean().item() * 1000.0
                        )
                verb_div_mm_list.append(float(np.mean(pair_diffs)))

                # CFG=2.5 vs CFG=0.0 (unconditional scene-only) shift
                uncond_out = run_generation_rollout(
                    model, c["sample"], emb_gt, p_gt_str,
                    c["gt_uv"].view(1, 2), cmask_1, span_1,
                    seed=seed_base, device=device, drop_mano0=True, cfg_scale_override=0.0,
                    scene_cache_dict=scene_cache, sample_uid=c_idx,
                )
                cfg_shift_mm_list.append(
                    (out_gt["j3d_c0"][:, h_idx] - uncond_out["j3d_c0"][:, h_idx]).norm(dim=-1).mean().item() * 1000.0
                )
                if c_idx == 0:
                    vis_records[mkey]["verbs"] = {
                        "lift": v_trajs[0][:, h_idx, 0],
                        "push": v_trajs[1][:, h_idx, 0],
                        "slide_left": v_trajs[2][:, h_idx, 0],
                        "bimanual_R": v_trajs[3][:, 1, 0],
                        "bimanual_L": v_trajs[3][:, 0, 0],
                    }

        # --- Suite 3: 2-Object Role Swapping (Object A <-> Object B on TACO) ---
        for t_idx, tc in enumerate(taco_cases if not reuse_metrics else []):
            s_t = tc["sample"]
            uv_ab = s_t["coord_ratio"][:2].clone()
            uv_ba = uv_ab[[1, 0]].clone()
            cm_2 = torch.ones((2,), dtype=torch.bool)
            seed_t = 70000 + t_idx * 13

            if is_inter:
                p_ab = tc["caption_deictic"]
                p_ba = tc["caption_deictic"]
                sp_2 = s_t["target_token_span_mask"][:2].clone()
            else:
                p_ab = tc["legacy_ab"]
                p_ba = tc["legacy_ba"]
                sp_2 = None

            emb_ab = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_ab])[0]]
            emb_ba = prompt_cache._cache[normalize_inline_target_tags_for_t5([p_ba])[0]]

            o_ab = run_generation_rollout(
                model, s_t, emb_ab, p_ab, uv_ab, cm_2, sp_2,
                seed=seed_t, device=device, drop_mano0=True,
                scene_cache_dict=scene_cache, sample_uid=1000 + t_idx,
            )
            o_ba = run_generation_rollout(
                model, s_t, emb_ba, p_ba, uv_ba, cm_2, sp_2,
                seed=seed_t, device=device, drop_mano0=True,
                scene_cache_dict=scene_cache, sample_uid=1000 + t_idx,
            )
            r_shift = (o_ab["j3d_c0"] - o_ba["j3d_c0"]).norm(dim=-1).mean().item() * 1000.0
            role_swap_shift_mm_list.append(r_shift)
            # Check right-hand (tool hand, idx=1) steering between p3d_A and p3d_B when A<->B swaps
            d_ab_A = min_tip_dist_to_point_mm(o_ab["verts_c0"], 1, tc["p3d_A"])
            d_ab_B = min_tip_dist_to_point_mm(o_ab["verts_c0"], 1, tc["p3d_B"])
            d_ba_A = min_tip_dist_to_point_mm(o_ba["verts_c0"], 1, tc["p3d_A"])
            d_ba_B = min_tip_dist_to_point_mm(o_ba["verts_c0"], 1, tc["p3d_B"])
            rgain = 0.5 * ((d_ba_A - d_ab_A) + (d_ab_B - d_ba_B))
            role_swap_gain_mm_list.append(rgain)
            if rgain > 0.0:
                role_swap_wins += 1

        elapsed = time.perf_counter() - t_start
        if reuse_metrics:
            summary_metrics[mkey] = cached_summary[mkey]
        else:
            summary_metrics[mkey] = {
                "title": spec["title"],
                "eval_seconds": round(elapsed, 1),
                "hot3d_gt_mpjpe_c0_mm": round(float(np.mean(mpjpe_gt_list)), 2),
                "hot3d_gt_wrist_c0_mm": round(float(np.mean(wrist_gt_list)), 2),
                "hot3d_tip_to_target_mm": round(float(np.mean(tip2tgt_gt_list)), 2),
                "target_switch_shift_no_mano0_mm": round(float(np.mean(target_shift_mm_list)), 2),
                "target_steer_gain_no_mano0_mm": round(float(np.mean(target_steer_gain_mm_list)), 2),
                "target_steer_win_rate_no_mano0_pct": round(100.0 * target_steer_wins / max(len(hot3d_cases), 1), 1),
                "target_switch_shift_with_mano0_mm": round(float(np.mean(target_shift_with_mano0_list)), 2),
                "target_steer_win_rate_with_mano0_pct": round(100.0 * target_wins_with_mano0 / 8.0, 1),
                "verb_switch_pairwise_div_mm": round(float(np.mean(verb_div_mm_list)), 2),
                "cfg_vs_uncond_shift_mm": round(float(np.mean(cfg_shift_mm_list)), 2),
                "taco_2obj_role_swap_shift_mm": round(float(np.mean(role_swap_shift_mm_list)), 2),
                "taco_2obj_role_swap_gain_mm": round(float(np.mean(role_swap_gain_mm_list)), 2),
                "taco_2obj_role_swap_win_pct": round(100.0 * role_swap_wins / max(len(taco_cases), 1), 1),
            }
        print(json.dumps(summary_metrics[mkey], indent=2, ensure_ascii=False), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Save JSON summary
    json_out.write_text(json.dumps(summary_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- Plot Figure 2: Side-by-side 2D RGB Target-Switch Trajectory Overlays ---
    mkeys = [s["key"] for s in model_specs]
    n_rows = len(vis_case_indices)
    n_cols = len(mkeys)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.7 * n_cols, 3.6 * n_rows), dpi=170)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)
    for r_i, c_idx in enumerate(vis_case_indices):
        c = hot3d_cases[c_idx]
        img = c["sample"]["first_img"].numpy()
        H_img, W_img, _ = img.shape
        K = c["sample"]["K_fullimg"]
        gt_uv = c["gt_uv"].numpy()
        alt_uv = c["alt_uv"].numpy()
        for col_i, mk in enumerate(mkeys):
            ax = axes[r_i, col_i]
            ax.imshow(img)
            rec = vis_records[mk]["hot3d"][c_idx]
            uv_A = project_3d_to_uv(rec["index_gt_target"], K, H_img, W_img)
            uv_B = project_3d_to_uv(rec["index_alt_target"], K, H_img, W_img)
            # Clip within image for clean plotting
            ok_A = (uv_A[:, 0] >= 0) & (uv_A[:, 0] <= 1) & (uv_A[:, 1] >= 0) & (uv_A[:, 1] <= 1)
            ok_B = (uv_B[:, 0] >= 0) & (uv_B[:, 0] <= 1) & (uv_B[:, 1] >= 0) & (uv_B[:, 1] <= 1)
            if ok_A.any():
                ax.plot(uv_A[ok_A, 0] * W_img, uv_A[ok_A, 1] * H_img, "-", color="#ff3b30", lw=2.2, alpha=0.92, label="Traj -> Target A")
                ax.scatter([uv_A[ok_A, 0][-1] * W_img], [uv_A[ok_A, 1][-1] * H_img], c="#ff3b30", s=34, zorder=5)
            if ok_B.any():
                ax.plot(uv_B[ok_B, 0] * W_img, uv_B[ok_B, 1] * H_img, "-", color="#00d8ff", lw=2.2, alpha=0.92, label="Traj -> Target B")
                ax.scatter([uv_B[ok_B, 0][-1] * W_img], [uv_B[ok_B, 1][-1] * H_img], c="#00d8ff", s=34, zorder=5)
            ax.scatter([gt_uv[0] * W_img], [gt_uv[1] * H_img], marker="*", s=210, c="#ff3b30", edgecolors="white", linewidths=1.0, zorder=6, label="Click A")
            ax.scatter([alt_uv[0] * W_img], [alt_uv[1] * H_img], marker="*", s=210, c="#00d8ff", edgecolors="black", linewidths=1.0, zorder=6, label="Click B")
            if r_i == 0:
                ax.set_title(vis_records[mk]["title"], fontsize=9.5, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(f"Unseen Test #{c['val_idx']}\n({c['hand_word']})", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0 and col_i == n_cols - 1:
                ax.legend(loc="lower right", fontsize=7.5, framealpha=0.82)
    plt.suptitle("Counterfactual Spatial Target Switching on Unseen HOT3D/test Scenes (Same Scene + Same Noise, Click A vs Click B)", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(ARTIFACT_DIR / "pilot_target_switch_visual_grid.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot Figure 3: 3D Metric Verb Switching & Quantitative Bar Summary ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=180)
    short_labels = [vis_records[mk]["title"].split(":")[0].replace("Orig v1 380k (Pre-Bugfix)", "Orig 380k") for mk in mkeys]

    # Panel 1: Target Switch 3D Steering Gain & Shift
    x = np.arange(len(mkeys))
    w = 0.36
    shifts = [summary_metrics[mk]["target_switch_shift_no_mano0_mm"] for mk in mkeys]
    gains = [summary_metrics[mk]["target_steer_gain_no_mano0_mm"] for mk in mkeys]
    axes[0].bar(x - w / 2, shifts, width=w, color="#4eb3d3", edgecolor="#222", label="3D Trajectory Shift (mm)")
    axes[0].bar(x + w / 2, gains, width=w, color="#e6550d", edgecolor="#222", label="Net 3D Target Steer Gain (mm ↑)")
    axes[0].axhline(0, color="#333", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=8.8)
    axes[0].set_title("Unseen HOT3D/test: Spatial Click Responsiveness", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Millimeters in Metric cam0 Space", fontsize=9.5)
    axes[0].legend(fontsize=8.2)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 2: Verb Switching & CFG Conditioning Strength
    v_divs = [summary_metrics[mk]["verb_switch_pairwise_div_mm"] for mk in mkeys]
    cfg_sh = [summary_metrics[mk]["cfg_vs_uncond_shift_mm"] for mk in mkeys]
    axes[1].bar(x - w / 2, v_divs, width=w, color="#31a354", edgecolor="#222", label="4-Verb Pairwise 3D Div (mm ↑)")
    axes[1].bar(x + w / 2, cfg_sh, width=w, color="#756bb1", edgecolor="#222", label="CFG=2.5 vs Uncond Shift (mm ↑)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.8)
    axes[1].set_title("Same Scene + Same Target: Action Verb Following", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Millimeters in Metric cam0 Space", fontsize=9.5)
    axes[1].legend(fontsize=8.2)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 3: 2-Object TACO Role Swapping (Object A <-> Object B) & True-Target Error
    taco_sh = [summary_metrics[mk]["taco_2obj_role_swap_shift_mm"] for mk in mkeys]
    taco_gn = [summary_metrics[mk]["taco_2obj_role_swap_gain_mm"] for mk in mkeys]
    axes[2].bar(x - w / 2, taco_sh, width=w, color="#fd8d3c", edgecolor="#222", label="A<->B Swap 3D Shift (mm ↑)")
    axes[2].bar(x + w / 2, taco_gn, width=w, color="#08519c", edgecolor="#222", label="A<->B Tool-Hand Steer Gain (mm ↑)")
    axes[2].axhline(0, color="#333", lw=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(short_labels, fontsize=8.8)
    axes[2].set_title("2-Object Scenes: Swapping Object A <-> Object B", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Millimeters in Metric cam0 Space", fontsize=9.5)
    axes[2].legend(fontsize=8.2)
    axes[2].grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    fig.savefig(ARTIFACT_DIR / "pilot_counterfactual_metrics_bars.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[DONE] Saved summary JSON to {json_out} and 3 PNG figures to {ARTIFACT_DIR}", flush=True)


if __name__ == "__main__":
    main()
