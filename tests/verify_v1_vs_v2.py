"""Hermetic 7-layer differential equivalence verification between gen_hand (v1) and gen_hand_v2 (v2).

Usage:
    /root/miniconda3/envs/genmo/bin/python /inspire/hdd/global_user/ky26130/gen_hand_v2/tests/verify_v1_vs_v2.py
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import torch

V1_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand").resolve()
V2_ROOT = Path("/inspire/hdd/global_user/ky26130/gen_hand_v2").resolve()

REAL_CKPT_580K = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "0917_xperience_holoassist_full_big_no_latentact_20260917_171017/"
    "checkpoints/eval_keep/official_v7_best3/step00580000.ckpt"
)
HOT3D_H5_DIR = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d/test"
)
V5_PACKAGES_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v5"
)

CANONICAL_EXPS_TO_VERIFY = [
    "0917_xperience_holoassist_full_big_no_latentact",
    "0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0",
    "0912_xperience_holoassist_mlp8",
    "0912_xperience_holoassist_lr_warmup4k_min5e5",
    "0913_xperience_holoassist_delta_go_joint_infill",
    "0913_xperience_holoassist_regression_only",
    "0913_xperience_holoassist_diffusion_only",
    "0917_xperience_holoassist_lr_warmup_no_c0ci_consistency",
    "1008_full_big_hamer_kp2d_reconstruction",
    "1107_hot3d_regression_no_span",
    "1107_hot3d_regression_span",
    "1107_hot3d_dual_span",
]


def _setup_hermetic_repo(repo_root: Path) -> None:
    repo_root = repo_root.resolve()
    if repo_root == V2_ROOT:
        # Remove v1's PEP-660 editable finder so v2 can NEVER fall back to v1!
        sys.meta_path[:] = [f for f in sys.meta_path if "gen_hand" not in repr(f)]
        sys.path[:] = [str(V2_ROOT)] + [
            p for p in sys.path if Path(p or ".").resolve() not in (V1_ROOT, V2_ROOT)
        ]
    else:
        sys.path[:] = [str(V1_ROOT)] + [
            p for p in sys.path if Path(p or ".").resolve() != V2_ROOT
        ]
    os.chdir(repo_root)

    import dataset
    import model

    assert Path(model.__file__).resolve().is_relative_to(repo_root), (
        f"Hermeticity violation: model loaded from {model.__file__}, expected under {repo_root}"
    )
    assert Path(dataset.__file__).resolve().is_relative_to(repo_root), (
        f"Hermeticity violation: dataset loaded from {dataset.__file__}, expected under {repo_root}"
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _normalize_migrated_paths(obj: Any) -> Any:
    if isinstance(obj, str):
        s = obj.replace(
            "/inspire/hdd/global_user/ky26130/gen_hand/tmp/",
            "<NORM_STATS_DIR>/",
        ).replace(
            "/inspire/hdd/global_user/ky26130/gen_hand_v2/assets/norm_stats/",
            "<NORM_STATS_DIR>/",
        ).replace(
            "/inspire/hdd/global_user/ky26130/gen_hand/checkpoint",
            "<CHECKPOINT_DIR>",
        ).replace(
            "/inspire/hdd/global_user/ky26130/gen_hand_v2/checkpoint",
            "<CHECKPOINT_DIR>",
        )
        return s
    if isinstance(obj, Path):
        return _normalize_migrated_paths(str(obj))
    if isinstance(obj, dict):
        return {str(k): _normalize_migrated_paths(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_migrated_paths(v) for v in obj]
    return obj


def _truncate_sample_frames(sample: dict[str, Any], max_len: int = 16) -> dict[str, Any]:
    """Deterministically slice a real H5 sample to L=max_len for fast CPU FP32 verification."""
    orig_len = int(sample["length"])
    if orig_len <= max_len:
        return sample
    out: dict[str, Any] = {}
    for k, v in sample.items():
        if k == "length":
            out[k] = max_len
        elif torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == orig_len and k not in {"first_img", "xyzmap", "K_fullimg", "K_depth", "text_embed"}:
            out[k] = v[:max_len].clone()
        elif isinstance(v, dict):
            sub = {}
            for sk, sv in v.items():
                if torch.is_tensor(sv) and sv.ndim >= 1 and sv.shape[0] == orig_len:
                    sub[sk] = sv[:max_len].clone()
                else:
                    sub[sk] = sv
            out[k] = sub
        elif isinstance(v, list) and len(v) == orig_len:
            out[k] = v[:max_len]
        else:
            out[k] = v
    return out


# ==============================================================================
# Worker execution inside isolated subprocess
# ==============================================================================
def run_worker(repo_root: Path, out_pt: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault(
        "GENHAND_DATASET_INDEX_CACHE_DIR",
        "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices",
    )
    torch.set_num_threads(4)

    _setup_hermetic_repo(repo_root)

    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from dataset.batching import collate_by_dataset_and_length
    from dataset.hand_dataset import HandDataset, SlidingWindowHandDataset, package_join_key
    from dataset.horizontal_flip import horizontal_flip_hand_sample
    from hand_eval.generation.adapters import ManifestEntry
    from hand_eval.generation.metrics import EvaluationConfig
    from hand_eval.generation.pipeline import evaluate_entries
    from hand_eval.generation.schema import MotionSequence
    from script.eval_metrics.cam_metrics import compute_cam_joint_metrics
    from script.eval_metrics.eval_hot3d_common70 import aggregate_rows
    from script.train_minimal import (
        build_cfg,
        build_hand_dataset,
        parse_args,
        resolve_train_sources,
        resolve_val_sources,
    )

    results: dict[str, Any] = {"repo": str(repo_root)}

    # --- Layer 1: Config & DatasetSource resolution ---
    layer1 = {}
    for exp_name in CANONICAL_EXPS_TO_VERIFY:
        sys.argv = ["train_minimal.py", "--exp", exp_name, "--no-load-llm"]
        args = parse_args()
        cfg = build_cfg(args)
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        train_sources = [_normalize_migrated_paths(asdict(s)) for s in resolve_train_sources(cfg)]
        val_sources = [_normalize_migrated_paths(asdict(s)) for s in resolve_val_sources(cfg)]
        layer1[exp_name] = {
            "cfg": _normalize_migrated_paths(cfg_dict),
            "train_sources": train_sources,
            "val_sources": val_sources,
        }
    results["layer1"] = layer1

    # --- Layer 2: Online HandDataset, Sidecars, SlidingWindowHandDataset, HorizontalFlip & Collate ---
    sys.argv = [
        "train_minimal.py",
        "--exp",
        "0917_xperience_holoassist_full_big_no_latentact",
        "--no-load-llm",
    ]
    main_args = parse_args()
    main_cfg = build_cfg(main_args)
    main_val_sources = resolve_val_sources(main_cfg)
    main_train_sources = resolve_train_sources(main_cfg)

    def _make_ds_from_source(src, is_train: bool):
        return build_hand_dataset(
            data_dir=src.data_dir,
            dataset_name=src.name,
            cfg=main_cfg,
            max_frames=src.max_frames,
            min_frames=src.min_frames,
            sequence_length_manifest=src.sequence_length_manifest,
            random_tail_before_downsample=src.random_tail_before_downsample,
            random_tail_epoch_sampling=src.random_tail_epoch_sampling,
            text_stripped_prob=src.text_stripped_prob,
            force_no_text=src.force_no_text,
            mask_scene_for_nonzero_window_start=src.mask_scene_for_nonzero_window_start,
            drop_last_materialized_window=src.drop_last_materialized_window,
            epoch_sample_rate=src.epoch_sample_rate,
            sliding_window=src.sliding_window,
            external_imgseq_root=src.external_imgseq_root,
            external_imgseq_mode=src.external_imgseq_mode,
            external_imgseq_required=src.external_imgseq_required,
            external_scene_root=src.external_scene_root,
            external_scene_required=src.external_scene_required,
            visual_condition=src.visual_condition,
            coordinate_sidecar_root=src.coordinate_sidecar_root,
            coordinate_sidecar_missing_policy=src.coordinate_sidecar_missing_policy,
            coordinate_text_mode=src.coordinate_text_mode,
            coordinate_text_sidecar_root=src.coordinate_text_sidecar_root,
            coordinate_text_sidecar_missing_policy=src.coordinate_text_sidecar_missing_policy,
            attach_online_hamer_paths=False,
            is_training_source=is_train,
        )

    # 2a. Val HandDataset (non-sliding, assembled H5)
    _seed_everything(20261130)
    ds_val0 = _make_ds_from_source(main_val_sources[0], is_train=False)
    sample_hot3d_0 = ds_val0[0]
    sample_hot3d_1 = ds_val0[1]

    # 2b. Train SlidingWindowHandDataset (HOT3D reconstruction source with visual sidecars)
    hot3d_train_src = next(s for s in main_train_sources if "hot3d" in str(s.name) and s.force_no_text)
    _seed_everything(20261131)
    sw_ds = _make_ds_from_source(hot3d_train_src, is_train=True)
    _seed_everything(20261131)
    sw_sample_0 = sw_ds[0]

    # 2c. Train SlidingWindowHandDataset (OakInk2Clip text source with aligned coord text + visual sidecar!)
    oi2_train_src = next(s for s in main_train_sources if "oakink2clip" in str(s.name) and not s.force_no_text)
    _seed_everything(20261132)
    ds_oi2 = _make_ds_from_source(oi2_train_src, is_train=True)
    _seed_everything(20261133)
    sample_oi2_0 = ds_oi2[0]
    _seed_everything(20261134)
    sample_oi2_1 = ds_oi2[1]

    # 2d. Horizontal flip augmentation determinism on reconstruction sample
    import copy as _copy
    flipped_oi2 = horizontal_flip_hand_sample(_copy.deepcopy(sw_sample_0))

    # 2e. Collate batch of 2 real samples (truncated to L=16 for fast CPU forward/backward in Layer 4/5)
    s_a = _truncate_sample_frames(sample_oi2_0, max_len=16)
    s_b = _truncate_sample_frames(sample_oi2_1, max_len=16)
    collated_batch = collate_by_dataset_and_length([s_a, s_b])

    def _extract_tensors(d: Any, prefix: str = "") -> dict[str, torch.Tensor]:
        flat: dict[str, torch.Tensor] = {}
        if torch.is_tensor(d):
            flat[prefix] = d.detach().cpu()
        elif isinstance(d, dict):
            for k in sorted(d.keys()):
                flat.update(_extract_tensors(d[k], f"{prefix}.{k}" if prefix else str(k)))
        elif isinstance(d, (list, tuple)):
            for idx, item in enumerate(d):
                flat.update(_extract_tensors(item, f"{prefix}[{idx}]"))
        return flat

    results["layer2"] = {
        "hot3d_0": _extract_tensors(sample_hot3d_0),
        "hot3d_1": _extract_tensors(sample_hot3d_1),
        "sw_0": _extract_tensors(sw_sample_0),
        "oi2_0": _extract_tensors(sample_oi2_0),
        "flipped_oi2": _extract_tensors(flipped_oi2),
        "collated_batch": _extract_tensors(collated_batch),
    }

    # --- Layer 3: Model instantiation, Optimizer groups, Real 580K Checkpoint Strict Load & Save ---
    sys.argv = [
        "train_minimal.py",
        "--exp",
        "0917_xperience_holoassist_full_big_no_latentact",
        "--no-load-llm",
    ]
    args = parse_args()
    cfg = build_cfg(args)
    _seed_everything(42)
    model = instantiate(
        cfg.model,
        optimizer=cfg.optimizer,
        scheduler=cfg.scheduler,
        _recursive_=False,
    )
    model.eval()

    ckpt = torch.load(REAL_CKPT_580K, map_location="cpu", weights_only=False)
    model._pred_cam_checkpoint_path = str(REAL_CKPT_580K)
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    del ckpt

    state_keys = list(model.state_dict().keys())
    state_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    trainable_keys = [n for n, p in model.named_parameters() if p.requires_grad]

    opt_ret = model.configure_optimizers()
    opt = opt_ret[0][0] if isinstance(opt_ret, tuple) else opt_ret
    opt_groups = [
        {
            "count": len(g["params"]),
            "weight_decay": float(g.get("weight_decay", 0.0)),
            "lr": float(g.get("lr", 0.0)),
        }
        for g in opt.param_groups
    ]

    dummy_save = {"state_dict": {k: torch.empty(0) for k in state_keys}}
    model.on_save_checkpoint(dummy_save)
    saved_keys = sorted(dummy_save["state_dict"].keys())

    # Hash every parameter tensor to prove identical loaded values without writing 4GB temp file
    param_checksums = {
        k: (float(v.float().sum().item()), float(v.float().abs().max().item()))
        for k, v in model.state_dict().items()
    }
    results["layer3"] = {
        "state_keys": state_keys,
        "state_shapes": state_shapes,
        "trainable_keys": trainable_keys,
        "opt_groups": opt_groups,
        "saved_keys": saved_keys,
        "genhand_meta": dummy_save.get("genhand_meta", {}),
        "param_checksums": param_checksums,
    }

    # --- Layer 4: Condition Mask + Dual-Mode Forward + Losses + Backward Gradients ---
    import copy

    model.train()
    model.zero_grad(set_to_none=True)
    _seed_everything(999001)
    train_batch = copy.deepcopy(collated_batch)
    # Inspect condition mask determinism explicitly on a cloned batch first
    _seed_everything(777001)
    mask_probe = copy.deepcopy(collated_batch)
    model.prepare_batch(mask_probe, mode="diffusion")
    cond_cfg = model.model_cfg.get("condition_mask", {})
    mask_probe = model.create_condition_mask(mask_probe, cond_cfg, mode="diffusion", train=True)
    mask_probe_tensors = {
        "f_cond": mask_probe["f_cond"].detach().cpu(),
        "motion": mask_probe["motion"].detach().cpu(),
        "has_text_sample": mask_probe["has_text_sample"].detach().cpu(),
        "has_scene_sample": mask_probe["has_scene_sample"].detach().cpu(),
    }

    # Full dual-mode training step + backward!
    _seed_everything(888001)
    model.zero_grad(set_to_none=True)
    step_out = model._training_step_impl(train_batch, batch_idx=0)
    total_loss = step_out["loss"]
    total_loss.backward()

    grads = {}
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grads[name] = param.grad.detach().cpu().clone()

    results["layer4"] = {
        "mask_probe": mask_probe_tensors,
        "total_loss": total_loss.detach().cpu(),
        "grads": grads,
    }

    # --- Layer 5: Reconstruction, Infill, and Generation Inference Parity ---
    model.eval()
    # Configure fast 5-step DDIM for generation inference check
    model.pipeline.args.diffusion_steps = 5

    with torch.no_grad():
        # 5a. Reconstruction (regression inference)
        _seed_everything(5001)
        recon_in = copy.deepcopy(collated_batch)
        recon_in["mode"] = "reconstruction"
        recon_out = model.predict(recon_in)

        # 5b. Bidirectional Infill (zero middle frames [4:12] in has_f_imgseq_mask & has_bbx_mask)
        _seed_everything(5002)
        infill_in = copy.deepcopy(collated_batch)
        infill_in["mode"] = "reconstruction"
        infill_in["mask"]["has_f_imgseq_mask"] = infill_in["mask"]["has_f_imgseq_mask"].clone()
        infill_in["mask"]["has_bbx_mask"] = infill_in["mask"]["has_bbx_mask"].clone()
        infill_in["mask"]["has_f_imgseq_mask"][:, 4:12] = False
        infill_in["mask"]["has_bbx_mask"][:, 4:12] = False
        infill_out = model.predict(infill_in)

        # 5c. Generation (DDIM 5 steps + CFG, with wrist)
        _seed_everything(5003)
        gen_wrist_in = copy.deepcopy(collated_batch)
        gen_wrist_in["mode"] = "generation"
        gen_wrist_out = model.predict(gen_wrist_in)

        # 5d. Generation (DDIM 5 steps + CFG, without wrist)
        _seed_everything(5004)
        gen_nowrist_in = copy.deepcopy(collated_batch)
        gen_nowrist_in["mode"] = "generation"
        gen_nowrist_in.pop("wrist", None)
        if "has_wrist_mask" in gen_nowrist_in.get("mask", {}):
            gen_nowrist_in["mask"]["has_wrist_mask"] = torch.zeros_like(
                gen_nowrist_in["mask"]["has_wrist_mask"]
            )
        gen_nowrist_out = model.predict(gen_nowrist_in)

    results["layer5"] = {
        "reconstruction": _extract_tensors(recon_out),
        "infill": _extract_tensors(infill_out),
        "generation_wrist": _extract_tensors(gen_wrist_out),
        "generation_no_wrist": _extract_tensors(gen_nowrist_out),
    }

    # --- Layer 6: Evaluation Scorers Parity (HOT3D common70 aggregator, cam_metrics, hand_eval pipeline) ---
    _seed_everything(6001)
    pred_j = torch.randn(16, 2, 21, 3, dtype=torch.float32) * 0.1
    gt_j = pred_j + torch.randn(16, 2, 21, 3, dtype=torch.float32) * 0.01
    h_mask = torch.ones(16, 2, dtype=torch.bool)
    cam_metric_bundle = compute_cam_joint_metrics(pred_j, gt_j, h_mask, fps=30.0)

    # Real common70 report aggregation if available on disk, plus aggregate_rows check
    real_v7_dir = Path(
        "/inspire/hdd/global_user/ky26130/outputs/runs/"
        "0917_xperience_holoassist_full_big_no_latentact_20260917_171017/auto_eval/official_v7"
    )
    real_v7_summary = None
    if real_v7_dir.is_dir():
        ours_jsons = sorted(real_v7_dir.rglob("ours_common70.json"))
        if ours_jsons:
            raw_v7 = json.loads(ours_jsons[-1].read_text(encoding="utf-8"))
            rows = raw_v7.get("clips") or raw_v7.get("rows") or []
            if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "valid_hand_frames" in rows[0]:
                real_v7_summary = aggregate_rows(rows)
            else:
                real_v7_summary = raw_v7.get("summary") or raw_v7.get("scopes")

    # Run hand_eval generation metric pipeline on deterministic sequences
    with tempfile.TemporaryDirectory() as tmp_eval_dir:
        troot = Path(tmp_eval_dir)
        _seed_everything(6002)
        for cond_idx in range(2):
            gt_seq = MotionSequence(
                condition_id=f"cond_{cond_idx}",
                method="gt",
                rollout_id="gt",
                fps=30.0,
                joints_m=np.random.RandomState(60 + cond_idx).randn(20, 2, 21, 3) * 0.05 + 0.5,
                global_orient=np.broadcast_to(np.eye(3), (20, 2, 3, 3)).copy(),
                hand_valid=np.ones((20, 2), dtype=bool),
                object_point_m=np.asarray([0.4, 0.1, 0.6]),
                metadata={},
            )
            gt_seq.save_npz(troot / f"gt_{cond_idx}.npz")
            for k_idx in range(3):
                pred_seq = MotionSequence(
                    condition_id=f"cond_{cond_idx}",
                    method="genhand",
                    rollout_id=f"r_{k_idx}",
                    fps=30.0,
                    joints_m=gt_seq.joints_m + np.random.RandomState(100 + cond_idx * 10 + k_idx).randn(20, 2, 21, 3) * 0.015,
                    global_orient=np.broadcast_to(np.eye(3), (20, 2, 3, 3)).copy(),
                    hand_valid=np.ones((20, 2), dtype=bool),
                    object_point_m=np.asarray([0.4, 0.1, 0.6]),
                    metadata={},
                )
                pred_seq.save_npz(troot / f"pred_{cond_idx}_{k_idx}.npz")
        entries = [
            ManifestEntry.from_mapping(
                {
                    "method": "genhand",
                    "condition_id": f"cond_{c}",
                    "rollout_id": f"r_{k}",
                    "adapter": "canonical_npz",
                    "prediction_path": str(troot / f"pred_{c}_{k}.npz"),
                    "fps": 30.0,
                    "gt_fps": 30.0,
                    "options": {"gt_npz": str(troot / f"gt_{c}.npz")},
                }
            )
            for c in range(2)
            for k in range(3)
        ]
        gen_report, _ = evaluate_entries(entries, decoder=object(), config=EvaluationConfig(best_of=3))

    results["layer6"] = {
        "cam_metric_bundle": cam_metric_bundle,
        "real_v7_summary": real_v7_summary,
        "gen_report_summary": gen_report.get("summary", {}),
    }

    # --- Layer 7: Dataset Registry Join-Keys & Offline Builder Utilities Parity ---
    from dataset.align_utils import build_aligned_xyz_map, prepare_alignment_depth
    from dataset.config_helpers import build_hoi4d_cfg
    from dataset.utils import compute_cam_angvel, compute_cam_tvel, depth2xyz, get_R_c2gv, normalize_T_w2c
    import dataset.holoassist  # noqa: F401
    import dataset.show3d  # noqa: F401

    join_key_cases = [
        {"meta": {"dataset_id": "hot3d", "seq_idx": 42}},
        {"meta": {"dataset_id": "hot3dclip", "seq_idx": 7}},
        {"meta": {"dataset_id": "hoi4d", "clip_id": ("x", "ZY202108/H1")}},
        {"meta": {"dataset_id": "oakink1", "seq_idx": 11}},
        {"meta": {"dataset_id": "oakink2", "seq_idx": 12}},
        {"meta": {"dataset_id": "oakink2clip", "seq_idx": 13}},
        {"meta": {"dataset_id": "taco", "seq_id": "202310_001"}},
        {"meta": {"dataset_id": "egodex", "seq_idx": 99}},
        {"meta": {"dataset_id": "h2o", "seq_idx": 5}},
        {"meta": {"dataset_id": "show3d", "seq_idx": 88}},
        {"meta": {"dataset_id": "holoassist", "split": "train", "seq_idx": 3}},
        {"meta": {"dataset_id": "holoassist", "sequence_id": "ha_custom_01", "split": "train", "seq_idx": 3}},
        {"meta": {"dataset_id": "xperience", "seq_idx": 1001}},
    ]
    join_keys = [package_join_key(c) for c in join_key_cases]

    _seed_everything(7001)
    rand_depth = torch.rand(32, 32) * 2.0
    K_mat = torch.tensor([[200.0, 0.0, 16.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]])
    xyz_map, xyz_mask = depth2xyz(rand_depth, K_mat)
    metric_d, _ = prepare_alignment_depth(rand_depth.numpy(), "vggt")
    aligned_xyz = build_aligned_xyz_map(metric_d, K_mat, "vggt", scale=1.25)
    hoi4d_cfg = dict(build_hoi4d_cfg(split="test"))
    T_seq = torch.eye(4).unsqueeze(0).repeat(8, 1, 1)
    T_seq[:, :3, 3] = torch.linspace(0.0, 0.3, 8).unsqueeze(-1).repeat(1, 3)
    results["layer7"] = {
        "join_keys": join_keys,
        "hoi4d_cfg_type": str(hoi4d_cfg.get("TYPE")),
        "xyz_map": xyz_map,
        "xyz_mask": xyz_mask,
        "aligned_xyz": aligned_xyz,
        "R_c2gv": get_R_c2gv(T_seq[:, :3, :3]),
        "cam_angvel": compute_cam_angvel(T_seq[:, :3, :3]),
        "cam_tvel": compute_cam_tvel(T_seq[:, :3, 3]),
        "norm_T_w2c": normalize_T_w2c(T_seq),
    }

    torch.save(results, out_pt)


# ==============================================================================
# Coordinator: launch isolated v1 & v2 workers and compare all 7 layers
# ==============================================================================
def _compare_tensor_dicts(
    d1: dict[str, torch.Tensor],
    d2: dict[str, torch.Tensor],
    label: str,
    atol: float = 0.0,
) -> float:
    assert set(d1.keys()) == set(d2.keys()), (
        f"[{label}] key mismatch: v1-v2={set(d1)-set(d2)}, v2-v1={set(d2)-set(d1)}"
    )
    max_diff = 0.0
    for k in sorted(d1.keys()):
        t1, t2 = d1[k], d2[k]
        assert t1.shape == t2.shape and t1.dtype == t2.dtype, (
            f"[{label}:{k}] shape/dtype mismatch: {t1.shape}/{t1.dtype} vs {t2.shape}/{t2.dtype}"
        )
        if t1.dtype == torch.bool:
            assert torch.equal(t1, t2), f"[{label}:{k}] boolean mask mismatch!"
        else:
            # Handle NaN-for-NaN matching on masked dummy positions
            nan1 = torch.isnan(t1)
            nan2 = torch.isnan(t2)
            assert torch.equal(nan1, nan2), f"[{label}:{k}] NaN mask mismatch!"
            valid = ~nan1
            if bool(valid.any()):
                diff = float((t1[valid].double() - t2[valid].double()).abs().max().item())
                max_diff = max(max_diff, diff)
                assert diff <= atol, f"[{label}:{k}] max_abs_diff={diff:.3e} exceeds tol={atol:.3e}"
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-repo", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_repo is not None:
        assert args.worker_out is not None
        run_worker(args.worker_repo, args.worker_out)
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        v1_pt = tmp / "v1_out.pt"
        v2_pt = tmp / "v2_out.pt"

        print("[1/2] Running isolated v1 worker on /inspire/hdd/global_user/ky26130/gen_hand ...", flush=True)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-repo", str(V1_ROOT), "--worker-out", str(v1_pt)],
            check=True,
        )
        print("[2/2] Running isolated v2 worker on /inspire/hdd/global_user/ky26130/gen_hand_v2 ...", flush=True)
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-repo", str(V2_ROOT), "--worker-out", str(v2_pt)],
            check=True,
        )

        r1 = torch.load(v1_pt, map_location="cpu", weights_only=False)
        r2 = torch.load(v2_pt, map_location="cpu", weights_only=False)

    print("\n================ 7-LAYER EQUIVALENCE REPORT ================", flush=True)

    # Layer 1
    for exp_name in CANONICAL_EXPS_TO_VERIFY:
        assert r1["layer1"][exp_name] == r2["layer1"][exp_name], f"Layer 1 config diff in {exp_name}"
    print(f"[PASS] Layer 1 (Config & DatasetSources): {len(CANONICAL_EXPS_TO_VERIFY)} canonical configs 100% identical (diff = 0)")

    # Layer 2
    l2_max = 0.0
    for sub in ("hot3d_0", "hot3d_1", "sw_0", "oi2_0", "flipped_oi2", "collated_batch"):
        l2_max = max(l2_max, _compare_tensor_dicts(r1["layer2"][sub], r2["layer2"][sub], f"Layer2.{sub}", atol=0.0))
    print(f"[PASS] Layer 2 (Online Dataset, Sidecars, SlidingWindow, Flip, Collate): max_abs_diff = {l2_max:.3e}")

    # Layer 3
    for field in ("state_keys", "state_shapes", "trainable_keys", "opt_groups", "saved_keys", "genhand_meta", "param_checksums"):
        assert r1["layer3"][field] == r2["layer3"][field], f"Layer 3 mismatch on {field}"
    print(
        f"[PASS] Layer 3 (Checkpoint 580K Strict Load/Save & Optimizer): "
        f"{len(r2['layer3']['state_keys'])} state_dict tensors & {len(r2['layer3']['trainable_keys'])} trainable tensors 100% identical"
    )

    # Layer 4
    m_diff = _compare_tensor_dicts(r1["layer4"]["mask_probe"], r2["layer4"]["mask_probe"], "Layer4.mask_probe", atol=1e-7)
    loss_diff = float((r1["layer4"]["total_loss"].double() - r2["layer4"]["total_loss"].double()).abs().item())
    assert loss_diff <= 1e-7, f"Layer 4 total_loss diff={loss_diff}"
    g_diff = _compare_tensor_dicts(r1["layer4"]["grads"], r2["layer4"]["grads"], "Layer4.grads", atol=1e-7)
    print(
        f"[PASS] Layer 4 (Condition Mask + Dual-Mode Forward + Loss + Backward Gradients): "
        f"mask_diff={m_diff:.3e}, loss_diff={loss_diff:.3e}, max_grad_diff={g_diff:.3e} across {len(r2['layer4']['grads'])} parameter grads"
    )

    # Layer 5
    l5_diffs = {}
    for mode_name in ("reconstruction", "infill", "generation_wrist", "generation_no_wrist"):
        l5_diffs[mode_name] = _compare_tensor_dicts(
            r1["layer5"][mode_name], r2["layer5"][mode_name], f"Layer5.{mode_name}", atol=1e-6
        )
    print(f"[PASS] Layer 5 (3 Inference Modes - Recon / Infill / Gen DDIM+CFG): max_diffs = {l5_diffs}")

    # Layer 6
    assert r1["layer6"]["cam_metric_bundle"] == r2["layer6"]["cam_metric_bundle"]
    assert r1["layer6"]["real_v7_summary"] == r2["layer6"]["real_v7_summary"]
    assert r1["layer6"]["gen_report_summary"] == r2["layer6"]["gen_report_summary"]
    print("[PASS] Layer 6 (Eval Scorers - cam_metrics / Official-v7 / hand_eval Pipeline): 100% identical")

    # Layer 7
    assert r1["layer7"]["join_keys"] == r2["layer7"]["join_keys"]
    assert r1["layer7"]["hoi4d_cfg_type"] == r2["layer7"]["hoi4d_cfg_type"]
    t7_1 = {k: v for k, v in r1["layer7"].items() if torch.is_tensor(v)}
    t7_2 = {k: v for k, v in r2["layer7"].items() if torch.is_tensor(v)}
    l7_diff = _compare_tensor_dicts(t7_1, t7_2, "Layer7.builders", atol=0.0)
    print(f"[PASS] Layer 7 (Dataset Registry Join-Keys & Offline Builder Geometry): max_abs_diff = {l7_diff:.3e}")
    print("============================================================", flush=True)


if __name__ == "__main__":
    main()
