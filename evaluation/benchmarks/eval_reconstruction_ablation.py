from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Iterable

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


DEFAULT_OUTPUT_ROOT = ROOT_DIR / "eval_out" / "reconstruction_ablation"
DEFAULT_DIFFUSION_STEPS = (1, 2, 5)
DEFAULT_DIFFUSION_SEED = 1234
INFERENCE_CACHE_SCHEMA = 1
EVAL_PROTOCOLS = (
    "detected",
    "missed_only_oraclebbox",
    "all_gt_oraclebbox",
)
SUMMARY_METRICS = (
    ("MPJPE abs", "mpjpe_abs_mm"),
    ("MPJPE root", "mpjpe_root_relative_mm"),
    ("PA-MPJPE", "pa_mpjpe_mm"),
    ("MPVPE abs", "mpvpe_abs_mm"),
    ("MPVPE root", "mpvpe_root_relative_mm"),
    ("Pred transl", "pred_transl_l2_mm"),
    ("Cam RTE (%)", "cam_rte_percent"),
    ("Accel", "cam_accel_error_mps2"),
    ("PA-AUC", "pa_joint_auc_0_50"),
)


@dataclass(frozen=True)
class CheckpointSpec:
    label: str
    path: Path


@dataclass(frozen=True)
class CandidateCase:
    dataset: str
    split: str
    seq: str
    source_name: str
    source_file: Path
    dataset_object: Any
    dataset_index: int


@dataclass(frozen=True)
class MaterializedCase:
    dataset: str
    split: str
    seq: str
    source_name: str
    source_file: Path
    data_dir: Path
    gt_reference_sample: Path
    length: int
    visual_condition_source: str | None
    external_imgseq_path: str | None


def slugify(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip()).strip("_.-")
    return value or "item"


def normalize_seq(value: str) -> str:
    return Path(str(value)).stem.removeprefix("seq_")


def parse_checkpoint(raw: str) -> CheckpointSpec:
    if "=" not in raw:
        raise ValueError(f"Expected --checkpoint LABEL=PATH, got {raw!r}")
    label, path_value = raw.split("=", 1)
    label = slugify(label)
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return CheckpointSpec(label=label, path=path)


def parse_case(raw: str) -> tuple[str, str, str]:
    parts = re.split(r"[:,]", raw)
    if len(parts) != 3:
        raise ValueError(f"Expected case DATASET:SPLIT:SEQ, got {raw!r}")
    dataset, split, seq = (part.strip() for part in parts)
    if not dataset or split not in {"train", "val", "test"} or not seq:
        raise ValueError(f"Expected case DATASET:SPLIT:SEQ, got {raw!r}")
    return dataset, split, normalize_seq(seq)


def load_cases_file(path: Path) -> list[tuple[str, str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("cases")
    if not isinstance(payload, list):
        raise TypeError(f"Expected a list or {{'cases': [...]}} in {path}")

    cases = []
    for entry in payload:
        if isinstance(entry, str):
            cases.append(parse_case(entry))
        elif isinstance(entry, dict):
            cases.append(
                parse_case(
                    f"{entry.get('dataset', '')}:"
                    f"{entry.get('split', '')}:"
                    f"{entry.get('seq', '')}"
                )
            )
        else:
            raise TypeError(f"Unsupported case entry in {path}: {entry!r}")
    return cases


def file_signature(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def json_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return payload


def stable_case_seed(
    base_seed: int,
    dataset: str,
    split: str,
    seq: str,
) -> int:
    case_key = f"{dataset}/{split}/{seq}".encode("utf-8")
    case_offset = int.from_bytes(hashlib.sha256(case_key).digest()[:8], "big")
    return int((int(base_seed) + case_offset) % (2**31 - 1))


def compose_protocol_config(args: argparse.Namespace):
    if args.protocol_resolved_config is not None:
        from omegaconf import OmegaConf

        return OmegaConf.load(args.protocol_resolved_config)

    from demo.common import compose_config

    config_args = argparse.Namespace(
        exp=args.protocol_exp,
        config_name=args.config_name,
        ckpt_path=None,
        mode="reconstruction",
        disable_kp2d=False,
        reconstruction_inference_mode=None,
        scene_local_repo_path=args.scene_local_repo_path,
        scene_local_checkpoint_path=args.scene_local_checkpoint_path,
        text_local_pretrained_path=args.text_local_pretrained_path,
        text_cache_dir=args.text_cache_dir,
        text_local_files_only=args.text_local_files_only,
    )
    return compose_config(config_args)


def resolved_config_payload(cfg: Any) -> dict[str, Any]:
    from omegaconf import OmegaConf

    value = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(value, dict):
        raise TypeError("Resolved protocol config must be a mapping")
    return value


def source_dataset_and_split(data_dir: Path) -> tuple[str, str]:
    split = data_dir.name
    if split not in {"train", "val", "test"}:
        raise ValueError(
            f"Validation source must end in train/val/test, got {data_dir}"
        )
    return data_dir.parent.name, split


def build_candidate_cases(
    cfg: Any,
) -> list[CandidateCase]:
    from script.train_minimal import build_hand_dataset, resolve_val_sources

    candidates: list[CandidateCase] = []
    for source in resolve_val_sources(cfg):
        if source.sliding_window is not None:
            raise NotImplementedError(
                "The reconstruction ablation evaluator currently requires "
                "ordinary validation sequences, not sliding-window sources."
            )
        dataset = build_hand_dataset(
            data_dir=source.data_dir,
            dataset_name=source.name,
            cfg=cfg,
            max_frames=source.max_frames,
            text_stripped_prob=None,
            force_no_text=source.force_no_text,
            sliding_window=None,
            external_imgseq_root=source.external_imgseq_root,
            external_imgseq_mode=source.external_imgseq_mode,
            external_imgseq_required=source.external_imgseq_required,
            external_scene_root=source.external_scene_root,
            external_scene_required=source.external_scene_required,
            visual_condition=source.visual_condition,
            attach_online_hamer_paths=bool(
                cfg.model.model_cfg.get("online_hamer", {}).get(
                    "run_during_eval",
                    False,
                )
            ),
            is_training_source=False,
        )
        if not hasattr(dataset, "files"):
            raise TypeError(
                f"Validation dataset for {source.name!r} has no files list."
            )
        dataset_name, split = source_dataset_and_split(source.data_dir)
        for index, source_file in enumerate(dataset.files):
            source_file = Path(source_file).expanduser().resolve()
            candidates.append(
                CandidateCase(
                    dataset=dataset_name,
                    split=split,
                    seq=normalize_seq(source_file.name),
                    source_name=source.name or dataset_name,
                    source_file=source_file,
                    dataset_object=dataset,
                    dataset_index=index,
                )
            )
    if not candidates:
        raise ValueError("The protocol config resolved no validation cases.")
    return candidates


def select_candidate_cases(
    candidates: list[CandidateCase],
    requested: list[tuple[str, str, str]],
    *,
    all_val: bool,
    num_seqs: int | None,
    sequence_seed: int,
    datasets: set[str] | None = None,
) -> list[CandidateCase]:
    if datasets:
        available = {candidate.dataset for candidate in candidates}
        missing_datasets = datasets - available
        if missing_datasets:
            raise ValueError(
                f"Requested datasets are not in protocol val sources: "
                f"{sorted(missing_datasets)}"
            )
        candidates = [
            candidate for candidate in candidates if candidate.dataset in datasets
        ]
    by_key: dict[tuple[str, str, str], CandidateCase] = {}
    for candidate in candidates:
        key = (candidate.dataset, candidate.split, candidate.seq)
        if key in by_key:
            raise ValueError(f"Duplicate validation case: {key}")
        by_key[key] = candidate

    selection_modes = int(bool(requested)) + int(all_val) + int(
        num_seqs is not None
    )
    if selection_modes != 1:
        raise ValueError(
            "Select exactly one of explicit --case/--cases-file, --all-val, "
            "or --num-seqs."
        )

    if requested:
        missing = [key for key in requested if key not in by_key]
        if missing:
            raise KeyError(f"Requested cases are not in protocol val sources: {missing}")
        selected = [by_key[key] for key in requested]
    elif all_val:
        selected = list(candidates)
    else:
        assert num_seqs is not None
        if num_seqs <= 0:
            raise ValueError("--num-seqs must be positive")
        grouped: dict[tuple[str, str], list[CandidateCase]] = defaultdict(list)
        for candidate in candidates:
            grouped[(candidate.dataset, candidate.split)].append(candidate)
        rng = random.Random(sequence_seed)
        selected = []
        for key in sorted(grouped):
            rows = sorted(grouped[key], key=lambda item: item.seq)
            selected.extend(rng.sample(rows, min(num_seqs, len(rows))))

    return sorted(
        selected,
        key=lambda item: (item.dataset, item.split, item.seq),
    )


def sidecar_signature_from_meta(meta: dict[str, Any]) -> dict[str, Any] | None:
    value = meta.get("external_imgseq_signature")
    if not isinstance(value, dict):
        return None
    path_value = value.get("path")
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_file():
        return None
    current = file_signature(path)
    return current if current == value else None


def materialize_gt_reference(
    candidate: CandidateCase,
    detector_sample_path: Path,
    *,
    force: bool,
) -> Path:
    """Save the pre-sidecar GT bbox/masks aligned with the detector sample."""
    from dataset.hand_dataset import HandDataset, load_data

    output_path = detector_sample_path.parent / "gt_reference_sample.pt"
    meta_path = detector_sample_path.parent / "gt_reference_meta.json"
    identity = {
        "source": file_signature(candidate.source_file),
        "detector_sample": file_signature(detector_sample_path),
        "schema": 1,
    }
    if output_path.is_file() and meta_path.is_file() and not force:
        metadata = load_json(meta_path)
        if metadata.get("identity") == identity:
            return output_path

    detector_sample = torch.load(
        detector_sample_path,
        map_location="cpu",
        weights_only=False,
    )
    raw_sample = load_data(candidate.source_file)
    raw_length = int(raw_sample["length"])
    target_length = int(detector_sample["length"])
    if raw_length < target_length:
        raise ValueError(
            f"GT reference is shorter than detector sample for {candidate.source_file}: "
            f"{raw_length} < {target_length}"
        )
    frame_indices = HandDataset._uniform_indices_keep_first(
        raw_length,
        target_length,
    )

    raw_bbox = torch.as_tensor(raw_sample["bbx_xys"]).float()
    if raw_bbox.shape[:2] != (raw_length, 2):
        raise ValueError(
            f"Unexpected GT bbox shape for {candidate.source_file}: "
            f"{tuple(raw_bbox.shape)}"
        )
    gt_bbox = raw_bbox.index_select(0, frame_indices)
    raw_mask = raw_sample.get("mask", {})
    if not isinstance(raw_mask, dict):
        raw_mask = {}
    raw_hand_valid = raw_mask.get("hand_valid_mask")
    if raw_hand_valid is None:
        raw_hand_valid = torch.isfinite(raw_bbox).all(dim=-1) & (
            raw_bbox[..., 2] > 0
        )
    gt_hand_valid = torch.as_tensor(raw_hand_valid).bool().index_select(
        0,
        frame_indices,
    )
    raw_bbox_valid = raw_mask.get("has_bbx_mask")
    if raw_bbox_valid is None:
        raw_bbox_valid = torch.isfinite(raw_bbox).all(dim=-1) & (
            raw_bbox[..., 2] > 0
        )
    gt_bbox_valid = torch.as_tensor(raw_bbox_valid).bool().index_select(
        0,
        frame_indices,
    )
    gt_bbox_valid &= torch.isfinite(gt_bbox).all(dim=-1) & (
        gt_bbox[..., 2] > 0
    )
    first_img = detector_sample.get("first_img")
    if torch.is_tensor(first_img) and first_img.ndim == 3:
        if first_img.shape[-1] in (1, 3, 4):
            image_height, image_width = first_img.shape[:2]
        elif first_img.shape[0] in (1, 3, 4):
            image_height, image_width = first_img.shape[1:]
        else:
            image_height = image_width = None
        if image_height is not None and image_width is not None:
            half_size = gt_bbox[..., 2] * 0.5
            intersects_image = (
                (gt_bbox[..., 0] + half_size > 0)
                & (gt_bbox[..., 1] + half_size > 0)
                & (gt_bbox[..., 0] - half_size < image_width)
                & (gt_bbox[..., 1] - half_size < image_height)
            )
            gt_bbox_valid &= intersects_image
    gt_bbox = gt_bbox.clone()
    gt_bbox[~gt_bbox_valid] = 0.0

    gt_sample = deepcopy(detector_sample)
    gt_sample["bbx_xys"] = gt_bbox
    gt_sample["mask"] = dict(gt_sample.get("mask", {}))
    gt_sample["mask"]["hand_valid_mask"] = gt_hand_valid
    gt_sample["mask"]["has_bbx_mask"] = gt_bbox_valid
    raw_joint_valid = raw_mask.get("joint_valid_mask")
    if (
        raw_joint_valid is not None
        and "joint_valid_mask" in gt_sample["mask"]
    ):
        gt_sample["mask"]["joint_valid_mask"] = torch.as_tensor(
            raw_joint_valid
        ).bool().index_select(0, frame_indices)
    gt_sample.setdefault("meta", {})["bbox_source"] = "gt_reference"

    temporary_path = output_path.with_suffix(".pt.tmp")
    torch.save(gt_sample, temporary_path)
    temporary_path.replace(output_path)
    save_json(
        meta_path,
        {
            "identity": identity,
            "gt_bbox_valid_hand_frames": int(
                (gt_hand_valid & gt_bbox_valid).sum().item()
            ),
        },
    )
    return output_path


def materialize_cases(
    selected: list[CandidateCase],
    *,
    output_root: Path,
    tag: str,
    protocol_hash: str,
    force: bool,
    allow_protocol_mismatch: bool = False,
) -> list[MaterializedCase]:
    materialized = []
    for candidate in selected:
        seq_root = (
            output_root
            / candidate.dataset
            / candidate.split
            / tag
            / f"seq_{candidate.seq}"
        )
        data_dir = seq_root / ".work" / "reconstruction"
        sample_path = data_dir / "sample.pt"
        meta_path = data_dir / "canonical_sample_meta.json"
        source_signature = file_signature(candidate.source_file)
        expected_identity = {
            "protocol_hash": protocol_hash,
            "source_signature": source_signature,
            "dataset": candidate.dataset,
            "split": candidate.split,
            "seq": candidate.seq,
            "source_name": candidate.source_name,
        }

        reused = False
        if sample_path.is_file() and meta_path.is_file() and not force:
            metadata = load_json(meta_path)
            cached_identity = metadata.get("identity")
            sidecar_value = metadata.get("external_imgseq_signature")
            sidecar_ok = (
                sidecar_value is None
                or sidecar_signature_from_meta(metadata) is not None
            )
            identity_without_protocol = {
                key: value
                for key, value in expected_identity.items()
                if key != "protocol_hash"
            }
            cached_without_protocol = (
                {
                    key: value
                    for key, value in cached_identity.items()
                    if key != "protocol_hash"
                }
                if isinstance(cached_identity, dict)
                else None
            )
            protocol_only_mismatch = (
                cached_without_protocol == identity_without_protocol
                and cached_identity != expected_identity
            )
            if (
                cached_identity == expected_identity
                or (
                    allow_protocol_mismatch
                    and protocol_only_mismatch
                )
            ) and sidecar_ok:
                reused = True
                if protocol_only_mismatch:
                    print(
                        "[materialize] WARNING: reusing canonical sample "
                        f"despite protocol hash mismatch: {data_dir}",
                        flush=True,
                    )
            else:
                raise RuntimeError(
                    f"Stale canonical sample cache at {data_dir}; pass "
                    "--force-materialize to replace it."
                )

        if reused:
            metadata = load_json(meta_path)
            print(f"[materialize] reuse {sample_path}", flush=True)
        else:
            sample = candidate.dataset_object[candidate.dataset_index]
            sample["mode"] = "reconstruction"
            data_dir.mkdir(parents=True, exist_ok=True)
            temporary_path = sample_path.with_suffix(".pt.tmp")
            torch.save(sample, temporary_path)
            temporary_path.replace(sample_path)

            external_imgseq_path = sample.get("external_imgseq_path")
            external_signature = None
            if external_imgseq_path:
                external_path = Path(str(external_imgseq_path))
                if external_path.is_file():
                    external_signature = file_signature(external_path)
            metadata = {
                "identity": expected_identity,
                "sample_path": str(sample_path),
                "length": int(sample["length"]),
                "join_key": str(sample.get("join_key", "")),
                "visual_condition_source": sample.get(
                    "visual_condition_source"
                ),
                "external_imgseq_path": (
                    str(external_imgseq_path)
                    if external_imgseq_path is not None
                    else None
                ),
                "external_imgseq_signature": external_signature,
            }
            save_json(meta_path, metadata)
            print(
                f"[materialize] {candidate.dataset}/{candidate.split}/"
                f"seq_{candidate.seq} -> {sample_path}",
                flush=True,
            )

        gt_reference_sample = materialize_gt_reference(
            candidate,
            sample_path,
            force=force,
        )

        materialized.append(
            MaterializedCase(
                dataset=candidate.dataset,
                split=candidate.split,
                seq=candidate.seq,
                source_name=candidate.source_name,
                source_file=candidate.source_file,
                data_dir=data_dir,
                gt_reference_sample=gt_reference_sample,
                length=int(metadata["length"]),
                visual_condition_source=metadata.get(
                    "visual_condition_source"
                ),
                external_imgseq_path=metadata.get("external_imgseq_path"),
            )
        )
    return materialized


def checkpoint_metadata(spec: CheckpointSpec) -> dict[str, Any]:
    from demo.common import find_resolved_config_for_checkpoint
    from omegaconf import OmegaConf

    try:
        checkpoint = torch.load(
            spec.path,
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
    except (RuntimeError, TypeError):
        checkpoint = torch.load(
            spec.path,
            map_location="cpu",
            weights_only=False,
        )
    global_step = checkpoint.get("global_step")
    epoch = checkpoint.get("epoch")
    del checkpoint

    resolved_config = find_resolved_config_for_checkpoint(spec.path)
    resolved_signature = (
        file_signature(resolved_config)
        if resolved_config is not None
        else None
    )
    train_modes = None
    comparable_config_hash = None
    if resolved_config is not None:
        resolved_cfg = OmegaConf.load(resolved_config)
        train_modes_value = OmegaConf.select(
            resolved_cfg,
            "model.model_cfg.train_modes",
        )
        if train_modes_value is not None:
            train_modes = list(train_modes_value)
        comparable = OmegaConf.to_container(resolved_cfg, resolve=True)
        if not isinstance(comparable, dict):
            raise TypeError(
                f"Resolved config is not a mapping: {resolved_config}"
            )
        model = comparable.get("model", {})
        model_cfg = model.get("model_cfg", {})
        for key in (
            "train_modes",
            "val_loss_tasks",
            "reconstruction_inference_mode",
        ):
            model_cfg.pop(key, None)
        # These flags were added after some mixed checkpoints were trained.
        # Their call sites use ``.get(key, False)``, so an older config where
        # the key is absent is semantically identical to an explicit false in
        # newer ablation configs. Canonicalize both forms before hashing.
        model_cfg.setdefault("condition_mask", {}).setdefault(
            "visual_mask_uses_source_text",
            False,
        )
        span_mask = model_cfg.setdefault("condition_mask", {}).setdefault(
            "f_imgseq_span_mask",
            {},
        )
        for mode in ("regression", "diffusion"):
            mode_span_mask = span_mask.setdefault(mode, {})
            # These fields were made explicit after the 0910 mixed run. Their
            # training call sites have always treated an absent value as false.
            mode_span_mask.setdefault("mask_cliffcam", False)
            mode_span_mask.setdefault("mask_wrist", False)
        model.setdefault("pipeline", {}).setdefault("args", {}).setdefault(
            "cfg_strict_text_uncond",
            False,
        )
        paths_cfg = comparable.get("paths", {})
        paths_cfg.pop("output_dir", None)
        paths_cfg.pop("checkpoint_dir", None)
        comparable_config_hash = json_hash(comparable)
    return {
        "label": spec.label,
        "checkpoint": file_signature(spec.path),
        "global_step": int(global_step) if global_step is not None else None,
        "epoch": int(epoch) if epoch is not None else None,
        "resolved_config": resolved_signature,
        "train_modes": train_modes,
        "comparable_config_hash": comparable_config_hash,
    }


def validate_checkpoint_steps(
    metadata: list[dict[str, Any]],
    *,
    allow_mismatch: bool,
) -> None:
    missing = [
        str(row["label"])
        for row in metadata
        if row.get("global_step") is None
    ]
    if missing and not allow_mismatch:
        raise ValueError(
            f"Checkpoints missing global_step metadata: {missing}"
        )
    steps = {
        row.get("global_step")
        for row in metadata
        if row.get("global_step") is not None
    }
    if len(steps) > 1 and not allow_mismatch:
        details = {
            str(row["label"]): row.get("global_step")
            for row in metadata
        }
        raise ValueError(
            f"Checkpoint global_step mismatch: {details}. Pass "
            "--allow-step-mismatch only for an intentional comparison."
        )


def validate_checkpoint_configs(
    metadata: list[dict[str, Any]],
    *,
    allow_mismatch: bool,
) -> None:
    missing = [
        str(row["label"])
        for row in metadata
        if row.get("comparable_config_hash") is None
    ]
    hashes = {
        str(row["comparable_config_hash"])
        for row in metadata
        if row.get("comparable_config_hash") is not None
    }
    if (missing or len(hashes) > 1) and not allow_mismatch:
        details = {
            str(row["label"]): row.get("comparable_config_hash")
            for row in metadata
        }
        raise ValueError(
            "Checkpoint resolved configs differ outside the permitted "
            "train_modes/val-task/inference ablation fields, or are missing: "
            f"{details}. Pass --allow-config-mismatch only intentionally."
        )


def model_config_args(
    args: argparse.Namespace,
    checkpoint_path: Path,
) -> argparse.Namespace:
    from demo.common import find_resolved_config_for_checkpoint

    resolved = find_resolved_config_for_checkpoint(checkpoint_path)
    fallback_exp = None if resolved is not None else args.protocol_exp
    return argparse.Namespace(
        exp=fallback_exp,
        config_name=args.config_name,
        ckpt_path=checkpoint_path,
        mode=None,
        disable_kp2d=False,
        reconstruction_inference_mode=None,
        scene_local_repo_path=args.scene_local_repo_path,
        scene_local_checkpoint_path=args.scene_local_checkpoint_path,
        text_local_pretrained_path=args.text_local_pretrained_path,
        text_cache_dir=args.text_cache_dir,
        text_local_files_only=args.text_local_files_only,
    )


def prediction_name(
    label: str,
    method: str,
    *,
    steps: int | None = None,
    base_seed: int | None = None,
) -> str:
    if method == "regression":
        return f"{slugify(label)}__regression"
    if steps is None or base_seed is None:
        raise ValueError("Diffusion prediction names require steps and base_seed")
    return (
        f"{slugify(label)}__ddim_{int(steps)}"
        f"__seed{int(base_seed)}"
    )


def protocol_prediction_name(prediction: str, protocol: str) -> str:
    if protocol == "detected":
        return prediction
    if protocol not in EVAL_PROTOCOLS:
        raise ValueError(f"Unsupported evaluation protocol: {protocol}")
    return f"{prediction}__{protocol}"


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ablation_cache_current(
    out_dir: Path,
    identity: dict[str, Any],
    *,
    force: bool,
) -> bool:
    meta_path = out_dir / "ablation_inference_meta.json"
    required = (
        out_dir / "sample.pt",
        out_dir / "predict_output.pt",
        meta_path,
    )
    if force or not all(path.is_file() for path in required):
        return False
    try:
        metadata = load_json(meta_path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return metadata.get("identity") == identity


def write_ablation_inference_meta(
    out_dir: Path,
    *,
    identity: dict[str, Any],
    elapsed_seconds: float,
    length: int,
) -> None:
    save_json(
        out_dir / "ablation_inference_meta.json",
        {
            "identity": identity,
            "elapsed_seconds": float(elapsed_seconds),
            "length": int(length),
            "seconds_per_frame": (
                float(elapsed_seconds) / int(length)
                if int(length) > 0
                else None
            ),
        },
    )


def run_inference_matrix(
    args: argparse.Namespace,
    checkpoints: list[CheckpointSpec],
    cases: list[MaterializedCase],
) -> None:
    from demo.common import compose_config, instantiate_model
    from script.eval_metrics.diffusion_steps import (
        configure_model_diffusion_steps,
        run_one as run_diffusion_one,
    )
    from script.eval_metrics.direct_regression import run_one as run_regression_one

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    for checkpoint in checkpoints:
        cfg = compose_config(model_config_args(args, checkpoint.path))
        model, incompatible = instantiate_model(cfg, checkpoint.path, device)
        mano0_disabled = checkpoint.label in set(args.disable_mano0_label)
        if mano0_disabled:
            model.pipeline.diffusion.denoiser.mano0_token_mode = "none"
            print(
                f"[checkpoint:{checkpoint.label}] MANO0 tokens disabled at denoiser input",
                flush=True,
            )
        if incompatible.get("unexpected_keys"):
            print(
                f"[checkpoint:{checkpoint.label}] unexpected keys="
                f"{incompatible['unexpected_keys']}",
                flush=True,
            )

        checkpoint_signature = file_signature(checkpoint.path)
        from demo.common import find_resolved_config_for_checkpoint

        resolved_config = find_resolved_config_for_checkpoint(checkpoint.path)
        model_config_identity = (
            file_signature(resolved_config)
            if resolved_config is not None
            else {
                "protocol_exp": args.protocol_exp,
                "fallback": True,
            }
        )
        for case in cases:
            out_name = prediction_name(checkpoint.label, "regression")
            out_dir = case.data_dir.parent / out_name
            identity = {
                "cache_schema": INFERENCE_CACHE_SCHEMA,
                "checkpoint": checkpoint_signature,
                "model_config": model_config_identity,
                "sample": file_signature(case.data_dir / "sample.pt"),
                "method": "regression",
                "mano0_input": "disabled" if mano0_disabled else "checkpoint_default",
            }
            if ablation_cache_current(
                out_dir,
                identity,
                force=args.force_inference,
            ):
                print(f"[regression] reuse {out_dir}", flush=True)
            else:
                synchronize(device)
                started = time.perf_counter()
                run_regression_one(
                    model,
                    case.data_dir,
                    out_dir,
                    device,
                    text=None,
                    checkpoint_path=checkpoint.path,
                )
                synchronize(device)
                write_ablation_inference_meta(
                    out_dir,
                    identity=identity,
                    elapsed_seconds=time.perf_counter() - started,
                    length=case.length,
                )

        for steps in args.diffusion_steps:
            configure_model_diffusion_steps(model, steps)
            for base_seed in args.diffusion_seed:
                out_name = prediction_name(
                    checkpoint.label,
                    "diffusion",
                    steps=steps,
                    base_seed=base_seed,
                )
                for case in cases:
                    case_seed = stable_case_seed(
                        base_seed,
                        case.dataset,
                        case.split,
                        case.seq,
                    )
                    out_dir = case.data_dir.parent / out_name
                    identity = {
                        "cache_schema": INFERENCE_CACHE_SCHEMA,
                        "checkpoint": checkpoint_signature,
                        "model_config": model_config_identity,
                        "sample": file_signature(
                            case.data_dir / "sample.pt"
                        ),
                        "method": "diffusion",
                        "mano0_input": (
                            "disabled" if mano0_disabled else "checkpoint_default"
                        ),
                        "steps": int(steps),
                        "base_seed": int(base_seed),
                        "case_seed": int(case_seed),
                        "ddim_eta": float(
                            model.pipeline.diffusion.model_cfg.diffusion.get(
                                "ddim_eta",
                                0.0,
                            )
                        ),
                        "force_zero_noise": bool(
                            model.pipeline.diffusion.args.get(
                                "force_zero_noise",
                                False,
                            )
                        ),
                        "use_cfg_sampler_for_gen": bool(
                            model.pipeline.diffusion.args.get(
                                "use_cfg_sampler_for_gen",
                                False,
                            )
                        ),
                    }
                    if ablation_cache_current(
                        out_dir,
                        identity,
                        force=args.force_inference,
                    ):
                        print(
                            f"[ddim={steps} seed={case_seed}] reuse {out_dir}",
                            flush=True,
                        )
                        continue
                    synchronize(device)
                    started = time.perf_counter()
                    run_diffusion_one(
                        model,
                        case.data_dir,
                        out_dir,
                        device,
                        text=None,
                        mode="reconstruction",
                        steps=steps,
                        seed=case_seed,
                        checkpoint_path=checkpoint.path,
                    )
                    synchronize(device)
                    write_ablation_inference_meta(
                        out_dir,
                        identity=identity,
                        elapsed_seconds=time.perf_counter() - started,
                        length=case.length,
                    )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def build_protocol_metric_inputs(
    args: argparse.Namespace,
    checkpoints: list[CheckpointSpec],
    cases: list[MaterializedCase],
) -> None:
    """Derive oracle-bbox all/missed metric inputs without rerunning inference."""
    from script.eval_metrics.shared_detector_protocol import (
        build_oracle_infill,
    )
    from model.mano_endecoder import MANOEnDecoder

    metric_device = torch.device(
        args.metric_device
        if args.metric_device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    endecoder = MANOEnDecoder(
        mano_assets_root=args.mano_assets_root
    ).to(metric_device).eval()

    predictions = []
    for checkpoint in checkpoints:
        predictions.append(prediction_name(checkpoint.label, "regression"))
        predictions.extend(
            prediction_name(
                checkpoint.label,
                "diffusion",
                steps=steps,
                base_seed=seed,
            )
            for steps in args.diffusion_steps
            for seed in args.diffusion_seed
        )

    for case in cases:
        for prediction in predictions:
            detector_dir = case.data_dir.parent / prediction
            build_oracle_infill(
                detector_dir,
                case.gt_reference_sample,
                case.data_dir.parent
                / protocol_prediction_name(prediction, "all_gt_oraclebbox"),
                case.data_dir.parent
                / protocol_prediction_name(
                    prediction,
                    "missed_only_oraclebbox",
                ),
                args.mano_assets_root,
                args.metric_device,
                force=(
                    args.force_metrics
                    or args.force_inference
                    or args.force_materialize
                ),
                endecoder=endecoder,
            )


def coverage_summary(cases: list[MaterializedCase]) -> dict[str, Any]:
    gt_evaluable = 0
    detected = 0
    missed = 0
    for case in cases:
        detector = torch.load(
            case.data_dir / "sample.pt",
            map_location="cpu",
            weights_only=False,
        )
        gt = torch.load(
            case.gt_reference_sample,
            map_location="cpu",
            weights_only=False,
        )
        gt_bbox = torch.as_tensor(gt["bbx_xys"]).float()
        gt_valid = torch.as_tensor(
            gt["mask"]["hand_valid_mask"],
        ).bool()
        gt_valid &= torch.isfinite(gt_bbox).all(dim=-1) & (
            gt_bbox[..., 2] > 0
        )
        detector_valid = torch.as_tensor(
            detector["mask"]["has_bbx_mask"],
        ).bool()
        detector_valid &= torch.isfinite(
            torch.as_tensor(detector["bbx_xys"]).float()
        ).all(dim=-1) & (
            torch.as_tensor(detector["bbx_xys"])[..., 2] > 0
        )
        gt_evaluable += int(gt_valid.sum().item())
        detected += int((gt_valid & detector_valid).sum().item())
        missed += int((gt_valid & ~detector_valid).sum().item())
    return {
        "gt_evaluable_hand_frames": gt_evaluable,
        "detected_hand_frames": detected,
        "missed_hand_frames": missed,
        "detector_coverage": (
            float(detected / gt_evaluable) if gt_evaluable else None
        ),
    }


def group_cases(
    cases: Iterable[MaterializedCase],
) -> dict[tuple[str, str], list[MaterializedCase]]:
    grouped: dict[tuple[str, str], list[MaterializedCase]] = defaultdict(list)
    for case in cases:
        grouped[(case.dataset, case.split)].append(case)
    return {
        key: sorted(rows, key=lambda item: item.seq)
        for key, rows in grouped.items()
    }


def build_aggregate_report(
    *,
    eval_root: Path,
    seqs: list[str],
    prediction: str,
    dataset: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from script.eval_metrics.aggregate import build_report

    return build_report(
        argparse.Namespace(
            eval_root=eval_root,
            seq=seqs,
            kind="model",
            prediction_name=prediction,
            device=args.metric_device,
            mano_assets_root=args.mano_assets_root,
            dataset=dataset,
            fps=args.fps,
            eval_world=args.eval_world,
        )
    )


def metric_summary(values: list[Any]) -> dict[str, Any]:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return {"mean": None, "std": None, "values": values}
    return {
        "mean": statistics.mean(numeric),
        "std": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
        "values": values,
    }


def timing_summary(
    cases: list[MaterializedCase],
    prediction: str,
) -> dict[str, Any]:
    elapsed = []
    per_frame = []
    for case in cases:
        meta = load_json(
            case.data_dir.parent
            / prediction
            / "ablation_inference_meta.json"
        )
        elapsed.append(meta.get("elapsed_seconds"))
        per_frame.append(meta.get("seconds_per_frame"))
    return {
        "seconds_per_sequence": metric_summary(elapsed),
        "seconds_per_frame": metric_summary(per_frame),
    }


def summarize_reports(
    *,
    raw_reports: list[dict[str, Any]],
    report_paths: list[Path],
    timing: dict[str, Any],
) -> dict[str, Any]:
    if not raw_reports:
        raise ValueError("No raw reports to summarize")
    metric_keys = raw_reports[0]["metric_keys"]
    for report in raw_reports[1:]:
        if report["metric_keys"] != metric_keys:
            raise ValueError("Metric schemas differ across diffusion seeds")
        if report["seqs"] != raw_reports[0]["seqs"]:
            raise ValueError("Sequence lists differ across diffusion seeds")

    aggregate_rows = [report["aggregate"] for report in raw_reports]
    valid_counts = {
        int(row.get("valid_hand_frames", 0) or 0)
        for row in aggregate_rows
    }
    if len(valid_counts) != 1:
        raise ValueError(
            f"valid_hand_frames differs across inference seeds: {valid_counts}"
        )
    return {
        "seqs": raw_reports[0]["seqs"],
        "num_seqs": raw_reports[0]["num_seqs"],
        "valid_hand_frames": next(iter(valid_counts)),
        "eval_fps": raw_reports[0].get("eval_fps"),
        "joint_definition": raw_reports[0].get("joint_definition"),
        "metrics": {
            key: metric_summary([row.get(key) for row in aggregate_rows])
            for key in metric_keys
        },
        "timing": timing,
        "raw_reports": [str(path) for path in report_paths],
    }


def evaluate_metrics(
    args: argparse.Namespace,
    checkpoints: list[CheckpointSpec],
    cases: list[MaterializedCase],
) -> list[dict[str, Any]]:
    reports_root = args.output_root / "reports" / args.tag
    evaluations = []
    for (dataset, split), group in group_cases(cases).items():
        eval_root = args.output_root / dataset / split / args.tag
        seqs = [case.seq for case in group]
        for checkpoint in checkpoints:
            combinations: list[tuple[str, int | None, list[int | None]]] = [
                ("regression", None, [None])
            ]
            combinations.extend(
                ("diffusion", int(steps), list(args.diffusion_seed))
                for steps in args.diffusion_steps
            )
            for method, steps, seeds in combinations:
                base_prediction_names = [
                    prediction_name(
                        checkpoint.label,
                        method,
                        steps=steps,
                        base_seed=base_seed,
                    )
                    for base_seed in seeds
                ]
                per_seed_timings = [
                    timing_summary(group, name)
                    for name in base_prediction_names
                ]
                timing = {
                    "seconds_per_sequence": metric_summary(
                        [
                            row["seconds_per_sequence"]["mean"]
                            for row in per_seed_timings
                        ]
                    ),
                    "seconds_per_frame": metric_summary(
                        [
                            row["seconds_per_frame"]["mean"]
                            for row in per_seed_timings
                        ]
                    ),
                }
                for protocol in EVAL_PROTOCOLS:
                    raw_reports = []
                    report_paths = []
                    for base_seed, base_name in zip(
                        seeds,
                        base_prediction_names,
                        strict=True,
                    ):
                        name = protocol_prediction_name(base_name, protocol)
                        suffix = (
                            "regression"
                            if method == "regression"
                            else f"ddim_{steps}_seed{base_seed}"
                        )
                        report_path = (
                            reports_root
                            / f"{dataset}_{split}__{checkpoint.label}__"
                            f"{suffix}__{protocol}.json"
                        )
                        prediction_paths = [
                            case.data_dir.parent
                            / name
                            / "predict_output.pt"
                            for case in group
                        ]
                        report_is_current = (
                            report_path.is_file()
                            and not args.force_metrics
                            and all(
                                path.is_file()
                                for path in prediction_paths
                            )
                            and report_path.stat().st_mtime_ns
                            >= max(
                                path.stat().st_mtime_ns
                                for path in prediction_paths
                            )
                        )
                        if report_is_current:
                            report = load_json(report_path)
                            print(
                                f"[metrics] reuse {report_path}",
                                flush=True,
                            )
                        else:
                            report = build_aggregate_report(
                                eval_root=eval_root,
                                seqs=seqs,
                                prediction=name,
                                dataset=dataset,
                                args=args,
                            )
                            save_json(report_path, report)
                        raw_reports.append(report)
                        report_paths.append(report_path)

                    summary = summarize_reports(
                        raw_reports=raw_reports,
                        report_paths=report_paths,
                        timing=timing,
                    )
                    summary.update(
                        {
                            "dataset": dataset,
                            "split": split,
                            "checkpoint_label": checkpoint.label,
                            "checkpoint_path": str(checkpoint.path),
                            "method": method,
                            "diffusion_steps": steps,
                            "diffusion_seeds": [
                                int(seed)
                                for seed in seeds
                                if seed is not None
                            ],
                            "protocol": protocol,
                        }
                    )
                    evaluations.append(summary)
    return evaluations


def format_metric(summary: dict[str, Any] | None, digits: int = 2) -> str:
    if not summary or summary.get("mean") is None:
        return "-"
    mean = float(summary["mean"])
    std = summary.get("std")
    if std is not None and float(std) > 0.0:
        return f"{mean:.{digits}f} ± {float(std):.{digits}f}"
    return f"{mean:.{digits}f}"


def evaluation_lookup(
    evaluations: list[dict[str, Any]],
) -> dict[
    tuple[str, str, str, str, int | None, str],
    dict[str, Any],
]:
    return {
        (
            row["dataset"],
            row["split"],
            row["checkpoint_label"],
            row["method"],
            row["diffusion_steps"],
            row["protocol"],
        ): row
        for row in evaluations
    }


def markdown_report(
    payload: dict[str, Any],
    *,
    baseline_label: str,
) -> str:
    evaluations = payload["evaluations"]
    lookup = evaluation_lookup(evaluations)
    checkpoint_labels = [
        row["label"] for row in payload["checkpoints"]
    ]
    dataset_splits = sorted(
        {(row["dataset"], row["split"]) for row in evaluations}
    )
    diffusion_steps = payload["diffusion_steps"]
    lines = [
        f"# {payload['tag']} reconstruction ablation",
        "",
        f"- protocol experiment: `{payload['protocol_exp']}`",
        f"- protocol hash: `{payload['protocol_hash']}`",
        f"- diffusion steps: `{diffusion_steps}`",
        f"- diffusion base seeds: `{payload['diffusion_seeds']}`",
        "- DDIM-1 is one-step diffusion from noise; it is not direct regression.",
        (
            "- Detected uses detector-valid frames; Missed-only and All "
            "use GT bbox only to recover camera translation on detector misses."
        ),
        "- Camera geometry is mm, Cam RTE is %, acceleration is m/s², PA-AUC is unitless.",
        "",
        "## Checkpoints",
        "",
        "| label | global step | epoch | path |",
        "|---|---:|---:|---|",
    ]
    for row in payload["checkpoints"]:
        lines.append(
            f"| {row['label']} | {row.get('global_step', '-')} | "
            f"{row.get('epoch', '-')} | `{row['checkpoint']['path']}` |"
        )
    coverage = payload.get("coverage", {})
    lines.extend(
        [
            "",
            "## Coverage",
            "",
            f"- GT-evaluable hand-frames: `{coverage.get('gt_evaluable_hand_frames', '-')}`",
            f"- detected hand-frames: `{coverage.get('detected_hand_frames', '-')}`",
            f"- missed hand-frames: `{coverage.get('missed_hand_frames', '-')}`",
            (
                "- detector coverage: `"
                + (
                    f"{100.0 * float(coverage['detector_coverage']):.2f}%"
                    if coverage.get("detector_coverage") is not None
                    else "-"
                )
                + "`"
            ),
        ]
    )

    for dataset, split in dataset_splits:
        lines.extend(["", f"## {dataset}/{split}"])
        protocol_titles = {
            "detected": "Detected",
            "missed_only_oraclebbox": "Missed-only (OracleBBox)",
            "all_gt_oraclebbox": "All GT-evaluable (OracleBBox on misses)",
        }
        for protocol in EVAL_PROTOCOLS:
            lines.extend(
                [
                    "",
                    f"### {protocol_titles[protocol]}: absolute MPJPE matrix",
                    "",
                    "| training | regression | "
                    + " | ".join(
                        f"DDIM-{step}" for step in diffusion_steps
                    )
                    + " |",
                    "|---|---:|" + "---:|" * len(diffusion_steps),
                ]
            )
            for label in checkpoint_labels:
                regression = lookup.get(
                    (
                        dataset,
                        split,
                        label,
                        "regression",
                        None,
                        protocol,
                    )
                )
                cells = [
                    format_metric(
                        regression.get("metrics", {}).get("mpjpe_abs_mm")
                        if regression
                        else None
                    )
                ]
                for step in diffusion_steps:
                    row = lookup.get(
                        (
                            dataset,
                            split,
                            label,
                            "diffusion",
                            int(step),
                            protocol,
                        )
                    )
                    cells.append(
                        format_metric(
                            row.get("metrics", {}).get("mpjpe_abs_mm")
                            if row
                            else None
                        )
                    )
                lines.append(
                    f"| {label} | " + " | ".join(cells) + " |"
                )

        headers = " | ".join(label for label, _ in SUMMARY_METRICS)
        lines.extend(
            [
                "",
                "### Full metrics",
                "",
                f"| protocol | training | inference | valid | {headers} | "
                "Δ abs vs baseline | sec/seq |",
                "|---|---|---|---:|"
                + "---:|" * len(SUMMARY_METRICS)
                + "---:|---:|",
            ]
        )
        dataset_rows = [
            row
            for row in evaluations
            if row["dataset"] == dataset and row["split"] == split
        ]
        method_order = {"regression": 0, "diffusion": 1}
        dataset_rows.sort(
            key=lambda row: (
                EVAL_PROTOCOLS.index(row["protocol"]),
                checkpoint_labels.index(row["checkpoint_label"]),
                method_order[row["method"]],
                row["diffusion_steps"] or 0,
            )
        )
        for row in dataset_rows:
            inference = (
                "regression"
                if row["method"] == "regression"
                else f"DDIM-{row['diffusion_steps']}"
            )
            metric_cells = [
                format_metric(row["metrics"].get(key))
                for _, key in SUMMARY_METRICS
            ]
            baseline = lookup.get(
                (
                    dataset,
                    split,
                    baseline_label,
                    "regression",
                    None,
                    row["protocol"],
                )
            )
            baseline_abs = (
                baseline.get("metrics", {})
                .get("mpjpe_abs_mm", {})
                .get("mean")
                if baseline
                else None
            )
            current_abs = (
                row["metrics"].get("mpjpe_abs_mm", {}).get("mean")
            )
            delta = (
                float(current_abs) - float(baseline_abs)
                if current_abs is not None and baseline_abs is not None
                else None
            )
            delta_text = f"{delta:.2f}" if delta is not None else "-"
            seconds = format_metric(
                row["timing"].get("seconds_per_sequence"),
                digits=3,
            )
            lines.append(
                f"| {protocol_titles[row['protocol']]} | "
                f"{row['checkpoint_label']} | {inference} | "
                f"{row['valid_hand_frames']} | "
                + " | ".join(metric_cells)
                + f" | {delta_text} | {seconds} |"
            )

        seqs = next(
            (
                row["seqs"]
                for row in dataset_rows
                if row.get("seqs")
            ),
            [],
        )
        lines.extend(
            [
                "",
                f"- sequences ({len(seqs)}): `"
                + ",".join(str(seq) for seq in seqs)
                + "`",
            ]
        )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- summary JSON: `{payload['summary_json']}`",
            f"- run manifest: `{payload['manifest_json']}`",
            "",
        ]
    )
    return "\n".join(lines)


def build_requested_cases(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    requested = [parse_case(value) for value in args.case]
    for path in args.cases_file:
        requested.extend(load_cases_file(path.expanduser().resolve()))
    seen = set()
    unique = []
    for case in requested:
        if case not in seen:
            seen.add(case)
            unique.append(case)
    return unique


def parse_args() -> argparse.Namespace:
    from script.eval_metrics.direct_regression import (
        DEFAULT_DINOV2_CKPT_PATH,
        DEFAULT_DINOV2_REPO_PATH,
        DEFAULT_HF_CACHE_DIR,
        DEFAULT_T5_SNAPSHOT_PATH,
    )

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate matched reconstruction regression and DDIM step sweeps "
            "for multiple training-ablation checkpoints."
        )
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="LABEL=PATH; repeat for mixed/regression-only/diffusion-only.",
    )
    parser.add_argument("--protocol-exp", required=True)
    parser.add_argument(
        "--protocol-resolved-config",
        type=Path,
        help=(
            "Load the validation protocol from this saved resolved_config.yaml "
            "instead of recomposing it from the current working tree."
        ),
    )
    parser.add_argument("--config-name", default="config")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument(
        "--cases-file",
        type=Path,
        action="append",
        default=[],
    )
    parser.add_argument("--all-val", action="store_true")
    parser.add_argument("--num-seqs", type=int)
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Restrict selection to this validation dataset; repeat as needed.",
    )
    parser.add_argument("--sequence-seed", type=int, default=20260626)
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        nargs="+",
        default=list(DEFAULT_DIFFUSION_STEPS),
    )
    parser.add_argument(
        "--skip-diffusion",
        action="store_true",
        help="Run only deterministic regression inference.",
    )
    parser.add_argument(
        "--diffusion-seed",
        type=int,
        action="append",
        default=None,
    )
    parser.add_argument("--baseline-label", default="mixed")
    parser.add_argument(
        "--disable-mano0-label",
        action="append",
        default=[],
        help=(
            "Checkpoint label whose denoiser should ignore MANO0 tokens at "
            "inference; repeat as needed."
        ),
    )
    parser.add_argument("--tag", default="reconstruction_ablation")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    parser.add_argument("--metric-device", default="cpu")
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument("--fps", type=float)
    parser.add_argument("--eval-world", action="store_true")
    parser.add_argument("--allow-step-mismatch", action="store_true")
    parser.add_argument("--allow-config-mismatch", action="store_true")
    parser.add_argument("--force-materialize", action="store_true")
    parser.add_argument(
        "--allow-protocol-mismatch",
        action="store_true",
        help=(
            "Reuse an existing canonical sample when only its protocol hash "
            "differs. Intended for metric-only backfills after unrelated "
            "config changes."
        ),
    )
    parser.add_argument("--force-inference", action="store_true")
    parser.add_argument("--force-metrics", action="store_true")
    parser.add_argument(
        "--scene-local-repo-path",
        type=str,
        default=str(DEFAULT_DINOV2_REPO_PATH),
    )
    parser.add_argument(
        "--scene-local-checkpoint-path",
        type=str,
        default=str(DEFAULT_DINOV2_CKPT_PATH),
    )
    parser.add_argument(
        "--text-local-pretrained-path",
        type=str,
        default=str(DEFAULT_T5_SNAPSHOT_PATH),
    )
    parser.add_argument(
        "--text-cache-dir",
        type=str,
        default=str(DEFAULT_HF_CACHE_DIR),
    )
    parser.add_argument(
        "--text-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    if args.protocol_resolved_config is not None:
        args.protocol_resolved_config = (
            args.protocol_resolved_config.expanduser().resolve()
        )
        if not args.protocol_resolved_config.is_file():
            raise FileNotFoundError(args.protocol_resolved_config)
    args.tag = slugify(args.tag)
    args.diffusion_steps = (
        []
        if args.skip_diffusion
        else sorted({int(value) for value in args.diffusion_steps})
    )
    if not args.skip_diffusion and (
        not args.diffusion_steps or min(args.diffusion_steps) <= 0
    ):
        raise ValueError("--diffusion-steps must contain positive integers")
    args.diffusion_seed = (
        list(dict.fromkeys(args.diffusion_seed))
        if args.diffusion_seed
        else [DEFAULT_DIFFUSION_SEED]
    )

    checkpoints = [parse_checkpoint(value) for value in args.checkpoint]
    labels = [spec.label for spec in checkpoints]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Checkpoint labels must be unique: {labels}")
    if args.baseline_label not in labels:
        raise ValueError(
            f"--baseline-label {args.baseline_label!r} is not in {labels}"
        )
    unknown_disabled_labels = sorted(set(args.disable_mano0_label) - set(labels))
    if unknown_disabled_labels:
        raise ValueError(
            "--disable-mano0-label values must name provided checkpoints, got "
            f"{unknown_disabled_labels}"
        )

    checkpoint_rows = [checkpoint_metadata(spec) for spec in checkpoints]
    validate_checkpoint_steps(
        checkpoint_rows,
        allow_mismatch=args.allow_step_mismatch,
    )
    validate_checkpoint_configs(
        checkpoint_rows,
        allow_mismatch=args.allow_config_mismatch,
    )

    protocol_cfg = compose_protocol_config(args)
    protocol_payload = resolved_config_payload(protocol_cfg)
    protocol_hash = json_hash(protocol_payload)
    candidates = build_candidate_cases(protocol_cfg)
    selected = select_candidate_cases(
        candidates,
        build_requested_cases(args),
        all_val=args.all_val,
        num_seqs=args.num_seqs,
        sequence_seed=args.sequence_seed,
        datasets=set(args.dataset),
    )
    cases = materialize_cases(
        selected,
        output_root=args.output_root,
        tag=args.tag,
        protocol_hash=protocol_hash,
        force=args.force_materialize,
        allow_protocol_mismatch=args.allow_protocol_mismatch,
    )

    manifest_path = (
        args.output_root / "reports" / args.tag / "manifest.json"
    )
    manifest = {
        "status": "running",
        "tag": args.tag,
        "protocol_exp": args.protocol_exp,
        "protocol_resolved_config": (
            file_signature(args.protocol_resolved_config)
            if args.protocol_resolved_config is not None
            else None
        ),
        "protocol_hash": protocol_hash,
        "checkpoints": checkpoint_rows,
        "diffusion_steps": args.diffusion_steps,
        "diffusion_seeds": args.diffusion_seed,
        "eval_protocols": list(EVAL_PROTOCOLS),
        "disable_mano0_labels": sorted(set(args.disable_mano0_label)),
        "sequence_seed": args.sequence_seed,
        "cases": [
            {
                **asdict(case),
                "source_file": str(case.source_file),
                "data_dir": str(case.data_dir),
            }
            for case in cases
        ],
    }
    save_json(manifest_path, manifest)

    run_inference_matrix(args, checkpoints, cases)
    build_protocol_metric_inputs(args, checkpoints, cases)
    evaluations = evaluate_metrics(args, checkpoints, cases)
    reports_root = args.output_root / "reports" / args.tag
    summary_json = reports_root / "summary.json"
    summary_md = reports_root / "summary.md"
    summary_payload = {
        "tag": args.tag,
        "protocol_exp": args.protocol_exp,
        "protocol_resolved_config": (
            file_signature(args.protocol_resolved_config)
            if args.protocol_resolved_config is not None
            else None
        ),
        "protocol_hash": protocol_hash,
        "checkpoints": checkpoint_rows,
        "diffusion_steps": args.diffusion_steps,
        "diffusion_seeds": args.diffusion_seed,
        "eval_protocols": list(EVAL_PROTOCOLS),
        "disable_mano0_labels": sorted(set(args.disable_mano0_label)),
        "coverage": coverage_summary(cases),
        "evaluations": evaluations,
        "summary_json": str(summary_json),
        "manifest_json": str(manifest_path),
    }
    save_json(summary_json, summary_payload)
    summary_md.parent.mkdir(parents=True, exist_ok=True)
    summary_md.write_text(
        markdown_report(
            summary_payload,
            baseline_label=args.baseline_label,
        ),
        encoding="utf-8",
    )
    manifest["status"] = "complete"
    manifest["summary_json"] = str(summary_json)
    manifest["summary_md"] = str(summary_md)
    save_json(manifest_path, manifest)
    print(f"[report] JSON: {summary_json}", flush=True)
    print(f"[report] Markdown: {summary_md}", flush=True)


if __name__ == "__main__":
    main()
