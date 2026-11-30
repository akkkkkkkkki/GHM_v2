from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch


PRED_CAM_MODES = {"stats_affine", "direct"}
PRED_CAM_METADATA_VERSION = 1


def find_pred_cam_owner(model):
    """Return the module that owns the active pred_cam head and configuration."""
    if hasattr(model, "pred_cam_parameterization"):
        return model

    pipeline = getattr(model, "pipeline", None)
    diffusion = getattr(pipeline, "diffusion", None)
    denoiser = getattr(diffusion, "denoiser", None)
    if denoiser is not None and hasattr(denoiser, "pred_cam_parameterization"):
        return denoiser
    return None


def _mode(owner) -> str:
    mode = str(getattr(owner, "pred_cam_parameterization", "stats_affine"))
    if mode not in PRED_CAM_MODES:
        raise RuntimeError(f"Unsupported pred_cam_parameterization: {mode!r}")
    return mode


def _stats_path(owner) -> Path:
    value = getattr(owner, "pred_cam_stats_path", None)
    if value is None:
        raise RuntimeError(
            "stats_affine pred_cam requires pred_cam_stats_path when saving or "
            "loading a checkpoint; refusing an identity/direct fallback"
        )
    path = Path(str(value)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"pred_cam stats file not found: {path}")
    return path


def _stats_tensors(owner) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(owner, "pred_cam_stat_means"):
        index = owner.pred_cam_stats_index[owner.default_pred_cam_stats_key]
        mean = owner.pred_cam_stat_means[index]
        std = owner.pred_cam_stat_stds[index]
    elif hasattr(owner, "pred_cam_mean") and hasattr(owner, "pred_cam_std"):
        mean = owner.pred_cam_mean
        std = owner.pred_cam_std
    else:
        raise RuntimeError("stats_affine pred_cam owner does not expose loaded stats")
    return mean.detach().cpu().float(), std.detach().cpu().float()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pred_cam_metadata(model) -> dict[str, Any] | None:
    owner = find_pred_cam_owner(model)
    if owner is None:
        return None

    mode = _mode(owner)
    metadata: dict[str, Any] = {
        "version": PRED_CAM_METADATA_VERSION,
        "parameterization": mode,
    }
    if mode == "direct":
        metadata["direct_init_s"] = float(
            getattr(owner, "pred_cam_direct_init_s", 10.0)
        )
        return metadata

    path = _stats_path(owner)
    mean, std = _stats_tensors(owner)
    metadata.update(
        {
            "stats_path": str(path),
            "stats_key": str(getattr(owner, "pred_cam_stats_key", "global")),
            "stats_sha256": _sha256(path),
            "stats_mean": mean.tolist(),
            "stats_std": std.tolist(),
        }
    )
    return metadata


def checkpoint_pred_cam_metadata(checkpoint) -> dict[str, Any] | None:
    if not isinstance(checkpoint, dict):
        return None
    genhand_meta = checkpoint.get("genhand_meta")
    if not isinstance(genhand_meta, dict):
        return None
    pred_cam_meta = genhand_meta.get("pred_cam")
    return pred_cam_meta if isinstance(pred_cam_meta, dict) else None


def _legacy_resolved_stats(
    checkpoint_path: str | Path | None,
) -> tuple[Path, str] | None:
    if checkpoint_path is None:
        return None
    checkpoint_path = Path(checkpoint_path).expanduser()
    candidates = [checkpoint_path.parent, *checkpoint_path.parents]
    resolved_path = next(
        (
            directory / "resolved_config.yaml"
            for directory in candidates[:6]
            if (directory / "resolved_config.yaml").is_file()
        ),
        None,
    )
    if resolved_path is None:
        return None

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(resolved_path)
    sections = (
        "model.baseline_cfg",
        "baseline_cfg",
        "model.pipeline.model_cfg.denoiser",
    )
    for section in sections:
        stats_path = OmegaConf.select(cfg, f"{section}.pred_cam_stats_path")
        if stats_path is None:
            continue
        stats_key = OmegaConf.select(
            cfg, f"{section}.pred_cam_stats_key", default="global"
        )
        path = Path(str(stats_path)).expanduser()
        if not path.is_absolute():
            path = (resolved_path.parent / path).resolve()
        return path, str(stats_key)
    return None


def validate_pred_cam_checkpoint(
    model,
    checkpoint,
    checkpoint_path: str | Path | None = None,
) -> None:
    """Reject incompatible modes; missing metadata is always legacy stats mode."""
    owner = find_pred_cam_owner(model)
    if owner is None:
        return

    configured_mode = _mode(owner)
    saved = checkpoint_pred_cam_metadata(checkpoint)
    saved_mode = (
        str(saved.get("parameterization", "stats_affine"))
        if saved is not None
        else "stats_affine"
    )
    if saved_mode not in PRED_CAM_MODES:
        raise RuntimeError(
            f"Checkpoint has unsupported pred_cam parameterization {saved_mode!r}"
        )
    if configured_mode != saved_mode:
        legacy = " (legacy checkpoint without pred_cam metadata)" if saved is None else ""
        raise RuntimeError(
            "pred_cam parameterization mismatch: checkpoint="
            f"{saved_mode!r}{legacy}, config={configured_mode!r}. "
            "Old stats checkpoints cannot be loaded as direct."
        )

    if configured_mode == "direct":
        return

    current_path = _stats_path(owner)
    current_hash = _sha256(current_path)
    current_key = str(getattr(owner, "pred_cam_stats_key", "global"))
    if saved is None:
        # Legacy checkpoints predate metadata. Their resolved config is the source
        # of truth, but the configured stats must exist; never substitute identity.
        if checkpoint_path is None:
            checkpoint_path = getattr(model, "_pred_cam_checkpoint_path", None)
        resolved_stats = _legacy_resolved_stats(checkpoint_path)
        if resolved_stats is None:
            raise RuntimeError(
                "Legacy stats checkpoint has no discoverable resolved_config.yaml; "
                "cannot prove which pred_cam stats belong to it"
            )
        expected_path, expected_key = resolved_stats
        if not expected_path.is_file():
            raise FileNotFoundError(
                f"Legacy checkpoint pred_cam stats file not found: {expected_path}"
            )
        if current_key != expected_key or current_hash != _sha256(expected_path):
            raise RuntimeError(
                "Legacy checkpoint must use the pred_cam stats recorded in its "
                f"resolved config (path={expected_path}, key={expected_key!r})"
            )
        return

    saved_key = str(saved.get("stats_key", ""))
    saved_hash = str(saved.get("stats_sha256", ""))
    if not saved_key or not saved_hash:
        raise RuntimeError(
            "stats_affine checkpoint metadata is incomplete; stats_key and "
            "stats_sha256 are required"
        )
    if current_key != saved_key:
        raise RuntimeError(
            "pred_cam stats key mismatch: "
            f"checkpoint={saved_key!r}, config={current_key!r}"
        )
    if current_hash != saved_hash:
        raise RuntimeError(
            "pred_cam stats file mismatch: the configured file does not match "
            f"the checkpoint SHA256 (configured path: {current_path})"
        )

    current_mean, current_std = _stats_tensors(owner)
    saved_mean = torch.as_tensor(saved.get("stats_mean"), dtype=torch.float32)
    saved_std = torch.as_tensor(saved.get("stats_std"), dtype=torch.float32)
    if (
        saved_mean.shape != current_mean.shape
        or saved_std.shape != current_std.shape
        or not torch.equal(saved_mean, current_mean)
        or not torch.equal(saved_std, current_std)
    ):
        raise RuntimeError(
            "pred_cam stats tensors differ from the values recorded in the checkpoint"
        )


def direct_pred_cam_output_biases(model) -> list[torch.nn.Parameter]:
    owner = find_pred_cam_owner(model)
    if owner is None or _mode(owner) != "direct":
        return []

    head = getattr(owner, "pred_cam_head", None)
    if head is not None:
        if hasattr(head, "fc2") and getattr(head.fc2, "bias", None) is not None:
            return [head.fc2.bias]
        net = getattr(head, "net", None)
        if net is not None:
            for layer in reversed(net):
                if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
                    return [layer.bias]

    net = getattr(getattr(owner, "pred_cam_net", None), "net", None)
    if net is not None:
        for layer in reversed(net):
            if isinstance(layer, torch.nn.Linear) and layer.bias is not None:
                return [layer.bias]
    raise RuntimeError("Could not locate the direct pred_cam output bias")
