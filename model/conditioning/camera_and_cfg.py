"""Camera relative-C0 transforms, camera-condition noise augmentation, and CFG state sampling."""
import hashlib
import math
import re

import torch

from model.utils.rotation_conversions import matrix_to_rotation_6d

HAND_21_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
TARGET_XY_PATTERN = re.compile(
    r"<\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*>"
)

GENERATION_CFG_STATE_TEXT_SCENE = 0
GENERATION_CFG_STATE_TEXT_WRIST_SCENE = 1
GENERATION_CFG_STATE_SCENE_ONLY = 2
GENERATION_CFG_STATE_INELIGIBLE = -1


def sample_generation_cfg_state_ids(eligible_mask, cfg, random_values=None):
    """Sample mutually exclusive generation-condition states.

    State probabilities are defined only over eligible generation samples.
    Ineligible samples receive ``GENERATION_CFG_STATE_INELIGIBLE`` so the
    caller can preserve the legacy reconstruction masking path exactly.
    """
    if eligible_mask.ndim != 1:
        raise ValueError(
            "generation CFG eligible_mask must be one-dimensional, got "
            f"{tuple(eligible_mask.shape)}"
        )
    eligible_mask = eligible_mask.to(dtype=torch.bool)
    probabilities = {
        "text_scene": float(cfg.get("text_scene", 0.0)),
        "text_wrist_scene": float(cfg.get("text_wrist_scene", 0.0)),
        "scene_only": float(cfg.get("scene_only", 0.0)),
    }
    if any(not math.isfinite(value) or value < 0.0 for value in probabilities.values()):
        raise ValueError(
            "generation CFG state probabilities must be finite and non-negative"
        )
    probability_sum = sum(probabilities.values())
    if not math.isclose(probability_sum, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            "generation CFG state probabilities must sum to 1, got "
            f"{probability_sum}"
        )

    if random_values is None:
        random_values = torch.rand(
            eligible_mask.shape[0], device=eligible_mask.device
        )
    else:
        random_values = random_values.to(device=eligible_mask.device)
        if tuple(random_values.shape) != tuple(eligible_mask.shape):
            raise ValueError(
                "generation CFG random_values must match eligible_mask shape, "
                f"got {tuple(random_values.shape)} and {tuple(eligible_mask.shape)}"
            )
    if bool(((random_values < 0.0) | (random_values >= 1.0)).any()):
        raise ValueError("generation CFG random_values must be in [0, 1)")

    state_ids = torch.full(
        eligible_mask.shape,
        GENERATION_CFG_STATE_INELIGIBLE,
        dtype=torch.long,
        device=eligible_mask.device,
    )
    text_scene_end = probabilities["text_scene"]
    text_wrist_scene_end = text_scene_end + probabilities["text_wrist_scene"]
    state_ids[
        eligible_mask & (random_values < text_scene_end)
    ] = GENERATION_CFG_STATE_TEXT_SCENE
    state_ids[
        eligible_mask
        & (random_values >= text_scene_end)
        & (random_values < text_wrist_scene_end)
    ] = GENERATION_CFG_STATE_TEXT_WRIST_SCENE
    state_ids[
        eligible_mask & (random_values >= text_wrist_scene_end)
    ] = GENERATION_CFG_STATE_SCENE_ONLY
    return state_ids


def build_cfg_uncond_exists(
    f_condition_exists,
    *,
    consistent_features=False,
    preserve=(),
):
    """Build frame-condition existence flags for the CFG uncond branch."""
    result = {
        key: torch.zeros_like(value)
        for key, value in f_condition_exists.items()
    }
    if not consistent_features:
        return result

    preserve = {str(key) for key in preserve}
    unknown = preserve - set(f_condition_exists)
    if unknown:
        raise ValueError(
            "cfg_preserve_in_uncond contains unknown frame conditions: "
            f"{sorted(unknown)}"
        )
    for key in preserve:
        result[key] = f_condition_exists[key].clone()
    return result


def camera_relative_c0_condition(T_w2c_raw, *, force_fp32=True, return_det=False):
    """Return per-frame Ci-to-C0 rotation-6D, translation, and validity."""
    if not force_fp32:
        return _camera_relative_c0_condition_impl(T_w2c_raw, return_det=return_det)
    # Lightning autocasts the entire training step. Casting inputs to float
    # alone does not protect matmul/einsum from BF16 rounding of camera poses.
    with torch.autocast(device_type=T_w2c_raw.device.type, enabled=False):
        return _camera_relative_c0_condition_impl(T_w2c_raw.float(), return_det=return_det)


def _camera_relative_c0_condition_impl(T_w2c_raw, *, return_det=False):
    if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
        raise ValueError(
            "Expected T_w2c_raw shape (B,L,4,4), got "
            f"{tuple(T_w2c_raw.shape)}"
        )
    T = T_w2c_raw.float()
    finite = torch.isfinite(T).all(dim=(-1, -2))
    R = torch.nan_to_num(T[..., :3, :3], nan=0.0, posinf=0.0, neginf=0.0)
    t = torch.nan_to_num(T[..., :3, 3], nan=0.0, posinf=0.0, neginf=0.0)
    det = torch.linalg.det(R)
    valid = finite & torch.isfinite(det) & (det.abs() > 1e-6)
    valid = valid & valid[:, :1]

    eye = torch.eye(3, dtype=R.dtype, device=R.device).view(1, 1, 3, 3)
    safe_R = torch.where(valid[..., None, None], R, eye)
    safe_t = torch.where(valid[..., None], t, torch.zeros_like(t))
    R_c0_from_ci = safe_R[:, :1] @ safe_R.transpose(-1, -2)
    t_c0_from_ci = safe_t[:, :1] - torch.einsum(
        "blij,blj->bli",
        R_c0_from_ci,
        safe_t,
    )
    rotation_6d = matrix_to_rotation_6d(R_c0_from_ci)
    rotation_6d = torch.where(
        valid[..., None],
        rotation_6d,
        matrix_to_rotation_6d(eye).expand_as(rotation_6d),
    )
    translation = torch.where(
        valid[..., None],
        t_c0_from_ci,
        torch.zeros_like(t_c0_from_ci),
    )
    if return_det:
        return rotation_6d, translation, valid, det
    return rotation_6d, translation, valid


def _camera_condition_noise_seed(batch, base_seed):
    """Make eval-only camera noise repeatable for one reconstruction sample."""
    meta = batch.get("meta")
    if isinstance(meta, (list, tuple)) and meta:
        meta = meta[0]
    if isinstance(meta, dict):
        identity = meta.get("sequence_id") or meta.get("join_key")
    else:
        identity = None
    if identity is None:
        identity = "camera-condition"
    digest = hashlib.sha256(str(identity).encode("utf-8")).digest()
    sample_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return (int(base_seed) + sample_seed) % (2**63 - 1)


def add_camera_condition_noise(batch, rotation_6d_std, translation_std, seed):
    """Add Gaussian noise before the learned camera-condition embedders."""
    rotation_6d_std = float(rotation_6d_std)
    translation_std = float(translation_std)
    if rotation_6d_std < 0.0 or translation_std < 0.0:
        raise ValueError(
            "camera-condition noise standard deviations must be non-negative"
        )
    if rotation_6d_std == 0.0 and translation_std == 0.0:
        return
    if "f_cam_angvel" not in batch or "f_cam_tvel" not in batch:
        raise KeyError("Camera-condition noise requires f_cam_angvel and f_cam_tvel")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(_camera_condition_noise_seed(batch, seed))
    rotation_noise = torch.randn(
        batch["f_cam_angvel"].shape,
        generator=generator,
        dtype=torch.float32,
    ).to(device=batch["f_cam_angvel"].device, dtype=batch["f_cam_angvel"].dtype)
    translation_noise = torch.randn(
        batch["f_cam_tvel"].shape,
        generator=generator,
        dtype=torch.float32,
    ).to(device=batch["f_cam_tvel"].device, dtype=batch["f_cam_tvel"].dtype)
    batch["f_cam_angvel"] = batch["f_cam_angvel"] + rotation_6d_std * rotation_noise
    batch["f_cam_tvel"] = batch["f_cam_tvel"] + translation_std * translation_noise


def maybe_augment_camera_condition_noise(batch, cfg, training):
    """Apply one cached, per-sample camera-noise draw during training.

    Each sequence first receives a Bernoulli add-noise decision. Noisy samples
    then draw one continuous severity shared by rotation and translation. The
    resulting frame-wise Gaussian perturbations are cached on the batch so
    regression and diffusion reuse the same corrupted camera condition.
    """
    if not training or not cfg or not bool(cfg.get("enabled", False)):
        return False
    if "f_cam_angvel" not in batch or "f_cam_tvel" not in batch:
        raise KeyError(
            "Camera-condition noise augmentation requires f_cam_angvel and "
            "f_cam_tvel"
        )

    probability = float(cfg.get("probability", 0.0))
    if probability < 0.0 or probability > 1.0:
        raise ValueError("camera noise probability must be in [0, 1]")

    rotation_range = tuple(float(value) for value in cfg.get(
        "rotation_6d_std_range", ()
    ))
    translation_range = tuple(float(value) for value in cfg.get(
        "translation_std_m_range", ()
    ))
    if len(rotation_range) != 2 or len(translation_range) != 2:
        raise ValueError(
            "camera noise std ranges must each contain [minimum, maximum]"
        )
    for name, bounds in (
        ("rotation_6d_std_range", rotation_range),
        ("translation_std_m_range", translation_range),
    ):
        if bounds[0] < 0.0 or bounds[1] < bounds[0]:
            raise ValueError(
                f"{name} must have 0 <= minimum <= maximum, got {bounds}"
            )

    distribution = str(cfg.get("severity_distribution", "uniform")).lower()
    if distribution not in {"uniform", "log_uniform"}:
        raise ValueError(
            "camera noise severity_distribution must be uniform or log_uniform"
        )
    if distribution == "log_uniform" and (
        rotation_range[0] <= 0.0 or translation_range[0] <= 0.0
    ):
        raise ValueError("log_uniform camera noise requires positive minima")

    rotation = batch["f_cam_angvel"]
    translation = batch["f_cam_tvel"]
    batch_size = int(rotation.shape[0])
    if translation.shape[0] != batch_size:
        raise ValueError("Camera rotation and translation batch sizes differ")

    cache_key = "_camera_condition_training_noise"
    cached = batch.get(cache_key)
    if cached is None:
        applied = torch.rand(batch_size, device=rotation.device) < probability
        severity = torch.rand(batch_size, device=rotation.device)

        def sample_std(bounds, *, device, dtype):
            severity_on_device = severity.to(device=device, dtype=torch.float32)
            if distribution == "log_uniform":
                log_min = math.log(bounds[0])
                log_max = math.log(bounds[1])
                sampled = torch.exp(
                    log_min + severity_on_device * (log_max - log_min)
                )
            else:
                sampled = bounds[0] + severity_on_device * (
                    bounds[1] - bounds[0]
                )
            return sampled.to(dtype=dtype)

        rotation_std_tensor = sample_std(
            rotation_range,
            device=rotation.device,
            dtype=rotation.dtype,
        ) * applied.to(dtype=rotation.dtype)
        translation_std_tensor = sample_std(
            translation_range,
            device=translation.device,
            dtype=translation.dtype,
        ) * applied.to(device=translation.device, dtype=translation.dtype)

        rotation_view = (batch_size,) + (1,) * (rotation.ndim - 1)
        translation_view = (batch_size,) + (1,) * (translation.ndim - 1)
        cached = {
            "rotation": torch.randn_like(rotation)
            * rotation_std_tensor.view(rotation_view),
            "translation": torch.randn_like(translation)
            * translation_std_tensor.view(translation_view),
            "applied": applied,
            "severity": severity,
            "rotation_std": rotation_std_tensor,
            "translation_std": translation_std_tensor,
        }
        batch[cache_key] = cached
    elif (
        tuple(cached["rotation"].shape) != tuple(rotation.shape)
        or tuple(cached["translation"].shape) != tuple(translation.shape)
    ):
        raise ValueError(
            "Cached camera-condition training noise does not match the current "
            "camera-condition tensor shapes"
        )

    batch["f_cam_angvel"] = rotation + cached["rotation"].to(
        device=rotation.device,
        dtype=rotation.dtype,
    )
    batch["f_cam_tvel"] = translation + cached["translation"].to(
        device=translation.device,
        dtype=translation.dtype,
    )
    batch["camera_condition_noise_applied"] = cached["applied"]
    batch["camera_condition_noise_severity"] = cached["severity"]
    batch["camera_condition_noise_rotation_6d_std"] = cached["rotation_std"]
    batch["camera_condition_noise_translation_std_m"] = cached["translation_std"]
    return True


def combine_image_bbox_masks(has_img_mask, has_bbx_mask, B, L):
    """Return the per-hand availability mask for bbox-derived conditions."""
    has_img_mask = has_img_mask.to(dtype=torch.bool)
    has_bbx_mask = has_bbx_mask.to(device=has_img_mask.device, dtype=torch.bool)
    if has_img_mask.ndim == 2:
        has_img_mask = has_img_mask[:, :, None]
    if has_bbx_mask.ndim == 2:
        has_bbx_mask = has_bbx_mask[:, :, None].expand(B, L, 2)
    if has_bbx_mask.shape != (B, L, 2):
        raise ValueError(
            "Expected has_bbx_mask shape (B,L) or (B,L,2), "
            f"got {tuple(has_bbx_mask.shape)}"
        )
    return has_img_mask & has_bbx_mask


def should_prepare_scene_tokens(scene_encoder, batch):
    """Preserve legacy scene conditioning unless the encoder is disabled."""
    has_scene_inputs = (
        ("scene_first_img" in batch and "scene_xyzmap" in batch)
        or ("first_img" in batch and "xyzmap" in batch)
    )
    return (
        scene_encoder is not None
        and bool(getattr(scene_encoder, "load_dinov2", True))
        and has_scene_inputs
    )
