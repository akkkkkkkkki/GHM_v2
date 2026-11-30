"""Sequence-consistent horizontal mirroring for cached GENHAND samples.

The cached HaMeR features are already hand-canonicalized: left-hand crops are
mirrored before encoding.  A full-image mirror therefore swaps the cached
left/right feature slots; it does not reverse the 1024 feature dimension.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from dataset.runtime.utils import compute_cam_angvel, compute_cam_tvel


_REFLECTION_3 = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
_HAND_SEQUENCE_KEYS = (
    "f_imgseq",
    "bbx_xys",
    "bbx_tight_xys",
    "reference_bbx_xys",
    "kp2d",
    "cond_kp2d",
    "joint_confidence",
    "joints_3d_c",
    "joints_3d_w",
    "wrist",
)
_HAND_MASK_KEYS = (
    "has_f_imgseq_mask",
    "has_bbx_mask",
    "hand_valid_mask",
    "joint_valid_mask",
    "reference_has_bbx_mask",
)
_BBOX_KEYS = ("bbx_xys", "bbx_tight_xys", "reference_bbx_xys")
_POINT3D_KEYS = ("joints_3d_c", "joints_3d_w")


def _swap_hand_slots(value: torch.Tensor, *, key: str) -> torch.Tensor:
    if value.ndim < 2 or int(value.shape[1]) != 2:
        raise ValueError(
            f"Horizontal flip expects {key} hand dimension 1 to have size 2, "
            f"got shape={tuple(value.shape)}"
        )
    return value.index_select(1, torch.tensor([1, 0], device=value.device))


def _reflection_like(value: torch.Tensor) -> torch.Tensor:
    return _REFLECTION_3.to(device=value.device, dtype=value.dtype)


def _reflect_xyz(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-1] != 3:
        raise ValueError(f"Expected xyz last dimension 3, got {tuple(value.shape)}")
    reflected = value.clone()
    reflected[..., 0] = -reflected[..., 0]
    return reflected


def _reflect_axis_angle(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-1] != 3:
        raise ValueError(
            f"Expected axis-angle last dimension 3, got {tuple(value.shape)}"
        )
    original_dtype = value.dtype
    rotations = axis_angle_to_matrix(value.float())
    reflection = _reflection_like(rotations)
    mirrored = reflection @ rotations @ reflection
    return matrix_to_axis_angle(mirrored).to(dtype=original_dtype)


def _reflect_pose_axis_angle(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-1] % 3 != 0:
        raise ValueError(
            "Expected flattened MANO pose dimension divisible by 3, "
            f"got {tuple(value.shape)}"
        )
    original_shape = value.shape
    return _reflect_axis_angle(value.reshape(*original_shape[:-1], -1, 3)).reshape(
        original_shape
    )


def _reflect_transform(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (...,4,4) transform, got {tuple(value.shape)}")
    reflection = torch.eye(4, device=value.device, dtype=value.dtype)
    reflection[0, 0] = -1
    return reflection @ value @ reflection


def _reflect_rotation(value: torch.Tensor) -> torch.Tensor:
    if value.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3) rotation, got {tuple(value.shape)}")
    reflection = _reflection_like(value)
    return reflection @ value @ reflection


def _read_positive_int(value: Any) -> int | None:
    if torch.is_tensor(value) and value.numel() == 1:
        value = value.item()
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _full_image_width(sample: Mapping[str, Any]) -> int:
    for container in (sample, sample.get("meta", {})):
        if not isinstance(container, Mapping):
            continue
        for key in ("image_width", "img_width", "width"):
            width = _read_positive_int(container.get(key))
            if width is not None:
                return width

    first_img = sample.get("first_img")
    if torch.is_tensor(first_img) and first_img.ndim == 3:
        return int(first_img.shape[1])
    imgseq = sample.get("imgseq")
    if torch.is_tensor(imgseq) and imgseq.ndim == 4:
        return int(imgseq.shape[2])
    raise ValueError(
        "Horizontal flip needs image_width metadata, first_img, or imgseq to "
        "mirror full-image 2D coordinates exactly."
    )


def _mirror_intrinsics(value: torch.Tensor, width: int) -> torch.Tensor:
    if value.shape[-2:] != (3, 3):
        raise ValueError(f"Expected (...,3,3) intrinsics, got {tuple(value.shape)}")
    mirrored = value.clone()
    mirrored[..., 0, 1] = -mirrored[..., 0, 1]
    mirrored[..., 0, 2] = (width - 1) - mirrored[..., 0, 2]
    return mirrored


def _mirror_bbox(value: torch.Tensor, width: int) -> torch.Tensor:
    if value.shape[-1] < 3:
        raise ValueError(f"Expected bbox (...,3+), got {tuple(value.shape)}")
    mirrored = value.clone()
    valid = torch.isfinite(value[..., :3]).all(dim=-1) & (value[..., 2] > 0)
    mirrored[..., 0] = torch.where(
        valid,
        value.new_tensor(width - 1) - value[..., 0],
        value[..., 0],
    )
    return mirrored


def _mirror_xy(value: torch.Tensor, width: int) -> torch.Tensor:
    if value.shape[-1] < 2:
        raise ValueError(f"Expected 2D points (...,2+), got {tuple(value.shape)}")
    mirrored = value.clone()
    mirrored[..., 0] = value.new_tensor(width - 1) - value[..., 0]
    return mirrored


def _mirror_image(value: torch.Tensor, *, key: str) -> torch.Tensor:
    if value.ndim not in (3, 4) or value.shape[-1] != 3:
        raise ValueError(f"Expected {key} HWC or THWC RGB tensor, got {tuple(value.shape)}")
    return value.flip(-2).contiguous()


def _swap_side_name(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    lowered = value.lower()
    if lowered == "left":
        return "right"
    if lowered == "right":
        return "left"
    return value


def horizontal_flip_hand_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Mirror one unbatched sample in place and return it.

    The operation is sequence-consistent and is an involution up to the usual
    axis-angle representation ambiguity. Hand slots are ordered [left, right].
    """

    width = _full_image_width(sample)

    for key in _HAND_SEQUENCE_KEYS:
        value = sample.get(key)
        if not torch.is_tensor(value):
            continue
        if key in _BBOX_KEYS:
            value = _mirror_bbox(value, width)
        elif key in {"kp2d", "cond_kp2d"}:
            value = _mirror_xy(value, width)
        elif key in _POINT3D_KEYS:
            value = _reflect_xyz(value)
        elif key == "wrist" and value.shape[-1] == 2:
            raise ValueError(
                "Stored wrist coordinates have ambiguous normalization; "
                "horizontal flip currently supports reconstruction samples "
                "where wrist is absent."
            )
        sample[key] = _swap_hand_slots(value, key=key)

    mask = sample.get("mask")
    if isinstance(mask, dict):
        for key in _HAND_MASK_KEYS:
            value = mask.get(key)
            if torch.is_tensor(value):
                mask[key] = _swap_hand_slots(value, key=f"mask/{key}")

    for mano_key in ("mano_params_c", "mano_params_w"):
        mano = sample.get(mano_key)
        if not isinstance(mano, dict):
            continue
        for param_key in ("pose", "shape", "global_orient", "transl"):
            value = mano.get(param_key)
            if not torch.is_tensor(value):
                continue
            if param_key == "pose":
                value = _reflect_pose_axis_angle(value)
            elif param_key == "global_orient":
                value = _reflect_axis_angle(value)
            elif param_key == "transl":
                value = _reflect_xyz(value)
            mano[param_key] = _swap_hand_slots(
                value,
                key=f"{mano_key}/{param_key}",
            )

    for key in ("T_w2c", "T_w2c_raw"):
        value = sample.get(key)
        if torch.is_tensor(value):
            sample[key] = _reflect_transform(value)
    value = sample.get("R_c2gv")
    if torch.is_tensor(value):
        sample["R_c2gv"] = _reflect_rotation(value)
    value = sample.get("gravity_vec")
    if torch.is_tensor(value):
        sample["gravity_vec"] = _reflect_xyz(value)

    value = sample.get("K_fullimg")
    if torch.is_tensor(value):
        sample["K_fullimg"] = _mirror_intrinsics(value, width)
    value = sample.get("K_depth")
    if torch.is_tensor(value):
        xyzmap = sample.get("xyzmap")
        if not torch.is_tensor(xyzmap) or xyzmap.ndim != 3:
            raise ValueError("K_depth horizontal flip requires an HWC xyzmap")
        sample["K_depth"] = _mirror_intrinsics(value, int(xyzmap.shape[1]))

    value = sample.get("first_img")
    if torch.is_tensor(value):
        sample["first_img"] = _mirror_image(value, key="first_img")
    value = sample.get("imgseq")
    if torch.is_tensor(value):
        sample["imgseq"] = _mirror_image(value, key="imgseq")
    value = sample.get("xyzmap")
    if torch.is_tensor(value):
        mirrored_xyz = value.flip(-2).contiguous()
        sample["xyzmap"] = _reflect_xyz(mirrored_xyz)

    # Camera velocities are derived quantities. Recompute them after changing
    # the camera coordinate convention instead of mirroring their packed 6D
    # representation directly.
    camera = sample.get("T_w2c")
    if torch.is_tensor(camera):
        if int(camera.shape[0]) <= 1:
            sample["cam_angvel"] = camera.new_tensor(
                [[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]],
                dtype=torch.float32,
            )
            sample["cam_tvel"] = torch.zeros(
                1,
                3,
                dtype=torch.float32,
                device=camera.device,
            )
        else:
            sample["cam_angvel"] = compute_cam_angvel(camera[:, :3, :3])
            sample["cam_tvel"] = compute_cam_tvel(camera[:, :3, 3])

    sample["handside"] = _swap_side_name(sample.get("handside"))
    meta = sample.get("meta")
    if isinstance(meta, dict):
        meta["handside"] = _swap_side_name(meta.get("handside"))
        meta["horizontal_flip_applied"] = True
    sample["horizontal_flip_applied"] = True
    return sample


class RandomHorizontalFlipHandSample:
    """Apply full-sample mirroring online without changing dataset length."""

    def __init__(self, config: Mapping[str, Any] | None) -> None:
        config = config or {}
        self.enabled = bool(config.get("enabled", False))
        self.probability = float(config.get("probability", 0.5))
        self.scope = str(config.get("scope", "reconstruction"))
        beta_max_abs = config.get("eligible_beta_max_abs")
        self.eligible_beta_max_abs = (
            None if beta_max_abs is None else float(beta_max_abs)
        )
        self._generator: torch.Generator | None = None
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError(
                "horizontal_flip_augmentation.probability must be in [0,1], "
                f"got {self.probability}"
            )
        if self.scope != "reconstruction":
            raise ValueError(
                "Only horizontal_flip_augmentation.scope=reconstruction is "
                "currently supported. Cached text embeddings cannot be safely "
                "mirrored when captions may encode left/right semantics."
            )
        if (
            self.eligible_beta_max_abs is not None
            and self.eligible_beta_max_abs < 0.0
        ):
            raise ValueError(
                "horizontal_flip_augmentation.eligible_beta_max_abs must be "
                f"non-negative, got {self.eligible_beta_max_abs}"
            )

    def _shape_is_eligible(self, sample: Mapping[str, Any]) -> bool:
        if self.eligible_beta_max_abs is None:
            return True
        mano = sample.get("mano_params_c")
        if not isinstance(mano, Mapping):
            return False
        shape = mano.get("shape")
        if not torch.is_tensor(shape) or shape.ndim != 3 or shape.shape[1:] != (2, 10):
            return False
        mask = sample.get("mask")
        hand_valid = mask.get("hand_valid_mask") if isinstance(mask, Mapping) else None
        if not torch.is_tensor(hand_valid) or hand_valid.shape != shape.shape[:2]:
            return False
        hand_valid = hand_valid.to(device=shape.device, dtype=torch.bool)
        if not bool(hand_valid.any().item()):
            return False
        valid_shape = shape[hand_valid]
        if not bool(torch.isfinite(valid_shape).all().item()):
            return False
        return bool(
            (valid_shape.abs().max() <= self.eligible_beta_max_abs).item()
        )

    def _draw(self) -> float:
        # Keep augmentation RNG separate from the worker-global torch stream.
        # Otherwise enabling flip would also shift later visual-condition and
        # text-option draws, so the A/B pair would differ in more than flip.
        if self._generator is None:
            self._generator = torch.Generator()
            self._generator.manual_seed(torch.initial_seed() ^ 0x48464C4950)
        return float(torch.rand((), generator=self._generator).item())

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        eligible = bool(sample.get("is_reconstruction_source", False))
        eligible = eligible and self._shape_is_eligible(sample)
        apply = bool(
            self.enabled
            and eligible
            and self.probability > 0.0
            and (
                self.probability >= 1.0
                or self._draw() < self.probability
            )
        )
        sample["horizontal_flip_eligible"] = eligible
        sample["horizontal_flip_applied"] = apply
        meta = sample.get("meta")
        if isinstance(meta, dict):
            meta["horizontal_flip_eligible"] = eligible
            meta["horizontal_flip_applied"] = apply
        if not apply:
            return sample
        return horizontal_flip_hand_sample(sample)
