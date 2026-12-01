"""Coordinate, MANO0, KP2D augmentation, span-mask sampling, and target-override policies."""
import math
from omegaconf import DictConfig
import torch

from model.conditioning.camera_and_cfg import HAND_21_PARENTS, TARGET_XY_PATTERN
from model.utils.geo_transform import get_bbx_xys, normalize_kp2d
from model.utils.net_utils import length_to_mask
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d


class ObservationPrepMixin:
    """Observation preprocessing, stochastic span masking, and task-level input policies."""

    @staticmethod
    def _caption_coord_ratio(caption):
        if not isinstance(caption, str):
            return []
        return [
            [float(match.group(1)), float(match.group(2))]
            for match in TARGET_XY_PATTERN.finditer(caption)
        ]

    def _prepare_coordinate_fields(self, batch):
        B = int(batch["B"])
        device = batch["device"]
        if "coord_ratio" not in batch or "has_coord" not in batch:
            captions = batch.get("caption", [""] * B)
            if isinstance(captions, str):
                captions = [captions]
            coord_values = []
            has_coord = []
            coord_states = batch.get("text_option_coord_state")
            if not isinstance(coord_states, (list, tuple)):
                coord_states = [coord_states] * B
            for idx in range(B):
                ratios = self._caption_coord_ratio(
                    captions[idx] if idx < len(captions) else ""
                )
                state = str(coord_states[idx]).strip() if idx < len(coord_states) else ""
                use_coord = bool(ratios) and state != "without_coord"
                coord_values.append(ratios)
                has_coord.append(use_coord)
            max_coords = max((len(ratios) for ratios in coord_values), default=0)
            coord_tensor = torch.zeros(
                B,
                max_coords,
                2,
                dtype=torch.float32,
                device=device,
            )
            coord_mask = torch.zeros(B, max_coords, dtype=torch.bool, device=device)
            for idx, ratios in enumerate(coord_values):
                if not ratios:
                    continue
                values = torch.tensor(ratios, dtype=torch.float32, device=device)
                coord_tensor[idx, : values.shape[0]] = values
                coord_mask[idx, : values.shape[0]] = True
            batch["coord_ratio"] = coord_tensor
            batch["has_coord"] = torch.tensor(
                has_coord,
                dtype=torch.bool,
                device=device,
            )
            batch["coord_mask"] = coord_mask
            return

        if torch.is_tensor(batch["coord_ratio"]):
            batch["coord_ratio"] = batch["coord_ratio"].to(device=device, dtype=torch.float32)
        else:
            batch["coord_ratio"] = torch.as_tensor(
                batch["coord_ratio"],
                dtype=torch.float32,
                device=device,
            )
        if batch["coord_ratio"].dim() == 1:
            batch["coord_ratio"] = batch["coord_ratio"].view(1, 1, -1).expand(B, -1, -1)
        elif batch["coord_ratio"].dim() == 2:
            if batch["coord_ratio"].shape[0] == B:
                batch["coord_ratio"] = batch["coord_ratio"][:, None, :]
            elif B == 1:
                batch["coord_ratio"] = batch["coord_ratio"][None, :, :]
            else:
                raise ValueError(
                    f"Cannot infer coord_ratio batch shape from {tuple(batch['coord_ratio'].shape)} and B={B}"
                )
        elif batch["coord_ratio"].dim() != 3:
            raise ValueError(f"Expected coord_ratio shape (B,N,2), got {tuple(batch['coord_ratio'].shape)}")
        if batch["coord_ratio"].shape[-1] != 2:
            raise ValueError(f"Expected coord_ratio last dim 2, got {tuple(batch['coord_ratio'].shape)}")
        if torch.is_tensor(batch["has_coord"]):
            batch["has_coord"] = batch["has_coord"].to(device=device, dtype=torch.bool)
        else:
            batch["has_coord"] = torch.as_tensor(
                batch["has_coord"],
                dtype=torch.bool,
                device=device,
            )
        if batch["has_coord"].dim() == 0:
            batch["has_coord"] = batch["has_coord"].view(1).expand(B)
        if "coord_mask" in batch and batch["coord_mask"] is not None:
            if torch.is_tensor(batch["coord_mask"]):
                batch["coord_mask"] = batch["coord_mask"].to(device=device, dtype=torch.bool)
            else:
                batch["coord_mask"] = torch.as_tensor(
                    batch["coord_mask"],
                    dtype=torch.bool,
                    device=device,
                )
            if batch["coord_mask"].dim() == 1:
                if batch["coord_mask"].shape[0] == B:
                    batch["coord_mask"] = batch["coord_mask"][:, None]
                elif B == 1:
                    batch["coord_mask"] = batch["coord_mask"][None, :]
                else:
                    raise ValueError(
                        f"Cannot infer coord_mask batch shape from {tuple(batch['coord_mask'].shape)} and B={B}"
                    )
        else:
            coord_count = batch["coord_ratio"].shape[1]
            batch["coord_mask"] = batch["has_coord"][:, None].expand(B, coord_count)
        if batch["coord_mask"].shape[0] != B or batch["coord_mask"].shape[1] != batch["coord_ratio"].shape[1]:
            raise ValueError(
                "coord_mask shape must match coord_ratio first two dims, "
                f"got {tuple(batch['coord_mask'].shape)} vs {tuple(batch['coord_ratio'].shape)}"
            )

    def _prepare_mano0_condition(self, batch):
        B = int(batch["B"])
        device = batch["device"]
        mano_c = batch.get("mano_params_c")
        if not isinstance(mano_c, dict):
            batch["mano0_cond"] = None
            batch["mano0_valid"] = None
            batch["mano0_tokens"] = None
            return

        required = ("pose", "shape", "global_orient", "transl")
        if any(key not in mano_c for key in required):
            batch["mano0_cond"] = None
            batch["mano0_valid"] = None
            batch["mano0_tokens"] = None
            return

        pose0 = mano_c["pose"][:, 0].to(device=device, dtype=torch.float32)
        betas0 = mano_c["shape"][:, 0].to(device=device, dtype=torch.float32)
        global_orient0 = mano_c["global_orient"][:, 0].to(device=device, dtype=torch.float32)
        transl0 = mano_c["transl"][:, 0].to(device=device, dtype=torch.float32)

        if pose0.ndim != 3 or pose0.shape[:2] != (B, 2) or pose0.shape[-1] % 3 != 0:
            raise ValueError(f"Expected mano pose0 shape (B,2,J*3), got {tuple(pose0.shape)}")
        if betas0.shape[:2] != (B, 2) or global_orient0.shape != (B, 2, 3) or transl0.shape != (B, 2, 3):
            raise ValueError(
                "Unexpected mano0 field shapes: "
                f"shape={tuple(betas0.shape)}, "
                f"global_orient={tuple(global_orient0.shape)}, "
                f"transl={tuple(transl0.shape)}"
            )

        num_joints = pose0.shape[-1] // 3
        pose_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(pose0.reshape(B, 2, num_joints, 3))
        ).reshape(B, 2, num_joints * 6)
        global_orient_r6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(global_orient0)
        ).reshape(B, 2, 6)

        batch["mano0_cond"] = torch.cat(
            [pose_r6d, betas0, global_orient_r6d, transl0],
            dim=-1,
        )

        batch["mano0_valid"] = self._infer_mano0_valid(
            batch=batch,
            pose0=pose0,
            betas0=betas0,
            global_orient0=global_orient0,
            transl0=transl0,
        )

        if self.mano0_token_mode != "append_scene":
            batch["mano0_tokens"] = None
            return

        if batch["mano0_cond"].shape[-1] != self.mano0_dim:
            raise ValueError(
                f"Expected mano0_cond last dim {self.mano0_dim}, got {batch['mano0_cond'].shape[-1]}"
            )

        valid_tokens = self.mano0_proj(batch["mano0_cond"].to(dtype=torch.float32))
        empty_tokens = self.mano0_empty_token.expand(B, -1, -1).to(
            device=device,
            dtype=valid_tokens.dtype,
        )
        batch["mano0_tokens"] = torch.where(
            batch["mano0_valid"][:, :, None],
            valid_tokens,
            empty_tokens,
        )

    def _infer_mano0_valid(self, batch, pose0, betas0, global_orient0, transl0):
        B = int(batch["B"])
        L = int(batch["L"])
        device = batch["device"]
        mask_dict = batch.get("mask", {})
        has_mano = mask_dict.get("has_mano")
        if has_mano is None:
            has_mano = torch.ones(B, dtype=torch.bool, device=device)
        else:
            has_mano = self._as_sample_bool_mask(has_mano, B, device, "has_mano")

        hand_valid_mask = mask_dict.get("hand_valid_mask")
        hand0_valid = None
        if hand_valid_mask is not None:
            hand_valid_mask = hand_valid_mask.to(device=device, dtype=torch.bool)
            if hand_valid_mask.ndim != 3 or hand_valid_mask.shape[:2] != (B, L) or hand_valid_mask.shape[2] != 2:
                raise ValueError(f"Expected hand_valid_mask shape (B,L,2), got {tuple(hand_valid_mask.shape)}")
            # MANO conditioning reads this window's t=0, not any later frame.
            hand0_valid = hand_valid_mask[:, 0, :]

        explicit_mask = mask_dict.get("has_mano0_mask")
        if explicit_mask is None:
            explicit_mask = mask_dict.get("mano0_valid_mask")
        if explicit_mask is not None:
            explicit_mask = explicit_mask.to(device=device, dtype=torch.bool)
            if explicit_mask.shape != (B, 2):
                raise ValueError(f"Expected mano0 valid mask shape (B,2), got {tuple(explicit_mask.shape)}")
            mano0_valid = explicit_mask & has_mano[:, None]
            if hand0_valid is not None:
                mano0_valid = mano0_valid & hand0_valid
            return mano0_valid

        finite = (
            torch.isfinite(pose0).all(dim=-1)
            & torch.isfinite(betas0).all(dim=-1)
            & torch.isfinite(global_orient0).all(dim=-1)
            & torch.isfinite(transl0).all(dim=-1)
        )
        nonzero = (
            (pose0.abs().sum(dim=-1) > 1e-6)
            | (betas0.abs().sum(dim=-1) > 1e-6)
            | (global_orient0.abs().sum(dim=-1) > 1e-6)
            | (transl0.abs().sum(dim=-1) > 1e-6)
        )
        # Prefer explicit per-frame annotation over the numeric zero heuristic.
        # Without it, preserve the legacy finite/nonzero fallback. Later valid
        # hands must never enable a missing or filled t=0 MANO condition.
        mano0_valid = finite & (hand0_valid if hand0_valid is not None else nonzero)

        return mano0_valid & has_mano[:, None]

    def _gate_mano0_condition_by_f_imgseq(self, batch, has_f_imgseq_input_mask):
        """Expose initial MANO only for hands without an image-sequence condition."""
        mano0_tokens = batch.get("mano0_tokens")
        mano0_valid = batch.get("mano0_valid")
        if mano0_tokens is None or mano0_valid is None:
            batch["mano0_input_mask"] = None
            return

        B = int(batch["B"])
        L = int(batch["L"])
        f_imgseq_mask = has_f_imgseq_input_mask.to(
            device=mano0_tokens.device,
            dtype=torch.bool,
        )
        if f_imgseq_mask.ndim == 2:
            f_imgseq_mask = f_imgseq_mask[:, :, None].expand(B, L, 2)
        if f_imgseq_mask.shape != (B, L, 2):
            raise ValueError(
                "Expected f_imgseq input mask shape (B,L) or (B,L,2), "
                f"got {tuple(f_imgseq_mask.shape)}"
            )

        mano0_input_mask = mano0_valid.to(
            device=mano0_tokens.device,
            dtype=torch.bool,
        )
        if self.mano0_requires_no_f_imgseq:
            mano0_input_mask = mano0_input_mask & ~f_imgseq_mask.any(dim=1)

        empty_tokens = self.mano0_empty_token.expand(B, -1, -1).to(
            device=mano0_tokens.device,
            dtype=mano0_tokens.dtype,
        )
        batch["mano0_tokens"] = torch.where(
            mano0_input_mask[:, :, None],
            mano0_tokens,
            empty_tokens,
        )
        batch["mano0_input_mask"] = mano0_input_mask

    def _apply_mano0_dropout(self, batch, *, train):
        """Optionally drop both initial-hand conditions together during training.

        Run after all existing condition decisions. This changes neither text,
        wrist, scene nor supervision, and never enables an unavailable MANO0.
        The default probability zero preserves the historical RNG stream.
        """
        probability = float(self.model_cfg.get("mano0_dropout_prob", 0.0))
        if not 0.0 <= probability <= 1.0:
            raise ValueError("mano0_dropout_prob must lie in [0, 1]")
        if not train or not self.training or probability == 0.0:
            return
        tokens = batch.get("mano0_tokens")
        available = batch.get("mano0_input_mask")
        if tokens is None or available is None:
            return
        drop = torch.rand(available.shape[0], device=available.device) < probability
        drop = drop & available.any(dim=1)
        empty = self.mano0_empty_token.expand(tokens.shape[0], -1, -1).to(tokens)
        batch["mano0_tokens"] = torch.where(drop[:, None, None], empty, tokens)
        batch["mano0_input_mask"] = available & ~drop[:, None]
        batch["mano0_dropout_mask"] = drop

    def normalize_attr(self, x, key):
        """Normalize input tensor using stored statistics"""
        mean = self.normalizer_stats[key]["mean"].to(x)
        std = self.normalizer_stats[key]["std"].to(x)
        normalized = (x - mean) / std
        clip_value = None
        if isinstance(self.normalizer_clip, (DictConfig, dict)):
            clip_value = self.normalizer_clip.get(key)
        elif self.normalizer_clip:
            clip_value = self.normalizer_clip
        if clip_value is not None:
            clip_value = float(clip_value)
            if clip_value <= 0.0:
                raise ValueError(
                    f"norm_attr_clip[{key!r}] must be positive, got {clip_value}"
                )
            normalized = normalized.clamp(min=-clip_value, max=clip_value)
        return normalized

    @staticmethod
    def _propagate_hand_joint_visibility(joint_mask):
        """Apply hand kinematic visibility: invisible parents hide descendants."""
        if joint_mask.shape[-1] != len(HAND_21_PARENTS):
            return joint_mask
        propagated = joint_mask.clone()
        for child, parent in enumerate(HAND_21_PARENTS):
            if parent >= 0:
                propagated[..., child] = propagated[..., child] & propagated[..., parent]
        return propagated

    @staticmethod
    def _condition_prob(cond_mask_cfg, key, default=0.0):
        if cond_mask_cfg is None:
            return float(default)
        value = cond_mask_cfg.get(key, default)
        if isinstance(value, DictConfig):
            return float(value.get("default", default))
        if isinstance(value, dict):
            return float(value.get("default", default))
        return float(value)

    @staticmethod
    def _kp2d_ar1_gaussian(shape, rho, *, device, dtype):
        """Sample unit Gaussian noise correlated along the sequence dimension."""
        rho = float(rho)
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"kp2d temporal correlation must be in [0, 1), got {rho}")
        noise = torch.randn(*shape, device=device, dtype=dtype)
        if rho == 0.0 or len(shape) < 2 or shape[1] <= 1:
            return noise
        innovation_scale = math.sqrt(1.0 - rho * rho)
        for frame_idx in range(1, shape[1]):
            noise[:, frame_idx] = (
                rho * noise[:, frame_idx - 1]
                + innovation_scale * noise[:, frame_idx]
            )
        return noise

    @classmethod
    def augment_kp2d_observations(
        cls,
        kp_xy,
        visible_mask,
        bbx_size,
        cond_mask_cfg,
    ):
        """Apply configurable HaMeR-like structured noise to raw pixel keypoints."""
        if kp_xy.ndim != 5 or tuple(kp_xy.shape[2:4]) != (2, 21):
            raise ValueError(
                "Expected kp_xy shape (B,L,2,21,2), got "
                f"{tuple(kp_xy.shape)}"
            )
        if visible_mask.shape != kp_xy.shape[:-1]:
            raise ValueError(
                "Expected visible_mask to match kp_xy without xy, got "
                f"{tuple(visible_mask.shape)} and {tuple(kp_xy.shape)}"
            )
        if tuple(bbx_size.shape) != tuple(kp_xy.shape[:3]):
            raise ValueError(
                "Expected bbx_size shape (B,L,2), got "
                f"{tuple(bbx_size.shape)}"
            )

        temporal_rho = cls._condition_prob(
            cond_mask_cfg, "kp2d_temporal_rho", 0.0
        )
        bbox_scale = (
            bbx_size.to(device=kp_xy.device, dtype=kp_xy.dtype)
            .nan_to_num(0.0)
            .clamp_min(1.0)
        )
        augmented = kp_xy

        # Local detector jitter. This preserves the legacy kp2d_noise_scale
        # behavior when all newly introduced parameters remain at zero.
        local_scale = cls._condition_prob(cond_mask_cfg, "kp2d_noise_scale", 0.0)
        if local_scale > 0.0:
            local_noise = cls._kp2d_ar1_gaussian(
                kp_xy.shape,
                temporal_rho,
                device=kp_xy.device,
                dtype=kp_xy.dtype,
            )
            augmented = augmented + local_noise * bbox_scale[..., None, None] * local_scale

        # A shared 2D offset models crop/detector/camera translation errors.
        translation_scale = cls._condition_prob(
            cond_mask_cfg, "kp2d_hand_translation_scale", 0.0
        )
        if translation_scale > 0.0:
            translation = cls._kp2d_ar1_gaussian(
                (*kp_xy.shape[:3], 1, 2),
                temporal_rho,
                device=kp_xy.device,
                dtype=kp_xy.dtype,
            )
            augmented = (
                augmented
                + translation * bbox_scale[..., None, None] * translation_scale
            )

        # Scale every hand around its wrist; log scale keeps the factor positive.
        scale_log_std = cls._condition_prob(
            cond_mask_cfg, "kp2d_hand_scale_log_std", 0.0
        )
        if scale_log_std > 0.0:
            log_scale = cls._kp2d_ar1_gaussian(
                (*kp_xy.shape[:3], 1, 1),
                temporal_rho,
                device=kp_xy.device,
                dtype=kp_xy.dtype,
            )
            factor = torch.exp((log_scale * scale_log_std).clamp(-1.0, 1.0))
            wrist = augmented[..., :1, :]
            augmented = wrist + (augmented - wrist) * factor

        def correlated_flags(probability, rho, flag_shape=None):
            probability = float(probability)
            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"kp2d corruption probability must be in [0, 1], got {probability}"
                )
            if flag_shape is None:
                flag_shape = (*kp_xy.shape[:-1], 1)
            if probability == 0.0:
                return torch.zeros(flag_shape, dtype=torch.bool, device=kp_xy.device)
            if probability == 1.0:
                return torch.ones(flag_shape, dtype=torch.bool, device=kp_xy.device)
            latent = cls._kp2d_ar1_gaussian(
                flag_shape,
                rho,
                device=kp_xy.device,
                dtype=kp_xy.dtype,
            )
            probability_tensor = torch.tensor(
                probability, device=kp_xy.device, dtype=kp_xy.dtype
            )
            threshold = math.sqrt(2.0) * torch.erfinv(2.0 * probability_tensor - 1.0)
            return latent < threshold

        # Sparse large errors capture failed fingertips and occluded-joint guesses.
        outlier_prob = cls._condition_prob(cond_mask_cfg, "kp2d_outlier_prob", 0.0)
        outlier_scale = cls._condition_prob(cond_mask_cfg, "kp2d_outlier_scale", 0.0)
        if outlier_prob > 0.0 and outlier_scale > 0.0:
            outlier_rho = cls._condition_prob(
                cond_mask_cfg, "kp2d_outlier_temporal_rho", temporal_rho
            )
            outlier_mask = correlated_flags(outlier_prob, outlier_rho)
            outlier_offset = cls._kp2d_ar1_gaussian(
                kp_xy.shape,
                outlier_rho,
                device=kp_xy.device,
                dtype=kp_xy.dtype,
            )
            augmented = augmented + (
                outlier_mask.to(kp_xy.dtype)
                * outlier_offset
                * bbox_scale[..., None, None]
                * outlier_scale
            )

        # Correlated joint occlusion complements the legacy iid joint masking.
        occlusion_prob = cls._condition_prob(
            cond_mask_cfg, "kp2d_occlusion_prob", 0.0
        )
        if occlusion_prob > 0.0:
            occlusion_rho = cls._condition_prob(
                cond_mask_cfg, "kp2d_occlusion_temporal_rho", temporal_rho
            )
            occluded = correlated_flags(occlusion_prob, occlusion_rho).squeeze(-1)
            visible_mask = visible_mask & ~occluded
            visible_mask = cls._propagate_hand_joint_visibility(visible_mask)

        # Detector failures remove an entire hand for temporally correlated
        # stretches. This differs from joint occlusion and sample-level
        # condition dropout: the other hand remains available in the frame.
        hand_dropout_prob = cls._condition_prob(
            cond_mask_cfg, "kp2d_hand_dropout_prob", 0.0
        )
        if hand_dropout_prob > 0.0:
            hand_dropout_rho = cls._condition_prob(
                cond_mask_cfg,
                "kp2d_hand_dropout_temporal_rho",
                temporal_rho,
            )
            hand_dropped = correlated_flags(
                hand_dropout_prob,
                hand_dropout_rho,
                (*kp_xy.shape[:3], 1, 1),
            ).squeeze(-1)
            visible_mask = visible_mask & ~hand_dropped

        return augmented, visible_mask

    @staticmethod
    def apply_kp2d_conditioned_f_imgseq_dropout(
        f_imgseq_mask,
        kp2d_mask,
        drop_prob,
    ):
        """Drop whole-sample f_imgseq only where at least one kp2d is kept."""
        drop_prob = float(drop_prob)
        if not 0.0 <= drop_prob <= 1.0:
            raise ValueError(
                "mask_f_imgseq_when_kp2d_kept_prob must be in [0, 1], "
                f"got {drop_prob}"
            )
        if f_imgseq_mask.shape[0] != kp2d_mask.shape[0]:
            raise ValueError(
                "f_imgseq and kp2d masks must have the same batch size, got "
                f"{f_imgseq_mask.shape[0]} and {kp2d_mask.shape[0]}"
            )
        if drop_prob == 0.0:
            return f_imgseq_mask

        batch_size = f_imgseq_mask.shape[0]
        kp2d_kept_sample = kp2d_mask.reshape(batch_size, -1).any(dim=1)
        if drop_prob == 1.0:
            drop_f_imgseq = kp2d_kept_sample
        else:
            drop_f_imgseq = kp2d_kept_sample & (
                torch.rand(batch_size, device=f_imgseq_mask.device) < drop_prob
            )
        while drop_f_imgseq.ndim < f_imgseq_mask.ndim:
            drop_f_imgseq = drop_f_imgseq.unsqueeze(-1)
        return f_imgseq_mask & ~drop_f_imgseq

    @staticmethod
    def generate_mask(mask_cfg, orig_mask, length):
        """Randomly hide complete keypoint frames in contiguous intervals."""
        mask = torch.ones_like(orig_mask, dtype=torch.bool)
        drop_prob = float(mask_cfg.get("drop_prob", 0.0))
        if drop_prob <= 0:
            return mask

        max_num_drops = int(mask_cfg.get("max_num_drops", 1))
        min_drop_nframes = int(mask_cfg.get("min_drop_nframes", 1))
        max_drop_nframes = int(mask_cfg.get("max_drop_nframes", 30))
        if max_num_drops < 1:
            raise ValueError(f"max_num_drops must be >= 1, got {max_num_drops}")
        if min_drop_nframes < 1 or max_drop_nframes < min_drop_nframes:
            raise ValueError(
                "Expected 1 <= min_drop_nframes <= max_drop_nframes, got "
                f"{min_drop_nframes} and {max_drop_nframes}"
            )

        sequence_length = orig_mask.shape[1]
        lengths = torch.as_tensor(length, device=orig_mask.device).reshape(-1)
        if lengths.numel() != orig_mask.shape[0]:
            raise ValueError(
                f"Expected one length per batch item, got {lengths.numel()} "
                f"for batch size {orig_mask.shape[0]}"
            )

        lengths_cpu = lengths.detach().cpu().tolist()
        for batch_idx in range(orig_mask.shape[0]):
            valid_length = min(max(int(lengths_cpu[batch_idx]), 0), sequence_length)
            if valid_length == 0 or torch.rand((), device=orig_mask.device) >= drop_prob:
                continue

            num_drops = int(
                torch.randint(
                    1,
                    max_num_drops + 1,
                    (),
                    device=orig_mask.device,
                ).item()
            )
            max_drop_length = min(max_drop_nframes, valid_length)
            min_drop_length = min(min_drop_nframes, max_drop_length)
            for _ in range(num_drops):
                drop_length = int(
                    torch.randint(
                        min_drop_length,
                        max_drop_length + 1,
                        (),
                        device=orig_mask.device,
                    ).item()
                )
                max_drop_start = valid_length - drop_length
                drop_start = int(
                    torch.randint(
                        0,
                        max_drop_start + 1,
                        (),
                        device=orig_mask.device,
                    ).item()
                )
                mask[batch_idx, drop_start : drop_start + drop_length] = False

        return mask

    @staticmethod
    def generate_f_imgseq_span_mask(mask_cfg, orig_mask, length, eligible_mask=None):
        """Return an input keep-mask with contiguous f_imgseq gaps."""
        if orig_mask.ndim not in (2, 3):
            raise ValueError(
                "Expected f_imgseq mask shape (B,L) or (B,L,H), "
                f"got {tuple(orig_mask.shape)}"
            )

        keep_mask = torch.ones_like(orig_mask, dtype=torch.bool)
        drop_prob = float(mask_cfg.get("drop_prob", 0.0))
        if drop_prob <= 0:
            return keep_mask

        max_num_drops = int(mask_cfg.get("max_num_drops", 1))
        min_drop_nframes = int(mask_cfg.get("min_drop_nframes", 1))
        max_drop_nframes = int(mask_cfg.get("max_drop_nframes", 30))
        hand_mode = str(mask_cfg.get("hand_mode", "random_hand"))
        if max_num_drops < 1:
            raise ValueError(f"max_num_drops must be >= 1, got {max_num_drops}")
        if min_drop_nframes < 1 or max_drop_nframes < min_drop_nframes:
            raise ValueError(
                "Expected 1 <= min_drop_nframes <= max_drop_nframes, got "
                f"{min_drop_nframes} and {max_drop_nframes}"
            )
        if hand_mode not in ("random_hand", "both"):
            raise ValueError(
                "f_imgseq span hand_mode must be 'random_hand' or 'both', "
                f"got {hand_mode!r}"
            )
        if hand_mode == "random_hand" and orig_mask.ndim != 3:
            raise ValueError("random_hand requires an f_imgseq mask with a hand dimension")

        batch_size, sequence_length = orig_mask.shape[:2]
        lengths = torch.as_tensor(length, device=orig_mask.device).reshape(-1)
        if lengths.numel() != batch_size:
            raise ValueError(
                f"Expected one length per batch item, got {lengths.numel()} "
                f"for batch size {batch_size}"
            )
        if eligible_mask is None:
            eligible_mask = torch.ones(batch_size, dtype=torch.bool, device=orig_mask.device)
        else:
            eligible_mask = torch.as_tensor(
                eligible_mask, device=orig_mask.device, dtype=torch.bool
            ).reshape(-1)
            if eligible_mask.numel() != batch_size:
                raise ValueError(
                    f"Expected one eligibility value per batch item, got {eligible_mask.numel()} "
                    f"for batch size {batch_size}"
                )

        eligible_cpu = eligible_mask.detach().cpu().tolist()
        if not any(eligible_cpu):
            return keep_mask
        lengths_cpu = lengths.detach().cpu().tolist()
        for batch_idx in range(batch_size):
            valid_length = min(max(int(lengths_cpu[batch_idx]), 0), sequence_length)
            if (
                not bool(eligible_cpu[batch_idx])
                or valid_length == 0
                or torch.rand((), device=orig_mask.device) >= drop_prob
            ):
                continue

            num_drops = int(
                torch.randint(1, max_num_drops + 1, (), device=orig_mask.device).item()
            )
            max_drop_length = min(max_drop_nframes, valid_length)
            min_drop_length = min(min_drop_nframes, max_drop_length)
            for _ in range(num_drops):
                drop_length = int(
                    torch.randint(
                        min_drop_length,
                        max_drop_length + 1,
                        (),
                        device=orig_mask.device,
                    ).item()
                )
                drop_start = int(
                    torch.randint(
                        0,
                        valid_length - drop_length + 1,
                        (),
                        device=orig_mask.device,
                    ).item()
                )
                drop_slice = slice(drop_start, drop_start + drop_length)
                if hand_mode == "random_hand":
                    hand_idx = int(
                        torch.randint(0, orig_mask.shape[2], (), device=orig_mask.device).item()
                    )
                    keep_mask[batch_idx, drop_slice, hand_idx] = False
                else:
                    keep_mask[batch_idx, drop_slice] = False

        return keep_mask

    @staticmethod
    def resolve_f_imgseq_supervision_mask(
        available_mask,
        input_mask,
        is_reconstruction_source=None,
        *,
        train,
        policy="reconstruction_available",
    ):
        """Choose where image-conditioned geometry losses remain active.

        During training, deliberately hidden image features remain supervised
        only for explicit reconstruction/infill sources. Text-generation
        sources follow the actual input mask, so a sample with no image input
        does not receive camera/geometry gradients. Evaluation always follows
        the actual input mask so generation validation keeps the legacy loss
        definition.
        """
        available_mask = available_mask.to(dtype=torch.bool)
        input_mask = input_mask.to(
            device=available_mask.device,
            dtype=torch.bool,
        )
        if available_mask.shape != input_mask.shape:
            raise ValueError(
                "Expected matching f_imgseq availability/input masks, got "
                f"{tuple(available_mask.shape)} and {tuple(input_mask.shape)}"
            )
        if available_mask.ndim != 3:
            raise ValueError(
                "Expected f_imgseq masks with shape (B,L,2), got "
                f"{tuple(available_mask.shape)}"
            )
        policy = str(policy).strip().lower()
        if policy not in {"input", "reconstruction_available"}:
            raise ValueError(
                "f_imgseq_supervision_policy must be 'input' or "
                f"'reconstruction_available', got {policy!r}"
            )
        if policy == "input" or not train:
            return input_mask

        batch_size = available_mask.shape[0]
        if is_reconstruction_source is None:
            reconstruction_source = torch.zeros(
                batch_size,
                device=available_mask.device,
                dtype=torch.bool,
            )
        else:
            reconstruction_source = torch.as_tensor(
                is_reconstruction_source,
                device=available_mask.device,
                dtype=torch.bool,
            ).reshape(-1)
            if reconstruction_source.numel() != batch_size:
                raise ValueError(
                    "Expected one is_reconstruction_source value per batch item, "
                    f"got {reconstruction_source.numel()} for batch size {batch_size}"
                )

        return torch.where(
            reconstruction_source[:, None, None],
            available_mask,
            input_mask,
        )

    def _prepare_kp2d_obs(self, batch, train_like):
        if "kp2d" not in batch or "bbx_xys" not in batch:
            return

        if "raw_kp2d" not in batch:
            batch["raw_kp2d"] = batch["kp2d"].clone()
        kp2d = batch.get("cond_kp2d", batch["raw_kp2d"]).float()
        if kp2d.ndim != 5 or kp2d.shape[2] != 2 or kp2d.shape[3] != 21:
            raise ValueError(f"Expected kp2d shape (B, L, 2, 21, C), got {tuple(kp2d.shape)}")
        if kp2d.shape[-1] == 2:
            conf = torch.ones(*kp2d.shape[:-1], dtype=kp2d.dtype, device=kp2d.device)
            kp_xy = kp2d
        elif kp2d.shape[-1] >= 3:
            kp_xy = kp2d[..., :2]
            conf = kp2d[..., 2]
        else:
            raise ValueError(f"Expected kp2d last dim 2 or 3, got {kp2d.shape[-1]}")

        batch["det_kp2d_conf"] = conf
        visible_mask = conf > 0.5

        B, L = kp2d.shape[:2]
        hand_valid_mask = batch.get("mask", {}).get("hand_valid_mask")
        if hand_valid_mask is not None:
            visible_mask = visible_mask & hand_valid_mask.to(
                device=kp2d.device,
                dtype=torch.bool,
            )[..., None]

        condition_mask = batch.setdefault("condition_mask", {})
        has_2d_mask = condition_mask.get("has_2d_mask")
        if has_2d_mask is not None:
            has_2d_mask = has_2d_mask.to(device=kp2d.device, dtype=torch.bool)
            if has_2d_mask.ndim == 2:
                visible_mask = visible_mask & has_2d_mask[:, :, None, None]
            elif has_2d_mask.ndim == 3:
                visible_mask = visible_mask & has_2d_mask[:, :, :, None]

        if train_like:
            cond_mask_cfg = self.model_cfg.get("condition_mask", {})
            kp_xy, visible_mask = self.augment_kp2d_observations(
                kp_xy,
                visible_mask,
                batch["bbx_xys"][..., 2],
                cond_mask_cfg,
            )

            joint_mask_prob = self._condition_prob(cond_mask_cfg, "kp2d_joint_mask_prob", 0.0)
            if joint_mask_prob > 0:
                keep_joint = torch.rand(B, L, 2, 21, device=kp2d.device) >= joint_mask_prob
                visible_mask = visible_mask & keep_joint
                visible_mask = self._propagate_hand_joint_visibility(visible_mask)

            if "mask_cfg" in self.model_cfg:
                mask = self.generate_mask(
                    self.model_cfg.mask_cfg,
                    visible_mask,
                    batch["length"],
                )
                visible_mask = visible_mask & mask

        kp2d_with_conf = torch.cat([kp_xy, visible_mask.to(kp_xy.dtype).unsqueeze(-1)], dim=-1)
        normalized_hands = []
        for hand_idx in range(2):
            normalized_hand = normalize_kp2d(
                kp2d_with_conf[:, :, hand_idx],
                batch["bbx_xys"][:, :, hand_idx],
            )
            normalized_visible = normalized_hand[..., 2] > 0.5
            normalized_hand[~normalized_visible] = 0
            normalized_hands.append(normalized_hand)

        batch["kp2d"] = torch.stack(normalized_hands, dim=2)
        condition_mask["j2d_visible_mask"] = batch["kp2d"][..., 2] > 0.5

    def _prepare_wrist_condition(self, batch):
        B, L = batch["B"], batch["L"]
        device = batch["device"]

        if "wrist" in batch:
            wrist = batch["wrist"].to(device=device, dtype=torch.float32)
            if wrist.ndim != 4 or wrist.shape[1] != L or wrist.shape[2:] != (2, 2):
                raise ValueError(
                    "Expected wrist shape (B, L, 2, 2), got "
                    f"{tuple(wrist.shape)}"
                )
            if wrist.shape[0] != B:
                raise ValueError(
                    f"Expected wrist batch size {B}, got {wrist.shape[0]}"
                )
            visible = torch.isfinite(wrist).all(dim=-1)
        else:
            raw_kp2d = batch.get("raw_kp2d")
            if raw_kp2d is None:
                raw_kp2d = batch.get("kp2d")

            if raw_kp2d is None:
                wrist = torch.zeros(B, L, 2, 2, device=device, dtype=torch.float32)
                visible = torch.zeros(B, L, 2, device=device, dtype=torch.bool)
            else:
                raw_kp2d = raw_kp2d.to(device=device, dtype=torch.float32)
                if raw_kp2d.ndim != 5 or raw_kp2d.shape[:3] != (B, L, 2) or raw_kp2d.shape[3] < 1:
                    raise ValueError(
                        "Expected raw_kp2d shape (B, L, 2, J, C), got "
                        f"{tuple(raw_kp2d.shape)}"
                    )
                wrist_joint = raw_kp2d[:, :, :, 0]
                xy = wrist_joint[..., :2]
                if wrist_joint.shape[-1] >= 3:
                    visible = wrist_joint[..., 2] > 0.5
                else:
                    visible = torch.ones(B, L, 2, device=device, dtype=torch.bool)

                scale = self._infer_wrist_image_scale(batch, xy)
                xy_norm = xy / scale[:, None, None].clamp_min(1.0)
                wrist = xy_norm

        length_mask = length_to_mask(
            torch.as_tensor(batch["length"], device=device),
            L,
        )
        visible = visible & length_mask[:, :, None]

        hand_valid_mask = batch.get("mask", {}).get("hand_valid_mask")
        if hand_valid_mask is not None:
            visible = visible & hand_valid_mask.to(device=device, dtype=torch.bool)

        has_bbx_mask = batch.get("mask", {}).get("has_bbx_mask")
        if has_bbx_mask is not None:
            has_bbx_mask = has_bbx_mask.to(device=device, dtype=torch.bool)
            if has_bbx_mask.ndim == 2:
                has_bbx_mask = has_bbx_mask[:, :, None].expand(B, L, 2)
            if has_bbx_mask.shape != (B, L, 2):
                raise ValueError(
                    "Expected has_bbx_mask shape (B,L) or (B,L,2), got "
                    f"{tuple(has_bbx_mask.shape)}"
                )
            visible = visible & has_bbx_mask

        visible = visible & torch.isfinite(wrist).all(dim=-1)
        wrist = wrist.clone().masked_fill(~visible[..., None], 0.0)
        batch["wrist"] = wrist
        batch.setdefault("mask", {})["has_wrist_mask"] = visible

    @staticmethod
    def _infer_wrist_image_scale(batch, xy):
        B = xy.shape[0]
        if "xyzmap_hw" in batch:
            hw = batch["xyzmap_hw"].to(device=xy.device, dtype=xy.dtype)
            height = hw[:, 0]
            width = hw[:, 1]
        elif "K_fullimg" in batch:
            K = batch["K_fullimg"].to(device=xy.device, dtype=xy.dtype)
            if K.ndim == 2:
                K = K.unsqueeze(0).expand(B, -1, -1)
            elif K.ndim == 4:
                K = K[:, 0]
            if K.ndim != 3 or K.shape[-2:] != (3, 3):
                raise ValueError(f"Unexpected K_fullimg shape {tuple(K.shape)}")
            width = 2.0 * K[:, 0, 2]
            height = 2.0 * K[:, 1, 2]
        elif "first_img" in batch:
            height = xy.new_full((B,), float(batch["first_img"].shape[1]))
            width = xy.new_full((B,), float(batch["first_img"].shape[2]))
        else:
            height = xy.new_ones(B)
            width = xy.new_ones(B)
        return torch.stack([width, height], dim=-1)

    @staticmethod
    def _as_sample_bool_mask(value, B, device, key):
        if torch.is_tensor(value):
            value = value.to(device=device, dtype=torch.bool)
        else:
            value = torch.tensor(value, dtype=torch.bool, device=device)
        if value.ndim == 0:
            value = value.expand(B)
        if value.shape != (B,):
            raise ValueError(f"Expected mask['{key}'] shape ({B},), got {tuple(value.shape)}")
        return value

    def _apply_kp2d_input_scope(
        self,
        has_2d_mask,
        batch,
        *,
        train,
        task_mode,
        scope,
    ):
        """Restrict kp2d conditioning to the configured task/source scope.

        ``legacy`` preserves the historical contract: every training source is
        eligible, generation inference hides kp2d, and reconstruction inference
        follows ``disable_kp2d_in_reconstruction``. ``reconstruction`` uses the
        explicit source marker during training and only reconstruction task mode
        at inference. ``all`` also permits kp2d-conditioned generation, while
        ``none`` disables the modality entirely.
        """
        scope = str(scope or "legacy").lower()
        valid_scopes = {"legacy", "reconstruction", "all", "none"}
        if scope not in valid_scopes:
            raise ValueError(
                "condition_mask.kp2d_input_scope must be one of "
                f"{sorted(valid_scopes)}, got {scope!r}"
            )

        if scope == "none":
            return torch.zeros_like(has_2d_mask)

        if train:
            if scope != "reconstruction":
                return has_2d_mask
            is_reconstruction_source = batch.get("is_reconstruction_source")
            if is_reconstruction_source is None:
                raise KeyError(
                    "kp2d_input_scope='reconstruction' requires "
                    "is_reconstruction_source on every training sample"
                )
            source_mask = self._as_sample_bool_mask(
                is_reconstruction_source,
                int(batch["B"]),
                batch["device"],
                "is_reconstruction_source",
            )
            source_mask = source_mask.reshape(
                (source_mask.shape[0],) + (1,) * (has_2d_mask.ndim - 1)
            )
            return has_2d_mask & source_mask

        generation_modes = {
            "generation",
            "generation_cliffcam",
            "generation_wrist",
        }
        if task_mode in generation_modes and scope != "all":
            return torch.zeros_like(has_2d_mask)
        if (
            task_mode == "reconstruction"
            and bool(self.model_cfg.get("disable_kp2d_in_reconstruction", True))
        ):
            return torch.zeros_like(has_2d_mask)
        return has_2d_mask

    def _apply_reconstruction_wrist_policy(
        self,
        has_wrist_mask,
        batch,
        *,
        train,
        task_mode,
    ):
        """Hide wrist inputs wherever the reconstruction interface has none.

        Training uses the explicit dataset/task marker rather than ``has_text``:
        an empty caption does not by itself make a generation sample a
        reconstruction sample. Inference uses the requested task mode because
        packaged evaluation samples need not contain the training-only marker.
        """
        if not train:
            return (
                torch.zeros_like(has_wrist_mask)
                if task_mode == "reconstruction"
                else has_wrist_mask
            )

        if not bool(self.model_cfg.get("disable_wrist_in_reconstruction", False)):
            return has_wrist_mask

        is_reconstruction_source = batch.get("is_reconstruction_source")
        if is_reconstruction_source is None:
            # HandDataset installs this marker before batching. Keep custom or
            # legacy batches unchanged instead of guessing from text presence.
            return has_wrist_mask
        is_reconstruction_source = self._as_sample_bool_mask(
            is_reconstruction_source,
            int(batch["B"]),
            batch["device"],
            "is_reconstruction_source",
        )
        return has_wrist_mask & ~is_reconstruction_source[:, None, None]

    def _apply_reconstruction_mano0_policy(
        self,
        batch,
        *,
        train,
        task_mode,
    ):
        """Replace MANO0 with learned empty tokens for reconstruction inputs."""
        mano0_tokens = batch.get("mano0_tokens")
        mano0_input_mask = batch.get("mano0_input_mask")
        if mano0_tokens is None or mano0_input_mask is None:
            return

        B = int(batch["B"])
        if not train:
            if task_mode != "reconstruction":
                return
            disable_samples = torch.ones(
                B, dtype=torch.bool, device=mano0_tokens.device
            )
        else:
            if not bool(
                self.model_cfg.get("disable_mano0_in_reconstruction", False)
            ):
                return
            is_reconstruction_source = batch.get("is_reconstruction_source")
            if is_reconstruction_source is None:
                # HandDataset installs this marker. Do not infer task identity
                # from an empty caption in custom or legacy training batches.
                return
            disable_samples = self._as_sample_bool_mask(
                is_reconstruction_source,
                B,
                batch["device"],
                "is_reconstruction_source",
            ).to(device=mano0_tokens.device)

        empty_tokens = self.mano0_empty_token.expand(B, -1, -1).to(
            device=mano0_tokens.device,
            dtype=mano0_tokens.dtype,
        )
        batch["mano0_tokens"] = torch.where(
            disable_samples[:, None, None],
            empty_tokens,
            mano0_tokens,
        )
        batch["mano0_input_mask"] = mano0_input_mask & ~disable_samples[:, None]

    def _apply_jointgt_target_overrides(self, batch, target_x, target_x_mask):
        mask = batch.get("mask", {})
        has_joint3d = mask.get("has_joint3d")
        if has_joint3d is None:
            return target_x, target_x_mask

        device = target_x.device
        B = target_x.shape[0]
        has_joint3d = self._as_sample_bool_mask(has_joint3d, B, device, "has_joint3d")
        has_mano = mask.get("has_mano")
        if has_mano is None:
            has_mano = torch.ones_like(has_joint3d)
        else:
            has_mano = self._as_sample_bool_mask(has_mano, B, device, "has_mano")
        joint_gt_only = has_joint3d & ~has_mano
        if not bool(joint_gt_only.any().item()):
            return target_x, target_x_mask

        # Previous-root-local translation needs the previous MANO orientation;
        # absolute MANO translation needs the pose/shape/orientation-dependent
        # zero-translation wrist offset. Joints-only packages provide neither
        # target, so do not fabricate latent supervision for either encoding.
        # Camera-space joint/root consistency is computed downstream.
        if getattr(self.endecoder, "encode_type", None) in {
            "cam0_prev_local_delta",
            "cam0_prev_go_abs_transl",
            "cam0_abs_go_abs_transl",
        }:
            target_x_mask = target_x_mask.clone()
            target_x_mask[joint_gt_only] = False
            return target_x, target_x_mask

        if "joints_3d_w" not in batch or "T_w2c_raw" not in batch:
            return target_x, target_x_mask

        joints_3d_w = batch["joints_3d_w"].to(device=device, dtype=target_x.dtype)
        T_w2c_raw = batch["T_w2c_raw"].to(device=device, dtype=target_x.dtype)
        if joints_3d_w.ndim != 5 or joints_3d_w.shape[2:4] != (2, 21):
            raise ValueError(f"Expected joints_3d_w shape (B,L,2,21,3), got {tuple(joints_3d_w.shape)}")
        if T_w2c_raw.ndim != 4 or T_w2c_raw.shape[-2:] != (4, 4):
            raise ValueError(f"Expected T_w2c_raw shape (B,L,4,4), got {tuple(T_w2c_raw.shape)}")

        root_w = joints_3d_w[..., 0, :]
        R_w2c0 = T_w2c_raw[:, 0, :3, :3]
        t_w2c0 = T_w2c_raw[:, 0, :3, 3]
        root_c0 = torch.einsum("bij,blhj->blhi", R_w2c0, root_w) + t_w2c0[:, None, None]
        root_vel_c0 = torch.zeros_like(root_c0)
        if root_c0.shape[1] > 1:
            root_vel_c0[:, 1:] = root_c0[:, 1:] - root_c0[:, :-1]

        joint_valid_mask = mask.get("joint_valid_mask")
        if joint_valid_mask is not None:
            root_valid = joint_valid_mask.to(device=device, dtype=torch.bool)[..., 0]
        else:
            root_valid = torch.ones(root_c0.shape[:3], dtype=torch.bool, device=device)
        hand_valid_mask = mask.get("hand_valid_mask")
        if hand_valid_mask is not None:
            root_valid = root_valid & hand_valid_mask.to(device=device, dtype=torch.bool)
        root_valid = root_valid & torch.isfinite(root_c0).all(dim=-1)
        if root_valid.shape[1] > 1:
            root_valid = root_valid.clone()
            root_valid[:, 1:] = root_valid[:, 1:] & root_valid[:, :-1]
        raw_valid = (
            torch.isfinite(T_w2c_raw[:, 0]).all(dim=(-1, -2))
            & (T_w2c_raw[:, 0, :3, :3].abs().sum(dim=(-1, -2)) > 1e-4)
        )
        root_valid = root_valid & raw_valid[:, None, None]
        spv_incam_only = mask.get("spv_incam_only")
        if spv_incam_only is not None:
            spv_incam_only = self._as_sample_bool_mask(
                spv_incam_only, B, device, "spv_incam_only"
            )
            root_valid = root_valid & ~spv_incam_only[:, None, None]

        per_hand_dim = self.endecoder.motion_dim_per_hand
        transl_idx = self.endecoder.indices_per_hand["transl_vel_c0"]
        transl_start = int(transl_idx[0].item())
        transl_stop = int(transl_idx[-1].item()) + 1
        left_slice = slice(transl_start, transl_stop)
        right_slice = slice(per_hand_dim + transl_start, per_hand_dim + transl_stop)

        target_x = target_x.clone()
        target_x_mask = target_x_mask.clone()
        mean = self.endecoder.mean.to(device=device, dtype=target_x.dtype)
        std = self.endecoder.std.to(device=device, dtype=target_x.dtype).clamp_min(1e-6)
        target_x[:, :, left_slice] = torch.where(
            joint_gt_only[:, None, None],
            (root_vel_c0[:, :, 0] - mean[left_slice]) / std[left_slice],
            target_x[:, :, left_slice],
        )
        target_x[:, :, right_slice] = torch.where(
            joint_gt_only[:, None, None],
            (root_vel_c0[:, :, 1] - mean[right_slice]) / std[right_slice],
            target_x[:, :, right_slice],
        )

        target_x_mask[joint_gt_only] = False
        target_x_mask[:, :, left_slice] |= joint_gt_only[:, None, None] & root_valid[:, :, [0]]
        target_x_mask[:, :, right_slice] |= joint_gt_only[:, None, None] & root_valid[:, :, [1]]
        return target_x, target_x_mask
