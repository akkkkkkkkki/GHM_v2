"""Unified condition mask builder and CFG feature assembly for training and inference."""
from einops import rearrange
from omegaconf import DictConfig
import torch

from model.conditioning.camera_and_cfg import (
    GENERATION_CFG_STATE_INELIGIBLE,
    GENERATION_CFG_STATE_SCENE_ONLY,
    GENERATION_CFG_STATE_TEXT_SCENE,
    GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
    build_cfg_uncond_exists,
    combine_image_bbox_masks,
    sample_generation_cfg_state_ids,
)
from model.utils.net_utils import length_to_mask


class ConditionMaskMixin:
    """Stochastic condition masking and conditional/unconditional feature packaging."""

    def create_condition_mask(self, batch, cond_mask_cfg, mode, train):
        """
        Create condition masks for training/inference

        For training:
            - Randomly mask conditions for robustness
            - Support classifier-free guidance

        For inference:
            - Generation mode: mask visual conditions, keep text
            - Reconstruction mode: keep image/bbox/camera/scene, but never
              consume text, wrist, or initial GT MANO conditions

        Args:
            batch: input batch
            cond_mask_cfg: config for condition masking
            mode: "regression" or "diffusion"
            train: training or inference

        Returns:
            batch: updated with f_cond, f_uncond, motion
        """
        B, L = batch["B"], batch["L"]
        device = batch["device"]
        full_image_condition_enabled = bool(
            getattr(self, "full_image_condition_enabled", False)
        )

        # Get condition masks from batch
        has_text = batch.get("has_text", torch.ones(B).bool().to(device))
        has_text = has_text.to(device=device, dtype=torch.bool)
        # Preserve the dataset-level text identity before stochastic text
        # dropout.  Opt-in experiments can use this to keep visual masking
        # independent of classifier-free text dropout while legacy configs
        # retain their original post-dropout gating semantics.
        source_has_text = has_text.clone()
        if "has_coord" in batch:
            has_coord = batch["has_coord"]
            if not torch.is_tensor(has_coord):
                has_coord = torch.as_tensor(has_coord, dtype=torch.bool, device=device)
            if has_coord.ndim == 0:
                has_coord = has_coord.expand(B)
        elif torch.is_tensor(batch.get("coord_xyz")) and batch["coord_xyz"].numel() > 0:
            cxyz = batch["coord_xyz"].to(device=device)
            if cxyz.ndim == 2:
                cxyz = cxyz.unsqueeze(0).expand(B, -1, -1)
            cm = batch.get("coord_xyz_mask", batch.get("coord_mask"))
            if torch.is_tensor(cm):
                cm = cm.to(device=device, dtype=torch.bool)
                if cm.ndim == 1:
                    cm = cm.unsqueeze(0).expand(B, -1)
                has_coord = cm.any(dim=-1)
            else:
                has_coord = torch.isfinite(cxyz).all(dim=-1).any(dim=-1)
        else:
            has_coord = torch.zeros(B, dtype=torch.bool, device=device)
        has_coord = has_coord.to(device=device, dtype=torch.bool)
        condition_mask = batch.get("condition_mask", {})

        def apply_frame_drop(mask, drop):
            while drop.ndim < mask.ndim:
                drop = drop.unsqueeze(-1)
            return mask & ~drop

        def replace_samples(mask, replacement, sample_selector):
            selector = sample_selector
            while selector.ndim < mask.ndim:
                selector = selector.unsqueeze(-1)
            return torch.where(selector, replacement, mask)

        def select_hand_mask(mask, hand_idx):
            if mask.ndim == 3:
                return mask[:, :, hand_idx]
            return mask

        def get_mode_prob(key, active_mode, default=0.0):
            if cond_mask_cfg is None:
                return default
            cfg_value = cond_mask_cfg.get(key, default)
            if isinstance(cfg_value, DictConfig):
                return float(cfg_value.get(active_mode, default))
            if isinstance(cfg_value, dict):
                return float(cfg_value.get(active_mode, default))
            return float(cfg_value)

        # Initialize masks (default: all available) 目前是全default的状态
        # has_img_mask = condition_mask.get("has_img_mask", torch.ones(B, L).bool().to(device))
        has_2d_mask = condition_mask.get("has_2d_mask", torch.ones(B, L).bool().to(device))
        has_cam_mask = condition_mask.get("has_cam_mask", torch.ones(B, L).bool().to(device))
        has_scene = condition_mask.get("has_scene_mask", torch.ones(B, L).bool().to(device))

        # Hand validity mask (for dual hands)
        hand_valid_mask = batch["mask"].get("hand_valid_mask", torch.ones(B, L, 2).bool().to(device))
        has_img_mask = batch["mask"].get("has_img_mask", torch.ones(B, L).bool().to(device)) # 有的例如taco的img有缺
        has_img_mask = has_img_mask.to(device=device, dtype=torch.bool)
        f_imgseq_extra_mask = batch["mask"].get("has_f_imgseq_mask", torch.ones_like(has_img_mask))
        f_imgseq_extra_mask = f_imgseq_extra_mask.to(device=device, dtype=torch.bool)
        has_f_imgseq_mask = has_img_mask
        while has_f_imgseq_mask.ndim < f_imgseq_extra_mask.ndim:
            has_f_imgseq_mask = has_f_imgseq_mask.unsqueeze(-1)
        while f_imgseq_extra_mask.ndim < has_f_imgseq_mask.ndim:
            f_imgseq_extra_mask = f_imgseq_extra_mask.unsqueeze(-1)
        has_f_imgseq_mask = has_f_imgseq_mask & f_imgseq_extra_mask
        if full_image_condition_enabled:
            fullimg_extra_mask = batch["mask"].get(
                "has_fullimg_mask", torch.zeros_like(has_img_mask)
            )
            fullimg_extra_mask = fullimg_extra_mask.to(
                device=device, dtype=torch.bool
            )
            if tuple(fullimg_extra_mask.shape) != (B, L):
                raise ValueError(
                    "Expected has_fullimg_mask shape (B,L), "
                    f"got {tuple(fullimg_extra_mask.shape)}"
                )
            has_fullimg_mask = has_img_mask & fullimg_extra_mask
        else:
            has_fullimg_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        # Preserve raw data availability before stochastic/task input masking.
        # Only explicit reconstruction sources may later use this broader mask
        # for geometry supervision.
        has_f_imgseq_available_mask = has_f_imgseq_mask.clone()
        # A real image does not imply that a hand bbox was detected.  Keep the
        # bbox-derived CLIFF camera condition per hand so missing detections do
        # not leak a dummy bbox into the reconstruction branch.
        has_bbx_mask = batch["mask"].get("has_bbx_mask")
        if has_bbx_mask is None:
            has_bbx_mask = torch.isfinite(batch["bbx_xys"]).all(dim=-1) & (
                batch["bbx_xys"][..., 2] > 0
            )
        has_cliffcam_condition_mask = combine_image_bbox_masks(
            has_img_mask,
            has_bbx_mask.to(device=device),
            B,
            L,
        )
        if "has_wrist_mask" in batch.get("mask", {}):
            has_wrist_mask = batch["mask"]["has_wrist_mask"].to(device=device, dtype=torch.bool)
        elif "wrist" in batch:
            has_wrist_mask = torch.isfinite(batch["wrist"]).all(dim=-1).to(device=device)
        else:
            has_wrist_mask = torch.zeros(B, L, 2, dtype=torch.bool, device=device)
        has_wrist_mask = has_wrist_mask & hand_valid_mask.to(device=device, dtype=torch.bool)
        # Structured generation CFG sampling below must be able to restore the
        # data-side availability after the legacy independent dropout draws.
        source_has_scene = has_scene.clone()
        source_has_wrist_mask = has_wrist_mask.clone()

        kp2d_input_scope = (
            cond_mask_cfg.get("kp2d_input_scope", "legacy")
            if cond_mask_cfg is not None
            else "legacy"
        )

        # Training: randomly mask conditions
        if train and cond_mask_cfg is not None: # TODO
            has_2d_mask = self._apply_kp2d_input_scope(
                has_2d_mask,
                batch,
                train=True,
                task_mode=None,
                scope=kp2d_input_scope,
            )
            mask_text_prob = cond_mask_cfg.get("mask_text_prob", {}).get(mode, 0.0)
            mask_text_scene_prob = cond_mask_cfg.get("mask_text_scene_prob", {}).get(mode, 0.0) # 新加的
            mask_2d_prob = get_mode_prob("mask_2d_prob", mode, 0.0)
            mask_wrist_prob = get_mode_prob("mask_wrist_prob", mode, 0.0)
            mask_img_prob = cond_mask_cfg.get("mask_img_prob", 0.0)
            mask_scene_prob_cfg = cond_mask_cfg.get("mask_scene_prob", 0.0)
            if isinstance(mask_scene_prob_cfg, DictConfig):
                mask_scene_prob = mask_scene_prob_cfg.get(mode, 0.0)
            else:
                mask_scene_prob = mask_scene_prob_cfg
            mask_cam_prob = get_mode_prob("mask_cam_prob", mode, 0.0)
            mask_cam_no_text_prob = get_mode_prob(
                "mask_cam_no_text_prob", mode, 0.0
            )
            regression_no_img_mask = cond_mask_cfg.get("regression_no_img_mask", False)
            mask_f_imgseq_prob = get_mode_prob("mask_f_imgseq_prob", mode, 0.0)
            mask_fullimg_prob = get_mode_prob("mask_fullimg_prob", mode, 0.0)
            visual_mask_uses_source_text = bool(
                cond_mask_cfg.get("visual_mask_uses_source_text", False)
            )

            # Jointly drop text and scene for generation-style masking.
            if mask_text_scene_prob > 0:
                drop_text_scene = (torch.rand(B) < mask_text_scene_prob).to(device)
                has_text = has_text & ~drop_text_scene
                has_scene = has_scene & ~drop_text_scene[:, None]

            # Mask text
            if mask_text_prob > 0:
                mask_text = (torch.rand(B) < mask_text_prob).to(device)
                has_text = has_text & ~mask_text
            
            if regression_no_img_mask and mode == "regression":
                mask_img_prob = 0
                mask_f_imgseq_prob = 0
                mask_fullimg_prob = 0
                # has_2d_mask[~batch["mask"]["2d_only"]] = True

            visual_mask_has_text = (
                source_has_text if visual_mask_uses_source_text else has_text
            )

            # Mask image (only if text is available)
            if mask_img_prob > 0:
                mask_img = (
                    visual_mask_has_text[:, None]
                    & (torch.rand(B) < mask_img_prob).to(device)[:, None]
                )
                has_f_imgseq_mask = apply_frame_drop(has_f_imgseq_mask, mask_img)
                has_fullimg_mask = apply_frame_drop(has_fullimg_mask, mask_img)
                has_cliffcam_condition_mask = apply_frame_drop(has_cliffcam_condition_mask, mask_img)
                has_2d_mask = apply_frame_drop(has_2d_mask, mask_img)

            # Mask image-sequence features.
            if mask_f_imgseq_prob > 0:
                mask_f_imgseq = (
                    visual_mask_has_text[:, None]
                    & (torch.rand(B) < mask_f_imgseq_prob).to(device)[:, None]
                )
                has_f_imgseq_mask = apply_frame_drop(has_f_imgseq_mask, mask_f_imgseq)

            # Independently drop the shared full-image PRoPE condition.
            if mask_fullimg_prob > 0:
                mask_fullimg = (
                    visual_mask_has_text[:, None]
                    & (torch.rand(B) < mask_fullimg_prob).to(device)[:, None]
                )
                has_fullimg_mask = apply_frame_drop(
                    has_fullimg_mask, mask_fullimg
                )

            # Independent temporal f_imgseq gaps for reconstruction/infill
            # training. This intentionally does not use the text/CFG gate.
            span_cfg = cond_mask_cfg.get("f_imgseq_span_mask", None)
            if span_cfg is not None:
                if isinstance(span_cfg, (DictConfig, dict)) and mode in span_cfg:
                    span_cfg = span_cfg.get(mode)
                if span_cfg is not None:
                    sample_scope = str(span_cfg.get("sample_scope", "no_text"))
                    if sample_scope == "no_text":
                        span_eligible = ~source_has_text
                    elif sample_scope == "text":
                        span_eligible = source_has_text
                    elif sample_scope == "all":
                        span_eligible = torch.ones_like(source_has_text)
                    else:
                        raise ValueError(
                            "f_imgseq span sample_scope must be 'no_text', 'text', or 'all', "
                            f"got {sample_scope!r}"
                        )
                    if (
                        str(span_cfg.get("hand_mode", "random_hand")) == "random_hand"
                        and has_f_imgseq_mask.ndim == 2
                    ):
                        has_f_imgseq_mask = has_f_imgseq_mask[:, :, None].expand(B, L, 2)
                    span_keep_mask = self.generate_f_imgseq_span_mask(
                        span_cfg,
                        has_f_imgseq_mask,
                        batch["length"],
                        eligible_mask=span_eligible,
                    )
                    has_f_imgseq_mask = has_f_imgseq_mask & span_keep_mask
                    # Opt-in infill training hides the same hand/frame's
                    # bbox-derived camera input, not the shared camera pose.
                    # Keep data-side bbox/GT and loss availability untouched.
                    local_span_keep = span_keep_mask
                    if local_span_keep.ndim == 2:
                        local_span_keep = local_span_keep[:, :, None]
                    if bool(span_cfg.get("mask_cliffcam", False)):
                        has_cliffcam_condition_mask = (
                            has_cliffcam_condition_mask & local_span_keep
                        )
                    if bool(span_cfg.get("mask_wrist", False)):
                        has_wrist_mask = has_wrist_mask & local_span_keep

            # Mask 2D keypoints independently of image features.
            if mask_2d_prob > 0:
                mask_2d = (torch.rand(B) < mask_2d_prob).to(device)[:, None]
                has_2d_mask = apply_frame_drop(has_2d_mask, mask_2d)

            # Opt-in whole-sample image-feature dropout for samples whose kp2d
            # condition survived scope filtering and stochastic kp2d dropout.
            # This deliberately runs after kp2d masking, is independent of the
            # text/CFG gate and regression_no_img_mask, and leaves scene,
            # bbox-derived CLIFF camera, and camera trajectory untouched.
            mask_f_imgseq_when_kp2d_kept_prob = get_mode_prob(
                "mask_f_imgseq_when_kp2d_kept_prob", mode, 0.0
            )
            has_f_imgseq_mask = (
                self.apply_kp2d_conditioned_f_imgseq_dropout(
                    has_f_imgseq_mask,
                    has_2d_mask,
                    mask_f_imgseq_when_kp2d_kept_prob,
                )
            )

            # Mask wrist trajectory independently of full 2D keypoints.
            if mask_wrist_prob > 0:
                mask_wrist = (torch.rand(B) < mask_wrist_prob).to(device)[:, None, None]
                has_wrist_mask = has_wrist_mask & ~mask_wrist

            # Mask scene only for samples without text.
            if mask_scene_prob > 0:
                mask_scene = (~has_text)[:, None] & (torch.rand(B) < mask_scene_prob).to(device)[:, None]
                has_scene = has_scene & ~mask_scene

            # Mask camera
            if mask_cam_prob > 0:
                mask_cam = (
                    visual_mask_has_text[:, None]
                    & (torch.rand(B) < mask_cam_prob).to(device)[:, None]
                )
                has_cam_mask = has_cam_mask & ~mask_cam

            # The legacy camera mask above only applies to text-bearing
            # samples.  Accumulated relative-C0 pose is a much stronger signal
            # than adjacent velocity, so reconstruction sources need an
            # independent dropout knob to prevent an always-on camera shortcut.
            if mask_cam_no_text_prob > 0:
                mask_cam_no_text = (
                    (~source_has_text)[:, None]
                    & (torch.rand(B) < mask_cam_no_text_prob).to(device)[:, None]
                )
                has_cam_mask = has_cam_mask & ~mask_cam_no_text

            # Opt-in, inference-matched CFG states for explicit generation
            # sources. Reconstruction sources retain every legacy mask above.
            # Applying this last makes the three states mutually exclusive
            # instead of relying on independent text/wrist/visual Bernoulli
            # draws that may never produce the actual sampling-time uncond.
            generation_cfg_states = cond_mask_cfg.get(
                "generation_cfg_states", {}
            )
            if bool(generation_cfg_states.get("enabled", False)):
                state_ids = torch.full(
                    (B,),
                    GENERATION_CFG_STATE_INELIGIBLE,
                    dtype=torch.long,
                    device=device,
                )
                if mode == "diffusion":
                    is_reconstruction_source = batch.get(
                        "is_reconstruction_source"
                    )
                    if is_reconstruction_source is None:
                        raise KeyError(
                            "generation_cfg_states requires "
                            "is_reconstruction_source on every training sample"
                        )
                    is_reconstruction_source = self._as_sample_bool_mask(
                        is_reconstruction_source,
                        B,
                        device,
                        "is_reconstruction_source",
                    )
                    generation_source = ~is_reconstruction_source
                    state_ids = sample_generation_cfg_state_ids(
                        generation_source,
                        generation_cfg_states,
                    )

                    # A generation package without usable text cannot realize
                    # either text-bearing state. Treat it as the true base
                    # condition rather than silently restoring empty text.
                    state_ids[
                        generation_source & ~source_has_text
                    ] = GENERATION_CFG_STATE_SCENE_ONLY
                    text_scene = (
                        state_ids == GENERATION_CFG_STATE_TEXT_SCENE
                    )
                    text_wrist_scene = (
                        state_ids == GENERATION_CFG_STATE_TEXT_WRIST_SCENE
                    )
                    scene_only = (
                        state_ids == GENERATION_CFG_STATE_SCENE_ONLY
                    )
                    text_state = text_scene | text_wrist_scene

                    has_text = torch.where(
                        generation_source,
                        source_has_text & text_state,
                        has_text,
                    )
                    gen_scene_mask = source_has_scene
                    text_only_drop_scene_prob = float(
                        generation_cfg_states.get("text_only_drop_scene_prob", 0.0) or 0.0
                    )
                    if text_only_drop_scene_prob > 0.0:
                        drop_scn_on_txt = (
                            generation_source
                            & has_text
                            & (torch.rand(B, device=device) < text_only_drop_scene_prob)
                        )
                        gen_scene_mask = gen_scene_mask & (~drop_scn_on_txt[:, None])
                    has_scene = replace_samples(
                        has_scene,
                        gen_scene_mask,
                        generation_source,
                    )
                    has_2d_mask = apply_frame_drop(
                        has_2d_mask, generation_source
                    )
                    has_f_imgseq_mask = apply_frame_drop(
                        has_f_imgseq_mask, generation_source
                    )
                    has_fullimg_mask = apply_frame_drop(
                        has_fullimg_mask, generation_source
                    )
                    has_cliffcam_condition_mask = apply_frame_drop(
                        has_cliffcam_condition_mask, generation_source
                    )
                    has_cam_mask = apply_frame_drop(
                        has_cam_mask, generation_source
                    )
                    has_wrist_mask = replace_samples(
                        has_wrist_mask,
                        source_has_wrist_mask
                        & text_wrist_scene[:, None, None],
                        generation_source,
                    )
                condition_mask["generation_cfg_state"] = state_ids

        # Inference: task-specific masking
        test_mode = None
        if not train:
            # Task mode: from batch or config
            test_mode = batch.get("mode", self.test_mode)
            uses_text_windows = batch.get("text_frame_mask") is not None
            if test_mode in ("generation", "generation_cliffcam", "generation_wrist"):
                # A text window opts into mixed condition composition: retain
                # the caller's existing per-frame visual masks while localizing
                # text in cross-attention. Legacy generation without a window
                # remains text/scene-only.
                if not uses_text_windows:
                    has_f_imgseq_mask = torch.zeros_like(has_f_imgseq_mask)
                    has_fullimg_mask = torch.zeros_like(has_fullimg_mask)
                    has_cliffcam_condition_mask = torch.zeros_like(has_cliffcam_condition_mask)
                    has_cam_mask = torch.zeros_like(has_cam_mask)
                    if test_mode != "generation_wrist":
                        has_wrist_mask = torch.zeros_like(has_wrist_mask)
                    # Keep scene and text for generation
            elif test_mode == "reconstruction":
                # Reconstruction: image/bbox/camera plus scene. 2D keypoints are
                # controlled by config; wrist/MANO0 are removed below as part
                # of the fixed reconstruction input contract.
                has_text = torch.zeros(B).bool().to(device)

            has_2d_mask = self._apply_kp2d_input_scope(
                has_2d_mask,
                batch,
                train=False,
                task_mode=("condition_composition" if uses_text_windows else test_mode),
                scope=kp2d_input_scope,
            )

            mask_2d_prob = get_mode_prob("mask_2d_prob", test_mode, 0.0)
            if mask_2d_prob > 0:
                mask_2d = (torch.rand(B) < mask_2d_prob).to(device)[:, None]
                has_2d_mask = has_2d_mask & ~mask_2d

            mask_wrist_prob = get_mode_prob("mask_wrist_prob", test_mode, 0.0)
            if mask_wrist_prob > 0:
                mask_wrist = (torch.rand(B) < mask_wrist_prob).to(device)[:, None, None]
                has_wrist_mask = has_wrist_mask & ~mask_wrist

        if self.model_cfg.get("language_scene_only", False):
            has_coord = torch.zeros_like(has_coord)
            has_wrist_mask = torch.zeros_like(has_wrist_mask)
            has_2d_mask = torch.zeros_like(has_2d_mask)
            has_cam_mask = torch.zeros_like(has_cam_mask)
            has_f_imgseq_mask = torch.zeros_like(has_f_imgseq_mask)
            has_fullimg_mask = torch.zeros_like(has_fullimg_mask)
            has_cliffcam_condition_mask = torch.zeros_like(has_cliffcam_condition_mask)

        # The reconstruction input contract has no wrist trajectory. Apply the
        # same rule to explicit reconstruction-source training examples and to
        # reconstruction inference; text/generation_wrist behavior is retained.
        has_wrist_mask = self._apply_reconstruction_wrist_policy(
            has_wrist_mask,
            batch,
            train=train,
            task_mode=test_mode if not train else None,
        )
        condition_mask["has_wrist_input_mask"] = has_wrist_mask.clone()
        condition_mask["has_cliffcam_input_mask"] = has_cliffcam_condition_mask.clone()

        # Per-modality condition existence for cond/uncond branches.
        # uncond branch is explicit null-condition (all zeros).
        f_condition_exists = {}
        for k in self.pipeline.args.in_attr:
            if k == "kp2d":
                f_condition_exists[k] = has_2d_mask.clone()
            elif k == "f_cliffcam":
                f_condition_exists[k] = has_cliffcam_condition_mask.clone()
            elif k == "f_imgseq":
                f_condition_exists[k] = has_f_imgseq_mask.clone()
            elif k in ["f_cam_angvel", "f_cam_tvel"]:
                f_condition_exists[k] = has_cam_mask.clone()
            elif k == "wrist":
                f_condition_exists[k] = has_wrist_mask.clone()
        if full_image_condition_enabled:
            f_condition_exists["full_img"] = has_fullimg_mask.clone()
            condition_mask["has_fullimg_input_mask"] = has_fullimg_mask.clone()
        has_f_imgseq_input_mask = f_condition_exists["f_imgseq"]
        if has_f_imgseq_input_mask.ndim == 2:
            has_f_imgseq_input_mask = has_f_imgseq_input_mask[:, :, None].expand(B, L, 2)
        if has_f_imgseq_input_mask.shape != (B, L, 2):
            raise ValueError(
                "Expected f_imgseq input mask shape (B,L) or (B,L,2), "
                f"got {tuple(has_f_imgseq_input_mask.shape)}"
            )
        condition_mask["has_f_imgseq_input_mask"] = has_f_imgseq_input_mask
        has_f_imgseq_available_mask = has_f_imgseq_available_mask.to(
            device=device, dtype=torch.bool
        )
        if has_f_imgseq_available_mask.ndim == 2:
            has_f_imgseq_available_mask = has_f_imgseq_available_mask[:, :, None].expand(B, L, 2)
        if has_f_imgseq_available_mask.shape != (B, L, 2):
            raise ValueError(
                "Expected f_imgseq availability mask shape (B,L) or (B,L,2), "
                f"got {tuple(has_f_imgseq_available_mask.shape)}"
            )
        has_f_imgseq_supervision_mask = self.resolve_f_imgseq_supervision_mask(
            has_f_imgseq_available_mask,
            has_f_imgseq_input_mask,
            batch.get("is_reconstruction_source"),
            train=train,
            policy=(
                cond_mask_cfg.get(
                    "f_imgseq_supervision_policy", "reconstruction_available"
                )
                if cond_mask_cfg is not None
                else "reconstruction_available"
            ),
        )
        condition_mask["has_f_imgseq_supervision_mask"] = has_f_imgseq_supervision_mask
        batch["condition_mask"] = condition_mask
        self._gate_mano0_condition_by_f_imgseq(
            batch,
            has_f_imgseq_input_mask,
        )
        self._apply_reconstruction_mano0_policy(
            batch,
            train=train,
            task_mode=test_mode if not train else None,
        )
        pipeline_args = self.pipeline.args
        cfg_consistent_uncond_features = bool(
            pipeline_args.get("cfg_consistent_uncond_features", False)
            if hasattr(pipeline_args, "get")
            else getattr(pipeline_args, "cfg_consistent_uncond_features", False)
        )
        cfg_preserve_in_uncond = (
            pipeline_args.get("cfg_preserve_in_uncond", [])
            if hasattr(pipeline_args, "get")
            else getattr(pipeline_args, "cfg_preserve_in_uncond", [])
        ) or []
        f_uncond_exists = build_cfg_uncond_exists(
            f_condition_exists,
            consistent_features=cfg_consistent_uncond_features,
            preserve=cfg_preserve_in_uncond,
        )
        # Legacy checkpoints paired conditional feature values with zero-valued
        # existence flags. Keep that behavior behind the default-off switch;
        # corrected experiments use the same mask for values and flags.
        f_uncond_feature_exists = (
            f_uncond_exists
            if cfg_consistent_uncond_features
            else f_condition_exists
        )

        if getattr(self, "motion_camera_prope", False):
            geometry_valid = batch["camera_geometry_valid"] & length_to_mask(batch["length"], L).to(device)
            for output_key, exists in (("camera_valid", f_condition_exists),
                                       ("camera_valid_uncond", f_uncond_feature_exists)):
                valid = geometry_valid.clone()
                for key in ("f_cam_angvel", "f_cam_tvel"):
                    valid = valid & exists.get(key, torch.zeros_like(valid))
                batch[output_key] = valid

        # Embed frame-level conditions
        # Strategy: Process each hand separately, sum per-hand conditions, then concat
        length = batch["length"]

        # Per-hand condition dicts (will be summed per hand, then concatenated)
        f_cond_left_dict = {}   # Conditions for left hand
        f_cond_right_dict = {}  # Conditions for right hand
        f_uncond_left_dict = {}
        f_uncond_right_dict = {}

        # Shared condition dicts (will be added to both hands)
        f_cond_shared_dict = {}
        f_uncond_shared_dict = {}

        for k in self.pipeline.args.in_attr:
            if k == "kp2d":
                # 2D keypoints (dual hands) - per-hand condition
                kp2d = batch["kp2d"]  # (B, L, 2, 21, 3), normalized xy + visibility
                B_kp, L_kp, num_hands, num_joints, num_channels = kp2d.shape
                assert num_channels == 3, f"Expected normalized kp2d with 3 channels, got {tuple(kp2d.shape)}"

                # Process each hand separately
                for hand_idx, hand_name in enumerate(["left", "right"]):
                    kp_hand = kp2d[:, :, hand_idx].clone()  # (B, L, 21, 3)
                    visible_mask = kp_hand[..., [2]] > 0.5  # (B, L, 21, 1)
                    kp_hand = kp_hand * visible_mask
                    kp_hand[~visible_mask[..., 0]] = 0

                    # Embed keypoints
                    f_kp = self.learned_pos_linear(kp_hand[..., :2])  # (B, L, 21, 32)
                    f_kp = (
                        f_kp * visible_mask
                        + self.learned_pos_params.repeat(B_kp, L_kp, 1, 1) * ~visible_mask
                    )
                    f_kp = self.embed_kp2d(f_kp.view(B_kp, L_kp, -1))  # (B, L, latent_dim)

                    cond_mask = f_condition_exists["kp2d"][:, :, None]
                    uncond_mask = f_uncond_feature_exists["kp2d"][:, :, None]
                    f_kp_cond = f_kp * cond_mask.float()
                    f_kp_uncond = f_kp * uncond_mask.float()

                    if hand_name == "left":
                        f_cond_left_dict["kp2d"] = f_kp_cond
                        f_uncond_left_dict["kp2d"] = f_kp_uncond
                    else:
                        f_cond_right_dict["kp2d"] = f_kp_cond
                        f_uncond_right_dict["kp2d"] = f_kp_uncond

            elif k == "f_cliffcam":
                # Cliff cam (dual hands) - per-hand condition
                f_cliffcam = batch["f_cliffcam"]  # (B, L, 2, 3)

                for hand_idx, hand_name in enumerate(["left", "right"]):
                    f_cliffcam_hand = f_cliffcam[:, :, hand_idx, :]  # (B, L, 3)
                    f_cliffcam_embed = self.cliffcam_embedder(f_cliffcam_hand)  # (B, L, latent_dim)

                    cond_mask = select_hand_mask(f_condition_exists["f_cliffcam"], hand_idx)[:, :, None]
                    uncond_mask = select_hand_mask(f_uncond_feature_exists["f_cliffcam"], hand_idx)[:, :, None]
                    f_cliffcam_cond = f_cliffcam_embed * cond_mask.float()
                    f_cliffcam_uncond = f_cliffcam_embed * uncond_mask.float()

                    if hand_name == "left":
                        f_cond_left_dict["f_cliffcam"] = f_cliffcam_cond
                        f_uncond_left_dict["f_cliffcam"] = f_cliffcam_uncond
                    else:
                        f_cond_right_dict["f_cliffcam"] = f_cliffcam_cond
                        f_uncond_right_dict["f_cliffcam"] = f_cliffcam_uncond

            elif k == "wrist":
                # Wrist trajectory (dual hands): normalized xy.
                wrist = batch["wrist"]  # (B, L, 2, 2)

                for hand_idx, hand_name in enumerate(["left", "right"]):
                    wrist_hand = wrist[:, :, hand_idx, :]
                    wrist_embed = self.wrist_embedder(wrist_hand)

                    cond_mask = select_hand_mask(f_condition_exists["wrist"], hand_idx)[:, :, None]
                    uncond_mask = select_hand_mask(f_uncond_feature_exists["wrist"], hand_idx)[:, :, None]
                    wrist_cond = wrist_embed * cond_mask.float()
                    wrist_uncond = wrist_embed * uncond_mask.float()

                    if hand_name == "left":
                        f_cond_left_dict["wrist"] = wrist_cond
                        f_uncond_left_dict["wrist"] = wrist_uncond
                    else:
                        f_cond_right_dict["wrist"] = wrist_cond
                        f_uncond_right_dict["wrist"] = wrist_uncond

            elif k == "f_cam_angvel":
                # Camera angular velocity - shared condition (same for both hands)
                f_cam_angvel = batch["f_cam_angvel"]  # (B, L, 6)
                f_cam_angvel = self.cam_angvel_embedder(f_cam_angvel)
                cond_mask = f_condition_exists["f_cam_angvel"][:, :, None]
                uncond_mask = f_uncond_feature_exists["f_cam_angvel"][:, :, None]
                f_cond_shared_dict["f_cam_angvel"] = f_cam_angvel * cond_mask.float()
                f_uncond_shared_dict["f_cam_angvel"] = f_cam_angvel * uncond_mask.float()

            elif k == "f_cam_tvel":
                # Camera translation velocity - shared condition (same for both hands)
                f_cam_tvel = batch["f_cam_tvel"]  # (B, L, 3)
                f_cam_tvel = self.cam_tvel_embedder(f_cam_tvel)
                cond_mask = f_condition_exists["f_cam_tvel"][:, :, None]
                uncond_mask = f_uncond_feature_exists["f_cam_tvel"][:, :, None]
                f_cond_shared_dict["f_cam_tvel"] = f_cam_tvel * cond_mask.float()
                f_uncond_shared_dict["f_cam_tvel"] = f_cam_tvel * uncond_mask.float()

            elif k == "f_imgseq":
                # Image sequence features (dual hands) - per-hand condition
                if "f_imgseq" in batch:
                    f_imgseq = batch["f_imgseq"]  # (B, L, 2, 1024) - [left, right]
                    B, L, num_hands, C = f_imgseq.shape

                    for hand_idx, hand_name in enumerate(["left", "right"]):
                        f_imgseq_hand = f_imgseq[:, :, hand_idx, :]  # (B, L, 1024)

                        # Reshape for embedding: (B, L, 1024) -> (B*L, 1024)
                        f_imgseq_hand = rearrange(f_imgseq_hand, 'b l c -> (b l) c')

                        # Project to latent_dim: (B*L, 1024) -> (B*L, latent_dim)
                        f_imgseq_hand = self.imgseq_embedder(f_imgseq_hand)

                        # Reshape back: (B*L, latent_dim) -> (B, L, latent_dim)
                        f_imgseq_hand = rearrange(f_imgseq_hand, '(b l) d -> b l d', b=B, l=L)

                        cond_mask = select_hand_mask(f_condition_exists["f_imgseq"], hand_idx)[:, :, None]
                        uncond_mask = select_hand_mask(f_uncond_feature_exists["f_imgseq"], hand_idx)[:, :, None]
                        f_imgseq_cond = f_imgseq_hand * cond_mask.float()
                        f_imgseq_uncond = f_imgseq_hand * uncond_mask.float()

                        if hand_name == "left":
                            f_cond_left_dict["f_imgseq"] = f_imgseq_cond
                            f_uncond_left_dict["f_imgseq"] = f_imgseq_uncond
                        else:
                            f_cond_right_dict["f_imgseq"] = f_imgseq_cond
                            f_uncond_right_dict["f_imgseq"] = f_imgseq_uncond

        if full_image_condition_enabled:
            for required_key in (
                "f_fullimg_patches",
                "fullimg_image_sizes",
                "T_w2c_raw",
                "K_fullimg",
            ):
                if required_key not in batch:
                    raise KeyError(
                        "Full-image PRoPE condition is enabled but "
                        f"{required_key} is missing"
                    )
            fullimg_mask = f_condition_exists["full_img"]
            fullimg_condition = self.full_image_conditioner(
                batch["f_fullimg_patches"],
                viewmats=batch["T_w2c_raw"],
                intrinsics=batch["K_fullimg"],
                image_sizes=batch["fullimg_image_sizes"],
                frame_mask=fullimg_mask,
                grid_shape=self.full_image_grid_shape,
            )
            f_cond_shared_dict["full_img"] = fullimg_condition
            fullimg_uncond_mask = f_uncond_feature_exists["full_img"]
            while fullimg_uncond_mask.ndim < fullimg_condition.ndim:
                fullimg_uncond_mask = fullimg_uncond_mask.unsqueeze(-1)
            f_uncond_shared_dict["full_img"] = (
                fullimg_condition * fullimg_uncond_mask.to(
                    dtype=fullimg_condition.dtype
                )
            )

        # Apply condition-existence embedding in a unified pass after all masking.
        if self.use_cond_exists_as_input:
            for k in self.pipeline.args.in_attr:
                if k not in f_condition_exists or k not in self.cond_exists_embedder:
                    continue
                cond_exist = f_condition_exists[k][:, :, None].float()
                uncond_exist = f_uncond_exists[k][:, :, None].float()

                if k in f_cond_left_dict:
                    cond_exist = select_hand_mask(f_condition_exists[k], 0)[:, :, None].float()
                    uncond_exist = select_hand_mask(f_uncond_exists[k], 0)[:, :, None].float()
                    f_cond_left_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_cond_left_dict[k], cond_exist], dim=-1)
                    )
                    f_uncond_left_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_uncond_left_dict[k], uncond_exist], dim=-1)
                    )
                if k in f_cond_right_dict:
                    cond_exist = select_hand_mask(f_condition_exists[k], 1)[:, :, None].float()
                    uncond_exist = select_hand_mask(f_uncond_exists[k], 1)[:, :, None].float()
                    f_cond_right_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_cond_right_dict[k], cond_exist], dim=-1)
                    )
                    f_uncond_right_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_uncond_right_dict[k], uncond_exist], dim=-1)
                    )
                if k in f_cond_shared_dict:
                    f_cond_shared_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_cond_shared_dict[k], cond_exist], dim=-1)
                    )
                    f_uncond_shared_dict[k] = self.cond_exists_embedder[k](
                        torch.cat([f_uncond_shared_dict[k], uncond_exist], dim=-1)
                    )

        camera_condition_embedding_scale = float(
            getattr(self, "camera_condition_embedding_scale", 1.0)
        )
        if camera_condition_embedding_scale != 1.0:
            for key in self.condition_source["camera"]:
                if key in f_cond_shared_dict:
                    f_cond_shared_dict[key] = (
                        f_cond_shared_dict[key]
                        * camera_condition_embedding_scale
                    )
                    f_uncond_shared_dict[key] = (
                        f_uncond_shared_dict[key]
                        * camera_condition_embedding_scale
                    )

        # Sum conditions per hand
        f_cond_left = sum(f_cond_left_dict.values()) if f_cond_left_dict else torch.zeros(B, L, self.latent_dim).to(device)
        f_cond_right = sum(f_cond_right_dict.values()) if f_cond_right_dict else torch.zeros(B, L, self.latent_dim).to(device)
        f_uncond_left = sum(f_uncond_left_dict.values()) if f_uncond_left_dict else torch.zeros(B, L, self.latent_dim).to(device)
        f_uncond_right = sum(f_uncond_right_dict.values()) if f_uncond_right_dict else torch.zeros(B, L, self.latent_dim).to(device)

        # Add shared conditions to both hands
        f_cond_shared = sum(f_cond_shared_dict.values()) if f_cond_shared_dict else torch.zeros(B, L, self.latent_dim).to(device)
        f_uncond_shared = sum(f_uncond_shared_dict.values()) if f_uncond_shared_dict else torch.zeros(B, L, self.latent_dim).to(device)

        f_cond_left = f_cond_left + f_cond_shared
        f_cond_right = f_cond_right + f_cond_shared
        f_uncond_left = f_uncond_left + f_uncond_shared
        f_uncond_right = f_uncond_right + f_uncond_shared

        left_valid = hand_valid_mask[:, :, 0:1].float()
        right_valid = hand_valid_mask[:, :, 1:2].float()
        f_cond_left = f_cond_left * left_valid
        f_cond_right = f_cond_right * right_valid
        f_uncond_left = f_uncond_left * left_valid
        f_uncond_right = f_uncond_right * right_valid

        # Concatenate left and right hand conditions
        f_cond = torch.cat([f_cond_left, f_cond_right], dim=-1)  # (B, L, latent_dim*2)
        f_uncond = torch.cat([f_uncond_left, f_uncond_right], dim=-1)  # (B, L, latent_dim*2)

        batch["f_cond"] = f_cond
        batch["f_uncond"] = f_uncond

        # Keep modality tensors present and apply sample-level masking instead of
        # deleting whole branches with `None`, which is fragile under DDP.  这里改了，如果这个sample就是不要text或者scene的话，这里置0而不是不传
        has_scene_sample = has_scene.reshape(B, -1).all(dim=1)
        batch["has_scene_sample"] = has_scene_sample
        batch["has_text_sample"] = has_text
        batch["has_coord_sample"] = has_coord & has_text

        if batch.get("scene_tokens") is not None:
            scene_scale = has_scene_sample.to(
                dtype=batch["scene_tokens"].dtype,
                device=batch["scene_tokens"].device,
            ).view(B, 1, 1, 1)
            batch["scene_tokens"] = batch["scene_tokens"] * scene_scale

        if batch.get("encoded_text") is not None:
            # T4 changes content only, after all original mask decisions. In
            # particular has_text still governs visual/coordinate availability.
            semantic_ablation = self.model_cfg.get("semantic_text_ablation", {})
            if semantic_ablation.get("enabled", False):
                from model.utils.semantic_text_ablation import geometry_only_text_embedding
                batch["encoded_text"] = geometry_only_text_embedding(
                    batch, semantic_ablation["cache_root"]
                )
            text_scale = has_text.to(
                dtype=batch["encoded_text"].dtype,
                device=batch["encoded_text"].device,
            ).view(B, 1, 1)
            batch["encoded_text"] = batch["encoded_text"] * text_scale

        self._apply_mano0_dropout(batch, train=train)
        if self.model_cfg.get("language_scene_only", False) and batch.get("mano0_tokens") is not None:
            batch["mano0_tokens"] = self.mano0_empty_token.expand(B, -1, -1).to(batch["mano0_tokens"])
            if batch.get("mano0_input_mask") is not None:
                batch["mano0_input_mask"] = torch.zeros_like(batch["mano0_input_mask"])


        # Prepare motion
        vis_mask = length_to_mask(length, L)
        motion = batch["target_x"] * vis_mask[..., None]
        batch["motion"] = motion

        return batch
