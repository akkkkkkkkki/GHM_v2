"""Conditioning preparation and stochastic mask builders."""
from model.conditioning.camera_and_cfg import (
    GENERATION_CFG_STATE_INELIGIBLE,
    GENERATION_CFG_STATE_SCENE_ONLY,
    GENERATION_CFG_STATE_TEXT_SCENE,
    GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
    HAND_21_PARENTS,
    TARGET_XY_PATTERN,
    add_camera_condition_noise,
    build_cfg_uncond_exists,
    camera_relative_c0_condition,
    combine_image_bbox_masks,
    maybe_augment_camera_condition_noise,
    sample_generation_cfg_state_ids,
    should_prepare_scene_tokens,
)
from model.conditioning.mask_mixin import ConditionMaskMixin
from model.conditioning.obs_prep_mixin import ObservationPrepMixin

__all__ = [
    "ConditionMaskMixin",
    "ObservationPrepMixin",
    "GENERATION_CFG_STATE_INELIGIBLE",
    "GENERATION_CFG_STATE_SCENE_ONLY",
    "GENERATION_CFG_STATE_TEXT_SCENE",
    "GENERATION_CFG_STATE_TEXT_WRIST_SCENE",
    "HAND_21_PARENTS",
    "TARGET_XY_PATTERN",
    "add_camera_condition_noise",
    "build_cfg_uncond_exists",
    "camera_relative_c0_condition",
    "combine_image_bbox_masks",
    "maybe_augment_camera_condition_noise",
    "sample_generation_cfg_state_ids",
    "should_prepare_scene_tokens",
]
