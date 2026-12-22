"""GENHAND LightningModule orchestrating dual-mode training, validation, and inference."""
from collections import defaultdict, deque
import math
import os
from pathlib import Path
from omegaconf import DictConfig
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from hydra.utils import instantiate
from timm.models.vision_transformer import Mlp

from model.utils import numpy_compat  # noqa: F401
from model.conditioning.camera_and_cfg import (
    GENERATION_CFG_STATE_INELIGIBLE,
    GENERATION_CFG_STATE_SCENE_ONLY,
    GENERATION_CFG_STATE_TEXT_SCENE,
    GENERATION_CFG_STATE_TEXT_WRIST_SCENE,
    HAND_21_PARENTS,
    TARGET_XY_PATTERN,
    _camera_condition_noise_seed,
    _camera_relative_c0_condition_impl,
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
from model.diagnostics.monitor_mixin import DiagnosticsMixin
from model.frontends.online_mixin import OnlineFrontendMixin
from model.hand_pipeline import masked_mean_grouping
from model.network.layer import zero_module
from model.network.motion_camera import build_motion_camera_projection
from model.network.projective_rope import FullImagePRoPEConditioner
from model.online_imgseq import (
    resolve_online_imgseq_config,
    resolve_online_imgseq_feature_dim,
)
from model.pred_cam_checkpoint import (
    build_pred_cam_metadata,
    direct_pred_cam_output_biases,
    validate_pred_cam_checkpoint,
)
from model.utils.bbx_augmentation import maybe_augment_bbx_batch
from model.utils.geo_transform import get_bbx_xys, normalize_kp2d
from model.utils.gvhmr import compute_bbox_info_bedlam
from model.utils.net_utils import length_to_mask
from model.utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d


class GENHAND(
    OnlineFrontendMixin,
    ObservationPrepMixin,
    ConditionMaskMixin,
    DiagnosticsMixin,
    pl.LightningModule,
):
    """
    GENHAND: Hand Motion Generation, Infilling, and Reconstruction Model.

    Supports dual-mode training (regression + diffusion) with unified condition masking.
    """

    def __init__(
        self,
        pipeline,           # HandDiffusion pipeline config
        optimizer=None,
        scheduler=None,
        model_cfg=None,
        ignored_weights_prefix=["mano_layer", "pipeline.endecoder"],
    ):
        super().__init__()

        # Main components
        if isinstance(pipeline, DictConfig):
            # It's a Hydra config, need to instantiate it
            self.pipeline = instantiate(pipeline)
        else:
            # Already instantiated (e.g., passed directly in code)
            self.pipeline = pipeline
        self.endecoder = self.pipeline.endecoder  # MANOEnDecoder
        self.scene_encoder = self.pipeline.scene_encoder  # SceneEncoder

        # Optimizer and scheduler
        self.optimizer = instantiate(optimizer, _partial_=True) if optimizer else None
        self.scheduler = scheduler
        self.model_cfg = model_cfg

        # Training modes
        self.train_modes = model_cfg.get("train_modes", ["regression", "diffusion"])
        if isinstance(self.train_modes, str):
            self.train_modes = [self.train_modes]
        # Opt-in source routing: explicit generation/text sources contribute
        # diffusion loss only, while reconstruction/infill sources retain both
        # configured modes.  Dataset identity, not sampled caption dropout,
        # controls this distinction through is_reconstruction_source.
        self.generation_sources_diffusion_only = bool(
            model_cfg.get("generation_sources_diffusion_only", False)
        )
        if (
            self.generation_sources_diffusion_only
            and "diffusion" not in self.train_modes
        ):
            raise ValueError(
                "generation_sources_diffusion_only requires diffusion in train_modes"
            )
        default_val_loss_tasks = {
            "regression": "reconstruction",
            "diffusion": "generation",
        }
        val_loss_tasks = model_cfg.get("val_loss_tasks", default_val_loss_tasks)
        self.val_loss_tasks = {
            str(mode): str(task_mode)
            for mode, task_mode in val_loss_tasks.items()
        }

        # Options
        self.ignored_weights_prefix = ignored_weights_prefix
        self.timing = os.environ.get("DEBUG_TIMING", "FALSE").upper() in {"1", "TRUE", "YES", "ON"}
        self.timing_every = max(int(os.environ.get("DEBUG_TIMING_EVERY", "10")), 1)
        self.online_hamer_cfg = model_cfg.get("online_hamer", {})
        self.online_da3_cfg = model_cfg.get("online_da3", {})
        self.full_image_condition_cfg = (
            model_cfg.get("full_image_condition", {}) or {}
        )
        self.full_image_condition_enabled = bool(
            self.full_image_condition_cfg.get("enabled", False)
        )
        self.online_imgseq_encoder, self.online_imgseq_cfg = (
            resolve_online_imgseq_config(model_cfg)
        )
        self.online_imgseq_feature_dim = resolve_online_imgseq_feature_dim(
            self.online_imgseq_encoder,
            self.online_imgseq_cfg,
        )
        self.camera_condition_mode = str(
            model_cfg.get("camera_condition_mode", "adjacent_velocity")
        )
        if self.camera_condition_mode not in {
            "adjacent_velocity",
            "relative_c0_pose",
        }:
            raise ValueError(
                "camera_condition_mode must be 'adjacent_velocity' or "
                f"'relative_c0_pose', got {self.camera_condition_mode!r}"
            )
        self.camera_condition_embedding_scale = float(
            model_cfg.get("camera_condition_embedding_scale", 1.0)
        )
        if self.camera_condition_embedding_scale < 0.0:
            raise ValueError(
                "camera_condition_embedding_scale must be non-negative, got "
                f"{self.camera_condition_embedding_scale}"
            )
        self.camera_condition_noise_augmentation_cfg = model_cfg.get(
            "camera_condition_noise_augmentation"
        )
        # Evaluation-only ablation hook. Environment variables keep the
        # checkpoint's resolved architecture/configuration unchanged.
        self.camera_condition_noise_rot6d_std = float(
            os.environ.get("GENHAND_CAMERA_CONDITION_NOISE_ROT6D_STD", "0")
        )
        self.camera_condition_noise_translation_std = float(
            os.environ.get("GENHAND_CAMERA_CONDITION_NOISE_TRANSLATION_STD", "0")
        )
        self.camera_condition_noise_seed = int(
            os.environ.get("GENHAND_CAMERA_CONDITION_NOISE_SEED", "20260917")
        )
        self.camera_condition_noise_config = {
            "rotation_6d_std": self.camera_condition_noise_rot6d_std,
            "translation_std_m": self.camera_condition_noise_translation_std,
            "seed": self.camera_condition_noise_seed,
            "location": "raw f_cam_angvel/f_cam_tvel before camera MLP",
        }
        configured_imgseq_dim = int(
            model_cfg.get("f_imgseq_dim", self.online_imgseq_feature_dim)
        )
        if configured_imgseq_dim != self.online_imgseq_feature_dim:
            raise ValueError(
                f"f_imgseq_dim={configured_imgseq_dim} does not match the "
                f"{self.online_imgseq_encoder} frontend dimension "
                f"{self.online_imgseq_feature_dim}"
            )
        self.f_imgseq_dim = configured_imgseq_dim
        # Kept inside an ordinary dict after lazy construction so the frozen
        # frontend is neither optimized nor serialized in GENHAND ckpts.
        self._online_hamer_runtime = None
        self._online_wilor_runtime = None
        self._online_da3_runtime = None
        self._scene_condition_status_announced = set()

        # Test/Inference mode: "generation" or "reconstruction"
        self.test_mode = model_cfg.get("test_mode", "reconstruction")
        self.reconstruction_inference_mode = str(
            model_cfg.get("reconstruction_inference_mode", "regression")
        )
        if self.reconstruction_inference_mode not in ("regression", "diffusion"):
            raise ValueError(
                "reconstruction_inference_mode must be 'regression' or 'diffusion', "
                f"got {self.reconstruction_inference_mode!r}"
            )

        # Text encoder (T5)
        if "text_encoder" in model_cfg:
            self.use_text_encoder = True
            self.max_text_len = model_cfg.text_encoder.max_text_len # 77，是因为

            if model_cfg.text_encoder.get("load_llm", False):
                text_encoder, self.tokenizer = self.load_and_freeze_llm(
                    model_cfg.text_encoder
                )
                # Note: text_encoder will be moved to correct device when model.to(device) is called
                self.text_encoder = [text_encoder]  # 用list包装不用被ckpt导出
            else:
                self.text_encoder = self.tokenizer = None
        else:
            self.use_text_encoder = False

        # Condition dimensions (per hand)
        self.f_condition_dim = {
            "kp2d": (21, 2),           # 21 keypoints, 2D coordinates
            "f_cliffcam": (3,),        # Camera intrinsics
            "f_cam_angvel": (6,),      # Camera angular velocity
            "f_cam_tvel": (3,),        # Camera translation velocity
            "f_imgseq": (self.f_imgseq_dim,),  # Online/cached image features
            "wrist": (2,),             # Normalized wrist xy
        }

        # Condition embedders (for frame-level conditions)
        dropout = self.pipeline.args_denoiser.get("dropout", 0.1)
        latent_dim = self.pipeline.args_denoiser.get("latent_dim", 512)
        self.latent_dim = latent_dim
        transformer_dim = latent_dim * 2

        self.full_image_input_size = tuple(
            int(value)
            for value in self.full_image_condition_cfg.get(
                "input_size", [224, 224]
            )
        )
        self.full_image_grid_shape = tuple(
            int(value)
            for value in self.full_image_condition_cfg.get(
                "spatial_grid", [4, 4]
            )
        )
        if len(self.full_image_input_size) != 2 or any(
            value <= 0 for value in self.full_image_input_size
        ):
            raise ValueError(
                "full_image_condition.input_size must contain two positive integers"
            )
        if len(self.full_image_grid_shape) != 2 or any(
            value <= 0 for value in self.full_image_grid_shape
        ):
            raise ValueError(
                "full_image_condition.spatial_grid must contain two positive integers"
            )
        scene_patch_size = int(getattr(self.scene_encoder, "patch_size", 14))
        if any(value % scene_patch_size for value in self.full_image_input_size):
            raise ValueError(
                "full_image_condition.input_size must be divisible by the DINO "
                f"patch size {scene_patch_size}, got {self.full_image_input_size}"
            )
        if self.full_image_condition_enabled:
            self.full_image_conditioner = FullImagePRoPEConditioner(
                input_dim=int(self.scene_encoder.dinov2_dim),
                output_dim=latent_dim,
                attention_dim=int(
                    self.full_image_condition_cfg.get("attention_dim", latent_dim)
                ),
                num_heads=int(
                    self.full_image_condition_cfg.get("num_heads", 8)
                ),
                num_layers=int(
                    self.full_image_condition_cfg.get("num_layers", 1)
                ),
                temporal_window=int(
                    self.full_image_condition_cfg.get("temporal_window", 8)
                ),
                mlp_ratio=float(
                    self.full_image_condition_cfg.get("mlp_ratio", 4.0)
                ),
                dropout=float(
                    self.full_image_condition_cfg.get("dropout", dropout)
                ),
            )

        denoiser = getattr(getattr(self.pipeline, "diffusion", None), "denoiser", None)
        self.motion_camera_prope = bool(getattr(denoiser, "motion_camera_prope", False))
        if self.motion_camera_prope and self.camera_condition_mode != "relative_c0_pose":
            raise ValueError("motion_camera_prope requires camera_condition_mode=relative_c0_pose")
        self.mano0_token_mode = getattr(denoiser, "mano0_token_mode", "none")
        self.mano0_dim = int(getattr(denoiser, "mano0_dim", 109))
        self.mano0_token_dim = int(getattr(denoiser, "transformer_dim", transformer_dim))
        self.mano0_requires_no_f_imgseq = bool(
            self.model_cfg.get("mano0_requires_no_f_imgseq", True)
        )
        if self.mano0_token_mode == "append_scene":
            self.mano0_proj = nn.Sequential(
                nn.LayerNorm(self.mano0_dim),
                nn.Linear(self.mano0_dim, self.mano0_token_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.mano0_token_dim, self.mano0_token_dim),
            )
            self.mano0_empty_token = nn.Parameter(
                torch.randn(1, 2, self.mano0_token_dim) * 0.02
            )

        # 2D keypoints embedder (21 joints per hand, 2 hands)
        if "kp2d" in self.pipeline.args.in_attr:
            self.learned_pos_linear = nn.Linear(2, 32)
            self.learned_pos_params = nn.Parameter(
                torch.randn(21, 32), requires_grad=True
            )
            self.embed_kp2d = Mlp(
                21 * 32,
                hidden_features=latent_dim * 2,
                out_features=latent_dim,
                drop=dropout,
            )
            # Fusion layer for dual hands (concat instead of average)
            self.kp_fusion_proj = nn.Linear(latent_dim * 2, latent_dim)

        # Camera condition embedders
        if "f_cliffcam" in self.pipeline.args.in_attr:
            self.cliffcam_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cliffcam"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "f_cam_angvel" in self.pipeline.args.in_attr:
            self.cam_angvel_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cam_angvel"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "f_cam_tvel" in self.pipeline.args.in_attr:
            self.cam_tvel_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["f_cam_tvel"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "f_imgseq" in self.pipeline.args.in_attr:
            # The frozen online frontend already returns one vector per hand.
            self.imgseq_embedder = nn.Sequential(
                nn.Linear(self.f_imgseq_dim, latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        if "wrist" in self.pipeline.args.in_attr:
            self.wrist_embedder = nn.Sequential(
                nn.Linear(self.f_condition_dim["wrist"][0], latent_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                zero_module(nn.Linear(latent_dim, latent_dim)),
            )

        # Condition source grouping (for masking)
        self.condition_source = {
            "image": ["f_imgseq"],
            "2d": ["kp2d", "f_cliffcam", "wrist"],
            "camera": ["f_cam_angvel", "f_cam_tvel"],
            "scene": ["scene_tokens"],
        }
        if self.full_image_condition_enabled:
            self.condition_source["image"].append("full_img")

        # Optional input normalization stats, loaded from disk or inline config.
        self.normalizer_stats = {}
        self.normalizer_clip = model_cfg.get("norm_attr_clip", {}) or {}
        if "norm_attr_stats" in self.model_cfg:
            for key, stats_spec in self.model_cfg.norm_attr_stats.items():
                if stats_spec is None:
                    continue
                if isinstance(stats_spec, (DictConfig, dict)):
                    if "mean" not in stats_spec or "std" not in stats_spec:
                        raise ValueError(
                            f"Inline norm_attr_stats[{key!r}] requires mean and std"
                        )
                    stats = {
                        "mean": torch.as_tensor(stats_spec["mean"], dtype=torch.float32),
                        "std": torch.as_tensor(stats_spec["std"], dtype=torch.float32),
                    }
                else:
                    stats = torch.load(
                        stats_spec, map_location="cpu", weights_only=False
                    )
                if torch.any(stats["std"] <= 0):
                    raise ValueError(
                        f"norm_attr_stats[{key!r}].std must be strictly positive"
                    )
                self.normalizer_stats[key] = stats

        # Condition existence embedders (optional)
        self.use_cond_exists_as_input = model_cfg.get("use_cond_exists_as_input", False)
        if self.use_cond_exists_as_input:
            self.cond_exists_embedder = nn.ModuleDict()
            for k in self.pipeline.args.in_attr:
                if k not in ["kp2d", "scene_tokens"]:  # These have special handling
                    self.cond_exists_embedder[k] = nn.Sequential(
                        nn.Linear(latent_dim + 1, latent_dim),
                        nn.SiLU(),
                        zero_module(nn.Linear(latent_dim, latent_dim)),
                    )

        self.loss_monitor_cfg = model_cfg.get("loss_monitor", {})
        self.loss_monitor_enabled = bool(self.loss_monitor_cfg.get("enabled", False))
        self.loss_monitor_window = max(int(self.loss_monitor_cfg.get("window_size", 100)), 1)
        self.loss_monitor_ratio = float(self.loss_monitor_cfg.get("spike_ratio", 3.0))
        self.loss_monitor_cooldown = max(
            int(self.loss_monitor_cfg.get("cooldown_steps", 20)),
            0,
        )
        self.loss_monitor_targets = {
            str(name) for name in self.loss_monitor_cfg.get("losses", [])
        }
        self.loss_monitor_output_filename = str(
            self.loss_monitor_cfg.get("output_filename", "loss_spike.jsonl")
        )
        self._loss_monitor_history = defaultdict(
            lambda: deque(maxlen=self.loss_monitor_window)
        )
        self._loss_monitor_last_report_step: dict[str, int] = {}
        self._loss_monitor_path: Path | None = None
        self._touch_debug_path: Path | None = None

        self.loss_jacobian_cfg = model_cfg.get("loss_jacobian", {})
        self.loss_jacobian_enabled = bool(
            self.loss_jacobian_cfg.get("enabled", False)
        )
        self.loss_jacobian_every_n_steps = max(
            int(self.loss_jacobian_cfg.get("every_n_steps", 10)),
            1,
        )
        jacobian_modes = self.loss_jacobian_cfg.get(
            "modes", ["regression", "diffusion"]
        )
        if isinstance(jacobian_modes, str):
            jacobian_modes = [jacobian_modes]
        self.loss_jacobian_modes = {str(value) for value in jacobian_modes}
        unknown_jacobian_modes = self.loss_jacobian_modes - {
            "regression",
            "diffusion",
        }
        if unknown_jacobian_modes:
            raise ValueError(
                "Unknown loss_jacobian modes: "
                f"{sorted(unknown_jacobian_modes)}"
            )
        jacobian_losses = self.loss_jacobian_cfg.get("losses", [])
        if isinstance(jacobian_losses, str):
            jacobian_losses = [jacobian_losses]
        self.loss_jacobian_losses = tuple(str(value) for value in jacobian_losses)
        self._loss_jacobian_last_step: dict[str, int] = {}
        self._loss_jacobian_announced = False

        self.loss_parameter_jacobian_cfg = model_cfg.get(
            "loss_parameter_jacobian", {}
        )
        self.loss_parameter_jacobian_enabled = bool(
            self.loss_parameter_jacobian_cfg.get("enabled", False)
        )
        self.loss_parameter_jacobian_every_n_steps = max(
            int(
                self.loss_parameter_jacobian_cfg.get(
                    "every_n_steps", 1000
                )
            ),
            1,
        )
        parameter_jacobian_modes = self.loss_parameter_jacobian_cfg.get(
            "modes", ["regression", "diffusion"]
        )
        if isinstance(parameter_jacobian_modes, str):
            parameter_jacobian_modes = [parameter_jacobian_modes]
        self.loss_parameter_jacobian_modes = {
            str(value) for value in parameter_jacobian_modes
        }
        unknown_parameter_jacobian_modes = (
            self.loss_parameter_jacobian_modes
            - {"regression", "diffusion"}
        )
        if unknown_parameter_jacobian_modes:
            raise ValueError(
                "Unknown loss_parameter_jacobian modes: "
                f"{sorted(unknown_parameter_jacobian_modes)}"
            )
        parameter_jacobian_losses = self.loss_parameter_jacobian_cfg.get(
            "losses", []
        )
        if isinstance(parameter_jacobian_losses, str):
            parameter_jacobian_losses = [parameter_jacobian_losses]
        self.loss_parameter_jacobian_losses = tuple(
            str(value) for value in parameter_jacobian_losses
        )
        if (
            self.loss_parameter_jacobian_enabled
            and not self.loss_parameter_jacobian_losses
        ):
            raise ValueError(
                "Enabled loss_parameter_jacobian requires at least one loss"
            )
        parameter_jacobian_groups = self.loss_parameter_jacobian_cfg.get(
            "groups", ["last_block", "xstart_head", "camera_embedder"]
        )
        if isinstance(parameter_jacobian_groups, str):
            parameter_jacobian_groups = [parameter_jacobian_groups]
        self.loss_parameter_jacobian_groups = tuple(
            str(value) for value in parameter_jacobian_groups
        )
        if (
            self.loss_parameter_jacobian_enabled
            and not self.loss_parameter_jacobian_groups
        ):
            raise ValueError(
                "Enabled loss_parameter_jacobian requires at least one group"
            )
        supported_parameter_jacobian_groups = {
            "last_block",
            "xstart_head",
            "pred_cam_head",
            "camera_embedder",
        }
        unknown_parameter_jacobian_groups = (
            set(self.loss_parameter_jacobian_groups)
            - supported_parameter_jacobian_groups
        )
        if unknown_parameter_jacobian_groups:
            raise ValueError(
                "Unknown loss_parameter_jacobian groups: "
                f"{sorted(unknown_parameter_jacobian_groups)}"
            )
        self._loss_parameter_jacobian_last_step: dict[str, int] = {}
        self._loss_parameter_jacobian_announced = False

    def prepare_batch(self, batch, mode):
        """
        Prepare batch for training/inference

        Encodes MANO parameters to latent space and sets up masks.

        Args:
            batch: input batch from dataloader
            mode: Training mode - "regression" or "diffusion"
                  Used only during training to decide supervision strategy
        """
        timing_enabled = self.timing
        prepare_timings: dict[str, float] = {}
        prepare_start = self._timing_start() if timing_enabled else 0.0

        # Apply one temporally coherent bbox perturbation per training batch.
        # The marker installed by maybe_augment_bbx_batch makes regression and
        # diffusion reuse the same boxes when both modes run in one step.
        maybe_augment_bbx_batch(
            batch,
            self.model_cfg.get("bbx_augmentation"),
            training=bool(self.training and mode is not None),
        )

        section_start = self._timing_start() if timing_enabled else 0.0
        self._maybe_refresh_online_hamer_features(batch, mode=mode)
        if timing_enabled:
            prepare_timings["online_hamer"] = self._timing_elapsed(section_start)

        section_start = self._timing_start() if timing_enabled else 0.0
        self._maybe_refresh_full_image_features(batch, mode=mode)
        if timing_enabled:
            prepare_timings["full_image"] = self._timing_elapsed(section_start)

        section_start = self._timing_start() if timing_enabled else 0.0
        self._maybe_refresh_online_da3_scene(batch, mode=mode)
        if timing_enabled:
            prepare_timings["online_da3"] = self._timing_elapsed(section_start)

        train_like = bool(self.training and mode is not None)
        mano_c = batch.get("mano_params_c")
        mano_pose_ref = mano_c.get("pose") if isinstance(mano_c, dict) else None
        if torch.is_tensor(mano_pose_ref):
            shared_cache_sig = (
                mano_pose_ref.data_ptr(),
                tuple(mano_pose_ref.shape),
                mano_pose_ref.device,
                train_like,
                bool(self.training),
                batch.get("mode", self.test_mode),
            )
            shared_cache = batch.get("_prepared_shared_cache")
            reuse_shared = bool(
                isinstance(shared_cache, dict)
                and shared_cache.get("sig") == shared_cache_sig
            )
        else:
            shared_cache_sig = None
            shared_cache = None
            reuse_shared = False

        # Encode MANO parameters to latent space
        section_start = self._timing_start() if timing_enabled else 0.0
        if reuse_shared:
            encoded_x_raw = shared_cache["encoded_x_raw"]
        else:
            encoded_x_raw = self.endecoder.encode(batch)  # (B, L, 230)
        if timing_enabled:
            prepare_timings["encode"] = self._timing_elapsed(section_start)

        # For diffusion mode, use regression output for 2d-only samples
        section_start = self._timing_start() if timing_enabled else 0.0
        has_2d_only_diff_override = bool(
            batch["mask"].get("2d_only") is not None
            and mode == "diffusion"
            and "regression_outputs" in batch
        )
        if reuse_shared and not has_2d_only_diff_override:
            target_x = shared_cache["target_x"]
            target_x_mask = shared_cache["target_x_mask"]
        else:
            target_x = encoded_x_raw.clone() if has_2d_only_diff_override else encoded_x_raw
            if has_2d_only_diff_override:
                target_x[batch["mask"]["2d_only"]] = batch["regression_outputs"][
                    "model_output"
                ]["pred_x_start"][batch["mask"]["2d_only"]]
                # 对于只有2d的话这样训练

            # Create target mask
            target_x_mask = torch.ones_like(target_x).bool()
            hand_valid_mask = batch["mask"].get("hand_valid_mask")

            if hand_valid_mask is not None:
                per_hand_dim = self.endecoder.motion_dim_per_hand
                hand_target_mask = hand_valid_mask.unsqueeze(-1).expand(
                    -1, -1, -1, per_hand_dim
                )
                hand_target_mask = hand_target_mask.reshape(target_x.shape[0], target_x.shape[1], -1)
                target_x_mask = target_x_mask & hand_target_mask

            # Mask out 2d-only samples
            if "2d_only" in batch["mask"]:
                target_x_mask[batch["mask"]["2d_only"]] = False

            # Mask out supervision-in-camera-only samples (if any)
            if "spv_incam_only" in batch["mask"]:
                # For these samples, only supervise camera-space parameters 不监督world 坐标
                # TODO: Adjust based on your supervision strategy
                pass

            target_x, target_x_mask = self._apply_jointgt_target_overrides(
                batch,
                target_x,
                target_x_mask,
            )

        batch["target_x"] = target_x
        batch["target_x_mask"] = target_x_mask
        batch["device"] = target_x.device
        batch["B"], batch["L"] = target_x.shape[:2]
        if batch.get("text_frame_mask") is not None and not reuse_shared:
            text_frame_mask = torch.as_tensor(
                batch["text_frame_mask"],
                device=target_x.device,
                dtype=torch.bool,
            )
            if text_frame_mask.ndim == 1 and batch["B"] == 1:
                text_frame_mask = text_frame_mask.unsqueeze(0)
            expected_shape = (int(batch["B"]), int(batch["L"]))
            if tuple(text_frame_mask.shape) != expected_shape:
                raise ValueError(
                    f"Expected text_frame_mask shape {expected_shape}, got "
                    f"{tuple(text_frame_mask.shape)}"
                )
            valid_frames = length_to_mask(batch["length"], batch["L"]).to(
                device=target_x.device,
                dtype=torch.bool,
            )
            batch["text_frame_mask"] = text_frame_mask & valid_frames
        if reuse_shared:
            batch["mano0_cond"] = shared_cache["mano0_cond"]
            batch["mano0_valid"] = shared_cache["mano0_valid"]
            if (
                self.mano0_token_mode == "append_scene"
                and batch["mano0_cond"] is not None
                and batch["mano0_valid"] is not None
            ):
                valid_tokens = self.mano0_proj(batch["mano0_cond"].to(dtype=torch.float32))
                empty_tokens = self.mano0_empty_token.expand(int(batch["B"]), -1, -1).to(
                    device=batch["device"],
                    dtype=valid_tokens.dtype,
                )
                batch["mano0_tokens"] = torch.where(
                    batch["mano0_valid"][:, :, None],
                    valid_tokens,
                    empty_tokens,
                )
            else:
                batch["mano0_tokens"] = None
            if "wrist" in shared_cache:
                batch["wrist"] = shared_cache["wrist"]
                batch.setdefault("mask", {})["has_wrist_mask"] = shared_cache["has_wrist_mask"]
        else:
            self._prepare_coordinate_fields(batch)
            self._prepare_mano0_condition(batch)
            self._prepare_wrist_condition(batch)
        # Keep _prepare_kp2d_obs per-mode when train_like has stochastic kp2d/mask_cfg
        # so the CUDA RNG stream remains bit-exact; reuse when deterministic.
        kp2d_deterministic = (
            not train_like
            or (
                "mask_cfg" not in self.model_cfg
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_noise_scale", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_hand_translation_scale", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_hand_scale_log_std", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_outlier_prob", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_occlusion_prob", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_hand_dropout_prob", 0.0) == 0.0
                and self._condition_prob(self.model_cfg.get("condition_mask", {}), "kp2d_joint_mask_prob", 0.0) == 0.0
            )
        )
        if reuse_shared and kp2d_deterministic and "kp2d" in shared_cache:
            batch["kp2d"] = shared_cache["kp2d"]
            batch.setdefault("condition_mask", {})["j2d_visible_mask"] = shared_cache["j2d_visible_mask"]
        else:
            self._prepare_kp2d_obs(batch, train_like=train_like)
        if timing_enabled:
            prepare_timings["target_mask_kp2d_wrist"] = self._timing_elapsed(section_start)

        # Encode text during training/validation as a stable branch, even when a
        # sample has no text. Missing-text samples are zeroed inside encode_text.
        section_start = self._timing_start() if timing_enabled else 0.0
        test_mode = batch.get("mode", self.test_mode)
        should_prepare_text = (
            batch.get("text_frame_mask") is not None
            or mode is not None
            or test_mode in (
                "generation",
                "generation_cliffcam",
                "generation_wrist",
            )
        )
        if reuse_shared and shared_cache.get("should_prepare_text") == should_prepare_text:
            if "encoded_text" in shared_cache:
                batch["encoded_text"] = shared_cache["encoded_text"]
            if "has_text_sample" in shared_cache:
                batch["has_text_sample"] = shared_cache["has_text_sample"]
        elif should_prepare_text:
            if "text_embed" in batch:
                if mode is None and not self.training:
                    print(
                        f"[GENHAND inference] using text_embed for caption={batch.get('caption')}",
                        flush=True,
                    )
                device = next(self.parameters()).device
                text_embed = batch["text_embed"].to(device)
                has_text = batch.get("has_text")
                if has_text is not None:
                    text_embed = text_embed * has_text.to(
                        device=device,
                        dtype=text_embed.dtype,
                    ).view(text_embed.shape[0], 1, 1)
                batch["encoded_text"] = text_embed
            elif self.use_text_encoder:
                denoiser_ref = getattr(getattr(self.pipeline, "diffusion", None), "denoiser", None)
                raw_captions = batch.get("caption")
                if (
                    (
                        getattr(denoiser_ref, "interleaved_target_mode", "none") != "none"
                        or getattr(denoiser_ref, "coord_token_mode", "none") == "append_text_xyz"
                    )
                    and isinstance(raw_captions, (list, tuple))
                ):
                    from model.conditioning.target_extractor import (
                        build_referent_span_mask_from_captions,
                        normalize_inline_target_tags_for_t5,
                    )
                    raw_captions = normalize_inline_target_tags_for_t5(list(raw_captions))
                    batch["caption"] = raw_captions
                    coord_src = (
                        batch["coord_xyz"]
                        if torch.is_tensor(batch.get("coord_xyz"))
                        else batch.get("coord_ratio")
                    )
                    if "target_token_span_mask" not in batch and torch.is_tensor(coord_src):
                        num_slots = int(coord_src.shape[1]) if coord_src.ndim >= 3 else int(coord_src.shape[0])
                        batch["target_token_span_mask"] = build_referent_span_mask_from_captions(
                            self.tokenizer,
                            raw_captions,
                            num_slots=num_slots,
                            max_text_len=int(self.max_text_len),
                            device=batch["device"],
                        )
                if mode is None and not self.training:
                    print(
                        f"[GENHAND inference] encoding caption={batch.get('caption')}",
                        flush=True,
                    )
                batch["encoded_text"] = self.encode_text(
                    batch.get("caption"),
                    batch.get("has_text")
                )
        else:
            # Reconstruction inference is intentionally text-free, but the
            # denoiser still has text cross-attention blocks.  Keep the text
            # modality present as an explicitly masked zero tensor so those
            # blocks follow the same execution path as training/validation
            # samples without text.  Leaving this as None silently skipped all
            # text cross-attention layers in reconstruction evaluation.
            denoiser = getattr(getattr(self.pipeline, "diffusion", None), "denoiser", None)
            text_proj = getattr(denoiser, "text_proj", None)
            args_denoiser = getattr(self.pipeline, "args_denoiser", {}) or {}
            if text_proj is not None:
                text_dim = int(text_proj.in_features)
                text_dtype = text_proj.weight.dtype
            else:
                text_dim = int(args_denoiser.get("encoded_text_dim", 1024))
                text_dtype = torch.float32
            max_text_len = int(
                getattr(
                    self,
                    "max_text_len",
                    getattr(denoiser, "max_text_len", args_denoiser.get("max_text_len", 77)),
                )
            )
            batch["encoded_text"] = torch.zeros(
                int(batch["B"]),
                max_text_len,
                text_dim,
                dtype=text_dtype,
                device=batch["device"],
            )
            batch["has_text_sample"] = torch.zeros(
                int(batch["B"]), dtype=torch.bool, device=batch["device"]
            )
        if timing_enabled:
            prepare_timings["text"] = self._timing_elapsed(section_start)

        # Camera conditions keep the existing 6D+3D embedder shapes so a
        # relative-C0 experiment can initialize all weights from a vel checkpoint.
        section_start = self._timing_start() if timing_enabled else 0.0
        if reuse_shared:
            if "f_cam_angvel" in shared_cache:
                batch["f_cam_angvel"] = shared_cache["f_cam_angvel"]
            if "f_cam_tvel" in shared_cache:
                batch["f_cam_tvel"] = shared_cache["f_cam_tvel"]
            if "has_cam_mask" in shared_cache:
                batch.setdefault("condition_mask", {})["has_cam_mask"] = shared_cache["has_cam_mask"]
            if "camera_projection" in shared_cache:
                batch["camera_projection"] = shared_cache["camera_projection"]
                batch["camera_projection_inv"] = shared_cache["camera_projection_inv"]
                batch["camera_geometry_valid"] = shared_cache["camera_geometry_valid"]
            batch["f_cliffcam"] = shared_cache["f_cliffcam"]
        else:
            if self.camera_condition_mode == "adjacent_velocity":
                if "cam_tvel" in batch:
                    batch["f_cam_tvel"] = batch["cam_tvel"]
                if "cam_angvel" in batch:
                    batch["f_cam_angvel"] = batch["cam_angvel"]
            else:
                if "T_w2c_raw" not in batch:
                    raise KeyError(
                        "relative_c0_pose camera conditioning requires T_w2c_raw"
                    )
                rel_rotation_6d, rel_translation, rel_valid, rel_det = (
                    camera_relative_c0_condition(
                        batch["T_w2c_raw"],
                        force_fp32=bool(self.model_cfg.get("camera_condition_fp32", True)),
                        return_det=True,
                    )
                )
                batch["_cached_T_w2c_raw_det"] = (
                    (
                        batch["T_w2c_raw"].data_ptr(),
                        tuple(batch["T_w2c_raw"].shape),
                        rel_det.device,
                    ),
                    rel_det,
                )
                batch["f_cam_angvel"] = rel_rotation_6d
                batch["f_cam_tvel"] = rel_translation
                condition_mask = batch.setdefault("condition_mask", {})
                existing_cam_mask = condition_mask.get("has_cam_mask")
                if existing_cam_mask is not None:
                    rel_valid = rel_valid & existing_cam_mask.to(
                        device=rel_valid.device,
                        dtype=torch.bool,
                    )
                condition_mask["has_cam_mask"] = rel_valid

            if train_like:
                maybe_augment_camera_condition_noise(
                    batch,
                    getattr(self, "camera_condition_noise_augmentation_cfg", None),
                    training=True,
                )
            else:
                add_camera_condition_noise(
                    batch,
                    self.camera_condition_noise_rot6d_std,
                    self.camera_condition_noise_translation_std,
                    self.camera_condition_noise_seed,
                )

            if getattr(self, "motion_camera_prope", False):
                # Construct physical camera matrices BEFORE normalizing/clipping
                # the MLP's f_cam_* vectors below. Reuse the same noise draw.
                image_hw = batch.get("fullimg_source_image_sizes")
                if image_hw is None:
                    image_hw = batch.get("camera_image_hw")
                if image_hw is None:
                    raise ValueError("motion_camera_prope requires camera_image_hw from the data loader")
                P, P_inv, geometry_valid = build_motion_camera_projection(
                    batch["f_cam_angvel"], batch["f_cam_tvel"], batch["K_fullimg"], image_hw,
                )
                batch["camera_projection"] = P
                batch["camera_projection_inv"] = P_inv
                batch["camera_geometry_valid"] = geometry_valid

            # Compute f_cliffcam for each hand separately
            # bbx_xys: (B, L, 2, 3) - [left, right] hands
            # f_cliffcam: (B, L, 2, 3) - each hand gets its own cliff cam
            if "bbx_xys" in batch and "K_fullimg" in batch:
                bbx_xys = batch["bbx_xys"]  # (B, L, 2, 3)
                K_fullimg = batch["K_fullimg"]  # (B, 3, 3)
                B, L = bbx_xys.shape[:2]

                f_cliffcam_list = []
                for hand_idx in range(2):  # left=0, right=1
                    # Extract bbx for this hand: (B, L, 3)
                    bbx_hand = bbx_xys[:, :, hand_idx, :]
                    # Compute cliff cam for this hand
                    f_cliffcam_hand = compute_bbox_info_bedlam(bbx_hand, K_fullimg)  # (B, L, 3)
                    f_cliffcam_list.append(f_cliffcam_hand)

                # Stack: (B, L, 2, 3) - [left, right]
                batch["f_cliffcam"] = torch.stack(f_cliffcam_list, dim=2)
            else:
                # Fallback: if no bbx_xys, create dummy f_cliffcam
                B, L = batch["B"], batch["L"]
                batch["f_cliffcam"] = torch.zeros(B, L, 2, 3).to(batch["device"])
        if timing_enabled:
            prepare_timings["cliffcam"] = self._timing_elapsed(section_start)

        # Process scene: XYZ + RGB -> scene tokens
        # Only use the first frame to save computation. Legacy checkpoints use
        # this branch even though scene_tokens is not listed in args.in_attr.
        section_start = self._timing_start() if timing_enabled else 0.0
        scene_condition_expected = should_prepare_scene_tokens(
            self.scene_encoder,
            batch,
        )
        cached_scene_tokens = batch.get("_scene_tokens_unmasked")
        reuse_scene_tokens = bool(
            scene_condition_expected and torch.is_tensor(cached_scene_tokens)
        )
        if reuse_scene_tokens:
            # Regression and diffusion share one backward graph, so the raw
            # scene encoding can fan out to both losses. create_condition_mask
            # replaces scene_tokens with a mode-specific masked view; retain
            # this unmasked tensor separately for the second mode.
            batch["scene_tokens"] = cached_scene_tokens
            if "_scene_xyz_resized_unmasked" in batch:
                batch["scene_xyz_resized"] = batch["_scene_xyz_resized_unmasked"]
            if "_scene_spatial_size_cached" in batch:
                batch["scene_spatial_size"] = batch["_scene_spatial_size_cached"]
            if timing_enabled:
                prepare_timings["scene_resize"] = 0.0
                prepare_timings["scene_encoder"] = 0.0
        if scene_condition_expected and not reuse_scene_tokens:
            import torch.nn.functional as F

            if "scene_first_img" in batch and "scene_xyzmap" in batch:
                rgb_resized = batch["scene_first_img"].permute(0, 3, 1, 2).float() / 255.0
                xyz_resized = rearrange(
                    batch["scene_xyzmap"].float(),
                    'b h w c -> b c h w',
                ).contiguous()
                new_H, new_W = rgb_resized.shape[-2:]
                scene_valid_hw = batch.get("scene_valid_hw")
                if timing_enabled:
                    prepare_timings["scene_resize"] = 0.0
            else:
                # RGB: (B, H, W, 3) -> (B, 3, H, W)
                rgb_first = batch["first_img"].permute(0, 3, 1, 2).float() / 255.0

                # XYZ map: (B, 3, H, W)
                xyz_first = rearrange(batch["xyzmap"].float(), 'b h w c -> b c h w').contiguous()

                # Resize with aspect ratio preserved.
                _, _, H, W = rgb_first.shape
                resize_short_side = int(getattr(self.scene_encoder, "resize_short_side", 224))
                if H < W:
                    new_H, new_W = resize_short_side, int(resize_short_side * W / H)
                else:
                    new_H, new_W = int(resize_short_side * H / W), resize_short_side

                # Make sure dimensions are divisible by DINOv2 patch size.
                patch_size = int(getattr(self.scene_encoder, "patch_size", 14))
                new_H = (new_H // patch_size) * patch_size
                new_W = (new_W // patch_size) * patch_size

                resize_start = self._timing_start() if timing_enabled else 0.0
                rgb_resized = F.interpolate(
                    rgb_first,
                    size=(new_H, new_W),
                    mode='bilinear',
                    align_corners=False
                )  # (B, 3, new_H, new_W)

                if bool(getattr(self.scene_encoder, "xyz_valid_downsample", False)):
                    from model.scene_encoder import resize_xyzmap_valid_chw

                    xyz_resized = resize_xyzmap_valid_chw(
                        xyz_first,
                        size=(new_H, new_W),
                    )
                else:
                    xyz_resized = F.interpolate(
                        xyz_first,
                        size=(new_H, new_W),
                        mode='nearest',
                    )  # (B, 3, new_H, new_W)
                scene_valid_hw = None
                if timing_enabled:
                    prepare_timings["scene_resize"] = self._timing_elapsed(resize_start)

            # Concat: (B, 6, new_H, new_W) - [xyz, rgb]
            scene_input_first = torch.cat([xyz_resized, rgb_resized], dim=1)

            # Add temporal dimension for scene encoder: (B, 1, 6, new_H, new_W)
            scene_input_first = scene_input_first.unsqueeze(1)

            # Store the spatial size and resized cam0 XYZ for scene/target encoders
            batch["scene_spatial_size"] = (new_H, new_W)
            batch["_scene_spatial_size_cached"] = (new_H, new_W)
            batch["scene_xyz_resized"] = xyz_resized
            batch["_scene_xyz_resized_unmasked"] = xyz_resized

            # Encode scene for first frame only
            scene_encoder_start = self._timing_start() if timing_enabled else 0.0
            if bool(
                getattr(self.scene_encoder, "xyz_anchor_enabled", False)
                or getattr(self.scene_encoder, "spatial_2d_pe_enabled", False)
            ):
                scene_tokens_first = self.scene_encoder(
                    scene_input_first,
                    valid_hw=scene_valid_hw,
                )  # (B, 1, N, D)
            else:
                scene_tokens_first = self.scene_encoder(scene_input_first)  # (B, 1, N, D)
            if timing_enabled:
                prepare_timings["scene_encoder"] = self._timing_elapsed(scene_encoder_start)

            # Expand to all frames: (B, 1, N, D) -> (B, L, N, D)
            batch["scene_tokens"] = scene_tokens_first
            batch["_scene_tokens_unmasked"] = scene_tokens_first
        elif not reuse_scene_tokens:
            batch["scene_tokens"] = None
        scene_condition_prepared = torch.is_tensor(batch.get("scene_tokens"))
        batch["_scene_condition_expected"] = scene_condition_expected
        batch["_scene_condition_prepared"] = scene_condition_prepared
        if scene_condition_expected and not scene_condition_prepared:
            raise RuntimeError(
                "Scene conditioning was expected from the available RGB+XYZ "
                "inputs, but the scene encoder did not produce a tensor"
            )
        if timing_enabled:
            prepare_timings["scene_total"] = self._timing_elapsed(section_start)

        # Normalize attributes 这个目前还没用，genmo也没配置到
        section_start = self._timing_start() if timing_enabled else 0.0
        if reuse_shared:
            if not kp2d_deterministic and "kp2d" in self.normalizer_stats and "kp2d" in batch:
                batch["kp2d"] = self.normalize_attr(batch["kp2d"], "kp2d")
        else:
            for k in self.normalizer_stats:
                if k in batch:
                    batch[k] = self.normalize_attr(batch[k], k)
            cache_entry = {
                "sig": shared_cache_sig,
                "encoded_x_raw": encoded_x_raw,
                "target_x": target_x,
                "target_x_mask": target_x_mask,
                "mano0_cond": batch.get("mano0_cond"),
                "mano0_valid": batch.get("mano0_valid"),
                "mano0_tokens": batch.get("mano0_tokens"),
                "should_prepare_text": should_prepare_text,
                "f_cliffcam": batch["f_cliffcam"],
            }
            if "wrist" in batch:
                cache_entry["wrist"] = batch["wrist"]
                cache_entry["has_wrist_mask"] = batch.get("mask", {}).get("has_wrist_mask")
            if kp2d_deterministic and "kp2d" in batch:
                cache_entry["kp2d"] = batch["kp2d"]
                cache_entry["j2d_visible_mask"] = batch.get("condition_mask", {}).get("j2d_visible_mask")
            if "encoded_text" in batch:
                cache_entry["encoded_text"] = batch["encoded_text"]
            if "has_text_sample" in batch:
                cache_entry["has_text_sample"] = batch["has_text_sample"]
            if "f_cam_angvel" in batch:
                cache_entry["f_cam_angvel"] = batch["f_cam_angvel"]
            if "f_cam_tvel" in batch:
                cache_entry["f_cam_tvel"] = batch["f_cam_tvel"]
            if "has_cam_mask" in batch.get("condition_mask", {}):
                cache_entry["has_cam_mask"] = batch["condition_mask"]["has_cam_mask"]
            if "camera_projection" in batch:
                cache_entry["camera_projection"] = batch["camera_projection"]
                cache_entry["camera_projection_inv"] = batch["camera_projection_inv"]
                cache_entry["camera_geometry_valid"] = batch["camera_geometry_valid"]
            if shared_cache_sig is not None:
                batch["_prepared_shared_cache"] = cache_entry
        if timing_enabled:
            prepare_timings["normalize"] = self._timing_elapsed(section_start)
            prepare_timings["total"] = self._timing_elapsed(prepare_start)
            batch["_timing_prepare"] = prepare_timings

    def _prepare_eval_batch(self, batch, task_mode, mode=None):
        batch["mode"] = task_mode
        self.prepare_batch(batch, mode=mode)
        cond_mask_cfg = self.model_cfg.get("condition_mask", {})
        return self.create_condition_mask(batch, cond_mask_cfg, mode=mode, train=False)

    def _needs_detached_regression_xstart_anchor(self, batch):
        """Whether a diffusion-only batch needs the joint-only x0 protocol.

        EgoDex/SHOW3D joint-only samples have no MANO-latent target, but their
        diffusion input is intentionally noised from a detached regression x0.
        In the normal two-mode training loop the preceding regression mode
        supplies that x0.  A diffusion-loss-only run has no preceding mode, so
        it must obtain the same *input* without adding a regression objective.
        """
        if not hasattr(self.pipeline.diffusion, "_forced_regression_xstart_mask"):
            return False

        metadata = batch.get("meta")
        length = batch.get("length")
        if not isinstance(metadata, (list, tuple)) or not torch.is_tensor(length):
            return False
        if len(metadata) == 0 or length.ndim == 0 or length.shape[0] != len(metadata):
            return False

        regression_outputs = batch.get("regression_outputs")
        if isinstance(regression_outputs, dict):
            model_output = regression_outputs.get("model_output", {})
            pred_x_start = (
                model_output.get("pred_x_start")
                if isinstance(model_output, dict)
                else None
            )
            if torch.is_tensor(pred_x_start) and pred_x_start.shape[0] == len(metadata):
                return False

        if hasattr(self.pipeline.diffusion, "_forced_regression_xstart_mask_with_any"):
            _, has_any_forced = (
                self.pipeline.diffusion._forced_regression_xstart_mask_with_any(
                    batch,
                    len(metadata),
                    length.device,
                )
            )
            return has_any_forced
        forced_mask = self.pipeline.diffusion._forced_regression_xstart_mask(
            batch,
            len(metadata),
            length.device,
        )
        return bool(forced_mask.any().item())

    def _prepare_detached_regression_xstart_anchor(
        self,
        batch,
        *,
        train,
        task_mode=None,
    ):
        """Populate the detached regression x0 needed by diffusion-only data.

        This forward is deliberately run under ``no_grad`` and its loss is
        discarded.  Consequently, the optimizer receives gradients only from
        the later diffusion forward, while EgoDex/SHOW3D retain their baseline
        diffusion-input construction.
        """
        if not self._needs_detached_regression_xstart_anchor(batch):
            return batch

        if train:
            self.prepare_batch(batch, mode="regression")
            cond_mask_cfg = self.model_cfg.get("condition_mask", {})
            anchor_batch = self.create_condition_mask(
                batch,
                cond_mask_cfg,
                mode="regression",
                train=True,
            )
            with torch.no_grad():
                regression_model_output = self.pipeline.diffusion(
                    anchor_batch,
                    train=True,
                    mode="regression",
                )
        else:
            if task_mode is None:
                raise ValueError("task_mode is required for validation anchors")
            anchor_batch = self._prepare_eval_batch(
                batch,
                task_mode=task_mode,
                mode="regression",
            )
            with torch.no_grad():
                regression_model_output = self.pipeline.diffusion.forward_val_loss(
                    anchor_batch,
                    mode="regression",
                )

        pred_x_start = regression_model_output.get("pred_x_start")
        if (
            not torch.is_tensor(pred_x_start)
            or pred_x_start.shape != anchor_batch["motion"].shape
        ):
            raise RuntimeError(
                "The detached regression anchor must provide pred_x_start with "
                f"shape {tuple(anchor_batch['motion'].shape)}."
            )

        # Only this tensor is consumed by prepare_batch/_build_xstart_anchor.
        # Keeping it detached prevents an auxiliary regression graph or loss
        # from entering the diffusion-only optimization objective.
        regression_outputs = {
            "model_output": {"pred_x_start": pred_x_start.detach()}
        }
        batch["regression_outputs"] = regression_outputs
        anchor_batch["regression_outputs"] = regression_outputs
        return batch

    @staticmethod
    def _slice_training_batch(value, start, stop, batch_size):
        """Slice batch-shaped leaves while preserving metadata leaves."""
        if torch.is_tensor(value):
            if value.ndim > 0 and value.shape[0] == batch_size:
                return value[start:stop]
            return value
        if isinstance(value, dict):
            return {
                key: GENHAND._slice_training_batch(
                    item, start, stop, batch_size
                )
                for key, item in value.items()
            }
        if isinstance(value, list) and len(value) == batch_size:
            return value[start:stop]
        return value

    @staticmethod
    def _index_training_batch(value, indices, batch_size):
        """Select arbitrary samples from batch-shaped leaves."""
        if torch.is_tensor(value):
            if value.ndim > 0 and value.shape[0] == batch_size:
                return value.index_select(0, indices.to(device=value.device))
            return value
        if isinstance(value, dict):
            return {
                key: GENHAND._index_training_batch(item, indices, batch_size)
                for key, item in value.items()
            }
        if isinstance(value, list) and len(value) == batch_size:
            selected = indices.detach().cpu().tolist()
            return [value[index] for index in selected]
        if isinstance(value, tuple) and len(value) == batch_size:
            selected = indices.detach().cpu().tolist()
            return tuple(value[index] for index in selected)
        return value

    def _route_training_batch_for_mode(self, batch, mode):
        """Return the source-eligible mode batch and its full-batch loss scale."""
        if mode != "regression" or not getattr(
            self, "generation_sources_diffusion_only", False
        ):
            return batch, 1.0

        lengths = batch.get("length")
        if not torch.is_tensor(lengths) or lengths.ndim == 0:
            raise ValueError(
                "generation_sources_diffusion_only requires a batched length tensor"
            )
        batch_size = int(lengths.shape[0])
        source_flags = batch.get("is_reconstruction_source")
        if source_flags is None:
            raise KeyError(
                "generation_sources_diffusion_only requires "
                "is_reconstruction_source on every training sample"
            )
        reconstruction_mask = torch.as_tensor(
            source_flags,
            device=lengths.device,
            dtype=torch.bool,
        ).reshape(-1)
        if reconstruction_mask.numel() != batch_size:
            raise ValueError(
                "Expected one is_reconstruction_source value per batch item, "
                f"got {reconstruction_mask.numel()} for batch size {batch_size}"
            )
        indices = torch.nonzero(reconstruction_mask, as_tuple=False).reshape(-1)
        selected_count = int(indices.numel())
        if selected_count == 0:
            return None, 0.0
        if selected_count == batch_size:
            return batch, 1.0
        return (
            self._index_training_batch(batch, indices, batch_size),
            selected_count / batch_size,
        )

    def training_step(self, batch, batch_idx):
        """Optionally replay a collated batch as true forward microbatches."""
        forward_microbatch_size = int(
            self.pipeline.args.get("forward_microbatch_size", 0) or 0
        )
        length = batch.get("length")
        batch_size = int(len(length)) if length is not None else 0
        if (
            forward_microbatch_size > 0
            and batch_size > forward_microbatch_size
        ):
            chunk_outputs = []
            for start in range(0, batch_size, forward_microbatch_size):
                stop = min(start + forward_microbatch_size, batch_size)
                chunk = self._slice_training_batch(
                    batch, start, stop, batch_size
                )
                chunk_outputs.append(
                    self._training_step_impl(chunk, batch_idx)
                )
            # The diagnostic uses equal-sized chunks. Weighting by chunk size
            # also gives the expected result for a non-divisible final chunk.
            weighted_loss = chunk_outputs[0]["loss"].new_zeros(())
            for output, start in zip(
                chunk_outputs,
                range(0, batch_size, forward_microbatch_size),
            ):
                stop = min(start + forward_microbatch_size, batch_size)
                weighted_loss = weighted_loss + output["loss"] * (
                    (stop - start) / batch_size
                )
            return {"loss": weighted_loss}
        return self._training_step_impl(batch, batch_idx)

    def _training_step_impl(self, batch, batch_idx):
        """Training step for both regression and diffusion modes"""
        timing_enabled = self.timing
        should_print_timing = self._should_print_timing(batch_idx)
        step_timings: dict[str, float] = {}
        step_start = self._timing_start() if timing_enabled else 0.0
        outputs = {"loss": 0}

        source_batch = batch
        for mode in self.train_modes:
            mode_batch, mode_loss_scale = self._route_training_batch_for_mode(
                source_batch,
                mode,
            )
            if mode_batch is None:
                # The scene diagnostic contains a synchronized scalar; every
                # DDP rank must enter it even when this rank has no eligible
                # reconstruction/infill sample for the regression branch.
                self._log_skipped_training_mode_scene_status(source_batch, mode)
                continue
            if mode == "diffusion":
                mode_batch = self._prepare_detached_regression_xstart_anchor(
                    mode_batch,
                    train=True,
                )

            # Prepare batch
            section_start = self._timing_start() if timing_enabled else 0.0
            self.prepare_batch(mode_batch, mode)
            prepare_timings = mode_batch.pop("_timing_prepare", {})
            if timing_enabled:
                step_timings[f"{mode}.prepare"] = self._timing_elapsed(section_start)
                for key in (
                    "online_hamer",
                    "full_image",
                    "online_da3",
                    "scene_encoder",
                    "scene_resize",
                    "scene_total",
                    "text",
                ):
                    if key in prepare_timings:
                        step_timings[f"{mode}.prepare.{key}"] = float(prepare_timings[key])
                online_hamer_stats = mode_batch.get("_online_hamer_stats", {})
                for key in (
                    "requested_hands",
                    "sampled_hands",
                    "encoded_hands",
                    "interpolated_hands",
                    "read_frames",
                    "temporal_stride",
                ):
                    if key in online_hamer_stats:
                        step_timings[
                            f"{mode}.prepare.online_hamer_{key}"
                        ] = float(online_hamer_stats[key])
                full_image_stats = mode_batch.get("_full_image_stats", {})
                for key in (
                    "requested_frames",
                    "encoded_frames",
                    "patches_per_frame",
                    "remote_worker_seconds",
                    "remote_roundtrip_seconds",
                    "request_unique_locators",
                    "request_deduplicated_frames",
                    "cache_hit_unique",
                    "cache_hit_frames",
                    "cache_miss_unique",
                    "encoded_miss_unique",
                    "cache_write_unique",
                    "cache_entries",
                    "cache_gib",
                ):
                    if key in full_image_stats:
                        step_timings[
                            f"{mode}.prepare.full_image_{key}"
                        ] = float(full_image_stats[key])

            # Create condition masks
            section_start = self._timing_start() if timing_enabled else 0.0
            cond_mask_cfg = self.model_cfg.get("condition_mask", {})
            mode_batch = self.create_condition_mask(
                mode_batch, cond_mask_cfg, mode, train=True
            )
            # create_condition_mask produces has_scene_sample. Logging before
            # this point can observe a stale value left by a preceding mode (or
            # by the detached diffusion-only regression anchor) on only some
            # ranks, which makes the conditional sync_dist collective diverge.
            self._log_scene_condition_status(mode_batch, mode)
            if timing_enabled:
                step_timings[f"{mode}.mask"] = self._timing_elapsed(section_start)

            # Forward
            section_start = self._timing_start() if timing_enabled else 0.0
            mode_batch["_global_step"] = int(self.global_step)
            masked_loss_group_size = int(
                self.pipeline.args.get("masked_loss_group_size", 0) or 0
            )
            with masked_mean_grouping(masked_loss_group_size):
                outputs_mode = self.pipeline.forward(
                    mode_batch, train=True, mode=mode
                )
            if timing_enabled:
                step_timings[f"{mode}.forward"] = self._timing_elapsed(section_start)

            # Accumulate loss
            outputs["loss"] += outputs_mode.get("loss", 0) * mode_loss_scale
            if mode == "diffusion" and self.pipeline.args.get("low_noise_supervision", {}).get("enabled", False):
                from model.utils.low_noise_supervision import add_low_noise_loss
                with masked_mean_grouping(masked_loss_group_size):
                    outputs["loss"] += add_low_noise_loss(self, mode_batch, outputs_mode["loss"]) * mode_loss_scale
            section_start = self._timing_start() if timing_enabled else 0.0
            self._log_train_mode_losses(outputs_mode, mode, mode_batch)
            self._log_grouped_loss_jacobian(outputs_mode, mode, mode_batch)
            self._log_loss_parameter_jacobian(outputs_mode, mode, mode_batch)
            self._monitor_loss_spikes(
                batch=mode_batch,
                outputs_mode=outputs_mode,
                mode=mode,
                batch_idx=batch_idx,
            )
            self._log_touch_debug(
                batch=mode_batch,
                outputs_mode=outputs_mode,
                mode=mode,
                batch_idx=batch_idx,
            )
            if timing_enabled:
                step_timings[f"{mode}.log_monitor"] = self._timing_elapsed(section_start)

            # Save regression outputs for diffusion mode
            if (
                mode == "regression"
                and "diffusion" in self.train_modes
                and mode_batch is source_batch
            ):
                source_batch["regression_outputs"] = outputs_mode.copy()

        section_start = self._timing_start() if timing_enabled else 0.0
        self._log_train_total_loss(outputs, source_batch)
        if timing_enabled:
            step_timings["total_log"] = self._timing_elapsed(section_start)
            step_timings["step_total"] = self._timing_elapsed(step_start)

        if should_print_timing:
            step_timings.update(self._memory_timing_fields())
            prefix = (
                f"[timing][train][step={int(self.global_step)}]"
                f"[batch_idx={batch_idx}]"
            )
            print(self._format_timing(prefix, step_timings), flush=True)

        return outputs

    def validation_step(self, batch, batch_idx):
        """Validation step with deterministic loss logging."""
        outputs = {"loss": 0}

        for mode in self.train_modes:
            task_mode = self.val_loss_tasks.get(mode, "reconstruction")
            if mode == "diffusion":
                batch = self._prepare_detached_regression_xstart_anchor(
                    batch,
                    train=False,
                    task_mode=task_mode,
                )
            eval_batch = self._prepare_eval_batch(batch, task_mode=task_mode, mode=mode)
            outputs_mode = self.pipeline.forward_val_loss(eval_batch, mode=mode)
            outputs["loss"] += outputs_mode.get("loss", 0)

            if mode == "regression" and "diffusion" in self.train_modes:
                regression_outputs = outputs_mode.copy()
                batch["regression_outputs"] = regression_outputs
                eval_batch["regression_outputs"] = regression_outputs

            self._log_val_mode_losses(outputs_mode, task_mode, mode, eval_batch)

        self._log_val_total_loss(outputs, batch)

        return outputs

    def predict(self, batch):
        """
        Inference function for demo/testing

        Args:
            batch: dict with raw input data (kp2d, imgseq, caption, etc.)
                   batch["mode"]: optional, "generation" or "reconstruction"

        Returns:
            outputs: dict with predictions (MANO params, etc.)
        """
        batch["mode"] = batch.get("mode", self.test_mode)

        # Step 1: Prepare batch (preprocess, encode text, extract scene features)
        self.prepare_batch(batch, mode=None)

        # Step 2: Create condition masks
        cond_mask_cfg = self.model_cfg.get("condition_mask", {})
        batch = self.create_condition_mask(batch, cond_mask_cfg=cond_mask_cfg, mode=None, train=False)

        # Step 3: Forward through pipeline.
        reconstruction_inference_mode = str(
            self.model_cfg.get(
                "reconstruction_inference_mode",
                self.reconstruction_inference_mode,
            )
        )
        if reconstruction_inference_mode not in ("regression", "diffusion"):
            raise ValueError(
                "reconstruction_inference_mode must be 'regression' or 'diffusion', "
                f"got {reconstruction_inference_mode!r}"
            )
        if batch["mode"] == "reconstruction" and reconstruction_inference_mode == "regression":
            outputs = self.pipeline.forward_regression_inference(batch)
        else:
            outputs = self.pipeline.forward(batch, train=False)

        return outputs

    def _ignored_checkpoint_prefixes(self):
        prefixes = self.ignored_weights_prefix or []
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        else:
            prefixes = list(prefixes)

        # ``scene_encoder`` is also exposed as a convenience alias of
        # ``pipeline.scene_encoder``. Both names appear in state_dict(), so
        # both must be omitted for frozen DINO weights.
        scene_rgb_prefixes = (
            "pipeline.scene_encoder.rgb_encoder",
            "scene_encoder.rgb_encoder",
        )
        if (
            self.scene_encoder is not None
            and getattr(self.scene_encoder, "freeze_dinov2", False)
        ):
            for scene_rgb_prefix in scene_rgb_prefixes:
                if scene_rgb_prefix not in prefixes:
                    prefixes.append(scene_rgb_prefix)
        return tuple(prefixes)

    def on_load_checkpoint(self, checkpoint):
        """Restore strict resume compatibility for weights omitted at save time."""
        validate_pred_cam_checkpoint(self, checkpoint)

        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            return

        missing_ignored = []
        missing_full_image = []
        current_state = self.state_dict()
        ignored_prefixes = self._ignored_checkpoint_prefixes()
        removed_ignored = []
        for key in list(state_dict):
            if key not in current_state and key.startswith(ignored_prefixes):
                state_dict.pop(key)
                removed_ignored.append(key)
        full_image_prefixes = (
            "full_image_conditioner.",
        )
        denoiser_ref = getattr(getattr(self.pipeline, "diffusion", None), "denoiser", None)
        step2_arch_enabled = bool(
            denoiser_ref is not None
            and (
                getattr(denoiser_ref, "interleaved_target_mode", "none") != "none"
                or getattr(denoiser_ref, "scene_prompt_fusion_layers", 0) > 0
                or getattr(denoiser_ref, "injection_backend", "legacy") != "legacy"
            )
        )
        step2_replaceable_prefixes = (
            "pipeline.diffusion.denoiser.coord_proj.",
            "pipeline.diffusion.denoiser.null_coord_token",
            "pipeline.diffusion.denoiser.coord_modality_embed",
            "pipeline.diffusion.denoiser.text_ca_layers.",
            "pipeline.diffusion.denoiser.scene_ca_layers.",
            "pipeline.diffusion.denoiser.context_ca_layers.",
            "pipeline.diffusion.denoiser.scene_contact_anchor_",
            "pipeline.diffusion.denoiser.scene_contact_attn_bias_",
            "pipeline.diffusion.go_consistency_ema_denoiser.coord_proj.",
            "pipeline.diffusion.go_consistency_ema_denoiser.null_coord_token",
            "pipeline.diffusion.go_consistency_ema_denoiser.coord_modality_embed",
            "pipeline.diffusion.go_consistency_ema_denoiser.text_ca_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_ca_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.context_ca_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_contact_anchor_",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_contact_attn_bias_",
        )
        step2_new_prefixes = (
            "pipeline.diffusion.denoiser.target_extractor.",
            "pipeline.diffusion.denoiser.scene_prompt_fusion.",
            "pipeline.diffusion.denoiser.mmdit_layers.",
            "pipeline.diffusion.denoiser.text_ca_layers.",
            "pipeline.diffusion.denoiser.scene_ca_layers.",
            "pipeline.diffusion.denoiser.scene_contact_",
            "pipeline.diffusion.go_consistency_ema_denoiser.target_extractor.",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_prompt_fusion.",
            "pipeline.diffusion.go_consistency_ema_denoiser.mmdit_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.text_ca_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_ca_layers.",
            "pipeline.diffusion.go_consistency_ema_denoiser.scene_contact_",
        )
        if step2_arch_enabled:
            # Map legacy DecoderRoPEBlock Q/K/V/proj weights into SinkFreeGatedAttention when warm-starting Route A
            remap_pairs = (
                (".cross_attn.query.", ".cross_attn.q_proj."),
                (".cross_attn.key.", ".cross_attn.k_proj."),
                (".cross_attn.value.", ".cross_attn.v_proj."),
                (".cross_attn.proj.", ".cross_attn.out_proj."),
                (".norm2.", ".cross_attn.query_norm."),
            )
            for old_key in list(state_dict):
                if old_key in current_state:
                    continue
                for src_sub, dst_sub in remap_pairs:
                    if src_sub in old_key:
                        mapped_key = old_key.replace(src_sub, dst_sub)
                        if mapped_key in current_state and mapped_key not in state_dict:
                            if state_dict[old_key].shape == current_state[mapped_key].shape:
                                state_dict[mapped_key] = state_dict[old_key]
            for old_key in list(state_dict):
                if old_key not in current_state and old_key.startswith(step2_replaceable_prefixes):
                    state_dict.pop(old_key)

        scene_anchor_enabled = bool(
            self.scene_encoder is not None
            and (
                getattr(self.scene_encoder, "xyz_anchor_enabled", False)
                or getattr(self.scene_encoder, "spatial_2d_pe_enabled", False)
            )
        )
        scene_anchor_new_prefixes = (
            "pipeline.scene_encoder.xyz_anchor_mlp.",
            "pipeline.scene_encoder.spatial_2d_pe_scale",
            "scene_encoder.xyz_anchor_mlp.",
            "scene_encoder.spatial_2d_pe_scale",
        )
        missing_scene_anchor = []
        missing_step2 = []
        for key, value in current_state.items():
            if key in state_dict:
                continue
            if key.startswith(ignored_prefixes):
                state_dict[key] = value
                missing_ignored.append(key)
            elif (
                bool(getattr(self, "full_image_condition_enabled", False))
                and key.startswith(full_image_prefixes)
            ):
                # Allows a weights-only initialization from a pre-branch
                # checkpoint while preserving strict checking for all old keys.
                state_dict[key] = value
                missing_full_image.append(key)
            elif step2_arch_enabled and key.startswith(step2_new_prefixes):
                state_dict[key] = value
                missing_step2.append(key)
            elif scene_anchor_enabled and key.startswith(scene_anchor_new_prefixes):
                state_dict[key] = value
                missing_scene_anchor.append(key)

        if missing_ignored and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print(
                "[checkpoint] filled "
                f"{len(missing_ignored)} ignored weights before strict resume",
                flush=True,
            )
        if removed_ignored and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print(
                "[checkpoint] discarded "
                f"{len(removed_ignored)} frozen weights absent from this runtime",
                flush=True,
            )
        if missing_full_image and int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print(
                "[checkpoint] initialized "
                f"{len(missing_full_image)} new full-image PRoPE weights",
                flush=True,
            )

    def configure_optimizers(self):
        """Configure optimizer and scheduler"""
        if self.optimizer is None:
            return None

        params = [p for p in self.parameters() if p.requires_grad]
        no_decay_biases = direct_pred_cam_output_biases(self)
        no_decay_ids = {id(param) for param in no_decay_biases if param.requires_grad}
        if bool(self.model_cfg.get("no_weight_decay_on_1d_and_gates", False)):
            no_decay_keywords = (
                "gate",
                "scale",
                "sink_logit",
                "norm",
                "modality_embed",
                "slot_embed",
                "null_coord_token",
                "mano0_empty_token",
                "anchor_hand_embed",
                "anchor_token_hand_embed",
            )
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                lname = name.lower()
                if (
                    param.ndim <= 1
                    or lname.endswith(".bias")
                    or any(kw in lname for kw in no_decay_keywords)
                ):
                    no_decay_ids.add(id(param))
        if no_decay_ids:
            optimizer_params = [
                {"params": [p for p in params if id(p) not in no_decay_ids]},
                {
                    "params": [p for p in params if id(p) in no_decay_ids],
                    "weight_decay": 0.0,
                },
            ]
        else:
            # Preserve the exact legacy optimizer construction in stats mode.
            optimizer_params = params
        optimizer = self.optimizer(params=optimizer_params)

        if self.scheduler is None or self.scheduler.get("scheduler") is None:
            return optimizer

        scheduler = dict(self.scheduler)
        scheduler["scheduler"] = instantiate(
            scheduler["scheduler"], optimizer=optimizer
        )
        return [optimizer], [scheduler]

    def on_train_batch_end(self, outputs, batch, batch_idx):
        """Advance an optional EMA exactly once after each optimizer step."""
        del outputs, batch, batch_idx
        diffusion = getattr(self.pipeline, "diffusion", None)
        if diffusion is None or diffusion.go_consistency_ema_denoiser is None:
            return
        global_step = int(self.global_step)
        if global_step <= 0:
            return
        last_step = getattr(self, "_go_consistency_ema_last_global_step", None)
        if last_step == global_step:
            return
        diffusion.update_go_consistency_ema()
        self._go_consistency_ema_last_global_step = global_step

    def on_save_checkpoint(self, checkpoint):
        """Remove ignored weights from checkpoint"""
        pred_cam_metadata = build_pred_cam_metadata(self)
        if pred_cam_metadata is not None:
            checkpoint.setdefault("genhand_meta", {})["pred_cam"] = pred_cam_metadata

        for ig_keys in self._ignored_checkpoint_prefixes():
            for k in list(checkpoint["state_dict"].keys()):
                if k.startswith(ig_keys):
                    checkpoint["state_dict"].pop(k)
