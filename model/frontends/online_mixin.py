"""Online visual frontends (HaMeR, WiLoR, DA3, Full-Image DINO) and frozen T5 text encoder."""
import math
import os
from pathlib import Path
import time

from omegaconf import DictConfig
import torch
from transformers import T5EncoderModel, T5Tokenizer

from model.full_image_condition import encode_full_image_paths
from model.online_imgseq import resolve_online_imgseq_config, resolve_online_imgseq_feature_dim
from model.utils.net_utils import length_to_mask


class OnlineFrontendMixin:
    """Lazy online encoder initialization and batch feature refresh for GENHAND."""

    @staticmethod
    def _expand_online_hand_mask(
        value: torch.Tensor,
        *,
        batch_size: int,
        length: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        value = value.to(device=device, dtype=torch.bool)
        if tuple(value.shape) == (batch_size, length):
            value = value[:, :, None].expand(batch_size, length, 2)
        elif tuple(value.shape) == (batch_size, length, 1):
            value = value.expand(batch_size, length, 2)
        if tuple(value.shape) != (batch_size, length, 2):
            raise ValueError(
                f"Expected {name} shape (B,L), (B,L,1), or (B,L,2), "
                f"got {tuple(value.shape)}"
            )
        return value

    def _active_online_imgseq_config(self) -> tuple[str, dict | DictConfig]:
        cfg = getattr(self, "online_imgseq_cfg", None)
        if cfg is not None:
            return getattr(self, "online_imgseq_encoder", "hamer"), cfg
        # Compatibility for lightweight tests and older pickled model objects.
        return "hamer", getattr(self, "online_hamer_cfg", {})

    def _online_hamer_rescale_factors(
        self,
        batch: dict,
        batch_size: int,
        cfg=None,
    ) -> torch.Tensor:
        # V6 already normalizes every stored bbox to GT-tight * 1.5.  A single
        # 4/3 frontend rescale therefore yields the same nominal GT-tight * 2
        # extent for every dataset before the frontend's BBOX_SHAPE adjustment;
        # image resolution must not select this value.  Experiments that mix
        # visual-condition sidecars can override the factor by selected source
        # (for example YOLO detector boxes use 2.0 while GT-Aug uses 4/3).
        cfg = cfg if cfg is not None else self._active_online_imgseq_config()[1]
        default_factor = float(cfg.get("rescale_factor", 4.0 / 3.0))

        def validate_factor(value, *, label: str) -> float:
            factor = float(value)
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"online frontend {label} must be positive, got {factor}"
                )
            return factor

        default_factor = validate_factor(
            default_factor,
            label="rescale_factor",
        )
        factor_by_source = cfg.get("rescale_factor_by_visual_condition")
        selected_sources = batch.get("visual_condition_source")
        normalized_flags = batch.get("bbx_xys_v6_1p5x_normalized")
        if factor_by_source is None or selected_sources is None:
            return torch.full((batch_size,), default_factor, dtype=torch.float32)

        if isinstance(selected_sources, str):
            selected_sources = [selected_sources]
        if not isinstance(selected_sources, (list, tuple)):
            raise TypeError(
                "visual_condition_source must collate to a list/tuple of strings, "
                f"got {type(selected_sources)!r}"
            )
        if len(selected_sources) != batch_size:
            raise ValueError(
                "visual_condition_source batch size mismatch: "
                f"expected={batch_size}, got={len(selected_sources)}"
            )

        if torch.is_tensor(normalized_flags):
            norm_list = [bool(x) for x in normalized_flags.reshape(-1).tolist()]
        elif isinstance(normalized_flags, (list, tuple)):
            norm_list = [bool(x) for x in normalized_flags]
        elif normalized_flags is not None:
            norm_list = [bool(normalized_flags)] * batch_size
        else:
            norm_list = [False] * batch_size

        factors = []
        for idx, source in enumerate(selected_sources):
            if idx < len(norm_list) and norm_list[idx]:
                # Sidecar bbx_xys was already scaled to V6 1.5x convention, so
                # canonical 4/3 rescale yields the nominal 2.0x crop without double-scaling.
                factors.append(validate_factor(4.0 / 3.0, label="v6_1p5x_canonical_rescale_factor"))
                continue
            source_name = str(source)
            factor = factor_by_source.get(source_name, default_factor)
            factors.append(
                validate_factor(
                    factor,
                    label=(
                        "rescale_factor_by_visual_condition"
                        f"[{source_name!r}]"
                    ),
                )
            )
        return torch.tensor(factors, dtype=torch.float32)

    @staticmethod
    def _online_imgseq_image_paths(batch: dict, cfg) -> list[list[str]]:
        image_paths = batch["image_paths"]
        rewrites = cfg.get("image_path_prefix_rewrites")
        if rewrites is None:
            return image_paths
        if isinstance(rewrites, (str, bytes)):
            raise TypeError(
                "online frontend image_path_prefix_rewrites must be a list of mappings"
            )

        normalized_rewrites: list[tuple[str, str]] = []
        for rewrite in rewrites:
            if not hasattr(rewrite, "get"):
                raise TypeError(
                    "Each image_path_prefix_rewrites entry must be a mapping, "
                    f"got {type(rewrite)!r}"
                )
            source = str(rewrite.get("source", "")).rstrip("/")
            target = str(rewrite.get("target", "")).rstrip("/")
            if not source or not target:
                raise ValueError(
                    "image_path_prefix_rewrites entries require non-empty "
                    "source and target"
                )
            normalized_rewrites.append((source, target))

        rewritten_batch: list[list[str]] = []
        for sequence_paths in image_paths:
            rewritten_sequence = []
            for raw_path in sequence_paths:
                path = str(raw_path)
                for source, target in normalized_rewrites:
                    if path == source or path.startswith(source + "/"):
                        path = target + path[len(source) :]
                        break
                rewritten_sequence.append(path)
            rewritten_batch.append(rewritten_sequence)
        return rewritten_batch

    @staticmethod
    def _mask_unavailable_image_paths(
        image_paths: list[list[str]],
        has_img_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Clear image availability for missing or zero-byte local media.

        Prefix rewriting happens before this check.  Keep non-file URI schemes
        untouched because their availability is owned by the corresponding
        decoder; ordinary images and ``video#frame=`` locators are backed by a
        local file and can be checked cheaply without decoding pixels.
        """
        if has_img_mask.ndim != 2:
            raise ValueError(
                "Image-path availability expects has_img_mask shape (B,L), "
                f"got {tuple(has_img_mask.shape)}"
            )
        batch_size, seq_len = has_img_mask.shape
        if len(image_paths) != batch_size:
            raise ValueError(
                "Image-path batch size does not match has_img_mask: "
                f"paths={len(image_paths)}, mask={batch_size}"
            )

        available = has_img_mask.detach().to(device="cpu", dtype=torch.bool).clone()
        for batch_index, sequence_paths in enumerate(image_paths):
            if isinstance(sequence_paths, (str, bytes)):
                raise TypeError(
                    "Expected one image locator per frame, not a single string, "
                    f"for batch item {batch_index}"
                )
            for frame_index in range(seq_len):
                if not bool(available[batch_index, frame_index]):
                    continue
                raw_locator = (
                    sequence_paths[frame_index]
                    if frame_index < len(sequence_paths)
                    else None
                )
                locator = "" if raw_locator is None else str(raw_locator).strip()
                if not locator:
                    available[batch_index, frame_index] = False
                    continue
                storage_path = locator.split("#frame=", 1)[0]
                if "://" in storage_path and not storage_path.startswith("file://"):
                    continue
                if storage_path.startswith("file://"):
                    storage_path = storage_path[len("file://") :]
                try:
                    stat = Path(storage_path).stat()
                    readable = stat.st_size > 0
                except OSError:
                    readable = False
                if not readable:
                    available[batch_index, frame_index] = False
        return available.to(device=has_img_mask.device)

    def _maybe_refresh_full_image_features(
        self,
        batch: dict,
        *,
        mode: str | None,
    ) -> bool:
        """Build the frozen DINO patch grid used by the PRoPE condition."""
        cfg = getattr(self, "full_image_condition_cfg", {}) or {}
        if not bool(getattr(self, "full_image_condition_enabled", False)):
            return False
        is_training_pass = bool(self.training and mode is not None)
        is_eval_pass = bool(
            not self.training and cfg.get("run_during_eval", True)
        )
        if not (is_training_pass or is_eval_pass):
            return False
        if bool(batch.get("_full_image_features_applied", False)):
            return False
        feature_backend = str(cfg.get("feature_backend", "inline")).strip().lower()
        if feature_backend not in {"inline", "remote_prefetch", "sidecar"}:
            raise ValueError(
                "full_image_condition.feature_backend must be inline, "
                f"remote_prefetch, or sidecar; got {feature_backend!r}"
            )
        if feature_backend in {"remote_prefetch", "sidecar"}:
            raise RuntimeError(
                f"The {feature_backend} full-image prefetcher did not attach "
                "features to this batch. Use its matching launcher."
            )
        for key in ("image_paths", "length", "K_fullimg", "T_w2c_raw"):
            if key not in batch:
                raise KeyError(
                    "Full-image PRoPE condition is enabled but "
                    f"{key} is missing from the batch"
                )

        viewmats = batch["T_w2c_raw"]
        intrinsics = batch["K_fullimg"]
        if not torch.is_tensor(viewmats) or viewmats.ndim != 4:
            raise ValueError(
                "Full-image PRoPE expects T_w2c_raw shape (B,L,4,4), "
                f"got {getattr(viewmats, 'shape', None)}"
            )
        batch_size, seq_len = viewmats.shape[:2]
        if tuple(viewmats.shape[-2:]) != (4, 4):
            raise ValueError(
                "Full-image PRoPE expects T_w2c_raw shape (B,L,4,4), "
                f"got {tuple(viewmats.shape)}"
            )
        if not torch.is_tensor(intrinsics) or intrinsics.ndim not in (3, 4):
            raise ValueError(
                "Full-image PRoPE expects K_fullimg shape (B,3,3) or "
                f"(B,L,3,3), got {getattr(intrinsics, 'shape', None)}"
            )
        if intrinsics.shape[0] != batch_size or tuple(intrinsics.shape[-2:]) != (
            3,
            3,
        ):
            raise ValueError(
                "Full-image PRoPE K_fullimg does not match T_w2c_raw: "
                f"K={tuple(intrinsics.shape)}, T={tuple(viewmats.shape)}"
            )
        if intrinsics.ndim == 4 and intrinsics.shape[1] != seq_len:
            raise ValueError(
                "Frame-varying K_fullimg length does not match T_w2c_raw: "
                f"K={tuple(intrinsics.shape)}, T={tuple(viewmats.shape)}"
            )

        lengths = torch.as_tensor(
            batch["length"], device=viewmats.device, dtype=torch.long
        )
        if lengths.ndim == 0:
            lengths = lengths.unsqueeze(0)
        if tuple(lengths.shape) != (batch_size,):
            raise ValueError(
                f"Expected length shape ({batch_size},), got {tuple(lengths.shape)}"
            )
        requested_mask = length_to_mask(lengths, seq_len).to(viewmats.device)
        image_paths = self._online_imgseq_image_paths(batch, cfg)
        # Persist rewritten paths so every online image consumer observes the
        # same relocatable mount instead of the build-time H5 prefix.
        batch["image_paths"] = image_paths
        has_img_mask = batch.get("mask", {}).get("has_img_mask")
        if has_img_mask is not None:
            has_img_mask = has_img_mask.to(
                device=viewmats.device, dtype=torch.bool
            )
            if tuple(has_img_mask.shape) != (batch_size, seq_len):
                raise ValueError(
                    "Full-image PRoPE expects has_img_mask shape (B,L), "
                    f"got {tuple(has_img_mask.shape)}"
                )
            if bool(cfg.get("mark_missing_image_paths_in_mask", False)):
                has_img_mask = self._mask_unavailable_image_paths(
                    image_paths,
                    has_img_mask,
                )
                batch.setdefault("mask", {})["has_img_mask"] = has_img_mask
            requested_mask = requested_mask & has_img_mask

        viewmats_float = viewmats.float()
        rotation = viewmats_float[..., :3, :3]
        rotation_det = torch.linalg.det(rotation)
        geometry_valid = (
            torch.isfinite(viewmats_float).all(dim=(-1, -2))
            & torch.isfinite(rotation_det)
            & (rotation_det.abs() > 1e-6)
        )
        intrinsics_float = intrinsics.float()
        intrinsics_valid = (
            torch.isfinite(intrinsics_float).all(dim=(-1, -2))
            & (intrinsics_float[..., 0, 0].abs() > 1e-6)
            & (intrinsics_float[..., 1, 1].abs() > 1e-6)
        )
        if intrinsics_valid.ndim == 1:
            intrinsics_valid = intrinsics_valid[:, None].expand(
                batch_size, seq_len
            )
        requested_mask = requested_mask & geometry_valid & intrinsics_valid

        missing_image_policy = str(
            cfg.get("missing_image_policy", "error")
        ).strip().lower()
        if missing_image_policy == "mask":
            missing_image_policy = "zero"
        rgb_encoder = self.scene_encoder.rgb_encoder
        rgb_encoder.eval()
        patch_tokens, encoded_mask, image_sizes = encode_full_image_paths(
            image_paths,
            requested_mask,
            rgb_encoder=rgb_encoder,
            feature_dim=int(self.scene_encoder.dinov2_dim),
            input_size=self.full_image_input_size,
            output_grid=self.full_image_grid_shape,
            encoder_batch_size=int(cfg.get("encoder_batch_size", 16)),
            amp_dtype=str(cfg.get("amp_dtype", "inherit")),
            missing_image_policy=missing_image_policy,
            video_decoder_threads=int(cfg.get("video_decoder_threads", 1)),
            video_open_retries=int(cfg.get("video_open_retries", 3)),
            video_retry_delay_seconds=float(
                cfg.get("video_retry_delay_seconds", 0.25)
            ),
            decode_workers=int(cfg.get("decode_workers", 1)),
        )
        source_image_sizes = batch.get("fullimg_source_image_sizes")
        if source_image_sizes is not None:
            source_image_sizes = torch.as_tensor(
                source_image_sizes,
                device=image_sizes.device,
                dtype=torch.float32,
            )
            if tuple(source_image_sizes.shape) != (batch_size, seq_len, 2):
                raise ValueError(
                    "Expected cached full-image source sizes shape "
                    f"({batch_size},{seq_len},2), got "
                    f"{tuple(source_image_sizes.shape)}"
                )
            valid_source_sizes = (
                torch.isfinite(source_image_sizes).all(dim=-1)
                & (source_image_sizes > 0).all(dim=-1)
            )
            image_sizes = torch.where(
                (encoded_mask & valid_source_sizes)[..., None],
                source_image_sizes,
                image_sizes,
            )
        batch["f_fullimg_patches"] = patch_tokens
        batch["fullimg_image_sizes"] = image_sizes
        batch.setdefault("mask", {})["has_fullimg_mask"] = encoded_mask
        batch["_full_image_stats"] = {
            "requested_frames": int(requested_mask.sum().item()),
            "encoded_frames": int(encoded_mask.sum().item()),
            "patches_per_frame": int(patch_tokens.shape[2]),
        }
        batch["_full_image_features_applied"] = True
        return True

    def _get_online_hamer_runtime(self, device: torch.device) -> dict:
        runtime = self._online_hamer_runtime
        if runtime is not None:
            runtime_device = torch.device(runtime["device"])
            if runtime_device != device:
                raise RuntimeError(
                    f"Online HaMeR was initialized on {runtime_device}, current device is {device}"
                )
            return runtime

        _, cfg = self._active_online_imgseq_config()
        checkpoint = Path(str(cfg.get("checkpoint", ""))).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Online HaMeR checkpoint not found: {checkpoint}")
        from hamer.encode_imgseq import build_hamer_runtime

        rank = int(os.environ.get("LOCAL_RANK", "0"))
        print(
            f"[online-hamer][rank={rank}] loading frozen encoder on {device} from {checkpoint}",
            flush=True,
        )
        runtime = build_hamer_runtime(
            checkpoint=str(checkpoint),
            with_detector=False,
            cache_dir=cfg.get("cache_dir"),
            device=device,
        )
        runtime["backbone"].eval()
        runtime["mano_head"].eval()
        self._online_hamer_runtime = runtime
        print(
            f"[online-hamer][rank={rank}] frozen encoder ready",
            flush=True,
        )
        return runtime

    def _get_online_wilor_runtime(self, device: torch.device) -> dict:
        runtime = self._online_wilor_runtime
        if runtime is not None:
            runtime_device = torch.device(runtime["device"])
            if runtime_device != device:
                raise RuntimeError(
                    f"Online WiLoR was initialized on {runtime_device}, current device is {device}"
                )
            return runtime

        _, cfg = self._active_online_imgseq_config()
        checkpoint = Path(str(cfg.get("checkpoint", ""))).expanduser()
        wilor_root = Path(str(cfg.get("wilor_root", ""))).expanduser()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Online WiLoR checkpoint not found: {checkpoint}")
        if not wilor_root.is_dir():
            raise FileNotFoundError(f"Online WiLoR root not found: {wilor_root}")
        from model.online_wilor import build_wilor_runtime

        rank = int(os.environ.get("LOCAL_RANK", "0"))
        print(
            f"[online-wilor][rank={rank}] loading frozen encoder on {device} from {checkpoint}",
            flush=True,
        )
        runtime = build_wilor_runtime(
            checkpoint=checkpoint,
            wilor_root=wilor_root,
            device=device,
            model_dtype=str(cfg.get("model_dtype", "fp16")),
            skip_blocks=bool(cfg.get("skip_blocks", False)),
        )
        self._online_wilor_runtime = runtime
        print(
            f"[online-wilor][rank={rank}] frozen encoder ready",
            flush=True,
        )
        return runtime

    def _maybe_refresh_online_hamer_features(
        self,
        batch: dict,
        *,
        mode: str | None,
    ) -> bool:
        encoder, cfg = self._active_online_imgseq_config()
        if cfg is None or not bool(cfg.get("enabled", False)):
            return False
        is_training_pass = bool(self.training and mode is not None)
        is_eval_pass = bool(
            not self.training and cfg.get("run_during_eval", False)
        )
        if not (is_training_pass or is_eval_pass):
            return False
        if bool(batch.get("_online_imgseq_features_applied", False)) or bool(
            batch.get("_online_hamer_features_applied", False)
        ):
            return False
        if "image_paths" not in batch:
            raise KeyError(
                f"Online {encoder} is enabled but image_paths are missing from the batch"
            )

        bbx_xys = batch["bbx_xys"]
        batch_size, length = bbx_xys.shape[:2]
        device = bbx_xys.device

        encode_mask = (
            torch.isfinite(bbx_xys).all(dim=-1)
            & (bbx_xys[..., 2] > 0)
        )
        length_mask = length_to_mask(
            torch.as_tensor(batch["length"], device=device),
            length,
        )
        encode_mask &= length_mask[:, :, None]

        mask_dict = batch.setdefault("mask", {})
        for mask_name in ("has_img_mask", "has_bbx_mask", "hand_valid_mask"):
            mask_value = mask_dict.get(mask_name)
            if mask_value is None:
                continue
            encode_mask &= self._expand_online_hand_mask(
                mask_value,
                batch_size=batch_size,
                length=length,
                device=device,
                name=mask_name,
            )

        batch["_online_imgseq_features_applied"] = True
        batch["_online_hamer_features_applied"] = True
        feature_dim = resolve_online_imgseq_feature_dim(encoder, cfg)
        if not bool(encode_mask.any()):
            batch["f_imgseq"] = torch.zeros(
                batch_size,
                length,
                2,
                feature_dim,
                dtype=torch.float32,
                device=device,
            )
            mask_dict["has_f_imgseq_mask"] = torch.zeros_like(encode_mask)
            empty_stats = {
                "requested_hands": 0,
                "encoded_hands": 0,
                "missing_frames": 0,
                "read_frames": 0,
                "encoder": encoder,
            }
            batch["_online_imgseq_stats"] = empty_stats
            batch["_online_hamer_stats"] = empty_stats
            return False

        if encoder == "hamer":
            from hamer.encode_imgseq import encode_batch_from_bbx_paths

            runtime = self._get_online_hamer_runtime(device)
        elif encoder == "wilor":
            from model.online_wilor import encode_batch_from_bbx_paths

            runtime = self._get_online_wilor_runtime(device)
        else:
            raise ValueError(f"Unsupported online image encoder: {encoder}")
        online_features, encoded_mask, stats = encode_batch_from_bbx_paths(
            self._online_imgseq_image_paths(batch, cfg),
            bbx_xys,
            encode_mask,
            self._online_hamer_rescale_factors(batch, batch_size, cfg),
            runtime=runtime,
            batch_size=int(cfg.get("batch_size", 16)),
            preprocess_backend=str(cfg.get("preprocess_backend", "skimage")),
            gaussian_mode=str(cfg.get("gaussian_mode", "reference")),
            temporal_stride=int(cfg.get("temporal_stride", 1)),
            amp_dtype=str(cfg.get("amp_dtype", "inherit")),
            video_workers=int(cfg.get("video_workers", 1)),
            video_prefetch_buffer=int(cfg.get("video_prefetch_buffer", 2)),
        )
        missing_mask = encode_mask & ~encoded_mask
        missing_count = int(missing_mask.sum().item())
        missing_policy = str(cfg.get("missing_image_policy", "error")).lower()
        if missing_count and missing_policy == "error":
            raise RuntimeError(
                f"Online {encoder} failed to encode {missing_count} requested hand/frame slots"
            )
        if missing_policy not in {"zero", "error"}:
            raise ValueError(
                "online frontend missing_image_policy must be 'zero' or 'error', "
                f"got {missing_policy!r}"
            )

        batch["f_imgseq"] = online_features.to(device=device, dtype=torch.float32)
        mask_dict["has_f_imgseq_mask"] = encoded_mask
        stats["zero_hands"] = missing_count
        stats["encoder"] = encoder
        batch["_online_imgseq_stats"] = stats
        batch["_online_hamer_stats"] = stats
        return True

    def _get_online_da3_runtime(self, device: torch.device) -> dict:
        runtime = getattr(self, "_online_da3_runtime", None)
        if runtime is not None:
            runtime_device = torch.device(runtime["device"])
            if runtime_device != device:
                raise RuntimeError(
                    f"Online DA3 was initialized on {runtime_device}, "
                    f"current device is {device}"
                )
            return runtime

        cfg = getattr(self, "online_da3_cfg", {})
        da3_root = Path(str(cfg.get("da3_root", ""))).expanduser()
        checkpoint = Path(str(cfg.get("checkpoint", ""))).expanduser()
        if not (da3_root / "src").is_dir():
            raise FileNotFoundError(f"Online DA3 source not found: {da3_root / 'src'}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"Online DA3 checkpoint not found: {checkpoint}")

        from model.online_da3 import build_da3_runtime

        rank = int(os.environ.get("LOCAL_RANK", "0"))
        print(
            f"[online-da3][rank={rank}] loading frozen model on {device} "
            f"from {checkpoint}",
            flush=True,
        )
        runtime = build_da3_runtime(
            da3_root=da3_root,
            checkpoint=checkpoint,
            device=device,
        )
        self._online_da3_runtime = runtime
        print(f"[online-da3][rank={rank}] frozen model ready", flush=True)
        return runtime

    def _maybe_refresh_online_da3_scene(
        self,
        batch: dict,
        *,
        mode: str | None,
    ) -> bool:
        cfg = getattr(self, "online_da3_cfg", {})
        if cfg is None or not bool(cfg.get("enabled", False)):
            return False
        is_training_pass = bool(self.training and mode is not None)
        is_eval_pass = bool(
            not self.training and cfg.get("run_during_eval", False)
        )
        if not (is_training_pass or is_eval_pass):
            return False
        if bool(batch.get("_online_da3_scene_applied", False)):
            return False
        if "image_paths" not in batch:
            raise KeyError("Online DA3 is enabled but image_paths are missing from the batch")
        if "K_fullimg" not in batch:
            raise KeyError("Online DA3 is enabled but K_fullimg is missing from the batch")
        if "length" not in batch:
            raise KeyError("Online DA3 is enabled but length is missing from the batch")

        K_fullimg = batch["K_fullimg"]
        if not torch.is_tensor(K_fullimg):
            raise TypeError(
                "Online DA3 expects K_fullimg to be a tensor, got "
                f"{type(K_fullimg)!r}"
            )
        if K_fullimg.ndim != 3 or tuple(K_fullimg.shape[-2:]) != (3, 3):
            raise ValueError(
                "Online DA3 expects K_fullimg shape (B,3,3), got "
                f"{tuple(K_fullimg.shape)}"
            )

        from model.online_da3 import (
            first_available_image_locators,
            infer_scene_from_paths,
        )

        batch_size = int(K_fullimg.shape[0])
        image_paths = self._online_imgseq_image_paths(batch, cfg)
        available_locators = first_available_image_locators(image_paths)
        if len(available_locators) != batch_size:
            raise ValueError(
                "Online DA3 image locator count does not match K batch: "
                f"{len(available_locators)} vs {batch_size}"
            )
        missing_indices = [
            batch_index
            for batch_index, locator in enumerate(available_locators)
            if locator is None
        ]
        missing_image_policy = str(
            cfg.get("missing_image_policy", "error")
        ).strip().lower()
        if missing_image_policy not in {"error", "mask"}:
            raise ValueError(
                "online_da3.missing_image_policy must be 'error' or 'mask', "
                f"got {missing_image_policy!r}"
            )

        def missing_context(batch_index: int) -> str:
            fields = [f"batch_index={batch_index}"]
            for key in (
                "source_file",
                "online_hamer_dataset",
                "online_hamer_ego_h5",
                "join_key",
            ):
                values = batch.get(key)
                if isinstance(values, (list, tuple)) and batch_index < len(values):
                    value = values[batch_index]
                    if value is not None:
                        fields.append(f"{key}={value}")
            return ", ".join(fields)

        if missing_indices and missing_image_policy == "error":
            raise ValueError(
                "Online DA3 found no non-empty image locator for "
                + "; ".join(missing_context(index) for index in missing_indices)
            )
        if missing_indices:
            rank = int(os.environ.get("LOCAL_RANK", "0"))
            print(
                f"[online-da3][rank={rank}] masking "
                f"{len(missing_indices)}/{batch_size} batch item(s) with no RGB "
                "locator: "
                + "; ".join(missing_context(index) for index in missing_indices),
                flush=True,
            )

        valid_indices = [
            batch_index
            for batch_index, locator in enumerate(available_locators)
            if locator is not None
        ]
        inference_batch_size = cfg.get("inference_batch_size")
        if valid_indices:
            runtime = self._get_online_da3_runtime(K_fullimg.device)
            valid_index_tensor = torch.tensor(
                valid_indices,
                device=K_fullimg.device,
                dtype=torch.long,
            )
            valid_paths = [
                [available_locators[index]]
                for index in valid_indices
            ]
            with torch.no_grad():
                valid_scene = infer_scene_from_paths(
                    valid_paths,
                    K_fullimg.index_select(0, valid_index_tensor),
                    runtime=runtime,
                    process_res=int(cfg.get("process_res", 504)),
                    process_res_method=str(
                        cfg.get("process_res_method", "upper_bound_resize")
                    ),
                    decode_workers=int(cfg.get("decode_workers", 8)),
                    video_decoder_threads=int(cfg.get("video_decoder_threads", 1)),
                    video_open_retries=int(cfg.get("video_open_retries", 3)),
                    video_retry_delay_seconds=float(
                        cfg.get("video_retry_delay_seconds", 0.25)
                    ),
                    inference_batch_size=(
                        int(inference_batch_size)
                        if inference_batch_size is not None
                        else None
                    ),
                )

            if len(valid_indices) == batch_size:
                scene = valid_scene
            else:
                scene = {}
                for key in (
                    "scene_first_img",
                    "scene_xyzmap",
                    "scene_K_depth",
                    "scene_depth",
                ):
                    valid_value = valid_scene[key]
                    full_value = valid_value.new_zeros(
                        (batch_size, *valid_value.shape[1:])
                    )
                    scatter_indices = valid_index_tensor.to(valid_value.device)
                    full_value.index_copy_(0, scatter_indices, valid_value)
                    scene[key] = full_value
                scene_locators = [None] * batch_size
                for valid_offset, batch_index in enumerate(valid_indices):
                    scene_locators[batch_index] = valid_scene[
                        "scene_image_locators"
                    ][valid_offset]
                scene["scene_image_locators"] = scene_locators
        else:
            scene_first_img = batch.get("scene_first_img")
            scene_xyzmap = batch.get("scene_xyzmap")
            if not torch.is_tensor(scene_first_img) or not torch.is_tensor(
                scene_xyzmap
            ):
                raise RuntimeError(
                    "Online DA3 cannot mask an all-missing RGB batch without "
                    "collated scene_first_img/scene_xyzmap placeholders"
                )
            scene = {
                "scene_first_img": torch.zeros_like(scene_first_img),
                "scene_xyzmap": torch.zeros_like(scene_xyzmap),
                "scene_K_depth": K_fullimg.detach().clone(),
                "scene_depth": scene_xyzmap.new_zeros(
                    scene_xyzmap.shape[:3]
                ),
                "scene_image_locators": [None] * batch_size,
            }

        for key in (
            "scene_first_img",
            "scene_xyzmap",
            "scene_K_depth",
            "scene_depth",
            "scene_image_locators",
        ):
            batch[key] = scene[key]

        lengths = torch.as_tensor(
            batch["length"],
            device=K_fullimg.device,
            dtype=torch.long,
        )
        if lengths.ndim == 0:
            lengths = lengths.unsqueeze(0)
        if tuple(lengths.shape) != (batch_size,):
            raise ValueError(
                f"Online DA3 expected length shape ({batch_size},), got "
                f"{tuple(lengths.shape)}"
            )
        if "bbx_xys" in batch:
            sequence_length = int(batch["bbx_xys"].shape[1])
        else:
            sequence_length = int(lengths.max().item())
        has_scene_mask = length_to_mask(
            lengths,
            sequence_length,
        )
        if missing_indices:
            available_mask = torch.tensor(
                [locator is not None for locator in available_locators],
                device=has_scene_mask.device,
                dtype=torch.bool,
            )
            has_scene_mask = has_scene_mask & available_mask[:, None]
        batch.setdefault("condition_mask", {})["has_scene_mask"] = has_scene_mask
        batch["_online_da3_stats"] = {
            "batch_size": batch_size,
            "valid_batch_size": len(valid_indices),
            "missing_batch_size": len(missing_indices),
            "height": int(scene["scene_depth"].shape[1]),
            "width": int(scene["scene_depth"].shape[2]),
            "inference_batch_size": (
                int(inference_batch_size)
                if inference_batch_size is not None
                else batch_size
            ),
        }
        batch["_online_da3_scene_applied"] = True
        return True

    def load_and_freeze_llm(self, text_encoder_cfg):
        """Load and freeze T5 text encoder"""
        llm_version = text_encoder_cfg.llm_version
        local_pretrained_path = text_encoder_cfg.get("local_pretrained_path")
        cache_dir = text_encoder_cfg.get("cache_dir")
        local_files_only = bool(text_encoder_cfg.get("local_files_only", False))

        load_candidates: list[tuple[str, str, bool]] = []
        if local_pretrained_path:
            local_path = Path(local_pretrained_path).expanduser()
            if local_path.exists():
                load_candidates.append((str(local_path), "local path", True))
            else:
                print(f"⚠ T5 local_pretrained_path not found: {local_path}")
        load_candidates.append((llm_version, "model id", local_files_only))

        last_error = None
        tokenizer = None
        model = None
        for source, source_label, source_local_only in load_candidates:
            try:
                load_kwargs = {}
                if cache_dir:
                    load_kwargs["cache_dir"] = cache_dir
                if source_local_only:
                    load_kwargs["local_files_only"] = True
                tokenizer = T5Tokenizer.from_pretrained(source, **load_kwargs)
                model = T5EncoderModel.from_pretrained(source, **load_kwargs)
                print(f"✓ Loaded T5 from {source_label}: {source}")
                break
            except Exception as exc:
                last_error = exc
                print(f"⚠ Failed to load T5 from {source_label} {source}: {exc}")

        if tokenizer is None or model is None:
            raise RuntimeError(
                f"Failed to load T5 model {llm_version}. Last error: {last_error}"
            )

        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        return model, tokenizer

    def encode_text(self, raw_text, has_text=None):
        """
        Encode text using T5

        Args:
            raw_text: list of strings
            has_text: (B,) bool tensor

        Returns:
            encoded_text: (B, max_text_len, text_dim)
        """
        device = next(self.parameters()).device

        # Move text_encoder to the same device (needed because it's wrapped in a list)
        if self.text_encoder[0].device != device:
            self.text_encoder[0] = self.text_encoder[0].to(device)

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=False):
                max_text_len = self.max_text_len

                encoded = self.tokenizer.batch_encode_plus(
                    raw_text,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=max_text_len,
                    truncation=True,
                )
                input_ids = encoded.input_ids.to(device)
                attn_mask = encoded.attention_mask.to(device)

                output = self.text_encoder[0](
                    input_ids=input_ids, attention_mask=attn_mask
                )
                encoded_text = output.last_hidden_state.detach()

                encoded_text = encoded_text[:, :max_text_len]
                attn_mask = attn_mask[:, :max_text_len]
                encoded_text *= attn_mask.unsqueeze(-1)

        if has_text is not None:
            no_text = ~has_text
            encoded_text[no_text] = 0

        return encoded_text
