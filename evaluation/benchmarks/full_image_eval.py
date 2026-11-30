"""Attach frozen full-image features in the shared evaluation launcher.

Training sidecars remain read-only. Missing/repaired frames are encoded with
the model's DINO and cached separately, independently of bbox protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[2])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from model.full_image_condition import encode_full_image_paths
from model.full_image_feature_prefetch import (
    SidecarFullImageEncoder,
    attach_full_image_response,
    build_full_image_request,
)
from script.eval_metrics.baseline_sequence_cache import cache_lock
from script.eval_metrics.h5_sample import prepare_image_paths
from script.eval_metrics.shared_detector_frontend import image_signature


def resolve_full_image_batch_paths(
    batch: dict[str, Any], data_dir: Path, full_cfg: dict[str, Any] | None = None
) -> None:
    """Resolve materialized Ours samples through the same RGB reader as HaMeR."""
    sequence = next(
        (
            path
            for path in (data_dir, *data_dir.parents)
            if re.fullmatch(r"seq_[0-9]+", path.name)
            and path.parent.name in {"train", "val", "test"}
        ),
        None,
    )
    if sequence is None:
        return
    lengths = torch.as_tensor(batch["length"]).reshape(-1)
    if lengths.numel() != 1:
        raise ValueError("Shared full-image evaluation expects one sequence per job")
    meta = batch.get("meta", [{}])
    if isinstance(meta, list):
        meta = meta[0]
    meta = dict(meta) if isinstance(meta, dict) else {}
    # The sparse overlay is currently a HOT3D repair mechanism. EgoDex image
    # paths are MP4#frame locators and must remain under its normal video-root
    # resolver; treating an EgoDex seq_N directory as HOT3D corrupts that URI.
    dataset_id = str(meta.get("dataset_id", "")).lower()
    existing = batch.get("image_paths")
    has_existing_paths = (
        existing is not None
        and len(existing) > 0
        and isinstance(existing[0], (list, tuple))
        and len(existing[0]) > 0
    )
    if dataset_id not in {"hot3d", "hot3dclip"} and has_existing_paths:
        # Materialized EgoDex samples already carry their extracted frame paths.
        return
    if has_existing_paths:
        meta["img_paths"] = list(existing[0])
    # This is a resolver-only descriptor, not an H5 file to load. Its standard
    # dataset/split/seq layout identifies the original RGB sequence.
    sample = {
        "sample_path": str(sequence.with_suffix(".h5")),
        "length": int(lengths[0]),
        "meta": meta,
    }
    if dataset_id == "egodex":
        full_cfg = full_cfg or {}
        split = sequence.parent.name
        video_root = full_cfg.get(
            "egodex_train_video_root" if split == "train" else "egodex_test_video_root"
        )
        if not video_root:
            raise FileNotFoundError(
                f"No EgoDex video root configured for {split}: {data_dir}"
            )
        prepare_image_paths(
            sample,
            Path(str(video_root)),
            data_dir / ".egodex_frames",
            direct_rgb_root=None,
        )
    else:
        # Other frame-based datasets (TACO, ARCTIC, OAKINK, ...) use the
        # relocatable direct RGB resolver. Only EgoDex needs a video root.
        prepare_image_paths(sample, Path("/"), data_dir / ".egodex_frames")
    if "img_paths" not in meta:
        raise KeyError(f"Cannot resolve Ours full-image RGB for {data_dir}")
    batch["image_paths"] = [list(meta["img_paths"])]
    batch["rgb_overlay_signature"] = meta.get("rgb_overlay_signature")


class EvaluationFullImageFrontend:
    def __init__(self, full_cfg: Any, scene_cfg: Any, cache_root: Path) -> None:
        self.cfg = (
            OmegaConf.to_container(full_cfg, resolve=True)
            if OmegaConf.is_config(full_cfg)
            else dict(full_cfg or {})
        )
        self.enabled = bool(self.cfg.get("enabled", False)) and bool(
            self.cfg.get("run_during_eval", True)
        )
        self.cache_root = cache_root
        self.sidecar = None
        if self.enabled and self.cfg.get("feature_backend", "inline") == "sidecar":
            self.sidecar = SidecarFullImageEncoder(
                self.cfg["sidecar_path"], self.cfg, scene_cfg
            )
        self.encoder_code_sha256 = hashlib.sha256(
            (
                Path(__file__).resolve().parents[2] / "model/full_image_condition.py"
            ).read_bytes()
        ).hexdigest()

    def close(self) -> None:
        if self.sidecar is not None:
            self.sidecar.close()

    def _encode_missing(self, model: Any, locators: list[str]) -> tuple[dict, bool]:
        cache = self.sidecar.feature_cache
        identity = {
            "schema_version": 1,
            "namespace": cache.namespace,
            "encoder_code_sha256": self.encoder_code_sha256,
            "image_signature": image_signature(
                [Path(path.split("#frame=", 1)[0]) for path in locators]
            ),
            "locators": locators,
            "amp_dtype": self.cfg.get("amp_dtype", "inherit"),
            "input_size": self.cfg.get("input_size", [224, 224]),
            "spatial_grid": self.cfg.get("spatial_grid", [4, 4]),
            "dtype": str(cache.dtype),
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()
        path = self.cache_root / digest[:2] / f"{digest}.pt"
        with cache_lock(path):
            if path.is_file():
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if payload.get("identity") == identity:
                    return payload, True
            rgb_encoder = model.scene_encoder.rgb_encoder
            rgb_encoder.eval()
            with torch.no_grad():
                features, mask, sizes = encode_full_image_paths(
                    [locators],
                    torch.ones(
                        1,
                        len(locators),
                        dtype=torch.bool,
                        device=next(rgb_encoder.parameters()).device,
                    ),
                    rgb_encoder=rgb_encoder,
                    feature_dim=int(model.scene_encoder.dinov2_dim),
                    input_size=tuple(identity["input_size"]),
                    output_grid=tuple(identity["spatial_grid"]),
                    # Training's value may be 256 for a dedicated offline GPU.
                    encoder_batch_size=min(
                        int(self.cfg.get("encoder_batch_size", 16)), 16
                    ),
                    amp_dtype=identity["amp_dtype"],
                    missing_image_policy="error",
                    decode_workers=min(int(self.cfg.get("decode_workers", 1)), 8),
                    video_decoder_threads=int(self.cfg.get("video_decoder_threads", 1)),
                    video_open_retries=int(self.cfg.get("video_open_retries", 3)),
                    video_retry_delay_seconds=float(
                        self.cfg.get("video_retry_delay_seconds", 0.25)
                    ),
                )
            if not bool(mask.all()):
                raise RuntimeError(
                    "DINO did not encode every requested evaluation repair"
                )
            payload = {
                "identity": identity,
                "features": features[0].detach().to(device="cpu", dtype=cache.dtype),
                "sizes": sizes[0].detach().cpu(),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
            try:
                with os.fdopen(fd, "wb") as stream:
                    torch.save(payload, stream)
                os.replace(name, path)
            finally:
                Path(name).unlink(missing_ok=True)
            return payload, False

    def __call__(self, model: Any, batch: dict[str, Any], data_dir: Path) -> None:
        if not self.enabled:
            return
        if model.training:
            raise RuntimeError(
                "EvaluationFullImageFrontend cannot be used for training"
            )
        resolve_full_image_batch_paths(batch, data_dir, self.cfg)
        if self.sidecar is None:
            # Inline checkpoints already attach features in prepare_batch.
            # A remote training launcher is unavailable in standalone eval.
            if self.cfg.get("feature_backend") == "remote_prefetch":
                model.full_image_condition_cfg = {
                    **self.cfg,
                    "feature_backend": "inline",
                    "encoder_batch_size": min(
                        int(self.cfg.get("encoder_batch_size", 16)), 16
                    ),
                }
            return

        request = build_full_image_request(batch, self.cfg, check_image_paths=True)
        requested = request["requested_mask"]
        positions: dict[str, list[tuple[int, int]]] = {}
        for b, sequence in enumerate(request["image_paths"]):
            for i in range(requested.shape[1]):
                if bool(requested[b, i]):
                    positions.setdefault(sequence[i], []).append((b, i))
        cache = self.sidecar.feature_cache
        hits, _unavailable = cache.get_many_with_status(list(positions))
        hits = dict(hits)
        # A now-readable file that was an offline tombstone must be encoded,
        # not silently treated as unavailable again. Overlay paths naturally
        # become new locators and cannot match stale original-image features.
        missing = [locator for locator in positions if locator not in hits]
        fallback_hit = False
        if missing:
            extra, fallback_hit = self._encode_missing(model, missing)
            for i, locator in enumerate(missing):
                hits[locator] = (extra["features"][i], extra["sizes"][i].tolist())
        device = batch["T_w2c_raw"].device
        features = torch.zeros(
            *requested.shape, *cache.feature_shape, dtype=cache.dtype
        )
        sizes = torch.zeros(*requested.shape, 2)
        encoded = torch.zeros_like(requested)
        for locator, indexes in positions.items():
            feature, size = hits[locator]
            for b, i in indexes:
                features[b, i] = feature
                sizes[b, i] = torch.as_tensor(size)
                encoded[b, i] = True
        source_sizes = request.get("source_image_sizes")
        if source_sizes is not None:
            valid_sizes = torch.isfinite(source_sizes).all(-1) & (source_sizes > 0).all(
                -1
            )
            sizes = torch.where((encoded & valid_sizes)[..., None], source_sizes, sizes)
        response = {
            # Sidecar storage is BF16, but standalone evaluation is usually
            # FP32 (outside training's autocast context).
            "patch_tokens": features.to(
                device=device,
                dtype=next(
                    getattr(
                        model, "full_image_conditioner", model.scene_encoder.rgb_encoder
                    ).parameters()
                ).dtype,
            ),
            "encoded_mask": encoded.to(device),
            "image_sizes": sizes.to(device),
        }
        attach_full_image_response(batch, request, response)
        if request["sanitized_has_img_mask"] is not None:
            batch["mask"]["has_img_mask"] = batch["mask"]["has_img_mask"].to(device)
        batch["_full_image_stats"].update(
            {
                "eval_sidecar_hits": len(positions) - len(missing),
                "eval_cache_hits": len(missing) if fallback_hit else 0,
                "eval_encoded_missing": 0 if fallback_hit else len(missing),
            }
        )
        print(
            f"[full-image-eval] {data_dir}: sidecar={len(positions) - len(missing)} "
            f"eval-cache={len(missing) if fallback_hit else 0} "
            f"encoded={0 if fallback_hit else len(missing)}",
            flush=True,
        )
