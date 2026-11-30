from __future__ import annotations

from typing import Any, Mapping


ONLINE_IMGSEQ_FEATURE_DIMS = {
    "hamer": 1024,
    "wilor": 1120,
}


def resolve_online_imgseq_config(
    model_cfg: Mapping[str, Any] | Any,
) -> tuple[str, Any]:
    """Resolve the generic online frontend while preserving online_hamer configs."""
    online_cfg = model_cfg.get("online_imgseq")
    legacy_hamer_cfg = model_cfg.get("online_hamer")
    online_enabled = bool(
        online_cfg is not None and online_cfg.get("enabled", False)
    )
    legacy_enabled = bool(
        legacy_hamer_cfg is not None and legacy_hamer_cfg.get("enabled", False)
    )
    if online_enabled and legacy_enabled:
        raise ValueError(
            "Enable only one online image frontend: online_imgseq or online_hamer"
        )

    if online_cfg is not None:
        encoder = str(online_cfg.get("encoder", "hamer")).strip().lower()
        if encoder not in ONLINE_IMGSEQ_FEATURE_DIMS:
            raise ValueError(
                "online_imgseq.encoder must be 'hamer' or 'wilor', "
                f"got {encoder!r}"
            )
        if online_enabled or not legacy_enabled:
            return encoder, online_cfg

    return "hamer", legacy_hamer_cfg or {}


def resolve_online_imgseq_feature_dim(encoder: str, cfg: Any) -> int:
    expected = ONLINE_IMGSEQ_FEATURE_DIMS[encoder]
    feature_dim = int(cfg.get("feature_dim", expected))
    if feature_dim != expected:
        raise ValueError(
            f"The {encoder} online frontend emits {expected} features, "
            f"but feature_dim={feature_dim}"
        )
    return feature_dim
