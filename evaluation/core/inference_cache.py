from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


ROOT_DIR = Path(__file__).resolve().parents[2]
FINGERPRINT_SCHEMA = "gen_hand_inference_code_v1"
CORE_INFERENCE_FILES = (
    "model/gen_hand.py",
    "model/hand_pipeline.py",
    "model/hand_denoiser.py",
    "model/hand_diffusion.py",
    "model/mano_endecoder.py",
    "model/scene_encoder.py",
    "model/full_image_condition.py",
    "model/online_imgseq.py",
    "model/pred_cam_checkpoint.py",
    "model/network/cfg_sampler.py",
    "model/network/projective_rope.py",
    "model/diffusion_utils/gaussian_diffusion.py",
    "model/diffusion_utils/model_util.py",
    "model/diffusion_utils/respace.py",
    "model/utils/geo_transform.py",
    "model/utils/rotation_conversions.py",
    "demo/common.py",
    "demo/run_demo.py",
)


def inference_code_fingerprint(
    runner_relative_path: str | Path,
    *,
    repo_root: Path = ROOT_DIR,
    extra_relative_paths: Iterable[str | Path] = (),
) -> dict[str, object]:
    """Hash inference implementation files using stable repository-relative names."""
    repo_root = Path(repo_root).resolve()
    relative_paths = [
        *(Path(value) for value in CORE_INFERENCE_FILES),
        *(Path(value) for value in extra_relative_paths),
        Path(runner_relative_path),
    ]
    # Preserve the declared dependency order while hashing every file once.
    unique_paths = list(dict.fromkeys(path.as_posix() for path in relative_paths))
    aggregate = hashlib.sha256()
    aggregate.update(FINGERPRINT_SCHEMA.encode("utf-8") + b"\0")
    files: list[dict[str, object]] = []
    for relative_name in unique_paths:
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(
                "Inference fingerprint paths must be repository-relative: "
                f"{relative_name}"
            )
        source_path = repo_root / relative_path
        content = source_path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        encoded_name = relative_path.as_posix().encode("utf-8")
        aggregate.update(len(encoded_name).to_bytes(8, "big"))
        aggregate.update(encoded_name)
        aggregate.update(len(content).to_bytes(8, "big"))
        aggregate.update(content)
        files.append(
            {
                "path": relative_path.as_posix(),
                "sha256": digest,
                "size_bytes": len(content),
            }
        )
    return {
        "schema": FINGERPRINT_SCHEMA,
        "algorithm": "sha256",
        "digest": aggregate.hexdigest(),
        "files": files,
    }


def cache_fingerprint_matches(
    metadata: dict[str, object],
    expected_fingerprint: dict[str, object],
) -> bool:
    """Require a complete current fingerprint; legacy metadata is stale."""
    cached = metadata.get("inference_code_fingerprint")
    return isinstance(cached, dict) and cached == expected_fingerprint
