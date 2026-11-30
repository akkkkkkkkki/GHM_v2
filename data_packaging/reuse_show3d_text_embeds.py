#!/usr/bin/env python3
"""Fail-closed reuse of canonical SHOW3D T5 embeddings in a rebuilt export."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import h5py
import numpy as np


DEFAULT_SOURCE_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v6/show3d"
)
MANIFEST_NAME = "_show3d_text_embed_reuse_manifest.json"
MANIFEST_SCHEMA_VERSION = "show3d_text_embed_reuse_v1"
EXPECTED_EMBED_SHAPE = (1, 77, 1024)
EXPECTED_EMBED_DTYPE = np.dtype(np.float32)
EXPECTED_TEXT_MODEL = "t5-3b"
EXPECTED_TEXT_SOURCE = "recomputed_from_h5_text_options"
EXPECTED_MODEL_SNAPSHOT = "bed96aab9ee46012a5046386105ee5fd0ac572f0"
EXPECTED_TARGET_SCHEMA = "genhand_show3d_joints_v3"
TEXT_EMBED_METADATA_ATTR = "text_embed_metadata"
SEQ_PATTERN = re.compile(r"^seq_(\d+)\.h5$")
SPLITS = ("train", "test")

TOP_IDENTITY_FIELDS = (
    "seq_idx",
    "source_scene_idx",
    "sequence_id",
    "join_key",
    "source_hand_pose_version",
)
META_IDENTITY_FIELDS = (
    "seq_idx",
    "source_scene_idx",
    "sequence_id",
    "subject_id",
    "scene_id",
    "camera",
    "camera_idx",
)


class ReuseValidationError(RuntimeError):
    """Raised after an error manifest has been written."""

    def __init__(self, message: str, manifest: dict[str, Any]):
        super().__init__(message)
        self.manifest = manifest


@dataclass(frozen=True)
class IndexedPackage:
    seq_idx: int
    split_dir: str
    path: Path


@dataclass(frozen=True)
class ReusePlan:
    seq_idx: int
    source: IndexedPackage
    target: IndexedPackage
    identity: dict[str, Any]
    texts: list[str]
    caption: str
    text_sha256: str
    embedding_sha256: str
    source_metadata_raw: str
    source_text_embed_source: str
    target_embedding_state: str


def _decode_value(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _decode_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_decode_value(item) for item in value]
    return value


def normalize_text_options(value: Any) -> list[str]:
    """Match recompute_h5_text_embeds.normalize_text_options semantics."""
    value = _decode_value(value)
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                return normalize_text_options(json.loads(stripped))
            except json.JSONDecodeError:
                return [stripped]
        return [stripped]
    if isinstance(value, dict):
        keys = [key for key in value if not str(key).startswith("_")]
        return [
            str(_decode_value(value[key])).strip()
            for key in sorted(
                keys,
                key=lambda item: (
                    (0, int(item)) if str(item).isdigit() else (1, str(item))
                ),
            )
            if str(_decode_value(value[key])).strip()
        ]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def read_texts(h5_file: h5py.File) -> list[str]:
    """Match recompute_h5_text_embeds.read_texts encoder-input semantics."""
    if "text_options" in h5_file and isinstance(
        h5_file["text_options"], h5py.Dataset
    ):
        texts = normalize_text_options(h5_file["text_options"][()])
        if texts:
            return texts
    if "text_options" in h5_file.attrs:
        texts = normalize_text_options(h5_file.attrs["text_options"])
        if texts:
            return texts
    caption = _decode_value(h5_file.attrs.get("caption", ""))
    return [caption.strip()] if isinstance(caption, str) and caption.strip() else []


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _embedding_sha256(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value, dtype=np.float32)
    return _sha256_bytes(contiguous.tobytes(order="C"))


def _relative_path(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def index_packages(root: Path, *, role: str) -> dict[int, IndexedPackage]:
    """Merge train/test by seq_idx and reject malformed or duplicate packages."""
    root = root.expanduser().resolve()
    indexed: dict[int, IndexedPackage] = {}
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            raise ValueError(f"{role} split directory does not exist: {split_dir}")
        for path in sorted(split_dir.glob("*.h5")):
            match = SEQ_PATTERN.fullmatch(path.name)
            if match is None:
                raise ValueError(f"{role} has malformed HDF5 filename: {path}")
            seq_idx = int(match.group(1))
            if seq_idx in indexed:
                previous = indexed[seq_idx]
                raise ValueError(
                    f"{role} has duplicate seq_idx={seq_idx}: "
                    f"{previous.path} and {path}"
                )
            indexed[seq_idx] = IndexedPackage(
                seq_idx=seq_idx,
                split_dir=split,
                path=path.resolve(),
            )
    if not indexed:
        raise ValueError(f"{role} has no seq_*.h5 packages under {root}")
    return indexed


def _require_group(h5_file: h5py.File, name: str, *, path: Path) -> h5py.Group:
    value = h5_file.get(name)
    if not isinstance(value, h5py.Group):
        raise ValueError(f"{path}: missing HDF5 group {name!r}")
    return value


def _read_identity(
    h5_file: h5py.File,
    package: IndexedPackage,
    *,
    target: bool,
) -> dict[str, Any]:
    path = package.path
    if _decode_value(h5_file.attrs.get("dataset_id", "")) != "show3d":
        raise ValueError(f"{path}: dataset_id must be 'show3d'")
    if not bool(h5_file.attrs.get("complete", False)):
        raise ValueError(f"{path}: package is not complete")

    top: dict[str, Any] = {}
    for field in TOP_IDENTITY_FIELDS:
        if field not in h5_file.attrs:
            raise ValueError(f"{path}: missing top-level identity attr {field!r}")
        top[field] = _decode_value(h5_file.attrs[field])
    if int(top["seq_idx"]) != package.seq_idx:
        raise ValueError(
            f"{path}: seq_idx attr={top['seq_idx']!r} does not match filename "
            f"seq_idx={package.seq_idx}"
        )
    if top["source_hand_pose_version"] != "v2":
        raise ValueError(
            f"{path}: source_hand_pose_version={top['source_hand_pose_version']!r}, "
            "expected 'v2'"
        )

    meta_group = _require_group(h5_file, "meta", path=path)
    meta: dict[str, Any] = {}
    for field in META_IDENTITY_FIELDS:
        if field not in meta_group.attrs:
            raise ValueError(f"{path}: missing meta identity attr {field!r}")
        meta[field] = _decode_value(meta_group.attrs[field])

    for field in ("seq_idx", "source_scene_idx", "sequence_id"):
        if top[field] != meta[field]:
            raise ValueError(
                f"{path}: top/meta {field} mismatch: "
                f"{top[field]!r} != {meta[field]!r}"
            )
    if int(meta["seq_idx"]) != package.seq_idx:
        raise ValueError(
            f"{path}: meta seq_idx={meta['seq_idx']!r} does not match filename"
        )

    if target:
        target_schema = _decode_value(
            h5_file.attrs.get("dataset_schema_version", "")
        )
        if target_schema != EXPECTED_TARGET_SCHEMA:
            raise ValueError(
                f"{path}: target dataset_schema_version={target_schema!r}, "
                f"expected={EXPECTED_TARGET_SCHEMA!r}"
            )
        if not bool(h5_file.attrs.get("contains_first_img", False)):
            raise ValueError(f"{path}: rebuilt target must contain first_img")
        if "first_img" not in h5_file:
            raise ValueError(f"{path}: rebuilt target first_img dataset is missing")
        if not bool(h5_file.attrs.get("first_frame_adjusted", False)):
            raise ValueError(
                f"{path}: rebuilt target must use first-frame adjustment"
            )
        top_split = _decode_value(h5_file.attrs.get("split", ""))
        meta_split = _decode_value(meta_group.attrs.get("split", ""))
        if top_split != package.split_dir or meta_split != package.split_dir:
            raise ValueError(
                f"{path}: target split attrs top={top_split!r}, "
                f"meta={meta_split!r}, directory={package.split_dir!r}"
            )
        top_source_split = _decode_value(
            h5_file.attrs.get("source_official_split", "")
        )
        meta_source_split = _decode_value(
            meta_group.attrs.get("source_official_split", "")
        )
        if top_source_split != "train" or meta_source_split != "train":
            raise ValueError(
                f"{path}: target source_official_split must be 'train' at both "
                f"top/meta, got {top_source_split!r}/{meta_source_split!r}"
            )

    source_camera = h5_file.attrs.get("source_camera")
    if source_camera is not None:
        source_camera = _decode_value(source_camera)
        if source_camera != meta["camera"]:
            raise ValueError(
                f"{path}: source_camera={source_camera!r} != "
                f"meta camera={meta['camera']!r}"
            )

    return {
        "top": top,
        "meta": meta,
    }


def _read_encoder_text(
    h5_file: h5py.File,
    path: Path,
) -> tuple[list[str], str]:
    text_options = h5_file.get("text_options")
    if not isinstance(text_options, h5py.Dataset):
        raise ValueError(f"{path}: text_options must be an HDF5 dataset")
    normalized_options = normalize_text_options(text_options[()])
    encoder_texts = read_texts(h5_file)
    if encoder_texts != normalized_options:
        raise ValueError(
            f"{path}: read_texts encoder input differs from text_options"
        )
    if len(encoder_texts) != 1 or not encoder_texts[0]:
        raise ValueError(
            f"{path}: SHOW3D overall encoder input must contain exactly one text"
        )

    raw_caption = _decode_value(h5_file.attrs.get("caption", ""))
    if not isinstance(raw_caption, str):
        raise ValueError(f"{path}: caption must be a string")
    if raw_caption != encoder_texts[0]:
        raise ValueError(
            f"{path}: caption does not exactly equal text_options[0]"
        )
    return encoder_texts, raw_caption


def _read_source_embedding(
    h5_file: h5py.File,
    path: Path,
    texts: list[str],
) -> tuple[np.ndarray, str, str, dict[str, Any]]:
    dataset = h5_file.get("text_embeds")
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{path}: missing source text_embeds dataset")
    if tuple(dataset.shape) != EXPECTED_EMBED_SHAPE:
        raise ValueError(
            f"{path}: text_embeds shape={tuple(dataset.shape)}, "
            f"expected={EXPECTED_EMBED_SHAPE}"
        )
    if dataset.dtype != EXPECTED_EMBED_DTYPE:
        raise ValueError(
            f"{path}: text_embeds dtype={dataset.dtype}, "
            f"expected={EXPECTED_EMBED_DTYPE}"
        )
    if dataset.compression != "gzip":
        raise ValueError(
            f"{path}: text_embeds compression={dataset.compression!r}, "
            "expected 'gzip'"
        )
    embeds = np.asarray(dataset[...], dtype=np.float32)
    if not np.isfinite(embeds).all():
        raise ValueError(f"{path}: text_embeds contains NaN or Inf")

    source_kind = _decode_value(h5_file.attrs.get("text_embed_source", ""))
    if source_kind != EXPECTED_TEXT_SOURCE:
        raise ValueError(
            f"{path}: text_embed_source={source_kind!r}, "
            f"expected={EXPECTED_TEXT_SOURCE!r}"
        )
    metadata_raw = _decode_value(
        h5_file.attrs.get(TEXT_EMBED_METADATA_ATTR, "")
    )
    if not isinstance(metadata_raw, str) or not metadata_raw:
        raise ValueError(f"{path}: missing text_embed_metadata")
    try:
        metadata = json.loads(metadata_raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid text_embed_metadata JSON") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: text_embed_metadata must be a JSON object")
    if metadata.get("text_model") != EXPECTED_TEXT_MODEL:
        raise ValueError(
            f"{path}: text_embed_metadata.text_model="
            f"{metadata.get('text_model')!r}, expected={EXPECTED_TEXT_MODEL!r}"
        )
    try:
        max_text_len = int(metadata.get("max_text_len", -1))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}: invalid text_embed_metadata.max_text_len"
        ) from exc
    if max_text_len != EXPECTED_EMBED_SHAPE[1]:
        raise ValueError(
            f"{path}: text_embed_metadata.max_text_len={max_text_len}, "
            f"expected={EXPECTED_EMBED_SHAPE[1]}"
        )
    source_texts = metadata.get("source_texts")
    if not isinstance(source_texts, list):
        raise ValueError(
            f"{path}: text_embed_metadata.source_texts must be a list"
        )
    source_texts = [_decode_value(value) for value in source_texts]
    if source_texts != texts:
        raise ValueError(
            f"{path}: text_embed_metadata.source_texts differs from encoder input"
        )
    if metadata.get("source_kind") != source_kind:
        raise ValueError(
            f"{path}: text_embed_metadata.source_kind differs from "
            "text_embed_source"
        )
    if metadata.get("dtype") != "float32":
        raise ValueError(
            f"{path}: text_embed_metadata.dtype must be 'float32'"
        )
    model_path = str(metadata.get("model_path", ""))
    if EXPECTED_MODEL_SNAPSHOT not in model_path:
        raise ValueError(
            f"{path}: text_embed_metadata.model_path does not identify "
            f"snapshot {EXPECTED_MODEL_SNAPSHOT}"
        )
    return embeds, source_kind, metadata_raw, metadata


def _validate_existing_target_embedding(
    h5_file: h5py.File,
    path: Path,
    *,
    source_embedding_sha256: str,
    source_text_embed_source: str,
    source_metadata_raw: str,
) -> str:
    has_dataset = "text_embeds" in h5_file
    has_source_attr = "text_embed_source" in h5_file.attrs
    has_metadata_attr = TEXT_EMBED_METADATA_ATTR in h5_file.attrs
    if not has_dataset and not has_source_attr and not has_metadata_attr:
        return "missing"
    if not (has_dataset and has_source_attr and has_metadata_attr):
        raise ValueError(
            f"{path}: partial target T5 state; text_embeds and both related "
            "attrs must be all present or all absent"
        )

    dataset = h5_file["text_embeds"]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"{path}: target text_embeds is not a dataset")
    if (
        tuple(dataset.shape) != EXPECTED_EMBED_SHAPE
        or dataset.dtype != EXPECTED_EMBED_DTYPE
        or dataset.compression != "gzip"
    ):
        raise ValueError(
            f"{path}: existing target text_embeds has incompatible "
            f"shape/dtype/compression={tuple(dataset.shape)}/"
            f"{dataset.dtype}/{dataset.compression!r}"
        )
    embeds = np.asarray(dataset[...], dtype=np.float32)
    if not np.isfinite(embeds).all():
        raise ValueError(f"{path}: existing target text_embeds contains NaN or Inf")
    target_hash = _embedding_sha256(embeds)
    if target_hash != source_embedding_sha256:
        raise ValueError(
            f"{path}: existing target text_embeds hash differs from source"
        )

    target_source = _decode_value(h5_file.attrs["text_embed_source"])
    target_metadata = _decode_value(h5_file.attrs[TEXT_EMBED_METADATA_ATTR])
    if target_source != source_text_embed_source:
        raise ValueError(
            f"{path}: existing target text_embed_source differs from source"
        )
    if target_metadata != source_metadata_raw:
        raise ValueError(
            f"{path}: existing target text_embed_metadata differs from source"
        )
    return "present_exact"


def _compare_identity(
    source_identity: dict[str, Any],
    target_identity: dict[str, Any],
    *,
    source_path: Path,
    target_path: Path,
) -> None:
    for section, fields in (
        ("top", TOP_IDENTITY_FIELDS),
        ("meta", META_IDENTITY_FIELDS),
    ):
        for field in fields:
            source_value = source_identity[section][field]
            target_value = target_identity[section][field]
            if source_value != target_value:
                raise ValueError(
                    f"identity mismatch {section}.{field}: "
                    f"source {source_path} has {source_value!r}, "
                    f"target {target_path} has {target_value!r}"
                )


def validate_pair(
    source: IndexedPackage,
    target: IndexedPackage,
) -> ReusePlan:
    with h5py.File(source.path, "r") as source_h5, h5py.File(
        target.path, "r"
    ) as target_h5:
        source_identity = _read_identity(source_h5, source, target=False)
        target_identity = _read_identity(target_h5, target, target=True)
        _compare_identity(
            source_identity,
            target_identity,
            source_path=source.path,
            target_path=target.path,
        )

        source_texts, source_caption = _read_encoder_text(
            source_h5, source.path
        )
        target_texts, target_caption = _read_encoder_text(
            target_h5, target.path
        )
        if source_texts != target_texts:
            raise ValueError(
                f"seq_idx={target.seq_idx}: source/target encoder input mismatch"
            )
        if source_caption != target_caption:
            raise ValueError(
                f"seq_idx={target.seq_idx}: source/target caption mismatch"
            )

        (
            source_embeds,
            source_kind,
            source_metadata_raw,
            _,
        ) = _read_source_embedding(source_h5, source.path, source_texts)
        embedding_sha256 = _embedding_sha256(source_embeds)
        target_state = _validate_existing_target_embedding(
            target_h5,
            target.path,
            source_embedding_sha256=embedding_sha256,
            source_text_embed_source=source_kind,
            source_metadata_raw=source_metadata_raw,
        )

    identity = {
        "seq_idx": int(target_identity["top"]["seq_idx"]),
        "source_scene_idx": int(
            target_identity["top"]["source_scene_idx"]
        ),
        "sequence_id": str(target_identity["top"]["sequence_id"]),
        "join_key": str(target_identity["top"]["join_key"]),
        "subject_id": str(target_identity["meta"]["subject_id"]),
        "scene_id": str(target_identity["meta"]["scene_id"]),
        "camera": str(target_identity["meta"]["camera"]),
        "camera_idx": int(target_identity["meta"]["camera_idx"]),
        "source_hand_pose_version": str(
            target_identity["top"]["source_hand_pose_version"]
        ),
    }
    return ReusePlan(
        seq_idx=target.seq_idx,
        source=source,
        target=target,
        identity=identity,
        texts=source_texts,
        caption=source_caption,
        text_sha256=_sha256_json(source_texts),
        embedding_sha256=embedding_sha256,
        source_metadata_raw=source_metadata_raw,
        source_text_embed_source=source_kind,
        target_embedding_state=target_state,
    )


def _record_for_plan(
    plan: ReusePlan,
    *,
    source_root: Path,
    target_root: Path,
    status: str,
) -> dict[str, Any]:
    return {
        "seq_idx": plan.seq_idx,
        "source_split_dir": plan.source.split_dir,
        "target_split_dir": plan.target.split_dir,
        "source_path": _relative_path(plan.source.path, source_root),
        "target_path": _relative_path(plan.target.path, target_root),
        "identity": plan.identity,
        "encoder_text_count": len(plan.texts),
        "text_sha256": plan.text_sha256,
        "embedding_sha256": plan.embedding_sha256,
        "target_embedding_before": plan.target_embedding_state,
        "status": status,
    }


def _write_embedding(plan: ReusePlan) -> None:
    temporary_name = "__show3d_reused_text_embeds_tmp__"
    with h5py.File(plan.source.path, "r") as source_h5, h5py.File(
        plan.target.path, "r+"
    ) as target_h5:
        if "text_embeds" in target_h5:
            raise ValueError(
                f"{plan.target.path}: text_embeds appeared after preflight"
            )
        if (
            "text_embed_source" in target_h5.attrs
            or TEXT_EMBED_METADATA_ATTR in target_h5.attrs
        ):
            raise ValueError(
                f"{plan.target.path}: T5 attrs appeared after preflight"
            )
        if temporary_name in target_h5:
            raise ValueError(
                f"{plan.target.path}: stale temporary dataset {temporary_name!r}"
            )

        source_dataset = source_h5["text_embeds"]
        embeds = np.asarray(source_dataset[...], dtype=np.float32)
        if _embedding_sha256(embeds) != plan.embedding_sha256:
            raise ValueError(
                f"{plan.source.path}: source embedding changed after preflight"
            )

        installed = False
        try:
            target_h5.create_dataset(
                temporary_name,
                data=embeds,
                dtype=np.float32,
                chunks=EXPECTED_EMBED_SHAPE,
                compression="gzip",
                compression_opts=source_dataset.compression_opts,
                shuffle=source_dataset.shuffle,
                fletcher32=source_dataset.fletcher32,
            )
            target_h5.flush()
            temporary = target_h5[temporary_name]
            written = np.asarray(temporary[...], dtype=np.float32)
            if (
                temporary.compression != "gzip"
                or _embedding_sha256(written) != plan.embedding_sha256
                or not np.isfinite(written).all()
            ):
                raise ValueError(
                    f"{plan.target.path}: temporary text_embeds verification failed"
                )

            target_h5.move(temporary_name, "text_embeds")
            installed = True
            target_h5.attrs["text_embed_source"] = (
                plan.source_text_embed_source
            )
            target_h5.attrs[TEXT_EMBED_METADATA_ATTR] = (
                plan.source_metadata_raw
            )
            target_h5.flush()
            state = _validate_existing_target_embedding(
                target_h5,
                plan.target.path,
                source_embedding_sha256=plan.embedding_sha256,
                source_text_embed_source=plan.source_text_embed_source,
                source_metadata_raw=plan.source_metadata_raw,
            )
            if state != "present_exact":
                raise ValueError(
                    f"{plan.target.path}: installed text_embeds verification failed"
                )
        except Exception:
            if temporary_name in target_h5:
                del target_h5[temporary_name]
            if installed and "text_embeds" in target_h5:
                del target_h5["text_embeds"]
            for attr_name in (
                "text_embed_source",
                TEXT_EMBED_METADATA_ATTR,
            ):
                if attr_name in target_h5.attrs:
                    del target_h5.attrs[attr_name]
            target_h5.flush()
            raise


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=True, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def _error_record(
    exc: Exception,
    *,
    scope: str,
    seq_idx: int | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "scope": scope,
        "error_type": type(exc).__name__,
        "message": str(exc),
    }
    if seq_idx is not None:
        record["seq_idx"] = seq_idx
    if path is not None:
        record["path"] = str(path)
    return record


def reuse_show3d_text_embeds(
    source_root: Path,
    target_root: Path,
    *,
    write: bool = False,
    manifest_path: Path | None = None,
    expected_target_count: int | None = None,
    progress_every: int = 100,
) -> dict[str, Any]:
    """Audit every target package, then optionally reuse canonical embeddings.

    The write phase starts only after every source/target pair has passed the
    complete preflight. Existing target embeddings are accepted only when their
    bytes and both T5 metadata attributes exactly match the canonical source.
    """
    source_root = source_root.expanduser().resolve()
    target_root = target_root.expanduser().resolve()
    if manifest_path is None:
        manifest_path = target_root / MANIFEST_NAME
    else:
        manifest_path = manifest_path.expanduser().resolve()

    created_at = datetime.now(timezone.utc).isoformat()
    errors: list[dict[str, Any]] = []
    plans: list[ReusePlan] = []
    source_index: dict[int, IndexedPackage] = {}
    target_index: dict[int, IndexedPackage] = {}

    try:
        source_index = index_packages(source_root, role="source")
    except Exception as exc:  # noqa: BLE001 - materialize fail-closed manifest.
        errors.append(_error_record(exc, scope="source_inventory"))
    try:
        target_index = index_packages(target_root, role="target")
    except Exception as exc:  # noqa: BLE001 - materialize fail-closed manifest.
        errors.append(_error_record(exc, scope="target_inventory"))

    if (
        expected_target_count is not None
        and target_index
        and len(target_index) != expected_target_count
    ):
        errors.append(
            {
                "scope": "target_inventory",
                "error_type": "ValueError",
                "message": (
                    f"actual target count={len(target_index)}, "
                    f"expected={expected_target_count}"
                ),
            }
        )

    if source_index and target_index:
        missing_sources = sorted(set(target_index).difference(source_index))
        if missing_sources:
            errors.append(
                {
                    "scope": "pair_inventory",
                    "error_type": "ValueError",
                    "message": (
                        "target seq_idx values missing from source: "
                        f"{missing_sources[:20]}"
                    ),
                    "seq_indices": missing_sources,
                }
            )
        for position, seq_idx in enumerate(sorted(target_index), start=1):
            if seq_idx not in source_index:
                continue
            try:
                plans.append(
                    validate_pair(source_index[seq_idx], target_index[seq_idx])
                )
            except Exception as exc:  # noqa: BLE001 - collect every mismatch.
                errors.append(
                    _error_record(
                        exc,
                        scope="pair_validation",
                        seq_idx=seq_idx,
                        path=target_index[seq_idx].path,
                    )
                )
            if progress_every > 0 and position % progress_every == 0:
                print(
                    f"[preflight] targets={position}/{len(target_index)} "
                    f"errors={len(errors)}",
                    flush=True,
                )

    records = [
        _record_for_plan(
            plan,
            source_root=source_root,
            target_root=target_root,
            status=(
                "already_reused"
                if plan.target_embedding_state == "present_exact"
                else "would_reuse"
            ),
        )
        for plan in plans
    ]
    newly_reused = 0
    if write and not errors:
        for position, plan in enumerate(plans, start=1):
            if plan.target_embedding_state == "present_exact":
                continue
            try:
                _write_embedding(plan)
                records[position - 1]["status"] = "reused"
                newly_reused += 1
            except Exception as exc:  # noqa: BLE001 - report partial write failure.
                errors.append(
                    _error_record(
                        exc,
                        scope="write",
                        seq_idx=plan.seq_idx,
                        path=plan.target.path,
                    )
                )
                break
            if progress_every > 0 and position % progress_every == 0:
                print(
                    f"[write] targets={position}/{len(plans)} "
                    f"written={newly_reused}",
                    flush=True,
                )

    already_reused = sum(
        plan.target_embedding_state == "present_exact" for plan in plans
    )
    reusable = len(plans)
    would_reuse = sum(
        plan.target_embedding_state == "missing" for plan in plans
    )
    reused_after = already_reused + newly_reused
    source_inventory_payload = [
        {
            "seq_idx": package.seq_idx,
            "split_dir": package.split_dir,
            "path": _relative_path(package.path, source_root),
        }
        for package in sorted(source_index.values(), key=lambda item: item.seq_idx)
    ]
    target_inventory_payload = [
        {
            "seq_idx": package.seq_idx,
            "split_dir": package.split_dir,
            "path": _relative_path(package.path, target_root),
        }
        for package in sorted(target_index.values(), key=lambda item: item.seq_idx)
    ]
    pair_hash_payload = [
        {
            "seq_idx": record["seq_idx"],
            "identity": record["identity"],
            "text_sha256": record["text_sha256"],
            "embedding_sha256": record["embedding_sha256"],
        }
        for record in records
    ]
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": created_at,
        "mode": "write" if write else "dry_run",
        "source_root": str(source_root),
        "target_root": str(target_root),
        "manifest_path": str(manifest_path),
        "policy": {
            "source_index": "merge train/test and require unique seq_idx",
            "target_index": "merge train/test and require unique seq_idx",
            "encoder_input_semantics": (
                "recompute_h5_text_embeds.read_texts/"
                "normalize_text_options"
            ),
            "source_official_split": "target must equal train",
            "write": (
                "preflight all pairs; create text_embeds and copy only "
                "text_embed_source/text_embed_metadata"
            ),
            "existing_target": "must be absent or exactly match source",
            "embedding_hash": "sha256 of C-contiguous float32 tensor bytes",
        },
        "expected": {
            "target_file_count": expected_target_count,
            "embedding_shape": list(EXPECTED_EMBED_SHAPE),
            "embedding_dtype": str(EXPECTED_EMBED_DTYPE),
            "embedding_compression": "gzip",
            "text_model": EXPECTED_TEXT_MODEL,
            "model_snapshot": EXPECTED_MODEL_SNAPSHOT,
            "max_text_len": EXPECTED_EMBED_SHAPE[1],
        },
        "counts": {
            "source_file_count": len(source_index),
            "actual_target_file_count": len(target_index),
            "validated_reusable_file_count": reusable,
            "would_reuse_file_count": would_reuse,
            "already_reused_file_count": already_reused,
            "newly_reused_file_count": newly_reused,
            "reused_file_count": reused_after,
            "error_count": len(errors),
        },
        "hashes": {
            "source_inventory_sha256": _sha256_json(source_inventory_payload),
            "target_inventory_sha256": _sha256_json(target_inventory_payload),
            "validated_pairs_sha256": _sha256_json(pair_hash_payload),
            "embedding_set_sha256": _sha256_json(
                [
                    [record["seq_idx"], record["embedding_sha256"]]
                    for record in records
                ]
            ),
            "errors_sha256": _sha256_json(errors),
        },
        "records": records,
        "errors": errors,
    }
    manifest["hashes"]["manifest_payload_sha256"] = _sha256_json(manifest)
    _write_manifest(manifest_path, manifest)

    if errors:
        raise ReuseValidationError(
            f"SHOW3D T5 reuse failed with {len(errors)} error(s); "
            f"manifest: {manifest_path}",
            manifest,
        )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and optionally reuse canonical SHOW3D T5 embeddings in a "
            "fresh rebuilt train/test export. Default mode is dry-run."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help=f"canonical SHOW3D root (default: {DEFAULT_SOURCE_ROOT})",
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        required=True,
        help="fresh rebuilt SHOW3D root containing train/ and test/",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=f"JSON report path (default: TARGET_ROOT/{MANIFEST_NAME})",
    )
    parser.add_argument(
        "--expected-target-count",
        type=int,
        default=None,
        help="fail unless the discovered target package count equals this value",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="print progress every N target packages; 0 disables progress",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="write validated embeddings; without this flag only audit",
    )
    args = parser.parse_args(argv)
    if args.expected_target_count is not None and args.expected_target_count <= 0:
        parser.error("--expected-target-count must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be non-negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = reuse_show3d_text_embeds(
            args.source_root,
            args.target_root,
            write=args.write,
            manifest_path=args.manifest,
            expected_target_count=args.expected_target_count,
            progress_every=args.progress_every,
        )
    except ReuseValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    counts = manifest["counts"]
    print(
        f"SHOW3D T5 {'write' if args.write else 'dry-run'} complete: "
        f"targets={counts['actual_target_file_count']} "
        f"reusable={counts['validated_reusable_file_count']} "
        f"reused={counts['reused_file_count']} "
        f"errors={counts['error_count']}"
    )
    print(f"Manifest: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
