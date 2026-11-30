#!/usr/bin/env python3
"""Build and populate persistent full-image DINO feature sidecars.

The manifest pass is CPU-only and resumable. The encode pass is intended to
run under torchrun: every rank owns one DINO instance and a disjoint locator
range. ``encode-shards`` additionally gives every rank its own LMDB so shared
storage never serializes all eight producers behind one writer lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from model.full_image_condition import encode_full_image_paths
from model.full_image_feature_prefetch import (
    FullImageFeatureSidecar,
    feature_cache_namespace,
    rewrite_image_paths,
)
from script.config_utils import maybe_merge_experiment_config, maybe_merge_local_config
from script.train_minimal import build_hand_dataset, resolve_train_sources, resolve_val_sources


SCHEMA_VERSION = 1
FINGERPRINT_SCHEMA = "genhand-full-image-locator-v2"
SHARD_PLAN_SCHEMA = "genhand-full-image-dino-shards-v1"
KEY_SNAPSHOT_SCHEMA = "genhand-full-image-sidecar-key-snapshot-v1"
SHARD_PROGRESS_SCHEMA = "genhand-full-image-dino-shard-progress-v1"
SHARD_DONE_SCHEMA = "genhand-full-image-dino-shard-done-v1"
SHARD_MERGE_PROGRESS_SCHEMA = "genhand-full-image-dino-shard-merge-progress-v1"

# These fields were added to the shared training config/source dataclass after
# the first 0902 cache manifest had already been created.  They do not change
# the locator set used by this script, but the original broad fingerprint
# included them and consequently made a valid resumable cache look stale.
_LEGACY_TRANSIENT_DATA_FIELDS = (
    "train_sliding_window_override",
    "train_epoch_sample_rate_by_source",
)
_LEGACY_TRANSIENT_SOURCE_FIELDS = (
    "min_frames",
    "sequence_length_manifest",
    "epoch_sample_rate",
)
_IMAGE_LOCATOR_CONFIG_FIELDS = (
    "ego_img_root",
    "direct_rgb_root",
    "egodex_train_video_root",
    "egodex_test_video_root",
    "prefer_ego_img_paths_for",
    "image_paths_required",
    "image_cache_source_root",
    "image_cache_root",
    "image_cache_required",
    "image_path_prefix_rewrites",
)


class ImagePathOnlyDataset(Dataset):
    """Picklable view used by manifest DataLoader workers."""

    def __init__(self, dataset, start_index: int) -> None:
        self.dataset = dataset
        self.start_index = int(start_index)

    def __len__(self) -> int:
        return len(self.dataset) - self.start_index

    def __getitem__(self, index: int) -> list[str]:
        return self.dataset.image_paths_for_index(self.start_index + int(index))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument(
        "--phase",
        choices=(
            "manifest",
            "indices",
            "encode",
            "encode-shards",
            "merge-shards",
            "status",
            "shard-status",
        ),
        required=True,
    )
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--sidecar-path", type=Path, default=None)
    parser.add_argument(
        "--shard-root",
        type=Path,
        default=None,
        help="Directory containing independent per-rank LMDB outputs.",
    )
    parser.add_argument(
        "--shard-count",
        type=int,
        default=8,
        help="Expected persistent shard count for shard-status.",
    )
    parser.add_argument("--manifest-commit-samples", type=int, default=128)
    parser.add_argument("--manifest-workers", type=int, default=16)
    parser.add_argument("--locator-batch-size", type=int, default=3840)
    parser.add_argument("--merge-batch-size", type=int, default=8192)
    parser.add_argument("--encoder-batch-size", type=int, default=None)
    parser.add_argument("--decode-workers", type=int, default=None)
    parser.add_argument("--sidecar-map-gib", type=float, default=None)
    return parser.parse_args()


def load_config(exp: str):
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT_DIR / "conf")):
        cfg = compose(config_name="config")
    cfg = maybe_merge_local_config(cfg)
    return maybe_merge_experiment_config(cfg, exp)


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def _source_manifest_record(split: str, source) -> dict[str, Any]:
    # Sliding/random-tail datasets can expose any source frame across epochs,
    # so their manifest deliberately contains the complete base sequence.  The
    # exact window stride, text policy, sampling rate, and other training-only
    # fields do not affect this locator set.
    cache_all_frames = bool(
        source.sliding_window is not None or source.random_tail_before_downsample
    )
    return {
        "split": split,
        "name": source.name,
        "data_dir": str(source.data_dir.expanduser().resolve()),
        "cache_all_frames": cache_all_frames,
        "max_frames": None if cache_all_frames else source.max_frames,
        "drop_last_materialized_window": source.drop_last_materialized_window,
    }


def _image_locator_config(cfg) -> dict[str, Any]:
    full_cfg = cfg.model.model_cfg.full_image_condition
    return {
        key: OmegaConf.to_container(full_cfg.get(key), resolve=True)
        if OmegaConf.is_config(full_cfg.get(key))
        else full_cfg.get(key)
        for key in _IMAGE_LOCATOR_CONFIG_FIELDS
    }


def manifest_fingerprint(cfg, exp: str) -> str:
    del exp  # Experiment names do not alter locator or feature identity.
    sources = [
        _source_manifest_record(split, source)
        for split, source in (
            [("train", item) for item in resolve_train_sources(cfg)]
            + [("val", item) for item in resolve_val_sources(cfg)]
        )
    ]
    payload = {
        "schema": FINGERPRINT_SCHEMA,
        "test_mode": str(cfg.model.model_cfg.test_mode),
        "image_locator_config": _image_locator_config(cfg),
        "sources": sources,
    }
    return _fingerprint(payload)


def legacy_manifest_fingerprints(cfg, exp: str) -> set[str]:
    """Return fingerprints emitted by the broad pre-v2 implementation.

    The second candidate reproduces the exact schema used before the Xperience
    window/filter fields landed.  This makes migration explicit and safe: an
    unrelated old manifest still cannot be silently adopted.
    """
    data = OmegaConf.to_container(cfg.data, resolve=True)
    sources = [
        asdict(source)
        for source in resolve_train_sources(cfg) + resolve_val_sources(cfg)
    ]

    def build(data_value, source_values) -> str:
        return _fingerprint(
            {
                "schema": SCHEMA_VERSION,
                "experiment": str(exp),
                "data": data_value,
                "full_image_condition": OmegaConf.to_container(
                    cfg.model.model_cfg.full_image_condition,
                    resolve=True,
                ),
                "sources": source_values,
            }
        )

    fingerprints = {build(data, sources)}
    pre_xperience_data = dict(data)
    for field in _LEGACY_TRANSIENT_DATA_FIELDS:
        pre_xperience_data.pop(field, None)
    pre_xperience_sources = []
    for source in sources:
        source = dict(source)
        for field in _LEGACY_TRANSIENT_SOURCE_FIELDS:
            source.pop(field, None)
        sliding = source.get("sliding_window")
        if isinstance(sliding, dict):
            sliding = dict(sliding)
            sliding.pop("consistent_text", None)
            source["sliding_window"] = sliding
        pre_xperience_sources.append(source)
    fingerprints.add(build(pre_xperience_data, pre_xperience_sources))
    return fingerprints


def connect_manifest(path: Path, *, readonly: bool = False) -> sqlite3.Connection:
    path = path.expanduser().resolve()
    if readonly:
        if not path.is_file():
            raise FileNotFoundError(f"DINO locator manifest does not exist: {path}")
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=MEMORY")
    return connection


def initialize_manifest(
    connection: sqlite3.Connection,
    fingerprint: str,
    *,
    compatible_fingerprints: set[str] | None = None,
) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS locators (
            id INTEGER PRIMARY KEY,
            locator TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS source_progress (
            source_key TEXT PRIMARY KEY,
            next_index INTEGER NOT NULL,
            sample_count INTEGER NOT NULL,
            complete INTEGER NOT NULL
        );
        """
    )
    existing = connection.execute(
        "SELECT value FROM meta WHERE key='fingerprint'"
    ).fetchone()
    if existing is not None and existing[0] != fingerprint:
        if existing[0] in (compatible_fingerprints or set()):
            connection.execute(
                "UPDATE meta SET value=? WHERE key='fingerprint'",
                (fingerprint,),
            )
            print(
                "[manifest] migrated compatible legacy fingerprint "
                f"{existing[0][:12]} -> {fingerprint[:12]}",
                flush=True,
            )
        else:
            raise RuntimeError(
                "Existing locator manifest belongs to different locator "
                "semantics. Choose a new manifest/sidecar path instead of "
                "mixing features."
            )
    connection.execute(
        "INSERT INTO meta(key, value) VALUES('fingerprint_schema', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (FINGERPRINT_SCHEMA,),
    )
    connection.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    connection.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES('fingerprint', ?)",
        (fingerprint,),
    )
    connection.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES('complete', '0')"
    )
    connection.commit()


def manifest_meta(connection: sqlite3.Connection) -> dict[str, str]:
    return dict(connection.execute("SELECT key, value FROM meta"))


def source_key(split: str, source, cache_all_frames: bool) -> str:
    record = _source_manifest_record(split, source)
    if bool(record["cache_all_frames"]) != bool(cache_all_frames):
        raise RuntimeError("Internal locator cache_all_frames mismatch")
    return stable_json(record)


def build_locator_dataset(cfg, source):
    # Sliding and random-tail sources may request any underlying frame across
    # epochs. Scan each base package once and cache the full sequence. Fixed
    # sources retain their deterministic max-frame selection to save space.
    cache_all_frames = bool(
        source.sliding_window is not None or source.random_tail_before_downsample
    )
    dataset = build_hand_dataset(
        data_dir=source.data_dir,
        dataset_name=source.name,
        cfg=cfg,
        max_frames=None if cache_all_frames else source.max_frames,
        random_tail_before_downsample=False,
        random_tail_epoch_sampling=None,
        text_stripped_prob=None,
        force_no_text=source.force_no_text,
        mask_scene_for_nonzero_window_start=False,
        drop_last_materialized_window=source.drop_last_materialized_window,
        sliding_window=None,
        external_imgseq_root=None,
        external_scene_root=None,
        visual_condition=None,
        attach_online_hamer_paths=True,
    )
    return dataset, cache_all_frames


def build_manifest(args: argparse.Namespace, cfg) -> None:
    if args.manifest_commit_samples < 1:
        raise ValueError("--manifest-commit-samples must be positive")
    if args.manifest_workers < 0:
        raise ValueError("--manifest-workers must be non-negative")
    fingerprint = manifest_fingerprint(cfg, args.exp)
    connection = connect_manifest(args.manifest_path)
    initialize_manifest(
        connection,
        fingerprint,
        compatible_fingerprints=legacy_manifest_fingerprints(cfg, args.exp),
    )
    full_cfg = cfg.model.model_cfg.full_image_condition
    sources = [
        ("train", source) for source in resolve_train_sources(cfg)
    ] + [("val", source) for source in resolve_val_sources(cfg)]

    started = time.perf_counter()
    total_samples = 0
    total_empty = 0
    for source_number, (split, source) in enumerate(sources, start=1):
        dataset, cache_all_frames = build_locator_dataset(cfg, source)
        key = source_key(split, source, cache_all_frames)
        row = connection.execute(
            "SELECT next_index, sample_count, complete FROM source_progress "
            "WHERE source_key=?",
            (key,),
        ).fetchone()
        next_index = int(row[0]) if row is not None else 0
        if row is not None and int(row[1]) != len(dataset):
            raise RuntimeError(
                f"Dataset length changed after manifest creation for {source.name}: "
                f"manifest={row[1]}, current={len(dataset)}. Use a new cache path."
            )
        if row is not None and bool(row[2]):
            print(
                f"[manifest] source {source_number}/{len(sources)} already complete "
                f"name={source.name} samples={row[1]}",
                flush=True,
            )
            total_samples += int(row[1])
            continue
        if next_index > len(dataset):
            raise RuntimeError(
                f"Manifest progress exceeds dataset length for {source.name}: "
                f"next={next_index}, length={len(dataset)}"
            )
        print(
            f"[manifest] source {source_number}/{len(sources)} name={source.name} "
            f"samples={len(dataset)} resume={next_index} all_frames={cache_all_frames}",
            flush=True,
        )
        pending: list[str] = []
        locator_dataset = ImagePathOnlyDataset(dataset, next_index)
        loader_kwargs = {}
        if args.manifest_workers > 0:
            loader_kwargs.update(prefetch_factor=4, persistent_workers=True)
        locator_loader = DataLoader(
            locator_dataset,
            batch_size=None,
            num_workers=args.manifest_workers,
            **loader_kwargs,
        )
        for index, paths in enumerate(locator_loader, start=next_index):
            rewritten = rewrite_image_paths([paths], full_cfg)[0]
            for locator in rewritten:
                locator = str(locator).strip()
                if locator:
                    pending.append(locator)
                else:
                    total_empty += 1
            at_boundary = (
                (index + 1) % args.manifest_commit_samples == 0
                or index + 1 == len(dataset)
            )
            if at_boundary:
                connection.executemany(
                    "INSERT OR IGNORE INTO locators(locator) VALUES(?)",
                    ((locator,) for locator in pending),
                )
                pending.clear()
                connection.execute(
                    "INSERT INTO source_progress(source_key, next_index, sample_count, complete) "
                    "VALUES(?, ?, ?, ?) ON CONFLICT(source_key) DO UPDATE SET "
                    "next_index=excluded.next_index, sample_count=excluded.sample_count, "
                    "complete=excluded.complete",
                    (key, index + 1, len(dataset), int(index + 1 == len(dataset))),
                )
                connection.commit()
                if (index + 1) % (args.manifest_commit_samples * 20) == 0:
                    unique_count = connection.execute(
                        "SELECT COUNT(*) FROM locators"
                    ).fetchone()[0]
                    print(
                        f"[manifest] name={source.name} samples={index + 1}/{len(dataset)} "
                        f"unique_locators={unique_count}",
                        flush=True,
                    )
        total_samples += len(dataset)

    locator_count = int(connection.execute("SELECT COUNT(*) FROM locators").fetchone()[0])
    connection.execute("UPDATE meta SET value='1' WHERE key='complete'")
    connection.execute(
        "INSERT INTO meta(key, value) VALUES('locator_count', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(locator_count),),
    )
    connection.commit()
    connection.close()
    print(
        f"[manifest] complete samples={total_samples} unique_locators={locator_count} "
        f"empty_locators={total_empty} elapsed={time.perf_counter() - started:.1f}s "
        f"path={args.manifest_path.expanduser().resolve()}",
        flush=True,
    )


def prewarm_dataset_indices(cfg) -> None:
    """Build each persistent sidecar index and length cache once on rank zero."""
    sources = [
        ("train", source) for source in resolve_train_sources(cfg)
    ] + [("val", source) for source in resolve_val_sources(cfg)]
    started = time.perf_counter()
    for source_number, (split, source) in enumerate(sources, start=1):
        dataset = build_hand_dataset(
            data_dir=source.data_dir,
            dataset_name=source.name,
            cfg=cfg,
            max_frames=source.max_frames,
            random_tail_before_downsample=source.random_tail_before_downsample,
            random_tail_epoch_sampling=source.random_tail_epoch_sampling,
            text_stripped_prob=source.text_stripped_prob,
            force_no_text=source.force_no_text,
            mask_scene_for_nonzero_window_start=(
                source.mask_scene_for_nonzero_window_start
            ),
            drop_last_materialized_window=source.drop_last_materialized_window,
            sliding_window=source.sliding_window,
            external_imgseq_root=source.external_imgseq_root,
            external_imgseq_mode=source.external_imgseq_mode,
            external_imgseq_required=source.external_imgseq_required,
            external_scene_root=source.external_scene_root,
            external_scene_required=source.external_scene_required,
            visual_condition=source.visual_condition,
        )
        print(
            f"[indices] source {source_number}/{len(sources)} split={split} "
            f"name={source.name} samples={len(dataset)}",
            flush=True,
        )
    print(
        f"[indices] complete sources={len(sources)} "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )


def sidecar_settings(cfg, args: argparse.Namespace):
    full_cfg = cfg.model.model_cfg.full_image_condition
    scene_cfg = cfg.model.pipeline.scene_encoder
    dtype_name = str(full_cfg.get("sidecar_dtype", "bf16")).lower()
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(dtype_name)
    if dtype is None:
        raise ValueError(f"Unsupported sidecar dtype: {dtype_name!r}")
    feature_dim = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
    }.get(str(scene_cfg.get("dinov2_model", "")))
    if feature_dim is None:
        raise ValueError("Unsupported DINOv2 model in scene encoder config")
    output_grid = tuple(int(value) for value in full_cfg.get("spatial_grid", [4, 4]))
    path_value = args.sidecar_path or full_cfg.get("sidecar_path")
    if not path_value:
        raise ValueError("Set --sidecar-path or full_image_condition.sidecar_path")
    map_gib = (
        float(args.sidecar_map_gib)
        if args.sidecar_map_gib is not None
        else float(full_cfg.get("sidecar_map_gib", 512))
    )
    if map_gib <= 0:
        raise ValueError("Sidecar map size must be positive")
    return {
        "path": Path(str(path_value)).expanduser().resolve(),
        "dtype_name": dtype_name,
        "dtype": dtype,
        "feature_dim": feature_dim,
        "output_grid": output_grid,
        "namespace": feature_cache_namespace(scene_cfg, full_cfg, dtype_name),
        "map_size_bytes": int(map_gib * 1024**3),
    }


def success_path(sidecar_path: Path) -> Path:
    return sidecar_path.parent / f"{sidecar_path.name}.success.json"


def resolve_shard_root(args: argparse.Namespace, settings: dict[str, Any]) -> Path:
    value = args.shard_root
    if value is None:
        value = settings["path"].parent / f"{settings['path'].name}.shards"
    return Path(value).expanduser().resolve()


def shard_sidecar_path(shard_root: Path, rank: int, world_size: int) -> Path:
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid shard rank={rank} world_size={world_size}")
    return shard_root / f"part-{rank:05d}-of-{world_size:05d}.lmdb"


def shard_plan_path(shard_root: Path) -> Path:
    return shard_root / "plan.json"


def shard_success_path(shard_root: Path) -> Path:
    return shard_root / "success.json"


def shard_progress_path(shard_root: Path, rank: int, world_size: int) -> Path:
    return shard_root / f"part-{rank:05d}-of-{world_size:05d}.progress.json"


def shard_done_path(shard_root: Path, rank: int, world_size: int) -> Path:
    return shard_root / f"part-{rank:05d}-of-{world_size:05d}.done.json"


def shard_merge_progress_path(shard_root: Path, rank: int, world_size: int) -> Path:
    return shard_root / f"part-{rank:05d}-of-{world_size:05d}.merge.json"


def shard_progress_identity(plan: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "schema": SHARD_PROGRESS_SCHEMA,
        "manifest_fingerprint": plan["manifest_fingerprint"],
        "locator_count": int(plan["locator_count"]),
        "base_entries": int(plan["base_entries"]),
        "feature_namespace": plan["feature_namespace"],
        "world_size": int(plan["world_size"]),
        "locator_batch_size": int(plan["locator_batch_size"]),
        "assignment": plan["assignment"],
        "rank": int(rank),
    }


def load_shard_progress(
    path: Path,
    *,
    identity: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        progress = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid DINO shard progress file: {path}") from error
    if progress.get("identity") != identity:
        raise RuntimeError(
            f"DINO shard progress identity mismatch at {path}: "
            f"existing={stable_json(progress.get('identity'))} "
            f"requested={stable_json(identity)}"
        )
    return progress


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_shard_done(
    path: Path,
    *,
    identity: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid DINO shard completion file: {path}") from error
    if record.get("schema") != SHARD_DONE_SCHEMA or record.get("identity") != identity:
        raise RuntimeError(f"DINO shard completion identity mismatch at {path}")
    if int(record.get("shard_entries", -1)) < 0 or int(
        record.get("shard_bytes", -1)
    ) < 0:
        raise RuntimeError(f"Invalid DINO shard completion statistics at {path}")
    return record


def shard_merge_identity(
    plan: dict[str, Any],
    rank: int,
    source_entries: int,
) -> dict[str, Any]:
    return {
        "schema": SHARD_MERGE_PROGRESS_SCHEMA,
        "manifest_fingerprint": plan["manifest_fingerprint"],
        "locator_count": int(plan["locator_count"]),
        "base_sidecar": plan["base_sidecar"],
        "base_entries": int(plan["base_entries"]),
        "feature_namespace": plan["feature_namespace"],
        "world_size": int(plan["world_size"]),
        "rank": int(rank),
        "source_entries": int(source_entries),
    }


def load_shard_merge_progress(
    path: Path,
    *,
    identity: dict[str, Any],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Invalid DINO shard merge progress file: {path}") from error
    if record.get("identity") != identity:
        raise RuntimeError(f"DINO shard merge identity mismatch at {path}")
    copied_entries = int(record.get("copied_entries", -1))
    if copied_entries < 0 or copied_entries > int(identity["source_entries"]):
        raise RuntimeError(f"Invalid DINO shard merge count at {path}")
    last_key_hex = record.get("last_key_hex")
    if copied_entries and (
        not isinstance(last_key_hex, str)
        or len(last_key_hex) != hashlib.sha256().digest_size * 2
    ):
        raise RuntimeError(f"Invalid DINO shard merge cursor at {path}")
    return record


def finalize_shard_success(
    shard_root: Path,
    plan: dict[str, Any],
) -> Path | None:
    """Create global success once every independent rank has finished.

    This intentionally uses durable filesystem markers instead of a terminal
    NCCL collective: shard runtimes can differ by hours, while the default
    process-group timeout is only ten minutes.
    """
    world_size = int(plan["world_size"])
    records = []
    for rank in range(world_size):
        record = load_shard_done(
            shard_done_path(shard_root, rank, world_size),
            identity=shard_progress_identity(plan, rank),
        )
        if record is None:
            return None
        records.append(record)
    shard_entries = [int(record["shard_entries"]) for record in records]
    shard_bytes = [int(record["shard_bytes"]) for record in records]
    combined_entries = int(plan["base_entries"]) + sum(shard_entries)
    locator_count = int(plan["locator_count"])
    if combined_entries < locator_count:
        raise RuntimeError(
            "DINO shards incomplete after all rank completion markers: "
            f"base={plan['base_entries']} shards={sum(shard_entries)} "
            f"combined={combined_entries}/{locator_count}"
        )
    destination = shard_success_path(shard_root)
    write_json_atomic(
        destination,
        {
            **plan,
            "completed_unix_time": time.time(),
            "shard_entries": shard_entries,
            "shard_bytes": shard_bytes,
            "combined_entries": combined_entries,
        },
    )
    return destination


def ensure_shard_plan(shard_root: Path, expected: dict[str, Any]) -> None:
    destination = shard_plan_path(shard_root)
    if destination.is_file():
        try:
            existing = json.loads(destination.read_text())
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Invalid DINO shard plan: {destination}") from error
        if existing != expected:
            raise RuntimeError(
                "Existing DINO shard plan does not match this run. "
                f"existing={stable_json(existing)} requested={stable_json(expected)}"
            )
        return
    write_json_atomic(destination, expected)


class SortedKeyIndex:
    """Memory-mapped exact membership index for sorted SHA-256 keys."""

    KEY_BYTES = hashlib.sha256().digest_size

    def __init__(self, path: Path, expected_count: int) -> None:
        self.path = Path(path).expanduser().resolve()
        expected_bytes = int(expected_count) * self.KEY_BYTES
        actual_bytes = self.path.stat().st_size
        if actual_bytes != expected_bytes:
            raise RuntimeError(
                f"Key snapshot size mismatch at {self.path}: "
                f"expected={expected_bytes}, actual={actual_bytes}"
            )
        self.count = int(expected_count)
        self._keys = (
            np.memmap(self.path, dtype=f"V{self.KEY_BYTES}", mode="r")
            if self.count
            else np.empty((0,), dtype=f"V{self.KEY_BYTES}")
        )

    def contains_many(self, keys: list[bytes]) -> list[bool]:
        if not keys or self.count == 0:
            return [False] * len(keys)
        if any(len(key) != self.KEY_BYTES for key in keys):
            raise ValueError("Key membership queries must contain 32-byte hashes")
        query = np.frombuffer(b"".join(keys), dtype=f"V{self.KEY_BYTES}")
        positions = np.searchsorted(self._keys, query)
        present = np.zeros(len(query), dtype=np.bool_)
        valid = positions < self.count
        present[valid] = self._keys[positions[valid]] == query[valid]
        return present.tolist()


def base_key_snapshot_paths(shard_root: Path) -> tuple[Path, Path]:
    return shard_root / "base-keys.bin", shard_root / "base-keys.json"


def ensure_base_key_snapshot(
    sidecar: FullImageFeatureSidecar | None,
    shard_root: Path,
    *,
    base_path: Path,
    base_entries: int,
    feature_namespace: str,
) -> Path:
    data_path, metadata_path = base_key_snapshot_paths(shard_root)
    expected_metadata = {
        "schema": KEY_SNAPSHOT_SCHEMA,
        "base_sidecar": str(Path(base_path).expanduser().resolve()),
        "base_entries": int(base_entries),
        "feature_namespace": str(feature_namespace),
        "key_bytes": SortedKeyIndex.KEY_BYTES,
    }
    existing_metadata = None
    if data_path.is_file() and metadata_path.is_file():
        try:
            existing_metadata = json.loads(metadata_path.read_text())
        except (OSError, json.JSONDecodeError):
            existing_metadata = None
    if (
        existing_metadata == expected_metadata
        and data_path.stat().st_size
        == int(base_entries) * SortedKeyIndex.KEY_BYTES
    ):
        return data_path

    if sidecar is None:
        if int(base_entries) != 0:
            raise RuntimeError("A non-empty base key snapshot requires a sidecar")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = data_path.with_suffix(data_path.suffix + ".tmp")
        temporary.write_bytes(b"")
        os.replace(temporary, data_path)
        exported_count = 0
    else:
        export_started = time.perf_counter()

        def report_progress(exported: int) -> None:
            elapsed = max(time.perf_counter() - export_started, 1e-6)
            print(
                f"[base-key-index] exported={exported}/{base_entries} "
                f"rate={exported / elapsed:.1f} keys/s",
                flush=True,
            )

        exported_count = sidecar.export_known_key_snapshot(
            data_path,
            progress_every=250_000,
            progress_callback=report_progress,
        )
    if exported_count != int(base_entries):
        raise RuntimeError(
            "Base sidecar changed while exporting its key snapshot: "
            f"expected={base_entries}, exported={exported_count}"
        )
    write_json_atomic(metadata_path, expected_metadata)
    return data_path


def open_sidecar(
    settings: dict[str, Any],
    path: Path,
    *,
    readonly: bool,
    map_size_bytes: int | None = None,
    readahead: bool = False,
) -> FullImageFeatureSidecar:
    return FullImageFeatureSidecar(
        path,
        feature_shape=(
            settings["output_grid"][0] * settings["output_grid"][1],
            settings["feature_dim"],
        ),
        dtype=settings["dtype"],
        namespace=settings["namespace"],
        map_size_bytes=(
            settings["map_size_bytes"]
            if map_size_bytes is None
            else int(map_size_bytes)
        ),
        readonly=readonly,
        readahead=readahead,
    )


def rank_locator_ranges(
    locator_count: int,
    rank: int,
    world_size: int,
    batch_size: int,
):
    """Yield indexed, round-robin ranges owned by one encoder rank.

    Locators are inserted source-by-source. One contiguous eighth therefore
    gave the old implementation severe media/decode skew (the interrupted 0902
    run had ranks 6/7 at about 8 locators/s while rank 4 exceeded 50). Striped
    indexed ranges retain efficient SQLite primary-key lookups while mixing
    sources evenly across ranks.
    """
    if locator_count < 0 or world_size < 1 or batch_size < 1:
        raise ValueError("Invalid locator sharding arguments")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid rank {rank} for world_size {world_size}")
    block_count = (locator_count + batch_size - 1) // batch_size
    for block_index in range(rank, block_count, world_size):
        range_start = block_index * batch_size + 1
        range_end = min(range_start + batch_size, locator_count + 1)
        yield range_start, range_end


def prepare_rgb_encoder(args: argparse.Namespace, cfg, settings, device):
    scene_encoder = instantiate(cfg.model.pipeline.scene_encoder)
    if getattr(scene_encoder, "rgb_encoder", None) is None:
        raise RuntimeError("Offline DINO precompute requires scene_encoder.load_dinov2=true")
    scene_encoder = scene_encoder.to(device).eval()
    full_cfg = cfg.model.model_cfg.full_image_condition
    encoder_batch_size = int(
        args.encoder_batch_size
        if args.encoder_batch_size is not None
        else full_cfg.get("encoder_batch_size", 256)
    )
    decode_workers = int(
        args.decode_workers
        if args.decode_workers is not None
        else full_cfg.get("decode_workers", 16)
    )
    return scene_encoder.rgb_encoder, encoder_batch_size, decode_workers


def encode_locator_batch(
    missing: list[str],
    *,
    cfg,
    settings,
    device,
    rgb_encoder,
    encoder_batch_size: int,
    decode_workers: int,
):
    full_cfg = cfg.model.model_cfg.full_image_condition
    with torch.inference_mode():
        features, encoded_mask, image_sizes = encode_full_image_paths(
            [missing],
            torch.ones(1, len(missing), dtype=torch.bool, device=device),
            rgb_encoder=rgb_encoder,
            feature_dim=settings["feature_dim"],
            input_size=tuple(
                int(value) for value in full_cfg.get("input_size", [224, 224])
            ),
            output_grid=settings["output_grid"],
            encoder_batch_size=encoder_batch_size,
            amp_dtype=str(full_cfg.get("amp_dtype", "bf16")),
            missing_image_policy="zero",
            video_decoder_threads=int(full_cfg.get("video_decoder_threads", 1)),
            video_open_retries=int(full_cfg.get("video_open_retries", 3)),
            video_retry_delay_seconds=float(
                full_cfg.get("video_retry_delay_seconds", 0.25)
            ),
            decode_workers=decode_workers,
            video_decode_group_size=int(full_cfg.get("video_decode_group_size", 16)),
        )
    features = features[0].to(device="cpu", dtype=settings["dtype"])
    encoded_mask = encoded_mask[0].to(device="cpu")
    image_sizes = image_sizes[0].to(device="cpu")
    entries = []
    failed = []
    for index, locator in enumerate(missing):
        if bool(encoded_mask[index]):
            entries.append(
                (
                    locator,
                    features[index],
                    (
                        float(image_sizes[index, 0]),
                        float(image_sizes[index, 1]),
                    ),
                )
            )
        else:
            failed.append(locator)
    return entries, failed


def encode_manifest(args: argparse.Namespace, cfg) -> None:
    if args.locator_batch_size < 1:
        raise ValueError("--locator-batch-size must be positive")
    connection = connect_manifest(args.manifest_path, readonly=True)
    meta = manifest_meta(connection)
    expected_fingerprint = manifest_fingerprint(cfg, args.exp)
    if meta.get("fingerprint") != expected_fingerprint or meta.get("complete") != "1":
        raise RuntimeError("Locator manifest is incomplete or belongs to another config")
    locator_count = int(meta["locator_count"])

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.device_count() <= local_rank:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA devices are visible"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    settings = sidecar_settings(cfg, args)
    sidecar = FullImageFeatureSidecar(
        settings["path"],
        feature_shape=(
            settings["output_grid"][0] * settings["output_grid"][1],
            settings["feature_dim"],
        ),
        dtype=settings["dtype"],
        namespace=settings["namespace"],
        map_size_bytes=settings["map_size_bytes"],
        readonly=False,
    )
    rgb_encoder, encoder_batch_size, decode_workers = prepare_rgb_encoder(
        args, cfg, settings, device
    )

    ranges = list(
        rank_locator_ranges(
            locator_count,
            rank,
            world_size,
            args.locator_batch_size,
        )
    )
    local_total = sum(range_end - range_start for range_start, range_end in ranges)
    processed = 0
    encoded_total = 0
    tombstone_total = 0
    hit_total = 0
    started = time.perf_counter()
    batch_number = 0
    for range_start, range_end in ranges:
        rows = connection.execute(
            "SELECT locator FROM locators WHERE id >= ? AND id < ? ORDER BY id",
            (range_start, range_end),
        ).fetchall()
        if len(rows) != range_end - range_start:
            raise RuntimeError(
                "Locator manifest primary-key range is unexpectedly sparse: "
                f"[{range_start}, {range_end}) returned {len(rows)} rows"
            )
        batch_number += 1
        locators = [str(row[0]) for row in rows]
        cached, unavailable = sidecar.known_many(locators)
        missing = [
            locator
            for locator in locators
            if locator not in cached and locator not in unavailable
        ]
        hit_total += len(locators) - len(missing)
        if missing:
            entries, failed = encode_locator_batch(
                missing,
                cfg=cfg,
                settings=settings,
                device=device,
                rgb_encoder=rgb_encoder,
                encoder_batch_size=encoder_batch_size,
                decode_workers=decode_workers,
            )
            encoded_total += sidecar.put_many(entries)
            tombstone_total += sidecar.put_unavailable_many(failed)
        processed += len(locators)
        if batch_number == 1 or batch_number % 10 == 0 or processed == local_total:
            elapsed = max(time.perf_counter() - started, 1e-6)
            print(
                f"[encode][rank={rank}] {processed}/{local_total} "
                f"rate={processed / elapsed:.1f} locators/s hits={hit_total} "
                f"encoded={encoded_total} unavailable={tombstone_total} "
                f"sidecar_gib={sidecar.current_bytes / 1024**3:.2f}",
                flush=True,
            )

    connection.close()
    if world_size > 1:
        dist.barrier()
    final_entries = len(sidecar)
    if rank == 0:
        if final_entries < locator_count:
            raise RuntimeError(
                f"DINO sidecar incomplete after all ranks: {final_entries}/{locator_count}"
            )
        record = {
            "schema": "genhand-full-image-dino-success-v1",
            "experiment": args.exp,
            "manifest": str(args.manifest_path.expanduser().resolve()),
            "manifest_fingerprint": expected_fingerprint,
            "locator_count": locator_count,
            "sidecar_entries": final_entries,
            "feature_namespace": settings["namespace"],
            "world_size": world_size,
            "completed_unix_time": time.time(),
        }
        destination = success_path(settings["path"])
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, destination)
        print(f"[encode] complete success={destination}", flush=True)
    sidecar.close()
    if world_size > 1:
        dist.destroy_process_group()


def encode_manifest_shards(args: argparse.Namespace, cfg) -> None:
    """Encode missing locators into one durable LMDB per torchrun rank."""
    if args.locator_batch_size < 1:
        raise ValueError("--locator-batch-size must be positive")
    connection = connect_manifest(args.manifest_path, readonly=True)
    meta = manifest_meta(connection)
    expected_fingerprint = manifest_fingerprint(cfg, args.exp)
    if meta.get("fingerprint") != expected_fingerprint or meta.get("complete") != "1":
        raise RuntimeError("Locator manifest is incomplete or belongs to another config")
    locator_count = int(meta["locator_count"])

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.device_count() <= local_rank:
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} CUDA devices are visible"
        )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    settings = sidecar_settings(cfg, args)
    shard_root = resolve_shard_root(args, settings)
    base_sidecar = None
    base_entry_count = 0
    if settings["path"].is_dir():
        base_sidecar = open_sidecar(
            settings,
            settings["path"],
            readonly=True,
            readahead=True,
        )
        base_entry_count = len(base_sidecar)

    if world_size > 1:
        gathered_base_counts: list[int | None] = [None] * world_size
        dist.all_gather_object(gathered_base_counts, base_entry_count)
        if len(set(gathered_base_counts)) != 1:
            raise RuntimeError(
                "Base sidecar changed while shard workers were starting; stop every "
                f"single-LMDB writer before encode-shards: {gathered_base_counts}"
            )

    plan = {
        "schema": SHARD_PLAN_SCHEMA,
        "experiment": args.exp,
        "manifest": str(args.manifest_path.expanduser().resolve()),
        "manifest_fingerprint": expected_fingerprint,
        "locator_count": locator_count,
        "base_sidecar": str(settings["path"]),
        "base_entries": base_entry_count,
        "feature_namespace": settings["namespace"],
        "world_size": world_size,
        "locator_batch_size": int(args.locator_batch_size),
        "assignment": "round_robin_contiguous_blocks_v1",
    }
    if rank == 0:
        ensure_shard_plan(shard_root, plan)
        snapshot_started = time.perf_counter()
        snapshot_path = ensure_base_key_snapshot(
            base_sidecar,
            shard_root,
            base_path=settings["path"],
            base_entries=base_entry_count,
            feature_namespace=settings["namespace"],
        )
        if base_sidecar is not None and len(base_sidecar) != base_entry_count:
            raise RuntimeError(
                "Base sidecar changed during key export; stop every legacy writer "
                "before starting encode-shards"
            )
        print(
            f"[encode-shards][rank=0] base_key_index={snapshot_path} "
            f"entries={base_entry_count} "
            f"elapsed={time.perf_counter() - snapshot_started:.1f}s",
            flush=True,
        )
    if base_sidecar is not None:
        base_sidecar.close()
        base_sidecar = None
    if world_size > 1:
        dist.barrier()
        # No collective communication is needed while ranks independently
        # encode their shards. Tear NCCL down now so a fast rank can finish
        # without waiting at a ten-minute terminal collective for slow ranks.
        dist.destroy_process_group()
    base_snapshot_path, _ = base_key_snapshot_paths(shard_root)
    base_key_index = SortedKeyIndex(base_snapshot_path, base_entry_count)

    output_path = shard_sidecar_path(shard_root, rank, world_size)
    per_shard_map_size = max(
        8 * 1024**3,
        (int(settings["map_size_bytes"]) + world_size - 1) // world_size,
    )
    output_sidecar = open_sidecar(
        settings,
        output_path,
        readonly=False,
        map_size_bytes=per_shard_map_size,
    )
    ranges = list(
        rank_locator_ranges(
            locator_count,
            rank,
            world_size,
            args.locator_batch_size,
        )
    )
    local_total = sum(range_end - range_start for range_start, range_end in ranges)
    progress_file = shard_progress_path(shard_root, rank, world_size)
    progress_identity = shard_progress_identity(plan, rank)
    progress = load_shard_progress(progress_file, identity=progress_identity)
    completed_batches = int(progress.get("completed_batches", 0)) if progress else 0
    if completed_batches < 0 or completed_batches > len(ranges):
        raise RuntimeError(
            f"Invalid completed_batches={completed_batches} in {progress_file}"
        )
    processed = sum(end - start for start, end in ranges[:completed_batches])
    if progress is not None and int(progress.get("processed", -1)) != processed:
        raise RuntimeError(
            f"Shard progress row count mismatch at {progress_file}: "
            f"expected={processed}, recorded={progress.get('processed')}"
        )
    recorded_entries = int(progress.get("shard_entries", 0)) if progress else 0
    actual_entries = len(output_sidecar)
    if actual_entries < recorded_entries:
        raise RuntimeError(
            f"Shard contains fewer entries than its progress record: "
            f"actual={actual_entries}, recorded={recorded_entries}"
        )
    if progress is None and actual_entries:
        raise RuntimeError(
            f"Shard has {actual_entries} entries but no progress record: {output_path}. "
            "Use a new shard root or restore its progress file."
        )
    check_uncheckpointed_batch = actual_entries > recorded_entries
    print(
        f"[encode-shards][rank={rank}] resume_batches={completed_batches}/{len(ranges)} "
        f"processed={processed}/{local_total} shard_entries={actual_entries} "
        f"path={output_path}",
        flush=True,
    )

    if completed_batches < len(ranges):
        rgb_encoder, encoder_batch_size, decode_workers = prepare_rgb_encoder(
            args, cfg, settings, device
        )
    encoded_total = 0
    tombstone_total = 0
    base_hit_total = 0
    shard_hit_total = 0
    started = time.perf_counter()
    session_start_processed = processed
    for batch_number, (range_start, range_end) in enumerate(
        ranges[completed_batches:],
        start=completed_batches + 1,
    ):
        rows = connection.execute(
            "SELECT locator FROM locators WHERE id >= ? AND id < ? ORDER BY id",
            (range_start, range_end),
        ).fetchall()
        if len(rows) != range_end - range_start:
            raise RuntimeError(
                "Locator manifest primary-key range is unexpectedly sparse: "
                f"[{range_start}, {range_end}) returned {len(rows)} rows"
            )
        locators = [str(row[0]) for row in rows]
        locator_keys = [output_sidecar.key_bytes(locator) for locator in locators]
        base_membership = base_key_index.contains_many(locator_keys)
        if check_uncheckpointed_batch:
            resume_cached, resume_unavailable = output_sidecar.known_many(locators)
            check_uncheckpointed_batch = False
        else:
            resume_cached, resume_unavailable = set(), set()
        missing = []
        for locator, in_base in zip(locators, base_membership, strict=True):
            if in_base:
                base_hit_total += 1
            elif locator in resume_cached or locator in resume_unavailable:
                shard_hit_total += 1
            else:
                missing.append(locator)

        if missing:
            entries, failed = encode_locator_batch(
                missing,
                cfg=cfg,
                settings=settings,
                device=device,
                rgb_encoder=rgb_encoder,
                encoder_batch_size=encoder_batch_size,
                decode_workers=decode_workers,
            )
            encoded_total += output_sidecar.put_many(entries)
            tombstone_total += output_sidecar.put_unavailable_many(failed)

        processed += len(locators)
        current_shard_entries = len(output_sidecar)
        write_json_atomic(
            progress_file,
            {
                "identity": progress_identity,
                "completed_batches": batch_number,
                "processed": processed,
                "shard_entries": current_shard_entries,
                "updated_unix_time": time.time(),
            },
        )
        if (
            batch_number == completed_batches + 1
            or batch_number % 10 == 0
            or processed == local_total
        ):
            elapsed = max(time.perf_counter() - started, 1e-6)
            session_processed = processed - session_start_processed
            print(
                f"[encode-shards][rank={rank}] {processed}/{local_total} "
                f"rate={session_processed / elapsed:.1f} locators/s "
                f"base_hits={base_hit_total} shard_hits={shard_hit_total} "
                f"encoded={encoded_total} unavailable={tombstone_total} "
                f"shard_gib={output_sidecar.current_bytes / 1024**3:.2f}",
                flush=True,
            )

    connection.close()
    final_shard_entries = len(output_sidecar)
    final_shard_bytes = output_sidecar.current_bytes
    output_sidecar.close()
    write_json_atomic(
        shard_done_path(shard_root, rank, world_size),
        {
            "schema": SHARD_DONE_SCHEMA,
            "identity": progress_identity,
            "completed_batches": len(ranges),
            "processed": local_total,
            "shard_entries": final_shard_entries,
            "shard_bytes": final_shard_bytes,
            "completed_unix_time": time.time(),
        },
    )
    destination = finalize_shard_success(shard_root, plan)
    if destination is not None:
        success_record = json.loads(destination.read_text())
        print(
            f"[encode-shards] complete "
            f"combined={success_record['combined_entries']}/{locator_count} "
            f"success={destination}",
            flush=True,
        )
    else:
        print(
            f"[encode-shards][rank={rank}] shard complete; "
            "other ranks may continue independently",
            flush=True,
        )


def merge_manifest_shards(args: argparse.Namespace, cfg) -> None:
    """Resumably copy completed shard records into the training sidecar."""
    if args.merge_batch_size < 1:
        raise ValueError("--merge-batch-size must be positive")
    settings = sidecar_settings(cfg, args)
    shard_root = resolve_shard_root(args, settings)
    plan_file = shard_plan_path(shard_root)
    shard_success_file = shard_success_path(shard_root)
    if not plan_file.is_file() or not shard_success_file.is_file():
        raise RuntimeError(
            "DINO shards are not complete; require both plan.json and success.json"
        )
    try:
        plan = json.loads(plan_file.read_text())
        shard_success = json.loads(shard_success_file.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("Invalid DINO shard plan or success file") from error

    expected_fingerprint = manifest_fingerprint(cfg, args.exp)
    locator_count = int(plan.get("locator_count", -1))
    world_size = int(plan.get("world_size", -1))
    if (
        plan.get("schema") != SHARD_PLAN_SCHEMA
        or plan.get("manifest_fingerprint") != expected_fingerprint
        or Path(str(plan.get("base_sidecar", ""))).resolve() != settings["path"]
        or plan.get("feature_namespace") != settings["namespace"]
        or world_size < 1
        or shard_success.get("manifest_fingerprint") != expected_fingerprint
        or int(shard_success.get("locator_count", -1)) != locator_count
        or int(shard_success.get("combined_entries", -1)) != locator_count
    ):
        raise RuntimeError("DINO shard success does not match the requested merge")

    done_records = []
    for rank in range(world_size):
        record = load_shard_done(
            shard_done_path(shard_root, rank, world_size),
            identity=shard_progress_identity(plan, rank),
        )
        if record is None:
            raise RuntimeError(f"DINO shard rank {rank} has no completion marker")
        done_records.append(record)

    target = open_sidecar(settings, settings["path"], readonly=False)
    try:
        target_entries = len(target)
        initial_base_entries = int(plan["base_entries"])
        if target_entries < initial_base_entries or target_entries > locator_count:
            raise RuntimeError(
                "Training sidecar has an invalid merge size: "
                f"entries={target_entries}, expected range="
                f"[{initial_base_entries}, {locator_count}]"
            )
        print(
            f"[merge-shards] target={settings['path']} "
            f"resume_entries={target_entries}/{locator_count}",
            flush=True,
        )

        for rank, done_record in enumerate(done_records):
            source_path = shard_sidecar_path(shard_root, rank, world_size)
            source = open_sidecar(
                settings,
                source_path,
                readonly=True,
                map_size_bytes=max(
                    8 * 1024**3,
                    (int(settings["map_size_bytes"]) + world_size - 1) // world_size,
                ),
                readahead=True,
            )
            try:
                source_entries = len(source)
                expected_source_entries = int(done_record["shard_entries"])
                if source_entries != expected_source_entries:
                    raise RuntimeError(
                        f"DINO shard rank {rank} changed after completion: "
                        f"entries={source_entries}, expected={expected_source_entries}"
                    )
                identity = shard_merge_identity(plan, rank, source_entries)
                progress_file = shard_merge_progress_path(
                    shard_root, rank, world_size
                )
                progress = load_shard_merge_progress(
                    progress_file,
                    identity=identity,
                )
                copied_entries = (
                    int(progress.get("copied_entries", 0)) if progress else 0
                )
                last_key = (
                    bytes.fromhex(progress["last_key_hex"])
                    if progress and copied_entries
                    else None
                )
                if copied_entries == source_entries:
                    print(
                        f"[merge-shards] rank={rank} already complete "
                        f"entries={source_entries}",
                        flush=True,
                    )
                    continue

                started = time.perf_counter()
                session_scanned = 0
                session_inserted = 0
                batch_number = 0
                log_every_batches = max(1, 25_000 // args.merge_batch_size)
                pending: list[tuple[bytes, bytes]] = []
                for key, value in source.iter_raw_items(start_after=last_key):
                    pending.append((key, value))
                    if len(pending) < args.merge_batch_size:
                        continue
                    batch_number += 1
                    session_inserted += target.put_raw_many(pending)
                    copied_entries += len(pending)
                    session_scanned += len(pending)
                    last_key = pending[-1][0]
                    pending.clear()
                    write_json_atomic(
                        progress_file,
                        {
                            "identity": identity,
                            "copied_entries": copied_entries,
                            "last_key_hex": last_key.hex(),
                            "complete": False,
                            "updated_unix_time": time.time(),
                        },
                    )
                    if batch_number == 1 or batch_number % log_every_batches == 0:
                        elapsed = max(time.perf_counter() - started, 1e-6)
                        print(
                            f"[merge-shards] rank={rank} "
                            f"{copied_entries}/{source_entries} "
                            f"rate={session_scanned / elapsed:.1f} entries/s "
                            f"inserted={session_inserted} "
                            f"target_gib={target.current_bytes / 1024**3:.2f}",
                            flush=True,
                        )
                if pending:
                    session_inserted += target.put_raw_many(pending)
                    copied_entries += len(pending)
                    session_scanned += len(pending)
                    last_key = pending[-1][0]
                if copied_entries != source_entries or last_key is None:
                    raise RuntimeError(
                        f"DINO shard merge ended early for rank {rank}: "
                        f"copied={copied_entries}, expected={source_entries}"
                    )
                write_json_atomic(
                    progress_file,
                    {
                        "identity": identity,
                        "copied_entries": copied_entries,
                        "last_key_hex": last_key.hex(),
                        "complete": True,
                        "updated_unix_time": time.time(),
                    },
                )
                print(
                    f"[merge-shards] rank={rank} complete entries={source_entries} "
                    f"inserted_this_run={session_inserted}",
                    flush=True,
                )
            finally:
                source.close()

        final_entries = len(target)
        if final_entries != locator_count:
            raise RuntimeError(
                f"Merged DINO sidecar is incomplete: {final_entries}/{locator_count}"
            )
        write_json_atomic(
            success_path(settings["path"]),
            {
                "schema": "genhand-full-image-dino-success-v1",
                "experiment": args.exp,
                "manifest": str(args.manifest_path.expanduser().resolve()),
                "manifest_fingerprint": expected_fingerprint,
                "locator_count": locator_count,
                "sidecar_entries": final_entries,
                "feature_namespace": settings["namespace"],
                "world_size": world_size,
                "merged_from": str(shard_root),
                "completed_unix_time": time.time(),
            },
        )
        print(
            f"[merge-shards] complete entries={final_entries}/{locator_count} "
            f"success={success_path(settings['path'])}",
            flush=True,
        )
    finally:
        target.close()


def show_status(args: argparse.Namespace, cfg) -> None:
    try:
        connection = connect_manifest(args.manifest_path, readonly=True)
    except FileNotFoundError as error:
        print(
            stable_json({"ready": False, "manifest_error": str(error)}),
            flush=True,
        )
        raise SystemExit(1) from None
    meta = manifest_meta(connection)
    actual_count = int(connection.execute("SELECT COUNT(*) FROM locators").fetchone()[0])
    connection.close()
    settings = sidecar_settings(cfg, args)
    sidecar_entries = None
    sidecar_gib = None
    sidecar_error = None
    try:
        sidecar = FullImageFeatureSidecar(
            settings["path"],
            feature_shape=(
                settings["output_grid"][0] * settings["output_grid"][1],
                settings["feature_dim"],
            ),
            dtype=settings["dtype"],
            namespace=settings["namespace"],
            map_size_bytes=settings["map_size_bytes"],
            readonly=True,
        )
        sidecar_entries = len(sidecar)
        sidecar_gib = sidecar.current_bytes / 1024**3
        sidecar.close()
    except (FileNotFoundError, RuntimeError) as error:
        sidecar_error = str(error)
    success = success_path(settings["path"])
    try:
        success_record = json.loads(success.read_text()) if success.is_file() else None
    except (OSError, json.JSONDecodeError):
        success_record = None
    expected_fingerprint = manifest_fingerprint(cfg, args.exp)
    ready = bool(
        meta.get("complete") == "1"
        and meta.get("fingerprint") == expected_fingerprint
        and int(meta.get("locator_count", -1)) == actual_count
        and sidecar_entries is not None
        and sidecar_entries >= actual_count
        and success_record is not None
        and success_record.get("manifest_fingerprint") == expected_fingerprint
        and int(success_record.get("locator_count", -1)) == actual_count
    )
    print(
        stable_json(
            {
                "ready": ready,
                "manifest_complete": meta.get("complete") == "1",
                "manifest_locators": actual_count,
                "sidecar_entries": sidecar_entries,
                "completion_percent": (
                    min(sidecar_entries, actual_count) * 100.0 / actual_count
                    if sidecar_entries is not None and actual_count
                    else None
                ),
                "remaining": (
                    max(actual_count - sidecar_entries, 0)
                    if sidecar_entries is not None
                    else None
                ),
                "sidecar_gib": sidecar_gib,
                "sidecar_error": sidecar_error,
                "success_file": str(success),
                "success_present": success_record is not None,
            }
        ),
        flush=True,
    )
    if not ready:
        raise SystemExit(1)


def show_shard_status(args: argparse.Namespace, cfg) -> None:
    if args.shard_count < 1:
        raise ValueError("--shard-count must be positive")
    try:
        connection = connect_manifest(args.manifest_path, readonly=True)
    except FileNotFoundError as error:
        print(
            stable_json({"ready": False, "manifest_error": str(error)}),
            flush=True,
        )
        raise SystemExit(1) from None
    meta = manifest_meta(connection)
    actual_count = int(connection.execute("SELECT COUNT(*) FROM locators").fetchone()[0])
    connection.close()

    settings = sidecar_settings(cfg, args)
    expected_fingerprint = manifest_fingerprint(cfg, args.exp)
    shard_root = resolve_shard_root(args, settings)
    plan_file = shard_plan_path(shard_root)
    success_file = shard_success_path(shard_root)
    try:
        plan = json.loads(plan_file.read_text()) if plan_file.is_file() else None
    except (OSError, json.JSONDecodeError):
        plan = None
    try:
        success_record = (
            json.loads(success_file.read_text()) if success_file.is_file() else None
        )
    except (OSError, json.JSONDecodeError):
        success_record = None

    shard_count = int(plan.get("world_size", args.shard_count)) if plan else args.shard_count
    initial_base_entries = (
        int(plan.get("base_entries", 0)) if plan is not None else 0
    )
    base_entries = 0
    base_bytes = 0
    base_error = None
    if settings["path"].is_dir():
        try:
            base_sidecar = open_sidecar(settings, settings["path"], readonly=True)
            base_entries = len(base_sidecar)
            base_bytes = base_sidecar.current_bytes
            base_sidecar.close()
        except (FileNotFoundError, RuntimeError) as error:
            base_error = str(error)

    key_data_path, key_metadata_path = base_key_snapshot_paths(shard_root)
    key_index_bytes = key_data_path.stat().st_size if key_data_path.is_file() else 0
    try:
        key_metadata = (
            json.loads(key_metadata_path.read_text())
            if key_metadata_path.is_file()
            else None
        )
    except (OSError, json.JSONDecodeError):
        key_metadata = None
    expected_key_metadata = {
        "schema": KEY_SNAPSHOT_SCHEMA,
        "base_sidecar": str(settings["path"]),
        "base_entries": initial_base_entries,
        "feature_namespace": settings["namespace"],
        "key_bytes": SortedKeyIndex.KEY_BYTES,
    }
    key_index_valid = bool(
        base_error is None
        and key_metadata == expected_key_metadata
        and key_index_bytes == initial_base_entries * SortedKeyIndex.KEY_BYTES
    )

    shard_entries = []
    shard_bytes = []
    missing_shards = []
    shard_errors = {}
    shard_progress = []
    progress_errors = {}
    shard_done = []
    done_errors = {}
    for rank in range(shard_count):
        progress_file = shard_progress_path(shard_root, rank, shard_count)
        if progress_file.is_file():
            try:
                progress = json.loads(progress_file.read_text())
                if plan is not None and progress.get("identity") != shard_progress_identity(
                    plan, rank
                ):
                    raise RuntimeError("progress identity does not match shard plan")
                shard_progress.append(
                    {
                        "completed_batches": int(progress.get("completed_batches", 0)),
                        "processed": int(progress.get("processed", 0)),
                    }
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError, RuntimeError) as error:
                shard_progress.append(None)
                progress_errors[str(rank)] = str(error)
        else:
            shard_progress.append(None)
        done_file = shard_done_path(shard_root, rank, shard_count)
        if plan is None:
            shard_done.append(False)
        else:
            try:
                done_record = load_shard_done(
                    done_file,
                    identity=shard_progress_identity(plan, rank),
                )
                shard_done.append(done_record is not None)
            except RuntimeError as error:
                shard_done.append(False)
                done_errors[str(rank)] = str(error)
        path = shard_sidecar_path(shard_root, rank, shard_count)
        if not path.is_dir():
            shard_entries.append(0)
            shard_bytes.append(0)
            missing_shards.append(rank)
            continue
        try:
            sidecar = open_sidecar(
                settings,
                path,
                readonly=True,
                map_size_bytes=max(
                    8 * 1024**3,
                    (int(settings["map_size_bytes"]) + shard_count - 1) // shard_count,
                ),
            )
            shard_entries.append(len(sidecar))
            shard_bytes.append(sidecar.current_bytes)
            sidecar.close()
        except (FileNotFoundError, RuntimeError) as error:
            shard_entries.append(0)
            shard_bytes.append(0)
            shard_errors[str(rank)] = str(error)

    combined_entries = initial_base_entries + sum(shard_entries)
    plan_matches = bool(
        plan is not None
        and plan.get("schema") == SHARD_PLAN_SCHEMA
        and plan.get("manifest_fingerprint") == expected_fingerprint
        and int(plan.get("locator_count", -1)) == actual_count
        and Path(str(plan.get("base_sidecar", ""))).resolve() == settings["path"]
        and initial_base_entries <= base_entries <= actual_count
        and int(plan.get("world_size", -1)) == shard_count
    )
    ready = bool(
        meta.get("complete") == "1"
        and meta.get("fingerprint") == expected_fingerprint
        and int(meta.get("locator_count", -1)) == actual_count
        and plan_matches
        and base_error is None
        and key_index_valid
        and not missing_shards
        and not shard_errors
        and not progress_errors
        and not done_errors
        and all(shard_done)
        and combined_entries >= actual_count
        and success_record is not None
        and success_record.get("schema") == SHARD_PLAN_SCHEMA
        and success_record.get("manifest_fingerprint") == expected_fingerprint
        and int(success_record.get("locator_count", -1)) == actual_count
        and int(success_record.get("combined_entries", -1)) == combined_entries
    )
    print(
        stable_json(
            {
                "ready": ready,
                "manifest_complete": meta.get("complete") == "1",
                "manifest_locators": actual_count,
                "base_entries": base_entries,
                "base_initial_entries": initial_base_entries,
                "base_gib": base_bytes / 1024**3,
                "base_error": base_error,
                "base_key_index": str(key_data_path),
                "base_key_index_bytes": key_index_bytes,
                "base_key_index_valid": key_index_valid,
                "shard_root": str(shard_root),
                "shard_count": shard_count,
                "shard_entries": shard_entries,
                "shard_progress": shard_progress,
                "progress_errors": progress_errors,
                "shard_done": shard_done,
                "done_errors": done_errors,
                "shard_gib": sum(shard_bytes) / 1024**3,
                "combined_entries": combined_entries,
                "completion_percent": (
                    min(combined_entries, actual_count) * 100.0 / actual_count
                    if actual_count
                    else 100.0
                ),
                "remaining": max(actual_count - combined_entries, 0),
                "missing_shards": missing_shards,
                "shard_errors": shard_errors,
                "plan_file": str(plan_file),
                "plan_matches": plan_matches,
                "success_file": str(success_file),
                "success_present": success_record is not None,
            }
        ),
        flush=True,
    )
    if not ready:
        raise SystemExit(1)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.exp)
    if not bool(cfg.model.model_cfg.full_image_condition.get("enabled", False)):
        raise ValueError("full_image_condition must be enabled")
    if args.phase == "manifest":
        build_manifest(args, cfg)
    elif args.phase == "indices":
        prewarm_dataset_indices(cfg)
    elif args.phase == "encode":
        encode_manifest(args, cfg)
    elif args.phase == "encode-shards":
        encode_manifest_shards(args, cfg)
    elif args.phase == "merge-shards":
        merge_manifest_shards(args, cfg)
    elif args.phase == "shard-status":
        show_shard_status(args, cfg)
    else:
        show_status(args, cfg)


if __name__ == "__main__":
    main()
