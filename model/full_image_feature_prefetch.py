"""Remote frozen-DINO feature prefetch for the full-image PRoPE branch.

Training ranks prepare image-locator requests on CPU.  A dedicated process on
another GPU encodes the frames and returns shared-memory CPU tensors.  The
loader keeps one request ahead so DINO for batch N+1 overlaps main-model
training for batch N.
"""

from __future__ import annotations

import os
import hashlib
import json
import struct
import time
from collections import OrderedDict
from multiprocessing import current_process
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch


DEFAULT_AUTHKEY = b"genhand-full-image-dino-v1"


def feature_cache_namespace(scene_cfg, full_cfg, dtype_name: str) -> str:
    """Return the content namespace shared by offline writers and readers."""
    checkpoint = Path(str(scene_cfg.get("local_checkpoint_path", ""))).expanduser()
    checkpoint_identity = str(checkpoint)
    if checkpoint.is_file():
        checkpoint = checkpoint.resolve()
        stat = checkpoint.stat()
        checkpoint_identity = f"{checkpoint}:{stat.st_size}:{stat.st_mtime_ns}"
    value = {
        "format": "genhand-full-image-dino-v1",
        "model": str(scene_cfg.get("dinov2_model", "")),
        "checkpoint": checkpoint_identity,
        "input_size": [int(v) for v in full_cfg.get("input_size", [224, 224])],
        "spatial_grid": [int(v) for v in full_cfg.get("spatial_grid", [4, 4])],
        "dtype": str(dtype_name),
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class FullImageFeatureLRU:
    """Bounded producer-local RAM cache for frozen-DINO frame features."""

    def __init__(self, max_bytes: int) -> None:
        if int(max_bytes) < 0:
            raise ValueError("max_bytes must be non-negative")
        self.max_bytes = int(max_bytes)
        self.current_bytes = 0
        self._entries: OrderedDict[
            str, tuple[torch.Tensor, tuple[float, float], int]
        ] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def get(
        self, locator: str
    ) -> tuple[torch.Tensor, tuple[float, float]] | None:
        key = str(locator)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        feature, image_size, _ = entry
        return feature, image_size

    def put(
        self,
        locator: str,
        feature: torch.Tensor,
        image_size: tuple[float, float],
    ) -> bool:
        if self.max_bytes == 0:
            return False
        # clone() is intentional: retaining a slice of a batch tensor would
        # keep the complete batch storage alive once for every cache entry.
        stored_feature = feature.detach().to(device="cpu").contiguous().clone()
        stored_size = (float(image_size[0]), float(image_size[1]))
        entry_bytes = stored_feature.numel() * stored_feature.element_size() + 8
        if entry_bytes > self.max_bytes:
            return False

        key = str(locator)
        previous = self._entries.pop(key, None)
        if previous is not None:
            self.current_bytes -= previous[2]
        while self._entries and self.current_bytes + entry_bytes > self.max_bytes:
            _, (_, _, evicted_bytes) = self._entries.popitem(last=False)
            self.current_bytes -= evicted_bytes
        self._entries[key] = (stored_feature, stored_size, entry_bytes)
        self.current_bytes += entry_bytes
        return True

    @property
    def storage_kind(self) -> str:
        return "ram"

    def get_many(
        self, locators: list[str]
    ) -> dict[str, tuple[torch.Tensor, tuple[float, float]]]:
        result = {}
        for locator in locators:
            cached = self.get(locator)
            if cached is not None:
                result[locator] = cached
        return result

    def put_many(
        self,
        entries: list[tuple[str, torch.Tensor, tuple[float, float]]],
    ) -> int:
        return sum(self.put(locator, feature, image_size) for locator, feature, image_size in entries)

    def close(self) -> None:
        return None


class FullImageFeatureSidecar:
    """Persistent LMDB sidecar keyed by a versioned full-image locator hash.

    LMDB provides atomic transactions and safe multi-process readers/writers,
    so both DINO producers can share one cache without creating millions of
    small feature files. The map size is only an address-space ceiling; the
    data file grows with features actually encountered during training.
    """

    FORMAT_VERSION = 2
    _METADATA_KEY = b"__genhand_full_image_feature_sidecar__"
    # A zero-length LMDB value records a locator that was conclusively
    # unavailable during the offline pass. It avoids restating the source file
    # on every training epoch while remaining distinct from every valid value.
    _UNAVAILABLE_VALUE = b""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        feature_shape: tuple[int, ...],
        dtype: torch.dtype,
        namespace: str,
        map_size_bytes: int,
        readonly: bool = False,
        readahead: bool = False,
    ) -> None:
        if int(map_size_bytes) <= 0:
            raise ValueError("LMDB map_size_bytes must be positive")
        try:
            import lmdb
        except ImportError as error:
            raise ImportError(
                "Training-time DINO sidecar requires the lmdb Python package"
            ) from error

        self._lmdb = lmdb
        self.path = Path(path).expanduser().resolve()
        if readonly:
            if not self.path.is_dir():
                raise FileNotFoundError(f"DINO sidecar does not exist: {self.path}")
        else:
            self.path.mkdir(parents=True, exist_ok=True)
        self.feature_shape = tuple(int(value) for value in feature_shape)
        if not self.feature_shape or any(value <= 0 for value in self.feature_shape):
            raise ValueError(f"Invalid sidecar feature shape: {self.feature_shape}")
        if dtype not in {torch.bfloat16, torch.float16, torch.float32}:
            raise ValueError(f"Unsupported sidecar feature dtype: {dtype}")
        self.dtype = dtype
        self.namespace = str(namespace)
        self.readonly = bool(readonly)
        self._element_count = int(np.prod(self.feature_shape))
        self._element_size = torch.empty((), dtype=dtype).element_size()
        self._value_bytes = 8 + self._element_count * self._element_size
        self._key_salt = hashlib.sha256(self.namespace.encode("utf-8")).digest()
        self._environment = lmdb.open(
            str(self.path),
            map_size=int(map_size_bytes),
            subdir=True,
            create=not self.readonly,
            readonly=self.readonly,
            lock=not self.readonly,
            readahead=bool(readahead),
            meminit=False,
            max_readers=512,
        )
        metadata = json.dumps(
            {
                "format_version": self.FORMAT_VERSION,
                "namespace": self.namespace,
                "feature_shape": self.feature_shape,
                "dtype": str(self.dtype),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        with self._environment.begin(write=not self.readonly) as transaction:
            existing = transaction.get(self._METADATA_KEY)
            if existing is None and not self.readonly:
                transaction.put(self._METADATA_KEY, metadata, overwrite=False)
                existing = metadata
            if existing is None:
                raise RuntimeError(f"DINO sidecar metadata is missing at {self.path}")
            if existing != metadata:
                raise RuntimeError(
                    f"DINO sidecar metadata mismatch at {self.path}: "
                    f"existing={existing.decode('utf-8', errors='replace')} "
                    f"requested={metadata.decode('utf-8')}"
                )

    @property
    def storage_kind(self) -> str:
        return "lmdb_sidecar"

    @property
    def current_bytes(self) -> int:
        data_path = self.path / "data.mdb"
        try:
            stat = data_path.stat()
        except OSError:
            return 0
        # st_blocks reports allocated storage rather than a sparse logical size.
        return int(stat.st_blocks * 512)

    def __len__(self) -> int:
        with self._environment.begin(write=False) as transaction:
            return max(int(transaction.stat()["entries"]) - 1, 0)

    def _key(self, locator: str) -> bytes:
        digest = hashlib.sha256()
        digest.update(self._key_salt)
        digest.update(b"\0")
        digest.update(str(locator).encode("utf-8"))
        return digest.digest()

    def key_bytes(self, locator: str) -> bytes:
        """Return the stable LMDB key used for a locator in this namespace."""
        return self._key(locator)

    def snapshot_known_keys(self) -> set[bytes]:
        """Load all feature/tombstone keys without touching feature payloads.

        LMDB feature values are large overflow records. Iterating keys only is
        sequential and is substantially faster than issuing millions of random
        negative lookups against a sidecar on shared storage. Offline builders
        can keep this compact key set in RAM for the duration of a run.
        """
        with self._environment.begin(write=False, buffers=False) as transaction:
            cursor = transaction.cursor()
            return {
                bytes(key)
                for key in cursor.iternext(keys=True, values=False)
                if key != self._METADATA_KEY
            }

    def export_known_key_snapshot(
        self,
        path: str | os.PathLike[str],
        *,
        progress_every: int = 0,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Atomically export sorted 32-byte data keys without feature values."""
        if int(progress_every) < 0:
            raise ValueError("progress_every must be non-negative")
        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        count = 0
        with temporary.open("wb") as stream:
            with self._environment.begin(write=False, buffers=False) as transaction:
                cursor = transaction.cursor()
                for key in cursor.iternext(keys=True, values=False):
                    if key == self._METADATA_KEY:
                        continue
                    key = bytes(key)
                    if len(key) != hashlib.sha256().digest_size:
                        raise RuntimeError(
                            f"Unexpected full-image sidecar key length: {len(key)}"
                        )
                    stream.write(key)
                    count += 1
                    if (
                        progress_callback is not None
                        and progress_every
                        and count % int(progress_every) == 0
                    ):
                        progress_callback(count)
        os.replace(temporary, destination)
        return count

    def iter_raw_items(
        self,
        *,
        start_after: bytes | None = None,
    ) -> Iterator[tuple[bytes, bytes]]:
        """Yield stored key/value bytes in LMDB order, excluding metadata."""
        if start_after is not None and len(start_after) != hashlib.sha256().digest_size:
            raise ValueError("start_after must be a 32-byte sidecar key")
        with self._environment.begin(write=False, buffers=False) as transaction:
            cursor = transaction.cursor()
            if start_after is None:
                present = cursor.first()
            else:
                present = cursor.set_range(start_after)
                if present and bytes(cursor.key()) == start_after:
                    present = cursor.next()
            while present:
                key = bytes(cursor.key())
                if key != self._METADATA_KEY:
                    yield key, bytes(cursor.value())
                present = cursor.next()

    def put_raw_many(self, entries: list[tuple[bytes, bytes]]) -> int:
        """Insert already serialized entries from a compatible sidecar."""
        if self.readonly:
            raise RuntimeError(f"Cannot write read-only DINO sidecar at {self.path}")
        if not entries:
            return 0
        for key, value in entries:
            if len(key) != hashlib.sha256().digest_size:
                raise ValueError("Raw sidecar keys must be 32-byte hashes")
            if value != self._UNAVAILABLE_VALUE and len(value) != self._value_bytes:
                raise ValueError(
                    f"Raw sidecar value must contain {self._value_bytes} bytes or be a tombstone"
                )
        inserted = 0
        with self._environment.begin(write=True) as transaction:
            for key, value in entries:
                inserted += int(transaction.put(key, value, overwrite=False))
        return inserted

    def _serialize(
        self, feature: torch.Tensor, image_size: tuple[float, float]
    ) -> bytes:
        feature = feature.detach().to(device="cpu", dtype=self.dtype).contiguous()
        if tuple(feature.shape) != self.feature_shape:
            raise ValueError(
                f"Expected sidecar feature {self.feature_shape}, got {tuple(feature.shape)}"
            )
        if self.dtype == torch.bfloat16:
            payload = feature.view(torch.uint16).numpy().tobytes(order="C")
        else:
            payload = feature.numpy().tobytes(order="C")
        return struct.pack("<ff", float(image_size[0]), float(image_size[1])) + payload

    def _deserialize(
        self, value: bytes
    ) -> tuple[torch.Tensor, tuple[float, float]]:
        if len(value) != self._value_bytes:
            raise RuntimeError(
                f"Corrupt DINO sidecar value: expected {self._value_bytes} bytes, "
                f"got {len(value)}"
            )
        image_size = struct.unpack_from("<ff", value, 0)
        if self.dtype == torch.bfloat16:
            bits = np.frombuffer(value, dtype=np.uint16, offset=8).copy()
            feature = torch.from_numpy(bits).view(torch.bfloat16)
        else:
            numpy_dtype = np.float16 if self.dtype == torch.float16 else np.float32
            array = np.frombuffer(value, dtype=numpy_dtype, offset=8).copy()
            feature = torch.from_numpy(array)
        return feature.reshape(self.feature_shape), image_size

    def get(
        self, locator: str
    ) -> tuple[torch.Tensor, tuple[float, float]] | None:
        return self.get_many([locator]).get(locator)

    def get_many(
        self, locators: list[str]
    ) -> dict[str, tuple[torch.Tensor, tuple[float, float]]]:
        result, _ = self.get_many_with_status(locators)
        return result

    def get_many_with_status(
        self, locators: list[str]
    ) -> tuple[
        dict[str, tuple[torch.Tensor, tuple[float, float]]],
        set[str],
    ]:
        result = {}
        unavailable = set()
        with self._environment.begin(write=False, buffers=False) as transaction:
            for locator in locators:
                value = transaction.get(self._key(locator))
                if value == self._UNAVAILABLE_VALUE:
                    unavailable.add(locator)
                elif value is not None:
                    result[locator] = self._deserialize(value)
        return result, unavailable

    def known_many(self, locators: list[str]) -> tuple[set[str], set[str]]:
        """Return cached and tombstoned keys without deserializing features."""
        cached = set()
        unavailable = set()
        with self._environment.begin(write=False, buffers=False) as transaction:
            for locator in locators:
                value = transaction.get(self._key(locator))
                if value == self._UNAVAILABLE_VALUE:
                    unavailable.add(locator)
                elif value is not None:
                    cached.add(locator)
        return cached, unavailable

    def put(
        self,
        locator: str,
        feature: torch.Tensor,
        image_size: tuple[float, float],
    ) -> bool:
        return bool(self.put_many([(locator, feature, image_size)]))

    def put_many(
        self,
        entries: list[tuple[str, torch.Tensor, tuple[float, float]]],
    ) -> int:
        if self.readonly:
            raise RuntimeError(f"DINO sidecar is read-only: {self.path}")
        inserted = 0
        try:
            with self._environment.begin(write=True) as transaction:
                for locator, feature, image_size in entries:
                    inserted += int(
                        transaction.put(
                            self._key(locator),
                            self._serialize(feature, image_size),
                            overwrite=False,
                        )
                    )
        except self._lmdb.MapFullError as error:
            raise RuntimeError(
                f"DINO sidecar map is full at {self.path}; increase "
                "DINO_SIDECAR_MAP_GIB"
            ) from error
        return inserted

    def put_unavailable_many(self, locators: list[str]) -> int:
        if self.readonly:
            raise RuntimeError(f"DINO sidecar is read-only: {self.path}")
        inserted = 0
        try:
            with self._environment.begin(write=True) as transaction:
                for locator in locators:
                    inserted += int(
                        transaction.put(
                            self._key(locator),
                            self._UNAVAILABLE_VALUE,
                            overwrite=False,
                        )
                    )
        except self._lmdb.MapFullError as error:
            raise RuntimeError(
                f"DINO sidecar map is full at {self.path}; increase "
                "DINO_SIDECAR_MAP_GIB"
            ) from error
        return inserted

    def close(self) -> None:
        self._environment.close()


def rewrite_image_paths(image_paths, cfg) -> list[list[str]]:
    rewrites = cfg.get("image_path_prefix_rewrites")
    if rewrites is None:
        return [[str(path) for path in sequence] for sequence in image_paths]
    if isinstance(rewrites, (str, bytes)):
        raise TypeError("image_path_prefix_rewrites must be a list of mappings")

    normalized: list[tuple[str, str]] = []
    for rewrite in rewrites:
        if not hasattr(rewrite, "get"):
            raise TypeError("Each image_path_prefix_rewrites entry must be a mapping")
        source = str(rewrite.get("source", "")).rstrip("/")
        target = str(rewrite.get("target", "")).rstrip("/")
        if not source or not target:
            raise ValueError("Path rewrites require non-empty source and target")
        normalized.append((source, target))

    result: list[list[str]] = []
    for sequence in image_paths:
        rewritten_sequence = []
        for raw_path in sequence:
            path = str(raw_path)
            for source, target in normalized:
                if path == source or path.startswith(source + "/"):
                    path = target + path[len(source) :]
                    break
            rewritten_sequence.append(path)
        result.append(rewritten_sequence)
    return result


def mask_unavailable_image_paths(
    image_paths: list[list[str]],
    has_img_mask: torch.Tensor,
    *,
    workers: int = 1,
) -> torch.Tensor:
    available = has_img_mask.detach().to(device="cpu", dtype=torch.bool).clone()
    if available.ndim != 2 or len(image_paths) != int(available.shape[0]):
        raise ValueError("image_paths and has_img_mask batch shapes do not match")
    _, seq_len = available.shape
    pending: list[tuple[int, int, str]] = []
    for batch_index, sequence in enumerate(image_paths):
        if isinstance(sequence, (str, bytes)):
            raise TypeError("Expected one image locator per frame")
        for frame_index in range(seq_len):
            if not bool(available[batch_index, frame_index]):
                continue
            locator = (
                str(sequence[frame_index]).strip()
                if frame_index < len(sequence) and sequence[frame_index] is not None
                else ""
            )
            if not locator:
                available[batch_index, frame_index] = False
                continue
            storage_path = locator.split("#frame=", 1)[0]
            if "://" in storage_path and not storage_path.startswith("file://"):
                continue
            if storage_path.startswith("file://"):
                storage_path = storage_path[len("file://") :]
            pending.append((batch_index, frame_index, storage_path))

    def readable(path: str) -> bool:
        try:
            return Path(path).stat().st_size > 0
        except OSError:
            return False

    # Video locators repeat one storage path for many frames. Stat each unique
    # path once; static PNG batches still benefit from bounded parallel stats.
    unique_paths = list(dict.fromkeys(path for _, _, path in pending))
    worker_count = min(max(int(workers), 1), max(len(unique_paths), 1))
    if worker_count == 1:
        statuses = [readable(path) for path in unique_paths]
    else:
        with ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="dino-stat"
        ) as executor:
            statuses = list(executor.map(readable, unique_paths))
    status_by_path = dict(zip(unique_paths, statuses, strict=True))
    for batch_index, frame_index, storage_path in pending:
        if not status_by_path[storage_path]:
            available[batch_index, frame_index] = False
    return available


def build_full_image_request(
    batch: dict[str, Any],
    cfg,
    *,
    check_image_paths: bool = True,
) -> dict[str, Any]:
    """Build the same frame-validity mask as inline full-image encoding."""
    for key in ("image_paths", "length", "K_fullimg", "T_w2c_raw"):
        if key not in batch:
            raise KeyError(f"Remote full-image DINO requires batch[{key!r}]")

    viewmats = torch.as_tensor(batch["T_w2c_raw"]).detach().cpu().float()
    intrinsics = torch.as_tensor(batch["K_fullimg"]).detach().cpu().float()
    if viewmats.ndim != 4 or tuple(viewmats.shape[-2:]) != (4, 4):
        raise ValueError(f"Expected T_w2c_raw (B,L,4,4), got {tuple(viewmats.shape)}")
    batch_size, seq_len = viewmats.shape[:2]
    if intrinsics.ndim not in (3, 4) or tuple(intrinsics.shape[-2:]) != (3, 3):
        raise ValueError(f"Expected K_fullimg (B,3,3) or (B,L,3,3), got {tuple(intrinsics.shape)}")
    if int(intrinsics.shape[0]) != batch_size:
        raise ValueError("K_fullimg batch size does not match T_w2c_raw")
    if intrinsics.ndim == 4 and int(intrinsics.shape[1]) != seq_len:
        raise ValueError("Frame-varying K_fullimg length does not match T_w2c_raw")

    lengths = torch.as_tensor(batch["length"], dtype=torch.long).detach().cpu()
    if lengths.ndim == 0:
        lengths = lengths.unsqueeze(0)
    if tuple(lengths.shape) != (batch_size,):
        raise ValueError(f"Expected length ({batch_size},), got {tuple(lengths.shape)}")
    requested_mask = (
        torch.arange(seq_len, dtype=torch.long)[None, :] < lengths[:, None]
    )

    image_paths = rewrite_image_paths(batch["image_paths"], cfg)
    has_img_mask = batch.get("mask", {}).get("has_img_mask")
    sanitized_has_img_mask = None
    if has_img_mask is not None:
        sanitized_has_img_mask = torch.as_tensor(has_img_mask).detach().cpu().bool()
        if tuple(sanitized_has_img_mask.shape) != (batch_size, seq_len):
            raise ValueError(
                f"Expected has_img_mask ({batch_size},{seq_len}), "
                f"got {tuple(sanitized_has_img_mask.shape)}"
            )
        if check_image_paths and bool(
            cfg.get("mark_missing_image_paths_in_mask", False)
        ):
            sanitized_has_img_mask = mask_unavailable_image_paths(
                image_paths,
                sanitized_has_img_mask,
                workers=int(cfg.get("decode_workers", 1)),
            )
        requested_mask &= sanitized_has_img_mask

    rotation = viewmats[..., :3, :3]
    rotation_det = torch.linalg.det(rotation)
    geometry_valid = (
        torch.isfinite(viewmats).all(dim=(-1, -2))
        & torch.isfinite(rotation_det)
        & (rotation_det.abs() > 1e-6)
    )
    intrinsics_valid = (
        torch.isfinite(intrinsics).all(dim=(-1, -2))
        & (intrinsics[..., 0, 0].abs() > 1e-6)
        & (intrinsics[..., 1, 1].abs() > 1e-6)
    )
    if intrinsics_valid.ndim == 1:
        intrinsics_valid = intrinsics_valid[:, None].expand(batch_size, seq_len)
    requested_mask &= geometry_valid & intrinsics_valid

    source_sizes = batch.get("fullimg_source_image_sizes")
    if source_sizes is not None:
        source_sizes = torch.as_tensor(source_sizes).detach().cpu().float()
        if tuple(source_sizes.shape) != (batch_size, seq_len, 2):
            raise ValueError(
                "Expected fullimg_source_image_sizes "
                f"({batch_size},{seq_len},2), got {tuple(source_sizes.shape)}"
            )

    return {
        "image_paths": image_paths,
        "requested_mask": requested_mask.contiguous(),
        "source_image_sizes": source_sizes,
        "sanitized_has_img_mask": sanitized_has_img_mask,
    }


def attach_full_image_response(
    batch: dict[str, Any], request: dict[str, Any], response: dict[str, Any]
) -> None:
    if response.get("error"):
        raise RuntimeError("Remote DINO worker failed:\n" + str(response["error"]))
    patch_tokens = response["patch_tokens"]
    encoded_mask = response["encoded_mask"]
    image_sizes = response["image_sizes"]
    if not all(torch.is_tensor(value) for value in (patch_tokens, encoded_mask, image_sizes)):
        raise TypeError("Remote DINO response contains non-tensor feature fields")

    batch["image_paths"] = request["image_paths"]
    batch["f_fullimg_patches"] = patch_tokens
    batch["fullimg_image_sizes"] = image_sizes.float()
    batch.setdefault("mask", {})["has_fullimg_mask"] = encoded_mask.bool()
    if request["sanitized_has_img_mask"] is not None:
        batch["mask"]["has_img_mask"] = request["sanitized_has_img_mask"]
    batch["_full_image_stats"] = {
        "requested_frames": int(request["requested_mask"].sum().item()),
        "encoded_frames": int(encoded_mask.sum().item()),
        "patches_per_frame": int(patch_tokens.shape[2]),
        "remote_worker_seconds": float(response.get("worker_seconds", 0.0)),
        "remote_roundtrip_seconds": float(response.get("roundtrip_seconds", 0.0)),
    }
    for key in (
        "request_unique_locators",
        "request_deduplicated_frames",
        "cache_hit_unique",
        "cache_hit_frames",
        "cache_miss_unique",
        "encoded_miss_unique",
        "cache_write_unique",
        "cache_entries",
        "cache_gib",
        "cache_unavailable_unique",
    ):
        if key in response:
            batch["_full_image_stats"][key] = float(response[key])
    batch["_full_image_features_applied"] = True


def load_full_image_request_from_sidecar(
    request: dict[str, Any],
    *,
    feature_cache: FullImageFeatureSidecar,
    cfg,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Materialize one batch from an immutable, complete DINO sidecar.

    LMDB itself is mmap-backed, so all DDP ranks naturally share the kernel's
    reclaimable page cache. Keeping a second Python LRU per rank would multiply
    host memory by the world size and is intentionally avoided.
    """
    started = time.perf_counter()
    requested_mask = torch.as_tensor(
        request["requested_mask"], device="cpu", dtype=torch.bool
    )
    if requested_mask.ndim != 2:
        raise ValueError(
            f"Expected requested_mask shape (B,L), got {tuple(requested_mask.shape)}"
        )
    batch_size, seq_len = requested_mask.shape
    image_paths = request["image_paths"]
    if len(image_paths) != batch_size:
        raise ValueError("image_paths and requested_mask batch sizes do not match")

    use_pinned = bool(pin_memory and torch.cuda.is_available())
    patch_tokens = torch.zeros(
        batch_size,
        seq_len,
        *feature_cache.feature_shape,
        dtype=feature_cache.dtype,
        device="cpu",
        pin_memory=use_pinned,
    )
    encoded_mask = torch.zeros(
        batch_size,
        seq_len,
        dtype=torch.bool,
        device="cpu",
        pin_memory=use_pinned,
    )
    image_sizes = torch.zeros(
        batch_size,
        seq_len,
        2,
        dtype=torch.float32,
        device="cpu",
        pin_memory=use_pinned,
    )

    positions_by_locator: dict[str, list[tuple[int, int]]] = {}
    empty_positions: list[tuple[int, int]] = []
    for batch_index, sequence in enumerate(image_paths):
        if isinstance(sequence, (str, bytes)):
            raise TypeError("Expected one full-image locator per frame")
        for frame_index in range(seq_len):
            if not bool(requested_mask[batch_index, frame_index]):
                continue
            raw_locator = sequence[frame_index] if frame_index < len(sequence) else None
            locator = "" if raw_locator is None else str(raw_locator).strip()
            if not locator:
                empty_positions.append((batch_index, frame_index))
                continue
            positions_by_locator.setdefault(locator, []).append(
                (batch_index, frame_index)
            )

    cached, unavailable = feature_cache.get_many_with_status(
        list(positions_by_locator)
    )
    missing = [
        locator
        for locator in positions_by_locator
        if locator not in cached and locator not in unavailable
    ]
    if missing:
        preview = "\n".join(f"  - {locator}" for locator in missing[:8])
        raise RuntimeError(
            f"Persistent DINO sidecar is incomplete: {len(missing)} cache "
            f"misses in one batch at {feature_cache.path}. Run the precompute "
            f"launcher to completion. First misses:\n{preview}"
        )

    for locator, (feature, image_size) in cached.items():
        for batch_index, frame_index in positions_by_locator[locator]:
            patch_tokens[batch_index, frame_index].copy_(feature)
            encoded_mask[batch_index, frame_index] = True
            image_sizes[batch_index, frame_index, 0] = image_size[0]
            image_sizes[batch_index, frame_index, 1] = image_size[1]

    unavailable_positions = list(empty_positions)
    for locator in unavailable:
        unavailable_positions.extend(positions_by_locator[locator])
    if unavailable_positions:
        if not bool(cfg.get("mark_missing_image_paths_in_mask", False)):
            raise RuntimeError(
                "Persistent DINO sidecar contains unavailable images but "
                "mark_missing_image_paths_in_mask is disabled"
            )
        sanitized = request.get("sanitized_has_img_mask")
        if sanitized is None:
            sanitized = torch.ones_like(requested_mask, dtype=torch.bool)
        else:
            sanitized = torch.as_tensor(sanitized).detach().cpu().bool().clone()
        for batch_index, frame_index in unavailable_positions:
            sanitized[batch_index, frame_index] = False
        request["sanitized_has_img_mask"] = sanitized

    source_sizes = request.get("source_image_sizes")
    if source_sizes is not None:
        source_sizes = torch.as_tensor(
            source_sizes, device="cpu", dtype=torch.float32
        )
        valid = (
            torch.isfinite(source_sizes).all(dim=-1)
            & (source_sizes > 0).all(dim=-1)
        )
        if use_pinned and not source_sizes.is_pinned():
            source_sizes = source_sizes.pin_memory()
        image_sizes.copy_(
            torch.where((encoded_mask & valid)[..., None], source_sizes, image_sizes)
        )

    return {
        "patch_tokens": patch_tokens,
        "encoded_mask": encoded_mask,
        "image_sizes": image_sizes,
        "worker_seconds": time.perf_counter() - started,
        "request_unique_locators": len(positions_by_locator),
        "request_deduplicated_frames": max(
            int(requested_mask.sum().item()) - len(positions_by_locator), 0
        ),
        "cache_hit_unique": len(cached),
        "cache_hit_frames": sum(
            len(positions_by_locator[locator]) for locator in cached
        ),
        "cache_miss_unique": 0,
        "encoded_miss_unique": 0,
        "cache_write_unique": 0,
        "cache_entries": len(feature_cache),
        "cache_gib": feature_cache.current_bytes / 1024**3,
        "cache_unavailable_unique": len(unavailable),
        "cache_storage": "lmdb_sidecar_readonly",
    }


class SidecarFullImageEncoder:
    """Read-only one-batch-ahead encoder for a completed persistent sidecar."""

    def __init__(self, path: str | os.PathLike[str], cfg, scene_cfg) -> None:
        self.cfg = cfg
        dtype_name = str(cfg.get("sidecar_dtype", "bf16")).strip().lower()
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }.get(dtype_name)
        if dtype is None:
            raise ValueError(
                "full_image_condition.sidecar_dtype must be bf16, fp16, or fp32"
            )
        model_name = str(scene_cfg.get("dinov2_model", ""))
        feature_dim = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
        }.get(model_name)
        if feature_dim is None:
            raise ValueError(f"Unknown DINOv2 feature dimension for {model_name!r}")
        output_grid = tuple(int(v) for v in cfg.get("spatial_grid", [4, 4]))
        self.feature_cache = FullImageFeatureSidecar(
            path,
            feature_shape=(output_grid[0] * output_grid[1], feature_dim),
            dtype=dtype,
            namespace=feature_cache_namespace(scene_cfg, cfg, dtype_name),
            map_size_bytes=int(float(cfg.get("sidecar_map_gib", 512)) * 1024**3),
            readonly=True,
        )
        self.pin_memory = bool(cfg.get("sidecar_pin_memory", True))

    def __call__(self, batch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        # Cache hits are authoritative, so avoid stat-ing thousands of source
        # images every epoch. Offline tombstones preserve missing-image masks.
        request = build_full_image_request(batch, self.cfg, check_image_paths=False)
        response = load_full_image_request_from_sidecar(
            request,
            feature_cache=self.feature_cache,
            cfg=self.cfg,
            pin_memory=self.pin_memory,
        )
        response["roundtrip_seconds"] = time.perf_counter() - started
        return request, response

    def close(self) -> None:
        cache = getattr(self, "feature_cache", None)
        if cache is not None:
            cache.close()
            self.feature_cache = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class RemoteFullImageEncoder:
    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        cfg,
        *,
        authkey: bytes = DEFAULT_AUTHKEY,
        connect_timeout_seconds: float = 120.0,
    ) -> None:
        self.socket_path = str(socket_path)
        self.cfg = cfg
        self.authkey = authkey
        self.connect_timeout_seconds = float(connect_timeout_seconds)

    def _connect(self):
        deadline = time.monotonic() + self.connect_timeout_seconds
        last_error: OSError | None = None
        while time.monotonic() < deadline:
            try:
                return Client(self.socket_path, family="AF_UNIX", authkey=self.authkey)
            except OSError as error:
                last_error = error
                time.sleep(0.05)
        raise TimeoutError(
            f"Timed out connecting to DINO worker socket {self.socket_path}: {last_error}"
        )

    def __call__(self, batch: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        request = build_full_image_request(batch, self.cfg)
        # torch's tensor reducer opens a secondary resource-sharer connection.
        # Independent torchrun/worker processes otherwise have unrelated random
        # authkeys even though the primary Unix socket uses a fixed one.
        current_process().authkey = self.authkey
        connection = self._connect()
        try:
            connection.send(request)
            response = connection.recv()
        finally:
            connection.close()
        if isinstance(response, dict):
            response["roundtrip_seconds"] = time.perf_counter() - started
        return request, response


class FullImagePrefetchLoader:
    """A transparent one-batch-ahead wrapper around a PyTorch DataLoader."""

    def __init__(
        self,
        loader,
        encode_batch: Callable[
            [dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
        ],
    ) -> None:
        self.loader = loader
        self.encode_batch = encode_batch

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str):
        return getattr(self.loader, name)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        source = iter(self.loader)
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dino-prefetch")
        pending: Future | None = None
        try:
            try:
                current_batch = next(source)
            except StopIteration:
                return
            pending = executor.submit(self.encode_batch, current_batch)

            while True:
                request, response = pending.result()
                attach_full_image_response(current_batch, request, response)
                try:
                    next_batch = next(source)
                except StopIteration:
                    pending = None
                    yield current_batch
                    break

                pending = executor.submit(self.encode_batch, next_batch)
                yield current_batch
                current_batch = next_batch
        finally:
            # Lightning can stop an iterator early via limit_train_batches.
            # Let the already-issued request finish before the executor exits;
            # this leaves the single-request worker protocol synchronized.
            executor.shutdown(wait=True, cancel_futures=False)


def socket_path_for_local_rank(pattern: str, local_rank: int | None = None) -> str:
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if "{local_rank}" not in pattern:
        raise ValueError("DINO socket pattern must contain {local_rank}")
    return pattern.format(local_rank=int(local_rank))
