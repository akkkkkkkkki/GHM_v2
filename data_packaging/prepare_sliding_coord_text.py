#!/usr/bin/env python3
"""Build window-aligned coordinate text and frozen T5 embeddings.

This is the text layer paired with ``prepare_sliding_coords.py``.  The
geometry sidecar remains small and authoritative for frame/instance identity.
For every legal 120/10 window start, this script rewrites each coordinate-
bearing text option with that start frame's coordinates and encodes the exact
rewritten string with the same frozen T5-3B used by the training packages.

Embeddings are stored sparsely: invalid coordinate windows have no embedding
record and the loader must use the paired ``without_coord`` option already in
the source H5.  A package gets a small ``.meta.npz`` lookup and one mmap-able
``.embeddings.npy`` array, so workers read only the selected embedding row.
Source H5 files and the geometry sidecars are never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from pathlib import Path as _BootstrapPath
import sys as _bootstrap_sys
_REPO_ROOT = str(_BootstrapPath(__file__).resolve().parents[1])
if _REPO_ROOT not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _REPO_ROOT)
del _BootstrapPath, _bootstrap_sys, _REPO_ROOT
from script.prepare_sliding_coords import (
    COORD_RE,
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT_ROOT as DEFAULT_GEOMETRY_ROOT,
    SOURCE_SPECS,
    SourceSpec,
    _decode,
    _json_safe,
    _sha256_file,
    _text_list,
    iter_packages,
    parse_coords,
    unique_valid_coords,
)


DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "sliding_coord_text_v1"
)
DEFAULT_T5_PATH = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
SCHEMA = "genhand-sliding-coordinate-text-sidecar-v1"


@dataclass
class PackageTextPlan:
    spec: SourceSpec
    h5_path: Path
    geometry_path: Path
    length: int
    window_starts: np.ndarray
    window_frame_ids: np.ndarray
    option_indices: np.ndarray
    fallback_option_indices: np.ndarray
    option_slot_mask: np.ndarray
    embedding_rows: np.ndarray
    rewritten_texts: list[str]
    record_window_indices: np.ndarray
    record_option_columns: np.ndarray
    original_option_texts: list[str]
    coordinate_decimals: int = 4

    @property
    def record_count(self) -> int:
        return len(self.rewritten_texts)


def legal_window_starts(
    length: int,
    *,
    window_size: int = 120,
    stride: int = 10,
    include_short: bool = True,
) -> np.ndarray:
    """Mirror ``SlidingWindowHandDataset._build_windows`` for one package."""
    length = int(length)
    if length <= 0:
        return np.zeros(0, dtype=np.int64)
    if length < window_size:
        return np.asarray([0], dtype=np.int64) if include_short else np.zeros(0, dtype=np.int64)
    starts = list(range(0, length - window_size + 1, stride))
    tail_start = length - window_size
    if not starts or starts[-1] != tail_start:
        starts.append(tail_start)
    return np.asarray(sorted(set(int(value) for value in starts)), dtype=np.int64)


def _read_1d(handle: h5py.File, key: str) -> list[Any]:
    if key not in handle or not isinstance(handle[key], h5py.Dataset):
        return []
    values = np.asarray(handle[key][()]).reshape(-1)
    return [_decode(value) for value in values]


def _coord_states(handle: h5py.File, texts: list[str]) -> list[str]:
    states = [str(value).strip() for value in _read_1d(handle, "text_option_coord_state")]
    if len(states) != len(texts):
        return ["with_coord" if parse_coords(text) else "without_coord" for text in texts]
    return states


def _group_ids(handle: h5py.File, count: int) -> list[str]:
    values = _read_1d(handle, "text_option_group_id")
    if len(values) != count:
        return [str(index // 2) for index in range(count)]
    return [str(value) for value in values]


def _fallback_option_indices(
    with_indices: list[int],
    states: list[str],
    groups: list[str],
) -> np.ndarray:
    without_indices = [
        index for index, state in enumerate(states) if state == "without_coord"
    ]
    result = []
    for option_index in with_indices:
        same_group = [
            index for index in without_indices if groups[index] == groups[option_index]
        ]
        candidates = same_group or without_indices
        result.append(int(candidates[0]) if candidates else -1)
    return np.asarray(result, dtype=np.int16)


def _option_slots(
    text: str,
    old_coords: np.ndarray,
    *,
    tolerance: float = 2.0e-3,
) -> list[int] | None:
    occurrences = parse_coords(text)
    if not occurrences or old_coords.size == 0:
        return None
    slots: list[int] = []
    for point in np.asarray(occurrences, dtype=np.float32):
        distances = np.linalg.norm(old_coords - point[None, :], axis=1)
        slot = int(np.argmin(distances))
        if not math.isfinite(float(distances[slot])) or float(distances[slot]) > tolerance:
            return None
        slots.append(slot)
    return slots


def _rewrite_text(
    text: str,
    occurrence_slots: list[int],
    coords: np.ndarray,
    *,
    decimals: int,
) -> str:
    matches = list(COORD_RE.finditer(text))
    if len(matches) != len(occurrence_slots):
        raise ValueError("coordinate occurrence count changed during rewrite")
    pieces: list[str] = []
    cursor = 0
    for match, slot in zip(matches, occurrence_slots, strict=True):
        pieces.append(text[cursor : match.start()])
        x, y = coords[int(slot)]
        pieces.append(f"<{float(x):.{decimals}f},{float(y):.{decimals}f}>")
        cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces)


def geometry_sidecar_path(root: Path, spec: SourceSpec, h5_path: Path) -> Path:
    return root / "sources" / spec.name / "train" / f"{h5_path.stem}.npz"


def output_paths(root: Path, spec: SourceSpec, h5_path: Path) -> tuple[Path, Path]:
    directory = root / "sources" / spec.name / "train"
    return (
        directory / f"{h5_path.stem}.meta.npz",
        directory / f"{h5_path.stem}.embeddings.npy",
    )


def build_package_plan(
    spec: SourceSpec,
    h5_path: Path,
    *,
    geometry_root: Path,
    window_size: int,
    stride: int,
    coordinate_decimals: int,
) -> tuple[PackageTextPlan | None, dict[str, Any]]:
    geometry_path = geometry_sidecar_path(geometry_root, spec, h5_path)
    base_row: dict[str, Any] = {
        "dataset": spec.name,
        "split": "train",
        "package": h5_path.name,
        "package_path": str(h5_path),
        "geometry_sidecar": str(geometry_path),
    }
    if not geometry_path.is_file():
        return None, {**base_row, "status": "missing_geometry_sidecar"}

    try:
        with h5py.File(h5_path, "r") as handle:
            texts = _text_list(handle, "text_options")
            states = _coord_states(handle, texts)
            groups = _group_ids(handle, len(texts))
        if not texts:
            return None, {**base_row, "status": "no_text_options"}
        with_indices = [
            index for index, state in enumerate(states) if state == "with_coord"
        ]
        if not with_indices:
            return None, {**base_row, "status": "no_with_coord_options"}

        with np.load(geometry_path, allow_pickle=False) as geometry:
            frame_ids = np.asarray(geometry["source_frame_ids"], dtype=np.int64)
            coord_ratio = np.asarray(geometry["coord_ratio"], dtype=np.float32)
            coord_valid = np.asarray(geometry["coord_valid"], dtype=bool)
            meta = json.loads(str(np.asarray(geometry["meta_json"]).item()))
        length = int(frame_ids.shape[0])
        if coord_ratio.shape[:2] != coord_valid.shape or coord_ratio.shape[0] != length:
            raise ValueError(
                f"geometry shape mismatch: frames={frame_ids.shape} "
                f"coords={coord_ratio.shape} valid={coord_valid.shape}"
            )
        if coord_ratio.shape[1] == 0:
            # The geometry audit intentionally writes an empty, explicit
            # sidecar when no trustworthy object slot can be recovered.  No
            # coordinate-bearing text may be emitted for these packages; the
            # loader will use the paired without-coordinate H5 option.
            return None, {
                **base_row,
                "status": "no_geometry_slots",
                "length": length,
            }
        old_coords = np.asarray(meta.get("prompt_old_coords", []), dtype=np.float32).reshape(-1, 2)
        if old_coords.shape[0] != coord_ratio.shape[1]:
            # Older/partial geometry payloads can omit prompt_old_coords.  The
            # first coordinate-bearing option is the same source used by the
            # geometry builder, so reconstruct its unique slots identically.
            old_coords = unique_valid_coords(parse_coords(texts[with_indices[0]]))
        if old_coords.shape[0] != coord_ratio.shape[1]:
            raise ValueError(
                f"prompt slot mismatch: old={old_coords.shape[0]} "
                f"geometry={coord_ratio.shape[1]}"
            )

        starts = legal_window_starts(
            length,
            window_size=window_size,
            stride=stride,
            include_short=True,
        )
        option_slots = [
            _option_slots(texts[index], old_coords) for index in with_indices
        ]
        option_slot_mask = np.zeros(
            (len(with_indices), coord_ratio.shape[1]), dtype=bool
        )
        for column, slots in enumerate(option_slots):
            if slots is not None:
                option_slot_mask[column, np.unique(slots)] = True

        embedding_rows = np.full(
            (starts.shape[0], len(with_indices)), -1, dtype=np.int32
        )
        rewritten_texts: list[str] = []
        record_window_indices: list[int] = []
        record_option_columns: list[int] = []
        for window_index, start in enumerate(starts.tolist()):
            for option_column, slots in enumerate(option_slots):
                if slots is None:
                    continue
                unique_slots = np.unique(np.asarray(slots, dtype=np.int64))
                if not bool(coord_valid[int(start), unique_slots].all()):
                    continue
                rewritten = _rewrite_text(
                    texts[with_indices[option_column]],
                    slots,
                    coord_ratio[int(start)],
                    decimals=coordinate_decimals,
                )
                record_index = len(rewritten_texts)
                embedding_rows[window_index, option_column] = record_index
                rewritten_texts.append(rewritten)
                record_window_indices.append(window_index)
                record_option_columns.append(option_column)

        plan = PackageTextPlan(
            spec=spec,
            h5_path=h5_path,
            geometry_path=geometry_path,
            length=length,
            window_starts=starts,
            window_frame_ids=frame_ids[starts],
            option_indices=np.asarray(with_indices, dtype=np.int16),
            fallback_option_indices=_fallback_option_indices(
                with_indices, states, groups
            ),
            option_slot_mask=option_slot_mask,
            embedding_rows=embedding_rows,
            rewritten_texts=rewritten_texts,
            record_window_indices=np.asarray(record_window_indices, dtype=np.int32),
            record_option_columns=np.asarray(record_option_columns, dtype=np.int16),
            original_option_texts=[texts[index] for index in with_indices],
            coordinate_decimals=int(coordinate_decimals),
        )
        return plan, {
            **base_row,
            "status": "planned",
            "length": length,
            "window_count": int(starts.shape[0]),
            "with_coord_option_count": len(with_indices),
            "valid_embedding_records": plan.record_count,
            "invalid_window_options": int(embedding_rows.size - plan.record_count),
            "estimated_embedding_bytes_float32": int(
                plan.record_count * 77 * 1024 * np.dtype(np.float32).itemsize
            ),
        }
    except Exception as exc:  # noqa: BLE001 - package-level audit continues.
        return None, {
            **base_row,
            "status": "plan_error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _load_t5(model_path: Path, device: str):
    import torch
    from transformers import T5EncoderModel, T5Tokenizer, logging as hf_logging

    hf_logging.set_verbosity_error()
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    tokenizer = T5Tokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = T5EncoderModel.from_pretrained(
        str(model_path), local_files_only=True
    )
    if int(model.config.d_model) != 1024:
        raise ValueError(f"Expected T5 hidden size 1024, got {model.config.d_model}")
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    torch.set_grad_enabled(False)
    return model, tokenizer


def _encode_into(
    output: np.memmap,
    texts: list[str],
    *,
    model,
    tokenizer,
    device: str,
    batch_size: int,
    max_text_len: int,
) -> None:
    import torch

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            tokens = tokenizer.batch_encode_plus(
                chunk,
                return_tensors="pt",
                padding="max_length",
                max_length=max_text_len,
                truncation=True,
            )
            input_ids = tokens.input_ids.to(device)
            attention_mask = tokens.attention_mask.to(device)
            encoded = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state[:, :max_text_len]
            encoded = encoded * attention_mask[:, :max_text_len].unsqueeze(-1)
            encoded = encoded.detach().to(dtype=torch.float32).cpu().numpy()
            if not np.isfinite(encoded).all():
                raise RuntimeError("T5 produced a non-finite embedding")
            output[start : start + len(chunk)] = encoded
            output.flush()


def _atomic_npz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="coord-text-meta-", dir=str(path.parent)))
    try:
        temporary = temp_dir / path.name
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def write_package(
    plan: PackageTextPlan,
    *,
    output_root: Path,
    model,
    tokenizer,
    device: str,
    batch_size: int,
    max_text_len: int,
) -> dict[str, Any]:
    meta_path, embedding_path = output_paths(output_root, plan.spec, plan.h5_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix="coord-text-embedding-", dir=str(meta_path.parent))
    )
    temporary_embedding = temp_dir / embedding_path.name
    try:
        output = np.lib.format.open_memmap(
            temporary_embedding,
            mode="w+",
            dtype=np.float32,
            shape=(plan.record_count, max_text_len, 1024),
        )
        if plan.record_count:
            _encode_into(
                output,
                plan.rewritten_texts,
                model=model,
                tokenizer=tokenizer,
                device=device,
                batch_size=batch_size,
                max_text_len=max_text_len,
            )
        output.flush()
        del output
        os.replace(temporary_embedding, embedding_path)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    meta_payload = {
        "window_starts": plan.window_starts,
        "window_frame_ids": plan.window_frame_ids,
        "option_indices": plan.option_indices,
        "fallback_option_indices": plan.fallback_option_indices,
        "option_slot_mask": plan.option_slot_mask,
        "embedding_rows": plan.embedding_rows,
        "rewritten_texts": np.asarray(plan.rewritten_texts),
        "record_window_indices": plan.record_window_indices,
        "record_option_columns": plan.record_option_columns,
        "original_option_texts": np.asarray(plan.original_option_texts),
        "meta_json": json.dumps(
            {
                "schema": SCHEMA,
                "dataset": plan.spec.name,
                "split": "train",
                "source_h5": str(plan.h5_path),
                "source_h5_size": int(plan.h5_path.stat().st_size),
                "geometry_sidecar": str(plan.geometry_path),
                "geometry_sidecar_sha256": _sha256_file(plan.geometry_path),
                "embedding_file": embedding_path.name,
                "embedding_dtype": "float32",
                "embedding_shape": [plan.record_count, max_text_len, 1024],
                "coordinate_decimals": plan.coordinate_decimals,
                "window_size": 120,
                "stride": 10,
            },
            sort_keys=True,
        ),
    }
    _atomic_npz(meta_path, meta_payload)
    return {
        "meta_sidecar": str(meta_path),
        "embedding_sidecar": str(embedding_path),
        "meta_size_bytes": int(meta_path.stat().st_size),
        "embedding_size_bytes": int(embedding_path.stat().st_size),
        "valid_embedding_records": plan.record_count,
    }


def _select_pilot(paths: list[Path], count: int | None) -> list[Path]:
    if count is None or count <= 0 or len(paths) <= count:
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=np.int64)
    return [paths[int(index)] for index in np.unique(indices)]


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    result = {
        "package_count": len(rows),
        "window_count": 0,
        "valid_embedding_records": 0,
        "invalid_window_options": 0,
        "estimated_embedding_bytes_float32": 0,
        "embedding_size_bytes": 0,
        "meta_size_bytes": 0,
    }
    for row in rows:
        status = str(row.get("status", "unknown"))
        status_counts[status] = status_counts.get(status, 0) + 1
        for key in tuple(result):
            if key == "package_count":
                continue
            result[key] += int(row.get(key, 0) or 0)
    result["status_counts"] = dict(sorted(status_counts.items()))
    return result


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def collect_plans(args: argparse.Namespace) -> tuple[list[PackageTextPlan], list[dict[str, Any]]]:
    plans: list[PackageTextPlan] = []
    rows: list[dict[str, Any]] = []
    for spec in SOURCE_SPECS:
        if args.datasets and spec.name not in args.datasets:
            continue
        paths, _ = iter_packages(spec)
        paths = _select_pilot(paths, args.pilot_per_source)
        source_rows = []
        for path in paths:
            plan, row = build_package_plan(
                spec,
                path,
                geometry_root=args.geometry_root,
                window_size=args.window_size,
                stride=args.stride,
                coordinate_decimals=args.coordinate_decimals,
            )
            rows.append(row)
            source_rows.append(row)
            if plan is not None:
                plans.append(plan)
        print(f"[plan] {spec.name}: {_aggregate(source_rows)}", flush=True)
    return plans, rows


def command_audit(args: argparse.Namespace) -> int:
    _, rows = collect_plans(args)
    report = {
        "schema": SCHEMA,
        "mode": "audit",
        "geometry_root": str(args.geometry_root),
        "output_root": str(args.output_root),
        "summary": _aggregate(rows),
        "rows": rows,
    }
    _write_json(args.output_root / "reports" / "inventory.json", report)
    print(f"[audit] wrote {args.output_root / 'reports' / 'inventory.json'}", flush=True)
    return 0


def command_build(args: argparse.Namespace) -> int:
    plans, rows = collect_plans(args)
    print(f"[build] loading T5 from {args.t5_path} on {args.device}", flush=True)
    model, tokenizer = _load_t5(args.t5_path, args.device)
    row_by_key = {(row["dataset"], row["package"]): row for row in rows}
    for index, plan in enumerate(plans):
        key = (plan.spec.name, plan.h5_path.name)
        row = row_by_key[key]
        try:
            written = write_package(
                plan,
                output_root=args.output_root,
                model=model,
                tokenizer=tokenizer,
                device=args.device,
                batch_size=args.batch_size,
                max_text_len=args.max_text_len,
            )
            row.update(written)
            row["status"] = "built"
        except Exception as exc:  # noqa: BLE001 - retain package report.
            row["status"] = "build_error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        if (index + 1) % 25 == 0 or index + 1 == len(plans):
            print(
                f"[build] packages={index + 1}/{len(plans)} "
                f"records={sum(int(item.get('valid_embedding_records', 0) or 0) for item in rows if item.get('status') == 'built')}",
                flush=True,
            )
    scope = "pilot" if args.pilot_per_source else "full"
    manifest = {
        "schema": SCHEMA,
        "mode": "build",
        "scope": scope,
        "complete": not any(
            row.get("status") in {"plan_error", "build_error"} for row in rows
        ),
        "baseline_config": str(args.baseline_config),
        "baseline_config_sha256": (
            _sha256_file(args.baseline_config) if args.baseline_config.is_file() else None
        ),
        "geometry_root": str(args.geometry_root),
        "t5_path": str(args.t5_path),
        "t5_config_sha256": (
            _sha256_file(args.t5_path / "config.json")
            if (args.t5_path / "config.json").is_file()
            else None
        ),
        "max_text_len": int(args.max_text_len),
        "embedding_dtype": "float32",
        "summary": _aggregate(rows),
        "rows": rows,
    }
    _write_json(args.output_root / "manifest.json", manifest)
    _write_json(args.output_root / "reports" / "coverage.json", manifest["summary"])
    print(f"[build] wrote {args.output_root / 'manifest.json'}", flush=True)
    return 0 if manifest["complete"] else 1


def _validate_package(row: dict[str, Any], *, full_finite: bool) -> list[str]:
    errors: list[str] = []
    meta_path = Path(str(row["meta_sidecar"]))
    embedding_path = Path(str(row["embedding_sidecar"]))
    try:
        with np.load(meta_path, allow_pickle=False) as meta:
            required = {
                "window_starts",
                "window_frame_ids",
                "option_indices",
                "fallback_option_indices",
                "option_slot_mask",
                "embedding_rows",
                "rewritten_texts",
                "record_window_indices",
                "record_option_columns",
                "meta_json",
            }
            missing = sorted(required - set(meta.files))
            if missing:
                return [f"missing:{name}" for name in missing]
            starts = np.asarray(meta["window_starts"], dtype=np.int64)
            frame_ids = np.asarray(meta["window_frame_ids"], dtype=np.int64)
            options = np.asarray(meta["option_indices"], dtype=np.int64)
            fallback = np.asarray(meta["fallback_option_indices"], dtype=np.int64)
            slot_mask = np.asarray(meta["option_slot_mask"], dtype=bool)
            lookup = np.asarray(meta["embedding_rows"], dtype=np.int64)
            texts = np.asarray(meta["rewritten_texts"]).astype(str)
            record_windows = np.asarray(meta["record_window_indices"], dtype=np.int64)
            record_columns = np.asarray(meta["record_option_columns"], dtype=np.int64)
        if frame_ids.shape != starts.shape:
            errors.append("window_frame_ids_shape")
        if fallback.shape != options.shape:
            errors.append("fallback_shape")
        if lookup.shape != (starts.shape[0], options.shape[0]):
            errors.append("embedding_lookup_shape")
        if slot_mask.shape[0] != options.shape[0]:
            errors.append("slot_mask_shape")
        record_count = int(texts.shape[0])
        if record_windows.shape != (record_count,) or record_columns.shape != (record_count,):
            errors.append("record_index_shape")
        valid_lookup = lookup[lookup >= 0]
        if valid_lookup.shape[0] != record_count or not np.array_equal(
            np.sort(valid_lookup), np.arange(record_count, dtype=np.int64)
        ):
            errors.append("embedding_lookup_not_bijective")
        embeddings = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
        if embeddings.shape != (record_count, 77, 1024) or embeddings.dtype != np.float32:
            errors.append(f"embedding_shape_dtype:{embeddings.shape}:{embeddings.dtype}")
        if record_count:
            indices = np.arange(record_count) if full_finite else np.unique(
                np.asarray([0, record_count // 2, record_count - 1], dtype=np.int64)
            )
            if not np.isfinite(np.asarray(embeddings[indices])).all():
                errors.append("nonfinite_embedding")
            if any(not COORD_RE.search(text) for text in texts.tolist()):
                errors.append("rewritten_text_missing_coordinate")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}:{exc}")
    return errors


def command_validate(args: argparse.Namespace) -> int:
    root = args.root or args.output_root
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checked = 0
    errors = []
    for row in manifest.get("rows", []):
        if row.get("status") != "built":
            continue
        checked += 1
        package_errors = _validate_package(row, full_finite=args.full_finite)
        if package_errors:
            errors.append(
                {
                    "dataset": row.get("dataset"),
                    "package": row.get("package"),
                    "errors": package_errors,
                }
            )
    report = {
        "schema": SCHEMA,
        "root": str(root),
        "checked": checked,
        "error_count": len(errors),
        "errors": errors,
        "full_finite": bool(args.full_finite),
        "ok": not errors and bool(manifest.get("complete", False)),
    }
    _write_json(root / "reports" / "validation.json", report)
    print(
        f"[validate] checked={checked} errors={len(errors)} ok={report['ok']}",
        flush=True,
    )
    return 0 if report["ok"] else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-root", type=Path, default=DEFAULT_GEOMETRY_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--baseline-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--t5-path", type=Path, default=DEFAULT_T5_PATH)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-text-len", type=int, default=77)
    parser.add_argument("--window-size", type=int, default=120)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--coordinate-decimals", type=int, default=4)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[spec.name for spec in SOURCE_SPECS],
        default=None,
    )
    parser.add_argument("--pilot-per-source", type=int, default=None)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("audit").set_defaults(function=command_audit)
    subparsers.add_parser("build").set_defaults(function=command_build)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--root", type=Path, default=None)
    validate.add_argument("--full-finite", action="store_true")
    validate.set_defaults(function=command_validate)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if getattr(args, "root", None) is not None:
        args.output_root = args.root
    for name in ("geometry_root", "output_root", "baseline_config", "t5_path"):
        setattr(args, name, Path(getattr(args, name)).expanduser())
    if args.batch_size < 1 or args.max_text_len != 77:
        raise ValueError("batch_size must be positive and max_text_len must remain 77")
    if args.window_size != 120 or args.stride != 10:
        raise ValueError("This sidecar version is bound to window_size=120, stride=10")
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
