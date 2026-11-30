#!/usr/bin/env python3
"""Encode HoloAssist Fine captions once and attach T5 embeddings to base H5 files.

The final HoloAssist manifests contain many repeated captions.  This script
therefore encodes each unique caption once, stores a resumable NumPy cache, and
then writes the matching ``(1, 77, 1024)`` array into every base package.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_DIR = ROOT / ".cache/holoassist/manifests"
DEFAULT_H5_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6/holoassist"
)
DEFAULT_MODEL_PATH = Path(
    "/inspire/hdd/project/robot-dna/ky26130/gen_hand/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
DEFAULT_CACHE_ROOT = ROOT / ".cache/holoassist/t5"
TEXT_EMBED_SOURCE = "recomputed_from_h5_text_options"


_WORKER_EMBEDS: np.ndarray | None = None
_WORKER_TEXT_TO_INDEX: dict[str, int] = {}
_WORKER_CONFIG: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--h5-root", type=Path, default=DEFAULT_H5_ROOT)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--model-id", default="t5-3b")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-text-len", type=int, default=77)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="write/check at most N H5 files")
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--write", action="store_true", help="build the cache and modify H5 files")
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def text_digest(texts: list[str]) -> str:
    payload = json.dumps(texts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_jobs(
    manifest_dir: Path,
    h5_root: Path,
    splits: Iterable[str],
) -> list[tuple[str, str, str]]:
    jobs: list[tuple[str, str, str]] = []
    seen_paths: set[str] = set()
    for split in splits:
        manifest_path = manifest_dir / f"{split}.json"
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        records = manifest.get("records")
        if not isinstance(records, list):
            raise ValueError(f"{manifest_path}: missing records list")
        if str(manifest.get("split")) != split:
            raise ValueError(f"{manifest_path}: split mismatch")
        for record in records:
            caption = str(record.get("caption", "")).strip()
            if not caption:
                raise ValueError(f"{manifest_path}: empty caption for {record.get('join_key')}")
            seq_idx = int(record["seq_idx"])
            path = str((h5_root / split / f"seq_{seq_idx}.h5").resolve())
            if path in seen_paths:
                raise ValueError(f"Duplicate target path: {path}")
            seen_paths.add(path)
            jobs.append((path, caption, str(record["join_key"])))
    return jobs


def cache_paths(cache_root: Path, model_id: str, max_text_len: int) -> tuple[Path, Path]:
    safe_model = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model_id)
    stem = f"{safe_model}_len{max_text_len}_float32"
    return cache_root / f"{stem}.npy", cache_root / f"{stem}.json"


def cache_is_valid(
    array_path: Path,
    metadata_path: Path,
    *,
    texts: list[str],
    model_id: str,
    model_path: Path,
    max_text_len: int,
) -> bool:
    if not array_path.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        array = np.load(array_path, mmap_mode="r")
    except Exception:
        return False
    expected_shape = (len(texts), max_text_len, 1024)
    return bool(
        tuple(array.shape) == expected_shape
        and array.dtype == np.float32
        and metadata.get("complete") is True
        and metadata.get("model_id") == model_id
        and metadata.get("model_path") == str(model_path)
        and int(metadata.get("max_text_len", -1)) == max_text_len
        and metadata.get("text_sha256") == text_digest(texts)
        and metadata.get("texts") == texts
    )


def build_cache(
    array_path: Path,
    metadata_path: Path,
    *,
    texts: list[str],
    model_id: str,
    model_path: Path,
    device: str,
    batch_size: int,
    max_text_len: int,
) -> None:
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    if not model_path.is_dir():
        raise FileNotFoundError(model_path)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = array_path.with_name(f".{array_path.name}.tmp-{os.getpid()}")
    if temporary.exists():
        temporary.unlink()

    print(f"Loading {model_id} from {model_path}", flush=True)
    tokenizer = T5Tokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = T5EncoderModel.from_pretrained(str(model_path), local_files_only=True)
    if int(model.config.d_model) != 1024:
        raise ValueError(f"Expected T5 hidden size 1024, got {model.config.d_model}")
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False

    output = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(len(texts), max_text_len, 1024),
    )
    try:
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
                output[start : start + len(chunk)] = (
                    encoded.detach().to(dtype=torch.float32).cpu().numpy()
                )
                output.flush()
                print(
                    f"Encoded unique captions: {start + len(chunk)}/{len(texts)}",
                    flush=True,
                )
        del output
        os.replace(temporary, array_path)
        atomic_json(
            metadata_path,
            {
                "complete": True,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "dtype": "float32",
                "shape": [len(texts), max_text_len, 1024],
                "model_id": model_id,
                "model_path": str(model_path),
                "max_text_len": max_text_len,
                "text_sha256": text_digest(texts),
                "texts": texts,
            },
        )
    finally:
        if temporary.exists():
            temporary.unlink()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def decode_strings(value: Any) -> list[str]:
    array = np.asarray(value).reshape(-1)
    return [
        bytes(item).decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item)
        for item in array
    ]


def valid_existing_embed(handle: h5py.File, caption: str, max_text_len: int) -> bool:
    if "text_embeds" not in handle:
        return False
    dataset = handle["text_embeds"]
    if not isinstance(dataset, h5py.Dataset):
        return False
    if dataset.shape != (1, max_text_len, 1024) or dataset.dtype != np.float32:
        return False
    if str(handle.attrs.get("text_embed_source", "")) != TEXT_EMBED_SOURCE:
        return False
    try:
        metadata = json.loads(str(handle.attrs["text_embed_metadata"]))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return bool(
        metadata.get("source_kind") == TEXT_EMBED_SOURCE
        and metadata.get("source_texts") == [caption]
        and metadata.get("dtype") == "float32"
        and int(metadata.get("max_text_len", -1)) == max_text_len
        and metadata.get("text_model") == _WORKER_CONFIG["model_id"]
        and metadata.get("model_path") == _WORKER_CONFIG["model_path"]
    )


def init_writer(
    array_path: str,
    texts: list[str],
    config: dict[str, Any],
) -> None:
    global _WORKER_EMBEDS, _WORKER_TEXT_TO_INDEX, _WORKER_CONFIG
    _WORKER_EMBEDS = np.load(array_path, mmap_mode="r")
    _WORKER_TEXT_TO_INDEX = {text: index for index, text in enumerate(texts)}
    _WORKER_CONFIG = config


def write_job(job: tuple[str, str, str]) -> tuple[str, str, str]:
    path_text, caption, join_key = job
    path = Path(path_text)
    try:
        if _WORKER_EMBEDS is None:
            raise RuntimeError("Writer embedding cache is not initialized")
        index = _WORKER_TEXT_TO_INDEX[caption]
        with h5py.File(path, "r+") as handle:
            if str(handle.attrs.get("dataset_id", "")) != "holoassist":
                raise ValueError("dataset_id is not holoassist")
            if str(handle.attrs.get("join_key", "")) != join_key:
                raise ValueError("join_key differs from manifest")
            if not bool(handle.attrs.get("complete", False)):
                raise ValueError("base package is incomplete")
            if decode_strings(handle["text_options"][()]) != [caption]:
                raise ValueError("text_options differs from manifest caption")
            if decode_strings(handle["text_option_coord_state"][()]) != ["without_coord"]:
                raise ValueError("unexpected text_option_coord_state")
            if np.asarray(handle["text_option_group_id"][()]).reshape(-1).tolist() != [0]:
                raise ValueError("unexpected text_option_group_id")
            if valid_existing_embed(handle, caption, _WORKER_CONFIG["max_text_len"]):
                return "skipped", path_text, ""

            for name in list(handle.keys()):
                if name.startswith("__text_embeds_tmp_"):
                    del handle[name]
            temporary_name = f"__text_embeds_tmp_{os.getpid()}"
            row = np.asarray(_WORKER_EMBEDS[index], dtype=np.float32)[None]
            handle.create_dataset(
                temporary_name,
                data=row,
                dtype=np.float32,
                compression="gzip",
                compression_opts=4,
                shuffle=True,
                chunks=(1, _WORKER_CONFIG["max_text_len"], 1024),
            )
            handle.flush()
            if "text_embeds" in handle:
                del handle["text_embeds"]
            handle.move(temporary_name, "text_embeds")
            handle.attrs["text_embed_metadata"] = json.dumps(
                {
                    "dtype": "float32",
                    "generated_at": _WORKER_CONFIG["generated_at"],
                    "max_text_len": _WORKER_CONFIG["max_text_len"],
                    "source_kind": TEXT_EMBED_SOURCE,
                    "source_texts": [caption],
                    "text_model": _WORKER_CONFIG["model_id"],
                    "model_path": _WORKER_CONFIG["model_path"],
                },
                ensure_ascii=True,
            )
            handle.attrs["text_embed_source"] = TEXT_EMBED_SOURCE
            if "text_embeds_stale" in handle.attrs:
                del handle.attrs["text_embeds_stale"]
            handle.flush()
        return "written", path_text, ""
    except Exception as exc:  # noqa: BLE001 - report all files instead of stopping early.
        return "error", path_text, f"{type(exc).__name__}: {exc}"


def inspect_job(job: tuple[str, str, str]) -> tuple[str, str, str]:
    path_text, caption, join_key = job
    path = Path(path_text)
    try:
        with h5py.File(path, "r") as handle:
            if str(handle.attrs.get("dataset_id", "")) != "holoassist":
                raise ValueError("dataset_id is not holoassist")
            if str(handle.attrs.get("join_key", "")) != join_key:
                raise ValueError("join_key differs from manifest")
            if decode_strings(handle["text_options"][()]) != [caption]:
                raise ValueError("text_options differs from manifest caption")
        return "checked", path_text, ""
    except Exception as exc:  # noqa: BLE001
        return "error", path_text, f"{type(exc).__name__}: {exc}"


def report_results(results, total: int, progress_every: int) -> dict[str, int]:
    counts: dict[str, int] = {"checked": 0, "written": 0, "skipped": 0, "error": 0}
    errors: list[tuple[str, str]] = []
    for index, (status, path, error) in enumerate(results, start=1):
        counts[status] = counts.get(status, 0) + 1
        if status == "error" and len(errors) < 20:
            errors.append((path, error))
        if progress_every > 0 and (index % progress_every == 0 or index == total):
            print(f"Progress {index}/{total}: {counts}", flush=True)
    for path, error in errors:
        print(f"ERROR {path}: {error}", file=sys.stderr, flush=True)
    print(f"Summary: {counts}", flush=True)
    return counts


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.workers <= 0 or args.max_text_len <= 0:
        raise SystemExit("batch size, workers, and max text length must be positive")
    jobs = load_jobs(args.manifest_dir, args.h5_root, args.splits)
    texts = sorted({caption for _, caption, _ in jobs})
    print(
        f"Manifest clips={len(jobs)} unique_captions={len(texts)} splits={args.splits}",
        flush=True,
    )
    selected_jobs = jobs[: args.limit] if args.limit is not None else jobs
    if not selected_jobs:
        raise SystemExit("No H5 jobs selected")

    if not args.write:
        results = map(inspect_job, selected_jobs)
        counts = report_results(results, len(selected_jobs), args.progress_every)
        print("Dry-run only; pass --write to create text_embeds.", flush=True)
        return 1 if counts["error"] else 0

    array_path, metadata_path = cache_paths(args.cache_root, args.model_id, args.max_text_len)
    if args.rebuild_cache or not cache_is_valid(
        array_path,
        metadata_path,
        texts=texts,
        model_id=args.model_id,
        model_path=args.model_path,
        max_text_len=args.max_text_len,
    ):
        build_cache(
            array_path,
            metadata_path,
            texts=texts,
            model_id=args.model_id,
            model_path=args.model_path,
            device=args.device,
            batch_size=args.batch_size,
            max_text_len=args.max_text_len,
        )
    else:
        print(f"Reusing complete unique-caption cache: {array_path}", flush=True)

    config = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_text_len": args.max_text_len,
        "model_id": args.model_id,
        "model_path": str(args.model_path),
    }
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_writer,
        initargs=(str(array_path), texts, config),
    ) as executor:
        results = executor.map(write_job, selected_jobs, chunksize=16)
        counts = report_results(results, len(selected_jobs), args.progress_every)
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
