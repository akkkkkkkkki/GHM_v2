#!/usr/bin/env python3
"""Attach resumable T5-3B embeddings to Xperience action main H5 packages."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-body/public/qiuyang/xperience"
)
DEFAULT_MODEL_PATH = (
    REPO_ROOT
    / "checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
MODEL_ID = "t5-3b"
MAX_TEXT_LEN = 77
TEXT_DIM = 1024
METADATA_ATTR = "text_embed_metadata"


@dataclass(frozen=True)
class Target:
    seq_idx: int
    split: str
    join_key: str
    path: Path
    text: str
    text_sha256: str


def decode_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def read_manifest(
    path: Path,
    output_root: Path,
    *,
    split: str,
    num_shards: int,
    shard_id: int,
    limit: int | None,
) -> list[tuple[int, str, str, Path]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            seq_idx = int(row["seq_idx"])
            row_split = str(row["split"])
            if split != "all" and row_split != split:
                continue
            if seq_idx % num_shards != shard_id:
                continue
            records.append(
                (
                    seq_idx,
                    row_split,
                    str(row["join_key"]),
                    output_root / str(row["output_relpath"]),
                )
            )
    records.sort()
    return records if limit is None else records[:limit]


def read_target(record: tuple[int, str, str, Path]) -> Target:
    seq_idx, split, join_key, path = record
    if not path.is_file():
        raise FileNotFoundError(f"Main H5 missing: {path}")
    with h5py.File(path, "r") as h5_file:
        if str(h5_file.attrs.get("status", "")) != "complete":
            raise RuntimeError(f"Main H5 is incomplete: {path}")
        if str(h5_file.attrs.get("dataset_id", "")) != "xperience":
            raise RuntimeError(f"Not an Xperience main H5: {path}")
        if str(h5_file.attrs.get("join_key", "")) != join_key:
            raise RuntimeError(f"join_key mismatch: {path}")
        if "text_options" not in h5_file or h5_file["text_options"].shape != (1,):
            raise RuntimeError(f"Expected one text option: {path}")
        text = decode_text(h5_file["text_options"][0]).strip()
        if not text:
            raise RuntimeError(f"Empty text option: {path}")
    return Target(
        seq_idx=seq_idx,
        split=split,
        join_key=join_key,
        path=path,
        text=text,
        text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def embedding_complete(target: Target, *, model_path: Path) -> tuple[bool, str]:
    try:
        with h5py.File(target.path, "r") as h5_file:
            if bool(h5_file.attrs.get("text_embeds_pending", True)):
                return False, "pending attribute is true"
            if "text_embeds" not in h5_file:
                return False, "missing text_embeds"
            dataset = h5_file["text_embeds"]
            if dataset.shape != (1, MAX_TEXT_LEN, TEXT_DIM):
                return False, f"wrong shape {dataset.shape}"
            if dataset.dtype != np.float32:
                return False, f"wrong dtype {dataset.dtype}"
            metadata = json.loads(str(h5_file.attrs.get(METADATA_ATTR, "{}")))
            expected = {
                "text_sha256": target.text_sha256,
                "model_id": MODEL_ID,
                "model_path": str(model_path.resolve()),
                "max_text_len": MAX_TEXT_LEN,
            }
            for key, value in expected.items():
                if str(metadata.get(key)) != str(value):
                    return False, f"metadata mismatch {key}"
    except Exception as exc:
        return False, f"unreadable: {exc}"
    return True, "complete"


def load_t5(model_path: Path, device: str):
    from transformers import T5EncoderModel, T5Tokenizer

    model_source = str(model_path.resolve())
    tokenizer = T5Tokenizer.from_pretrained(model_source, local_files_only=True)
    model = T5EncoderModel.from_pretrained(model_source, local_files_only=True)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model, tokenizer


@torch.no_grad()
def encode_batch(
    texts: list[str],
    *,
    model,
    tokenizer,
    device: str,
) -> np.ndarray:
    encoded = tokenizer.batch_encode_plus(
        texts,
        return_tensors="pt",
        padding="max_length",
        max_length=MAX_TEXT_LEN,
        truncation=True,
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    output = model(input_ids=input_ids, attention_mask=attention_mask)
    embeddings = output.last_hidden_state[:, :MAX_TEXT_LEN]
    embeddings = embeddings * attention_mask[:, :MAX_TEXT_LEN].unsqueeze(-1)
    result = embeddings.detach().cpu().to(dtype=torch.float32).numpy()
    if result.shape != (len(texts), MAX_TEXT_LEN, TEXT_DIM):
        raise RuntimeError(f"Unexpected T5 output shape: {result.shape}")
    if not np.isfinite(result).all():
        raise RuntimeError("T5 output contains non-finite values")
    return result


def write_embedding(target: Target, embedding: np.ndarray, *, model_path: Path) -> None:
    if embedding.shape != (MAX_TEXT_LEN, TEXT_DIM) or embedding.dtype != np.float32:
        raise ValueError(f"Invalid embedding {embedding.shape}/{embedding.dtype}")
    metadata = {
        "dtype": "float32",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_text_len": MAX_TEXT_LEN,
        "model_id": MODEL_ID,
        "model_path": str(model_path.resolve()),
        "source_kind": "xperience_action_description",
        "text_sha256": target.text_sha256,
    }
    with h5py.File(target.path, "r+") as h5_file:
        h5_file.attrs["text_embeds_pending"] = True
        if "text_embeds" in h5_file:
            del h5_file["text_embeds"]
        h5_file.create_dataset(
            "text_embeds",
            data=embedding[None],
            dtype=np.float32,
            compression="gzip",
            compression_opts=4,
            shuffle=True,
            chunks=(1, MAX_TEXT_LEN, TEXT_DIM),
        )
        h5_file.attrs[METADATA_ATTR] = json.dumps(metadata, sort_keys=True)
        h5_file.attrs["text_embed_source"] = "xperience_action_description"
        h5_file.attrs["text_embeds_pending"] = False
        h5_file.flush()


def chunks(values: list[Target], size: int) -> Iterable[list[Target]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0,--num-shards)")
    if args.batch_size <= 0 or args.progress_every <= 0:
        parser.error("--batch-size and --progress-every must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    args.output_root = args.output_root.expanduser().resolve()
    args.model_path = args.model_path.expanduser().resolve()
    args.manifest = (
        args.manifest.expanduser().resolve()
        if args.manifest is not None
        else args.output_root / "manifests/xperience_actions.jsonl"
    )
    return args


def main() -> int:
    args = parse_args()
    if not args.model_path.is_dir():
        raise FileNotFoundError(f"Local T5 snapshot missing: {args.model_path}")
    records = read_manifest(
        args.manifest,
        args.output_root,
        split=args.split,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        limit=args.limit,
    )
    targets: list[Target] = []
    missing_main = 0
    for record in records:
        try:
            target = read_target(record)
        except FileNotFoundError:
            missing_main += 1
            continue
        targets.append(target)
    pending = []
    resumed = 0
    for target in targets:
        complete, reason = embedding_complete(target, model_path=args.model_path)
        if complete and not args.overwrite:
            resumed += 1
        else:
            if target.path.exists() and not args.overwrite and reason != "pending attribute is true":
                print(f"[resume] rebuild {target.path.name}: {reason}", flush=True)
            pending.append(target)
    print(
        f"selected={len(records)} existing_main={len(targets)} missing_main={missing_main} "
        f"pending={len(pending)} resumed={resumed} shard={args.shard_id}/{args.num_shards}",
        flush=True,
    )
    if not args.apply:
        for target in pending[:5]:
            print(f"[pending] {target.path.name}: {target.text[:100]}", flush=True)
        print("DRY_RUN complete; T5 was not loaded and H5 files were not modified.")
        return 0
    if missing_main:
        raise RuntimeError(
            f"Refusing partial text pass: {missing_main} selected main H5 files are missing"
        )
    if not pending:
        return 0

    model, tokenizer = load_t5(args.model_path, args.device)
    started = time.perf_counter()
    written = 0
    failures = []
    for batch in chunks(pending, args.batch_size):
        try:
            embeddings = encode_batch(
                [target.text for target in batch],
                model=model,
                tokenizer=tokenizer,
                device=args.device,
            )
        except Exception as exc:
            if args.fail_fast:
                raise
            failures.extend(
                {"seq_idx": target.seq_idx, "path": str(target.path), "error": repr(exc)}
                for target in batch
            )
            continue
        for target, embedding in zip(batch, embeddings, strict=True):
            try:
                write_embedding(target, embedding, model_path=args.model_path)
                complete, reason = embedding_complete(target, model_path=args.model_path)
                if not complete:
                    raise RuntimeError(reason)
            except Exception as exc:
                failures.append(
                    {"seq_idx": target.seq_idx, "path": str(target.path), "error": repr(exc)}
                )
                if args.fail_fast:
                    raise
            else:
                written += 1
        if written == len(batch) or written % args.progress_every < len(batch):
            print(
                f"[text {written}/{len(pending)}] failures={len(failures)} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    result = {
        "selected": len(records),
        "existing_main": len(targets),
        "missing_main": missing_main,
        "pending": len(pending),
        "resumed": resumed,
        "written": written,
        "failures": failures,
        "elapsed_seconds": time.perf_counter() - started,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "split": args.split,
    }
    atomic_json(
        args.output_root
        / "manifests"
        / (
            f"text_result.{args.split}.shard_{args.shard_id:03d}_of_"
            f"{args.num_shards:03d}.json"
        ),
        result,
    )
    print(json.dumps({**result, "failures": len(failures)}, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
