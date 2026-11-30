#!/usr/bin/env python3
"""Recompute cached T5 text_embeds in HDF5 packages from current prompt text."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch


DEFAULT_INPUT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego/arctic/train"
)
DEFAULT_T5_PATH = Path(
    "/inspire/hdd/project/robot-dna/ky26130/gen_hand/checkpoint/"
    "models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
)
DEFAULT_CACHE_DIR = Path(
    "/inspire/hdd/project/robot-dna/ky26130/gen_hand/checkpoint"
)
TEXT_EMBED_METADATA_ATTR = "text_embed_metadata"


@dataclass
class FileReport:
    path: Path
    status: str
    meta: dict[str, Any] = field(default_factory=dict)
    text_count: int = 0
    old_shape: tuple[int, ...] | None = None
    new_shape: tuple[int, ...] | None = None
    example_text: str = ""
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute HDF5 text_embeds from current text_options/caption. "
            "By default this is a dry-run and only targets ARCTIC p2 ego files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"HDF5 file or directory (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="overwrite/create text_embeds; without this flag only reports targets",
    )
    parser.add_argument(
        "--no-target-filter",
        action="store_true",
        help="recompute any H5 with text instead of only ARCTIC p2 ego files",
    )
    parser.add_argument(
        "--stale-only",
        action="store_true",
        help="only process files whose text_embeds_stale attribute is true",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_T5_PATH,
        help=f"local T5 snapshot path (default: {DEFAULT_T5_PATH})",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="t5-3b",
        help="fallback HF model id if --model-path is unavailable (default: t5-3b)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"Hugging Face cache dir (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow transformers to download model files if local files are missing",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="encoding device (default: cuda if available else cpu)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="number of text prompts to encode per batch (default: 8)",
    )
    parser.add_argument(
        "--max-text-len",
        type=int,
        default=77,
        help="T5 max token length (default: 77)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="process at most N files",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="print progress every N files (default: 25)",
    )
    parser.add_argument(
        "--show-skipped",
        action="store_true",
        help="also print skipped files",
    )
    return parser.parse_args()


def discover_files(input_path: Path) -> list[Path]:
    input_path = input_path.expanduser()
    if input_path.is_file():
        if input_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise SystemExit(f"Input file is not .h5/.hdf5: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise SystemExit(f"Input path does not exist: {input_path}")
    return sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}
    )


def decode_text(value: Any) -> Any:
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
        return decode_text(value.tolist())
    if isinstance(value, (list, tuple)):
        return [decode_text(item) for item in value]
    return value


def normalize_bool(value: Any) -> bool | None:
    value = decode_text(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    return None


def normalize_int(value: Any) -> int | None:
    value = decode_text(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def read_meta(h5_file: h5py.File) -> dict[str, Any]:
    meta_sources = []
    if "meta" in h5_file and isinstance(h5_file["meta"], h5py.Group):
        meta_sources.append(h5_file["meta"].attrs)
    meta_sources.append(h5_file.attrs)

    meta: dict[str, Any] = {}
    for key in ("dataset_id", "setup", "is_ego", "view_idx", "seq_id", "subject", "sequence_name"):
        for attrs in meta_sources:
            if key in attrs:
                meta[key] = decode_text(attrs[key])
                break
    return meta


def is_arctic_p2_ego(meta: dict[str, Any]) -> bool:
    dataset_id = str(meta.get("dataset_id", "")).strip().lower()
    setup = str(meta.get("setup", "")).strip().lower()
    is_ego = normalize_bool(meta.get("is_ego"))
    view_idx = normalize_int(meta.get("view_idx"))
    return dataset_id == "arctic" and setup == "p2" and (is_ego is True or view_idx == 0)


def normalize_text_options(value: Any) -> list[str]:
    value = decode_text(value)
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
        keys = [key for key in value.keys() if not str(key).startswith("_")]
        return [
            str(decode_text(value[key])).strip()
            for key in sorted(keys, key=lambda item: (0, int(item)) if str(item).isdigit() else (1, str(item)))
            if str(decode_text(value[key])).strip()
        ]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()] if str(value).strip() else []


def read_texts(h5_file: h5py.File) -> list[str]:
    if "text_options" in h5_file and isinstance(h5_file["text_options"], h5py.Dataset):
        texts = normalize_text_options(h5_file["text_options"][()])
        if texts:
            return texts
    if "text_options" in h5_file.attrs:
        texts = normalize_text_options(h5_file.attrs["text_options"])
        if texts:
            return texts
    caption = decode_text(h5_file.attrs.get("caption", ""))
    return [caption.strip()] if isinstance(caption, str) and caption.strip() else []


def load_t5(args: argparse.Namespace):
    try:
        from transformers import T5EncoderModel, T5Tokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is not installed in this environment") from exc

    load_kwargs: dict[str, Any] = {}
    if args.cache_dir:
        load_kwargs["cache_dir"] = str(args.cache_dir)

    candidates: list[tuple[str, str, bool]] = []
    model_path = args.model_path.expanduser()
    if model_path.exists():
        candidates.append((str(model_path), "local path", True))
    candidates.append((args.model_id, "model id", not args.allow_remote))

    last_error: Exception | None = None
    for source, label, local_files_only in candidates:
        try:
            tokenizer = T5Tokenizer.from_pretrained(
                source,
                local_files_only=local_files_only,
                **load_kwargs,
            )
            model = T5EncoderModel.from_pretrained(
                source,
                local_files_only=local_files_only,
                **load_kwargs,
            )
            model.eval().to(args.device)
            for param in model.parameters():
                param.requires_grad = False
            print(f"Loaded T5 from {label}: {source}")
            return model, tokenizer
        except Exception as exc:  # noqa: BLE001 - try configured fallback.
            last_error = exc
            print(f"Failed to load T5 from {label} {source}: {exc}")

    raise RuntimeError(f"Could not load T5. Last error: {last_error}")


@torch.no_grad()
def encode_texts(
    texts: list[str],
    *,
    model,
    tokenizer,
    device: str,
    batch_size: int,
    max_text_len: int,
) -> np.ndarray:
    batches: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        encoded = tokenizer.batch_encode_plus(
            chunk,
            return_tensors="pt",
            padding="max_length",
            max_length=max_text_len,
            truncation=True,
        )
        input_ids = encoded.input_ids.to(device)
        attn_mask = encoded.attention_mask.to(device)
        output = model(input_ids=input_ids, attention_mask=attn_mask)
        text_embed = output.last_hidden_state[:, :max_text_len].detach()
        text_embed = text_embed * attn_mask[:, :max_text_len].unsqueeze(-1)
        batches.append(text_embed.cpu().to(dtype=torch.float32))
    return torch.cat(batches, dim=0).numpy()


def write_text_embeds(
    h5_file: h5py.File,
    embeds: np.ndarray,
    *,
    texts: list[str],
    args: argparse.Namespace,
) -> None:
    if "text_embeds" in h5_file:
        dataset = h5_file["text_embeds"]
        if isinstance(dataset, h5py.Dataset) and dataset.shape == embeds.shape and dataset.dtype == embeds.dtype:
            dataset[...] = embeds
        else:
            del h5_file["text_embeds"]
            h5_file.create_dataset(
                "text_embeds",
                data=embeds,
                compression="gzip",
                chunks=(1, embeds.shape[1], embeds.shape[2]),
            )
    else:
        h5_file.create_dataset(
            "text_embeds",
            data=embeds,
            compression="gzip",
            chunks=(1, embeds.shape[1], embeds.shape[2]),
        )

    h5_file.attrs[TEXT_EMBED_METADATA_ATTR] = json.dumps(
        {
            "dtype": str(embeds.dtype),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "max_text_len": int(args.max_text_len),
            "source_kind": "recomputed_from_h5_text_options",
            "source_texts": texts,
            "text_model": args.model_id,
            "model_path": str(args.model_path),
        },
        ensure_ascii=True,
    )
    h5_file.attrs["text_embed_source"] = "recomputed_from_h5_text_options"
    if "text_embeds_stale" in h5_file.attrs:
        del h5_file.attrs["text_embeds_stale"]


def process_file(path: Path, args: argparse.Namespace, model=None, tokenizer=None) -> FileReport:
    report = FileReport(path=path, status="skipped")
    mode = "r+" if args.write else "r"
    try:
        with h5py.File(path, mode) as h5_file:
            report.meta = read_meta(h5_file)
            if args.stale_only and not bool(h5_file.attrs.get("text_embeds_stale", False)):
                return report
            if not args.no_target_filter and not is_arctic_p2_ego(report.meta):
                return report

            texts = read_texts(h5_file)
            report.text_count = len(texts)
            report.example_text = texts[0] if texts else ""
            if "text_embeds" in h5_file and isinstance(h5_file["text_embeds"], h5py.Dataset):
                report.old_shape = tuple(int(dim) for dim in h5_file["text_embeds"].shape)
            if not texts:
                report.status = "no_text"
                return report

            report.new_shape = (len(texts), args.max_text_len, 1024)
            report.status = "target"
            if args.write:
                embeds = encode_texts(
                    texts,
                    model=model,
                    tokenizer=tokenizer,
                    device=args.device,
                    batch_size=args.batch_size,
                    max_text_len=args.max_text_len,
                )
                report.new_shape = tuple(int(dim) for dim in embeds.shape)
                write_text_embeds(h5_file, embeds, texts=texts, args=args)
                report.status = "written"
    except Exception as exc:  # noqa: BLE001 - keep batch runs going.
        report.status = "error"
        report.error = f"{type(exc).__name__}: {exc}"
    return report


def shorten(text: str, max_len: int = 180) -> str:
    text = " ".join(text.split())
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def print_report(report: FileReport, args: argparse.Namespace) -> None:
    prefix = "WRITE" if args.write else "DRY-RUN"
    if report.status == "skipped":
        if args.show_skipped:
            print(f"[{prefix}] SKIP {report.path}")
        return

    print(f"[{prefix}] {report.status.upper()} {report.path}")
    print(
        "  meta "
        f"dataset_id={report.meta.get('dataset_id')!r} "
        f"setup={report.meta.get('setup')!r} "
        f"is_ego={report.meta.get('is_ego')!r} "
        f"view_idx={report.meta.get('view_idx')!r} "
        f"seq_id={report.meta.get('seq_id')!r}"
    )
    print(
        f"  texts={report.text_count} old_text_embeds_shape={report.old_shape} "
        f"new_text_embeds_shape={report.new_shape}"
    )
    if report.example_text:
        print(f"  text[0]: {shorten(report.example_text)}")
    if report.error:
        print(f"  ERROR {report.error}")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.max_text_len <= 0:
        raise SystemExit("--max-text-len must be positive")

    files = discover_files(args.input)
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        print(f"No HDF5 files found under {args.input}", file=sys.stderr)
        return 1

    print(f"Mode: {'WRITE' if args.write else 'DRY-RUN'}")
    print(f"Input files: {len(files)}")
    print(f"Target filter: {'disabled' if args.no_target_filter else 'ARCTIC p2 ego only'}")
    if args.write:
        print(f"Device: {args.device}")
    print()

    model = tokenizer = None
    if args.write:
        model, tokenizer = load_t5(args)
        print()

    reports: list[FileReport] = []
    for idx, path in enumerate(files, start=1):
        report = process_file(path, args, model=model, tokenizer=tokenizer)
        reports.append(report)
        print_report(report, args)
        if args.progress_every > 0 and idx % args.progress_every == 0:
            print(f"Progress: {idx}/{len(files)}")

    targets = [report for report in reports if report.status in {"target", "written"}]
    written = [report for report in reports if report.status == "written"]
    no_text = [report for report in reports if report.status == "no_text"]
    errors = [report for report in reports if report.status == "error"]

    print()
    print("Summary")
    print(f"  files_scanned={len(reports)}")
    print(f"  target_files={len(targets)}")
    print(f"  written_files={len(written)}")
    print(f"  no_text_files={len(no_text)}")
    print(f"  error_files={len(errors)}")
    if not args.write:
        print()
        print("Dry-run only. Re-run with --write to recompute and overwrite text_embeds.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
