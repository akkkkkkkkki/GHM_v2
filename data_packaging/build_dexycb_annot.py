#!/usr/bin/env python3
"""Annotate DexYCB action text from exported image sequences.

Expected inputs by default:
    annot_frames_info/<split>/dexycb.json
    /inspire/dataset/dexycb/v1/dexycb/<seq_id>/color_*.jpg

Output by default:
    annot_frames_info/<split>/dexycb_text_<model>.jsonl
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]
DEXYCB_IMAGE_ROOT = Path("/inspire/dataset/dexycb/v1/dexycb")

# YCB object ID to descriptive name mapping
YCB_OBJECT_DESCRIPTIONS = {
    "002_master_chef_can": "red metal food can",
    "003_cracker_box": "yellow snack box",
    "004_sugar_box": "white sugar box",
    "005_tomato_soup_can": "red tomato soup can",
    "006_mustard_bottle": "yellow mustard bottle",
    "007_tuna_fish_can": "silver tuna fish can",
    "008_pudding_box": "brown pudding box",
    "009_gelatin_box": "orange gelatin box",
    "010_potted_meat_can": "tan potted meat can",
    "011_banana": "yellow banana",
    "019_pitcher_base": "pitcher base",
    "021_bleach_cleanser": "white bleach cleanser bottle",
    "024_bowl": "white bowl",
    "025_mug": "red mug",
    "035_power_drill": "black power drill",
    "036_wood_block": "brown wooden block",
    "037_scissors": "silver scissors",
    "040_large_marker": "large black marker",
    "052_extra_large_clamp": "black clamp",
    "061_foam_brick": "white foam brick",
}


DEXYCB_SYSTEM_PROMPT = """
# Role
You are an expert annotator for egocentric hand-object interaction videos.
You will receive 8 frames sampled from a DexYCB clip showing a grasp-and-lift action and the object being manipulated.

# Task
Describe what is happening in the image sequence and write one concise English sentence describing the action.

# Rules
1. Use the full temporal sequence.
2. Focus on the physical action。
3. Use anatomical hand names: "left hand" or "right hand". If the colored boxes are visible, green indicates left hand and blue indicates right hand.
4. Use the descriptive object name provided, not the raw object ID. 
5. Placeholder: use this exact pattern: "the [candidate object name]<x,y>"
    Put placeholder <x,y> immediately after the candidate object name, not after the whole description.
    Do not put any descriptive words after <x,y>. Do not output real coordinates.
6. Vary your sentence structure across different clips. 
7. Avoid vague intent words. Describe the physical motion: reaching, grasping, picking up, lifting.
8. Output only the final sentence, with no markdown, no bullet list, and no reasoning.
""".strip()


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _safe_model_name(model: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", model).strip("_") or "model"


def _natural_sort_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.stem)
    key = [int(part) if part.isdigit() else part for part in parts]
    return (*key, path.suffix)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id") is not None:
                ids.add(str(row["id"]))
    return ids


def _resolve_split_dir(annot_root: Path, split: str) -> Path:
    return annot_root / split


def _find_sequence_images(seq_id: str, meta: dict[str, Any]) -> list[Path]:
    frame_paths = meta.get("frame_paths")
    if isinstance(frame_paths, list):
        resolved = []
        for frame_path in frame_paths:
            p = Path(frame_path)
            if p.exists() and p.suffix.lower() in IMAGE_EXTS:
                resolved.append(p)
        return sorted(resolved, key=_natural_sort_key)
    return []


def _sample_images(images: list[Path], max_frames: int | None) -> list[Path]:
    if max_frames is None or max_frames <= 0 or len(images) <= max_frames:
        return images
    if max_frames == 1:
        return [images[len(images) // 2]]

    selected = []
    last_idx = len(images) - 1
    for i in range(max_frames):
        idx = round(i * last_idx / (max_frames - 1))
        selected.append(images[idx])
    return selected


def _get_obj_description(obj_name: str) -> str:
    return YCB_OBJECT_DESCRIPTIONS.get(obj_name, obj_name)


def _build_user_prompt(seq_key: str, meta: dict[str, Any], obj_desc: str) -> str:
    handside = meta.get("handside", "right")
    return (
        f"Active hand: {handside}\n"
        f"Object: {obj_desc}\n\n"
        "Please infer the action from the provided frame sequence and generate the final sentence."
    )


def _encode_image_content(image_paths: list[Path]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for idx, path in enumerate(image_paths):
        mime_type, _ = mimetypes.guess_type(str(path))
        mime_type = mime_type or "image/jpeg"
        image_data = base64.b64encode(path.read_bytes()).decode("utf-8")
        content.append({"type": "text", "text": f"Frame {idx}: {path.name}"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image_data}"},
            }
        )
    return content


def _call_openai_style(
    system_prompt: str,
    user_prompt: str,
    image_paths: list[Path],
    model: str,
    base_url: str | None,
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    provider: str = "openai",
    qwen_base_url: str | None = None,
    qwen_api_key: str | None = None,
) -> str:
    if provider == "qwen":
        try:
            from openai import OpenAI as QwenOpenAI
        except ImportError:
            raise ImportError("qwen provider requires openai package: pip install openai")
        qwen_url = qwen_base_url or base_url
        qwen_key = qwen_api_key or api_key
        client = QwenOpenAI(api_key=qwen_key, base_url=qwen_url)
    else:
        from openai import OpenAI
        client_kwargs = {}
        if api_key:
            client_kwargs["api_key"] = api_key
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)

    user_content = [{"type": "text", "text": user_prompt}]
    user_content.extend(_encode_image_content(image_paths))

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    print(response.usage)
    return response.choices[0].message.content


def _call_openai_style_with_retry(
    system_prompt: str,
    user_prompt: str,
    image_paths: list[Path],
    model: str,
    base_url: str | None,
    api_key: str | None,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_interval: float,
    seq_key: str,
    provider: str = "openai",
    qwen_base_url: str | None = None,
    qwen_api_key: str | None = None,
) -> tuple[str, int]:
    attempts = max(0, max_retries) + 1
    for attempt in range(1, attempts + 1):
        try:
            text = _call_openai_style(
                system_prompt,
                user_prompt,
                image_paths,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                provider=provider,
                qwen_base_url=qwen_base_url,
                qwen_api_key=qwen_api_key,
            )
            return text, attempt
        except Exception as exc:
            if attempt >= attempts:
                raise
            retry_no = attempt
            print(
                f"[dexycb] error on seq {seq_key}, attempt {attempt}/{attempts}: "
                f"{exc}; retry {retry_no}/{max_retries} in {retry_interval:g}s",
                flush=True,
            )
            if retry_interval > 0:
                time.sleep(retry_interval)

    raise RuntimeError("retry loop ended unexpectedly")


def _annotate_one_sequence(
    offset: int,
    total: int,
    seq_key: str,
    meta: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_images = _find_sequence_images(seq_key, meta)
    image_paths = _sample_images(all_images, args.max_frames)
    if not image_paths:
        print(f"[{offset}/{total}] missing images for seq {seq_key}", flush=True)
        return {
            "id": seq_key,
            "seq_idx": meta.get("clip_id"),
            "sequence_id": meta.get("seq_id"),
            "obj_name": meta.get("obj_name"),
            "obj_desc": _get_obj_description(meta.get("obj_name", "")),
            "handside": meta.get("handside"),
            "text": None,
            "status": "missing_images",
        }

    obj_desc = _get_obj_description(meta.get("obj_name", ""))
    user_prompt = _build_user_prompt(seq_key, meta, obj_desc)

    print(
        f"[{offset}/{total}] seq {seq_key}: "
        f"{len(image_paths)}/{len(all_images)} image(s), obj={obj_desc}",
        flush=True,
    )

    error = None
    attempts = 0
    if args.dry_run:
        print(user_prompt, flush=True)
        text = None
        status = "dry_run"
    else:
        try:
            text, attempts = _call_openai_style_with_retry(
                DEXYCB_SYSTEM_PROMPT,
                user_prompt,
                image_paths,
                model=args.model,
                base_url=args.base_url,
                api_key=args.api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
                retry_interval=args.retry_interval,
                seq_key=seq_key,
                provider=args.provider,
                qwen_base_url=args.qwen_base_url,
                qwen_api_key=args.qwen_api_key,
            )
            print(user_prompt)
            status = "ok"
            print(f"[{offset}/{total}] seq {seq_key} ok: {text}", flush=True)
        except Exception as exc:
            text = None
            status = "error"
            error = str(exc)
            attempts = max(0, args.max_retries) + 1
            print(f"[dexycb] error on seq {seq_key} after {attempts} attempt(s): {exc}", flush=True)

    record = {
        "id": seq_key,
        "seq_idx": meta.get("clip_id"),
        "sequence_id": meta.get("seq_id"),
        "obj_name": meta.get("obj_name"),
        "obj_desc": obj_desc,
        "handside": meta.get("handside"),
        "text": text,
        "status": status,
        "model": args.model,
        "image_paths": [str(p) for p in image_paths],
        "attempts": attempts,
    }
    if error:
        record["error"] = error
    return record


def annotate_dexycb(args: argparse.Namespace) -> None:
    annot_root = Path(args.annot_root)
    split_dir = _resolve_split_dir(annot_root, args.split)
    input_json = Path(args.input_json) if args.input_json else split_dir / "dexycb.json"

    model_slug = _safe_model_name(args.model)
    out_path = Path(args.output) if args.output else split_dir / f"dexycb_text_{model_slug}.jsonl"

    data = _load_json(input_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = set() if args.overwrite else _load_existing_ids(out_path)

    items = list(data.items())
    if args.start > 0:
        items = items[args.start :]
    if args.limit is not None:
        items = items[: args.limit]

    print(f"[dexycb] input_json: {input_json}")
    print(f"[dexycb] output: {out_path}")
    print(f"[dexycb] processing {len(items)} sequence(s)")
    print(f"[dexycb] workers: {args.workers}")
    print(f"[dexycb] max_retries: {args.max_retries}, retry_interval: {args.retry_interval:g}s")

    mode = "w" if args.overwrite else "a"
    with out_path.open(mode, encoding="utf-8") as fout:
        pending = []
        for offset, (seq_key, meta) in enumerate(items, start=1):
            seq_key = str(seq_key)
            if seq_key in existing_ids:
                print(f"[{offset}/{len(items)}] skip existing seq {seq_key}")
                continue
            pending.append((offset, seq_key, meta))

        if args.workers == 1:
            for offset, seq_key, meta in pending:
                record = _annotate_one_sequence(offset, len(items), seq_key, meta, args)
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
            return

        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="dexycb") as executor:
            futures = [
                executor.submit(_annotate_one_sequence, offset, len(items), seq_key, meta, args)
                for offset, seq_key, meta in pending
            ]
            for future in as_completed(futures):
                record = future.result()
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate DexYCB actions from exported image sequences.")
    parser.add_argument("--annot-root", type=str, default="annot_frames_info")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--input-json", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--model", type=str, default="gpt-5.2")
    parser.add_argument("--base-url", type=str, default="http://apicz.boyuerichdata.com/v1")
    parser.add_argument("--api-key", type=str, default="sk-14e6SYQQz31azTSb09BrYOkfJdZrfV9lclhNYODyZPj2iDn9")
    parser.add_argument("--provider", type=str, default="openai",
        choices=["openai", "qwen"],
        help="API provider: 'openai' (default) or 'qwen'")
    parser.add_argument("--qwen-base-url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        help="Qwen API base URL (if provider=qwen)")
    parser.add_argument("--qwen-api-key", type=str, default="sk-a84d5adab7104450930cf83622f1885b",
        help="Qwen API key (if provider=qwen)")
    parser.add_argument("--limit", type=int, default=None, help="Only annotate the first N selected sequences.")
    parser.add_argument("--start", type=int, default=0, help="Skip the first N sequences before applying --limit.")
    parser.add_argument("--max-frames", type=int, default=8, help="Evenly sample at most this many images per sequence.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum retries after the first failed API call for each sequence.",
    )
    parser.add_argument("--retry-interval", type=float, default=1.0, help="Seconds to wait between API retry attempts.")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent API calls.")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite the output file instead of resuming.")
    parser.add_argument("--dry-run", action="store_true", help="Print prompts and write dry-run records without API calls.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be >= 0")
    if args.start < 0:
        raise ValueError("--start must be >= 0")
    if args.max_frames < 0:
        raise ValueError("--max-frames must be >= 0")
    if args.max_retries < 0:
        raise ValueError("--max-retries must be >= 0")
    if args.retry_interval < 0:
        raise ValueError("--retry-interval must be >= 0")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")
    annotate_dexycb(args)


if __name__ == "__main__":
    main()