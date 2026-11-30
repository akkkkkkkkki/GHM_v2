#!/usr/bin/env python3
"""Annotate HOT3DCLIP action text from exported image sequences.

Expected inputs by default:
    annot_frames_info/<split>/hot3dclip.json
    annot_frames_info/<split>/hot3dclip/<seq_id>/*.jpg

Output by default:
    annot_frames_info/<split>/hot3dclip_text_<model>.jsonl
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


HOT3D_SYSTEM_PROMPT = """
# Role
You are an expert annotator for egocentric hand-object interaction videos.
You will receive a short sequence of frames sampled from one HOT3D clip and a list of candidate objects.

# Task
Infer the hand action across the image sequence and write one concise English sentence.

# Rules
1. Use the full temporal sequence. Do not describe a single static image.
2. Mention only objects that are actually interacted with. The candidate object list may include visible objects that are not used in this clip.
3. When an interacted object is first mentioned, use this exact mention pattern: "the [brief visual description] [candidate object name]<x,y>"
    Put placeholder <x,y> immediately after the candidate object name, not after the whole description.
    Do not put any descriptive words after <x,y>. Do not output real coordinates.
4. If both hands participate, describe what each hand does. If only one hand is relevant, focus on that hand.
5. Use anatomical hand names when clear: "left hand" and "right hand". If the colored boxes are visible, green indicates left hand and blue indicates right hand.
6. Avoid vague intent words. Describe the physical motion, contact, or manipulation, such as grasping, picking up, placing, pressing, sliding, opening, closing, or moving.
7. Do not invent object names outside the candidate list unless no candidate matches the interacted object.
8. Describe the hand-object interaction in one fluent sentence. Do NOT put object attributes, object identity explanations, or visual details in parentheses. Instead, integrate those details naturally into the sentence.
9. Output only the final sentence, with no markdown, no bullet list, and no reasoning.
10. Before finalizing, silently check that every <x,y> is followed by a verb, preposition, comma, conjunction, or sentence end, not by another descriptive noun phrase.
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
    split_dir = annot_root / split
    if split_dir.exists():
        return split_dir
    if (annot_root / "hot3dclip.json").exists():
        return annot_root
    return split_dir


def _find_sequence_images(image_root: Path, seq_key: str, meta: dict[str, Any]) -> list[Path]:
    seq_dir = image_root / seq_key
    if seq_dir.is_dir():
        images = [p for p in seq_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        return sorted(images, key=_natural_sort_key)

    frame_paths = meta.get("frame_paths")
    if isinstance(frame_paths, list):
        resolved = []
        for frame_path in frame_paths:
            p = Path(frame_path)
            if not p.is_absolute():
                p = ROOT_DIR / p
            if p.exists() and p.suffix.lower() in IMAGE_EXTS:
                resolved.append(p)
        return resolved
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


def _collect_candidate_objects(points: dict[str, Any]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for hand_key in ("lh", "rh"):
        hand_points = points.get(hand_key, [])
        if not isinstance(hand_points, list):
            continue
        for item in hand_points:
            if not isinstance(item, dict):
                continue
            obj_name = str(item.get("obj_name") or "").strip()
            obj_id = str(item.get("obj_id") or "").strip()
            if not obj_name:
                continue
            key = (obj_id, obj_name)
            entry = by_key.setdefault(
                key,
                {
                    "obj_id": obj_id,
                    "obj_name": obj_name,
                    "hands": set(),
                    "ratio": item.get("ratio"),
                    "visibility": item.get("visibility"),
                },
            )
            entry["hands"].add(hand_key)
            visibility = item.get("visibility")
            if visibility is not None and (
                entry.get("visibility") is None or float(visibility) > float(entry["visibility"])
            ):
                entry["visibility"] = visibility
                entry["ratio"] = item.get("ratio")

    objects = []
    for entry in by_key.values():
        entry = dict(entry)
        entry["hands"] = sorted(entry["hands"])
        objects.append(entry)
    objects.sort(key=lambda obj: (obj["obj_name"], obj["obj_id"]))
    return objects


def _format_objects_for_prompt(objects: list[dict[str, Any]], max_objects: int) -> str:
    if not objects:
        return "No candidate objects are provided."

    lines = []
    for obj in objects[:max_objects]:
        ratio = obj.get("ratio")
        if isinstance(ratio, list) and len(ratio) >= 2:
            ratio_text = f"approx_position=({float(ratio[0]):.3f}, {float(ratio[1]):.3f})"
        else:
            ratio_text = "approx_position=unknown"
        visibility = obj.get("visibility")
        visibility_text = "unknown" if visibility is None else f"{float(visibility):.3f}"
        hands = ",".join(obj.get("hands", [])) or "unknown"
        lines.append(
            f"- {obj['obj_name']} [obj_id={obj.get('obj_id', '')}, near_hands={hands}, "
            f"{ratio_text}, visibility={visibility_text}]"
        )

    if len(objects) > max_objects:
        lines.append(f"- ... {len(objects) - max_objects} more low-priority candidate objects omitted")
    return "\n".join(lines)


def _build_user_prompt(seq_key: str, meta: dict[str, Any], objects: list[dict[str, Any]], max_objects: int) -> str:
    seq_name = meta.get("sequence_id", seq_key)
    hot3d_sequence_id = meta.get("hot3d_sequence_id", "")
    handside = meta.get("handside", "both")
    length = meta.get("length", "")
    objects_text = _format_objects_for_prompt(objects, max_objects=max_objects)
    return (
        f"Clip id: {seq_key}\n"
        f"Sequence id: {seq_name}\n"
        f"HOT3D sequence id: {hot3d_sequence_id}\n"
        f"Active hand annotation: {handside}\n"
        f"Original sequence length: {length} frames\n\n"
        f"Candidate objects. Only mention objects that are actually interacted with:\n{objects_text}\n\n"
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
) -> str:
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
        max_tokens=max_tokens,
    )
    print(response.usage)
    return response.choices[0].message.content.strip()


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
            )
            return text, attempt
        except Exception as exc:
            if attempt >= attempts:
                raise
            retry_no = attempt
            print(
                f"[hot3d] error on seq {seq_key}, attempt {attempt}/{attempts}: "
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
    image_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    all_images = _find_sequence_images(image_root, seq_key, meta)
    image_paths = _sample_images(all_images, args.max_frames)
    if not image_paths:
        print(f"[{offset}/{total}] missing images for seq {seq_key}", flush=True)
        return {
            "id": seq_key,
            "seq_idx": meta.get("seq_idx"),
            "sequence_id": meta.get("sequence_id"),
            "hot3d_sequence_id": meta.get("hot3d_sequence_id"),
            "text": None,
            "status": "missing_images",
        }

    objects = _collect_candidate_objects(meta.get("points", {}))
    user_prompt = _build_user_prompt(seq_key, meta, objects, args.max_objects)

    print(
        f"[{offset}/{total}] seq {seq_key}: "
        f"{len(image_paths)}/{len(all_images)} image(s), {len(objects)} candidate object(s)",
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
                HOT3D_SYSTEM_PROMPT,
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
            )
            status = "ok"
            print(f"[{offset}/{total}] seq {seq_key} ok: {text}", flush=True)
        except Exception as exc:
            text = None
            status = "error"
            error = str(exc)
            attempts = max(0, args.max_retries) + 1
            print(f"[hot3d] error on seq {seq_key} after {attempts} attempt(s): {exc}", flush=True)

    record = {
        "id": seq_key,
        "seq_idx": meta.get("seq_idx"),
        "sequence_id": meta.get("sequence_id"),
        "hot3d_sequence_id": meta.get("hot3d_sequence_id"),
        "text": text,
        "status": status,
        "model": args.model,
        "image_paths": [str(p) for p in image_paths],
        "candidate_objects": objects,
        "attempts": attempts,
    }
    if error:
        record["error"] = error
    return record


def annotate_hot3d(args: argparse.Namespace) -> None:
    annot_root = Path(args.annot_root)
    split_dir = _resolve_split_dir(annot_root, args.split)
    input_json = Path(args.input_json) if args.input_json else split_dir / "hot3dclip.json"
    image_root = Path(args.image_dir) if args.image_dir else split_dir / "hot3dclip"

    model_slug = _safe_model_name(args.model)
    out_path = Path(args.output) if args.output else split_dir / f"hot3dclip_text_{model_slug}.jsonl"

    data = _load_json(input_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = set() if args.overwrite else _load_existing_ids(out_path)

    items = list(data.items())
    if args.start > 0:
        items = items[args.start :]
    if args.limit is not None:
        items = items[: args.limit]

    print(f"[hot3d] input_json: {input_json}")
    print(f"[hot3d] image_root: {image_root}")
    print(f"[hot3d] output: {out_path}")
    print(f"[hot3d] processing {len(items)} sequence(s)")
    print(f"[hot3d] workers: {args.workers}")
    print(f"[hot3d] max_retries: {args.max_retries}, retry_interval: {args.retry_interval:g}s")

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
                record = _annotate_one_sequence(offset, len(items), seq_key, meta, image_root, args)
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
            return

        with ThreadPoolExecutor(max_workers=args.workers, thread_name_prefix="hot3d") as executor:
            futures = [
                executor.submit(_annotate_one_sequence, offset, len(items), seq_key, meta, image_root, args)
                for offset, seq_key, meta in pending
            ]
            for future in as_completed(futures):
                record = future.result()
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate HOT3DCLIP actions from exported image sequences.")
    parser.add_argument("--annot-root", type=str, default="annot_frames_info")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--input-json", type=str, default=None)
    parser.add_argument("--image-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--model", type=str, default="gpt-5.2")
    parser.add_argument("--base-url", type=str, default="http://apicz.boyuerichdata.com/v1")
    parser.add_argument("--api-key", type=str, default="sk-14e6SYQQz31azTSb09BrYOkfJdZrfV9lclhNYODyZPj2iDn9")
    parser.add_argument("--limit", type=int, default=None, help="Only annotate the first N selected sequences.")
    parser.add_argument("--start", type=int, default=0, help="Skip the first N sequences before applying --limit.")
    parser.add_argument("--max-frames", type=int, default=50, help="Evenly sample at most this many images per sequence.")
    parser.add_argument("--max-objects", type=int, default=40, help="Maximum candidate objects included in the prompt.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum retries after the first failed API call for each sequence.",
    )
    parser.add_argument("--retry-interval", type=float, default=30.0, help="Seconds to wait between API retry attempts.")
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
    if args.max_objects <= 0:
        raise ValueError("--max-objects must be > 0")
    if args.max_retries < 0:
        raise ValueError("--max-retries must be >= 0")
    if args.retry_interval < 0:
        raise ValueError("--retry-interval must be >= 0")
    if args.workers <= 0:
        raise ValueError("--workers must be > 0")
    annotate_hot3d(args)


if __name__ == "__main__":
    main()
