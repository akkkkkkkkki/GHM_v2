"""
如文件名。给hot3d的text annot进行fill的一次性代码
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


PLACEHOLDER_RE = re.compile(r"<\s*x\s*,\s*y\s*>", re.IGNORECASE)
TAIL_WORD_RE = re.compile(r"([A-Za-z0-9_/-]+(?:\s+[A-Za-z0-9_/-]+){0,5})\s*$")
WORD_RE = re.compile(r"[A-Za-z0-9_/-]+")
LEADING_STOPWORDS = {"a", "an", "the"}
DEFAULT_OUTPUT_ROOT = Path("annot_frames_info/filled_text")
DEFAULT_OUTPUT_FILENAME = "hot3dclip_text_filled.jsonl"


def read_rows(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    first = raw[0]
    if first == "[":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}")
        return data

    if first == "{":
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return [data]
        except json.JSONDecodeError:
            pass

    rows = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(row)
    return rows


def normalize_name(text: str) -> str:
    words = [w.lower() for w in WORD_RE.findall(text.replace("_", " ").replace("-", " "))]
    while words and words[0] in LEADING_STOPWORDS:
        words.pop(0)
    return " ".join(words)


def format_ratio(ratio: Any, precision: int) -> str | None:
    if not isinstance(ratio, (list, tuple)) or len(ratio) < 2:
        return None
    try:
        x = float(ratio[0])
        y = float(ratio[1])
    except (TypeError, ValueError):
        return None
    return f"<{x:.{precision}f},{y:.{precision}f}>"


def build_ratio_index(candidate_objects: list[dict[str, Any]], precision: int) -> dict[str, str]:
    key_to_values: dict[str, set[str]] = {}
    for obj in candidate_objects:
        if not isinstance(obj, dict):
            continue
        ratio_text = format_ratio(obj.get("ratio"), precision)
        if ratio_text is None:
            continue

        name = str(obj.get("obj_name", "")).strip()
        obj_id = str(obj.get("obj_id", "")).strip()
        keys = set()
        norm_name = normalize_name(name)
        if norm_name:
            keys.add(norm_name)
            name_words = norm_name.split()
            if name_words:
                keys.add(name_words[-1])
        if obj_id:
            keys.add(obj_id.lower())

        for key in keys:
            key_to_values.setdefault(key, set()).add(ratio_text)

    # Keep only unambiguous keys. If two objects share "plate", require a longer name.
    return {key: next(iter(values)) for key, values in key_to_values.items() if len(values) == 1}


def find_ratio_for_placeholder(prefix: str, ratio_index: dict[str, str]) -> str | None:
    match = TAIL_WORD_RE.search(prefix)
    if not match:
        return None

    words = [w.lower() for w in WORD_RE.findall(match.group(1))]
    while words and words[0] in LEADING_STOPWORDS:
        words.pop(0)
    for start in range(len(words)):
        key = normalize_name(" ".join(words[start:]))
        if key in ratio_index:
            return ratio_index[key]
    return None


def fill_text(text: str, candidate_objects: list[dict[str, Any]], precision: int) -> tuple[str, dict[str, int]]:
    ratio_index = build_ratio_index(candidate_objects, precision)
    out_parts = []
    cursor = 0
    filled = 0
    dropped = 0

    for match in PLACEHOLDER_RE.finditer(text):
        prefix = text[: match.start()]
        ratio_text = find_ratio_for_placeholder(prefix, ratio_index)
        out_parts.append(text[cursor : match.start()])
        if ratio_text is None:
            dropped += 1
        else:
            out_parts.append(ratio_text)
            filled += 1
        cursor = match.end()

    out_parts.append(text[cursor:])
    return "".join(out_parts), {
        "num_placeholders": filled + dropped,
        "num_filled": filled,
        "num_dropped": dropped,
    }


def convert_row(row: dict[str, Any], *, dataset: str, text_field: str, precision: int) -> dict[str, Any]:
    text = row.get(text_field, "")
    if not isinstance(text, str):
        text = ""

    candidate_objects = row.get("candidate_objects", [])
    if not isinstance(candidate_objects, list):
        candidate_objects = []

    filled_text, stats = fill_text(text, candidate_objects, precision)
    source = str(row.get("model", "unknown"))
    return {
        "id": str(row.get("id", row.get("seq_idx", ""))),
        "dataset": dataset,
        "sequence_id": row.get("sequence_id"),
        "hot3d_sequence_id": row.get("hot3d_sequence_id"),
        "seq_idx": row.get("seq_idx"),
        "text_annotations": [{"text": filled_text.strip(), "source": source}],
        "fill_ok": stats["num_dropped"] == 0,
        "fill_stats": stats,
    }


def split_keys_from_entry(entry: str) -> set[str]:
    path = Path(entry)
    manifest_path = path if path.name == "frame_manifest.json" else path / "frame_manifest.json"
    clip_dir = manifest_path.parent if manifest_path.name == "frame_manifest.json" else path
    keys = {clip_dir.name}

    if manifest_path.exists():
        try:
            manifest = load_json(manifest_path)
        except Exception:
            manifest = {}
        for field in ("sequence_id", "hot3d_sequence_id"):
            value = manifest.get(field)
            if value:
                keys.add(str(value))
    return keys


def load_split_index(split_list_root: Path) -> dict[str, str]:
    key_to_split: dict[str, str] = {}
    for split in ("train", "test"):
        split_path = split_list_root / f"{split}.txt"
        if not split_path.exists():
            raise FileNotFoundError(f"Missing HOT3D split list: {split_path}")

        for line in split_path.read_text(encoding="utf-8").splitlines():
            item = line.strip()
            if not item or item.startswith("#"):
                continue
            for key in split_keys_from_entry(item):
                existing = key_to_split.get(key)
                if existing is not None and existing != split:
                    raise ValueError(f"Split key appears in both {existing} and {split}: {key}")
                key_to_split[key] = split
    return key_to_split


def row_split(row: dict[str, Any], split_index: dict[str, str]) -> str | None:
    for field in ("sequence_id", "hot3d_sequence_id"):
        value = row.get(field)
        if value is not None and str(value) in split_index:
            return split_index[str(value)]
    return None


def update_totals(totals: dict[str, int], stats: dict[str, int]) -> None:
    totals["rows"] += 1
    totals["placeholders"] += stats["num_placeholders"]
    totals["filled"] += stats["num_filled"]
    totals["dropped"] += stats["num_dropped"]


def write_single_output(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.output is None:
        raise ValueError("Either --output or --split-list-root must be provided.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals = {"rows": 0, "placeholders": 0, "filled": 0, "dropped": 0}
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            out = convert_row(row, dataset=args.dataset, text_field=args.text_field, precision=args.precision)
            update_totals(totals, out["fill_stats"])
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"input rows: {len(rows)}")
    print(f"output: {args.output}")
    print(
        f"placeholders: {totals['placeholders']}, "
        f"filled: {totals['filled']}, dropped: {totals['dropped']}"
    )


def write_split_outputs(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    split_index = load_split_index(args.split_list_root)
    output_paths = {
        "train": args.output_root / "train" / args.output_filename,
        "test": args.output_root / "test" / args.output_filename,
    }
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    totals = {
        "train": {"rows": 0, "placeholders": 0, "filled": 0, "dropped": 0},
        "test": {"rows": 0, "placeholders": 0, "filled": 0, "dropped": 0},
    }
    missing_rows = []

    with output_paths["train"].open("w", encoding="utf-8") as train_f, output_paths["test"].open(
        "w", encoding="utf-8"
    ) as test_f:
        files = {"train": train_f, "test": test_f}
        for row in rows:
            split = row_split(row, split_index)
            if split is None:
                missing_rows.append(row)
                if args.skip_missing_split:
                    continue
                seq = row.get("sequence_id")
                hot3d_seq = row.get("hot3d_sequence_id")
                raise ValueError(f"Could not assign row to train/test split: sequence_id={seq}, hot3d_sequence_id={hot3d_seq}")

            out = convert_row(row, dataset=args.dataset, text_field=args.text_field, precision=args.precision)
            update_totals(totals[split], out["fill_stats"])
            files[split].write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"input rows: {len(rows)}")
    for split in ("train", "test"):
        stats = totals[split]
        print(
            f"{split}: rows={stats['rows']}, placeholders={stats['placeholders']}, "
            f"filled={stats['filled']}, dropped={stats['dropped']} -> {output_paths[split]}"
        )
    if missing_rows:
        print(f"skipped missing split rows: {len(missing_rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill HOT3D <x,y> placeholders from candidate object ratios.")
    parser.add_argument("--input", required=True, type=Path, help="Input HOT3D annotation json/jsonl file.")
    parser.add_argument("--output", type=Path, help="Output filled jsonl file for single-file mode.")
    parser.add_argument(
        "--split-list-root",
        type=Path,
        help="Directory containing train.txt and test.txt. When set, writes split outputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root for split output dirs, e.g. annot_frames_info/filled_text.",
    )
    parser.add_argument(
        "--output-filename",
        default=DEFAULT_OUTPUT_FILENAME,
        help="Filename written under each split dir in split mode.",
    )
    parser.add_argument(
        "--skip-missing-split",
        action="store_true",
        help="Skip rows that cannot be matched to train/test instead of raising an error.",
    )
    parser.add_argument("--dataset", default="hot3dclip", help="Dataset name written to each output row.")
    parser.add_argument("--text-field", default="text", help="Input row field containing text.")
    parser.add_argument("--precision", default=4, type=int, help="Decimal precision for filled ratio values.")
    args = parser.parse_args()

    rows = read_rows(args.input)
    if args.split_list_root is not None:
        write_split_outputs(rows, args)
    else:
        write_single_output(rows, args)


if __name__ == "__main__":
    main()
