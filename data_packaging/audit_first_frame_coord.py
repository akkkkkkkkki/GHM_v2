#!/usr/bin/env python3
"""Audit and visualize first-frame prompt coordinates in GENHAND HDF5 data.

The script is read-only with respect to the source datasets.  It scans the
coordinate-bearing text options, checks first-frame metadata and hand-bbox
visibility, and writes deterministic stratified visualizations plus CSV/JSON
reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import textwrap
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover - depends on the runtime env.
    raise SystemExit(
        "Missing audit dependency. Run with a Python environment containing "
        "h5py, numpy and Pillow."
    ) from exc


DEFAULT_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"
)
DEFAULT_DATASETS = (
    "hot3d",
    "oakink2clip",
    "taco",
    "hoi4d",
    "arctic",
    "h2o",
    "egodex",
)
NO_COORD_EXPECTED = frozenset({"egodex"})
WITH_COORD = "with_coord"
WITHOUT_COORD = "without_coord"
COORD_RE = re.compile(
    r"<\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"\s*,\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"\s*>"
)
LEFT_COLOR = (0, 210, 255)
RIGHT_COLOR = (255, 70, 210)
COORD_COLORS = (
    (255, 45, 45),
    (45, 235, 80),
    (255, 180, 30),
    (90, 120, 255),
)


@dataclass
class AuditRecord:
    dataset: str
    path: str
    filename: str
    dataset_id: str = ""
    seq_id: str = ""
    status: str = "ok"
    image_h: int = 0
    image_w: int = 0
    option_count: int = 0
    with_coord_options: int = 0
    without_coord_options: int = 0
    coord_count: int = 0
    unique_coord_count: int = 0
    max_coords_per_option: int = 0
    coords: list[list[float]] = field(default_factory=list)
    first_frame_visibility: float = 0.0
    visible_hand_count: int = 0
    first_frame_idx: int | None = None
    raw_first_frame_idx: int | None = None
    edge_coord: bool = False
    multi_coord: bool = False
    anomalies: list[str] = field(default_factory=list)
    display_text: str = ""

    @property
    def is_anomaly(self) -> bool:
        return bool(self.anomalies) or self.status != "ok"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit first-frame prompt coordinates in packaged HDF5 datasets."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset directory names below ROOT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug_vis/first_frame_coord_audit"),
    )
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--samples-per-dataset", type=int, default=24)
    parser.add_argument("--egodex-samples", type=int, default=8)
    parser.add_argument("--edge-threshold", type=float, default=0.05)
    parser.add_argument("--min-hand-visibility", type=float, default=0.30)
    parser.add_argument(
        "--limit-per-dataset",
        type=int,
        default=None,
        help="Scan at most N files per dataset (smoke tests only).",
    )
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--no-visuals", action="store_true")
    return parser.parse_args()


def decode_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.shape == ():
        return decode_text(value.item())
    if isinstance(value, np.str_):
        return str(value)
    return str(value)


def read_text_list(h5_file: h5py.File, key: str) -> list[str]:
    if key not in h5_file or not isinstance(h5_file[key], h5py.Dataset):
        return []
    value = h5_file[key][()]
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return [decode_text(value)]
        return [decode_text(item) for item in value.reshape(-1)]
    return [decode_text(value)]


def parse_coords(text: str) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in COORD_RE.findall(text)]


def attr_value(h5_file: h5py.File, key: str) -> Any | None:
    if "meta" in h5_file and isinstance(h5_file["meta"], h5py.Group):
        meta = h5_file["meta"]
        if key in meta.attrs:
            return meta.attrs[key]
        if key in meta and isinstance(meta[key], h5py.Dataset):
            return meta[key][()]
    if key in h5_file.attrs:
        return h5_file.attrs[key]
    return None


def optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if isinstance(value, np.ndarray) and value.shape == ():
            value = value.item()
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def bbox_inside_ratio(cx: float, cy: float, scale: float, h: int, w: int) -> float:
    if not all(math.isfinite(value) for value in (cx, cy, scale)) or scale <= 0:
        return 0.0
    half = scale / 2.0
    left, right = max(0.0, cx - half), min(float(w), cx + half)
    top, bottom = max(0.0, cy - half), min(float(h), cy + half)
    if right <= left or bottom <= top:
        return 0.0
    return float((right - left) * (bottom - top) / (scale * scale))


def first_frame_hand_visibility(
    h5_file: h5py.File, image_h: int, image_w: int
) -> tuple[float, int]:
    if "bbx_xys" not in h5_file or h5_file["bbx_xys"].shape[0] == 0:
        return 0.0, 0
    boxes = np.asarray(h5_file["bbx_xys"][0], dtype=np.float64).reshape(-1, 3)
    valid = np.ones(len(boxes), dtype=bool)
    for key in ("mask/hand_valid_mask", "mask/has_bbx_mask"):
        if key in h5_file and h5_file[key].shape[0] > 0:
            candidate = np.asarray(h5_file[key][0], dtype=bool).reshape(-1)
            if len(candidate) == len(valid):
                valid &= candidate
    ratios = [
        bbox_inside_ratio(float(cx), float(cy), float(scale), image_h, image_w)
        for (cx, cy, scale), is_valid in zip(boxes, valid)
        if is_valid and float(scale) > 0
    ]
    return (max(ratios, default=0.0), len(ratios))


def unique_coords(coords: Iterable[list[float]]) -> list[list[float]]:
    result: list[list[float]] = []
    seen: set[tuple[float, float]] = set()
    for coord in coords:
        key = (round(float(coord[0]), 6), round(float(coord[1]), 6))
        if key not in seen:
            seen.add(key)
            result.append([float(coord[0]), float(coord[1])])
    return result


def scan_file(
    dataset: str,
    path: Path,
    *,
    edge_threshold: float,
    min_hand_visibility: float,
) -> AuditRecord:
    record = AuditRecord(dataset=dataset, path=str(path), filename=path.name)
    try:
        with h5py.File(path, "r") as h5_file:
            record.dataset_id = decode_text(attr_value(h5_file, "dataset_id") or "")
            seq_value = attr_value(h5_file, "seq_idx")
            if seq_value is None:
                seq_value = attr_value(h5_file, "seq_id")
            record.seq_id = decode_text(seq_value if seq_value is not None else path.stem)

            if "first_img" not in h5_file or not isinstance(
                h5_file["first_img"], h5py.Dataset
            ):
                record.anomalies.append("missing_first_img")
            else:
                shape = h5_file["first_img"].shape
                if len(shape) != 3 or shape[-1] not in (1, 3, 4):
                    record.anomalies.append("invalid_first_img_shape")
                elif shape[0] <= 0 or shape[1] <= 0:
                    record.anomalies.append("empty_first_img")
                else:
                    record.image_h, record.image_w = int(shape[0]), int(shape[1])

            texts = read_text_list(h5_file, "text_options")
            if not texts:
                texts = read_text_list(h5_file, "caption")
            states = read_text_list(h5_file, "text_option_coord_state")
            if not states and texts:
                states = ["unknown"] * len(texts)
            record.option_count = len(texts)
            record.display_text = next(
                (text for text, state in zip(texts, states) if state == WITH_COORD),
                texts[0] if texts else "",
            )

            if len(states) != len(texts):
                record.anomalies.append("text_state_length_mismatch")
            option_coords: list[list[list[float]]] = []
            all_coords: list[list[float]] = []
            for option_idx, text in enumerate(texts):
                coords = parse_coords(text)
                option_coords.append(coords)
                all_coords.extend(coords)
                state = states[option_idx] if option_idx < len(states) else "unknown"
                if state == WITH_COORD:
                    record.with_coord_options += 1
                    if not coords:
                        record.anomalies.append("with_coord_text_missing_coord")
                elif state == WITHOUT_COORD:
                    record.without_coord_options += 1
                    if coords:
                        record.anomalies.append("without_coord_text_has_coord")

            record.coord_count = len(all_coords)
            record.coords = unique_coords(all_coords)
            record.unique_coord_count = len(record.coords)
            record.max_coords_per_option = max((len(value) for value in option_coords), default=0)
            record.multi_coord = record.max_coords_per_option > 1

            finite_coords = [
                coord
                for coord in all_coords
                if math.isfinite(coord[0]) and math.isfinite(coord[1])
            ]
            if len(finite_coords) != len(all_coords):
                record.anomalies.append("nonfinite_coord")
            if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in finite_coords):
                record.anomalies.append("coord_out_of_range")
            record.edge_coord = any(
                min(x, 1.0 - x, y, 1.0 - y) < edge_threshold
                for x, y in finite_coords
                if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
            )

            expects_coord = dataset not in NO_COORD_EXPECTED
            if expects_coord and texts and record.with_coord_options == 0:
                record.anomalies.append("dataset_missing_with_coord_option")
            if not expects_coord and record.coord_count:
                record.anomalies.append("unexpected_coord_for_dataset")

            if "coord_ratio" in h5_file:
                values = np.asarray(h5_file["coord_ratio"][()], dtype=np.float64)
                if values.size and (values.ndim == 0 or values.shape[-1] != 2):
                    record.anomalies.append("invalid_coord_ratio_shape")
                elif values.size:
                    stored = unique_coords(values.reshape(-1, 2).tolist())
                    parsed_set = {tuple(np.round(v, 4)) for v in record.coords}
                    stored_set = {tuple(np.round(v, 4)) for v in stored}
                    if parsed_set != stored_set:
                        record.anomalies.append("coord_ratio_text_mismatch")

            record.first_frame_idx = optional_int(attr_value(h5_file, "first_frame_idx"))
            if "meta/raw_frame_ids" in h5_file and h5_file["meta/raw_frame_ids"].shape[0]:
                record.raw_first_frame_idx = int(h5_file["meta/raw_frame_ids"][0])
                if (
                    record.first_frame_idx is not None
                    and record.first_frame_idx != record.raw_first_frame_idx
                ):
                    record.anomalies.append("first_frame_idx_mismatch")

            if record.image_h and record.image_w:
                visibility, hand_count = first_frame_hand_visibility(
                    h5_file, record.image_h, record.image_w
                )
                record.first_frame_visibility = visibility
                record.visible_hand_count = hand_count
                if hand_count == 0:
                    record.anomalies.append("no_valid_first_frame_hand_bbox")
                elif visibility + 1e-7 < min_hand_visibility:
                    record.anomalies.append("low_first_frame_hand_visibility")

            record.anomalies = sorted(set(record.anomalies))
    except Exception as exc:  # noqa: BLE001 - keep batch audits running.
        record.status = "read_error"
        record.anomalies.append(f"read_error:{type(exc).__name__}")
    return record


def select_records(
    records: list[AuditRecord], *, count: int, seed: int
) -> list[tuple[str, AuditRecord]]:
    rng = random.Random(seed)
    chosen: list[tuple[str, AuditRecord]] = []
    chosen_paths: set[str] = set()

    def add(category: str, candidates: list[AuditRecord], limit: int) -> None:
        candidates = [item for item in candidates if item.path not in chosen_paths]
        rng.shuffle(candidates)
        for item in candidates[:limit]:
            chosen.append((category, item))
            chosen_paths.add(item.path)

    add("anomaly", [item for item in records if item.is_anomaly], min(6, count))
    add("edge", [item for item in records if item.edge_coord], min(4, count - len(chosen)))
    add("multi", [item for item in records if item.multi_coord], min(4, count - len(chosen)))
    add("random", records, max(0, count - len(chosen)))
    return chosen


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def first_frame_boxes(h5_file: h5py.File) -> list[tuple[str, list[float]]]:
    if "bbx_xys" not in h5_file or h5_file["bbx_xys"].shape[0] == 0:
        return []
    boxes = np.asarray(h5_file["bbx_xys"][0], dtype=np.float64).reshape(-1, 3)
    labels = ("LH", "RH")
    result = []
    for index, (cx, cy, scale) in enumerate(boxes):
        if not np.isfinite((cx, cy, scale)).all() or scale <= 0:
            continue
        half = float(scale) / 2.0
        result.append(
            (
                labels[index] if index < len(labels) else f"H{index}",
                [float(cx - half), float(cy - half), float(cx + half), float(cy + half)],
            )
        )
    return result


def render_sample(
    category: str,
    record: AuditRecord,
    output_path: Path,
    *,
    cell_width: int = 520,
    image_height: int = 360,
) -> Image.Image:
    title_font = load_font(16)
    body_font = load_font(13)
    with h5py.File(record.path, "r") as h5_file:
        array = np.asarray(h5_file["first_img"][()])
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        if array.shape[-1] == 4:
            array = array[..., :3]
        image = Image.fromarray(np.asarray(array, dtype=np.uint8))
        draw = ImageDraw.Draw(image)
        radius = max(6, round(min(image.size) * 0.009))
        line_width = max(3, radius // 3)
        for index, (x_ratio, y_ratio) in enumerate(record.coords):
            x = float(x_ratio) * image.width
            y = float(y_ratio) * image.height
            color = COORD_COLORS[index % len(COORD_COLORS)]
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=color,
                width=line_width,
            )
            draw.line((x - radius * 2, y, x + radius * 2, y), fill=color, width=line_width)
            draw.line((x, y - radius * 2, x, y + radius * 2), fill=color, width=line_width)
            draw.text((x + radius + 3, y - radius), f"C{index + 1}", fill=color, font=title_font)
        for label, box in first_frame_boxes(h5_file):
            color = LEFT_COLOR if label == "LH" else RIGHT_COLOR
            draw.rectangle(tuple(box), outline=color, width=line_width)
            draw.text((box[0] + 3, box[1] + 3), label, fill=color, font=title_font)

    scale = min(cell_width / image.width, image_height / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    panel_h = 145
    cell = Image.new("RGB", (cell_width, image_height + panel_h), "white")
    cell.paste(resized, ((cell_width - resized.width) // 2, (image_height - resized.height) // 2))
    draw = ImageDraw.Draw(cell)
    anomalies = ",".join(record.anomalies) if record.anomalies else "none"
    title = (
        f"[{category}] {record.filename} seq={record.seq_id} "
        f"vis={record.first_frame_visibility:.2f} anomalies={anomalies}"
    )
    y = image_height + 5
    for line in textwrap.wrap(title, width=72)[:2]:
        draw.text((6, y), line, fill="black", font=body_font)
        y += 17
    coord_text = "coords=" + ", ".join(
        f"<{x:.4f},{y_coord:.4f}>" for x, y_coord in record.coords
    )
    draw.text((6, y), coord_text[:115], fill=(160, 0, 0), font=body_font)
    y += 18
    for line in textwrap.wrap(record.display_text, width=76)[:4]:
        draw.text((6, y), line, fill=(30, 30, 30), font=body_font)
        y += 16
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cell.save(output_path, quality=92)
    return cell


def make_contact_sheet(
    dataset: str,
    selected: list[tuple[str, AuditRecord]],
    output_dir: Path,
) -> None:
    if not selected:
        return
    cells = []
    samples_dir = output_dir / dataset / "samples"
    for index, (category, record) in enumerate(selected):
        safe_name = f"{index:03d}_{category}_{Path(record.filename).stem}.jpg"
        try:
            cells.append(
                render_sample(category, record, samples_dir / safe_name)
            )
        except Exception as exc:  # noqa: BLE001 - retain the remaining sheet.
            print(f"[warn] visualize failed {record.path}: {exc}", file=sys.stderr)
    if not cells:
        return
    columns = 4
    rows = math.ceil(len(cells) / columns)
    sheet = Image.new(
        "RGB",
        (columns * cells[0].width, rows * cells[0].height),
        (225, 225, 225),
    )
    for index, cell in enumerate(cells):
        sheet.paste(cell, ((index % columns) * cell.width, (index // columns) * cell.height))
    sheet.save(output_dir / dataset / "contact_sheet.jpg", quality=90)


def write_records(records: list[AuditRecord], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    fields = [
        "dataset",
        "path",
        "filename",
        "dataset_id",
        "seq_id",
        "status",
        "image_h",
        "image_w",
        "option_count",
        "with_coord_options",
        "without_coord_options",
        "coord_count",
        "unique_coord_count",
        "max_coords_per_option",
        "first_frame_visibility",
        "visible_hand_count",
        "first_frame_idx",
        "raw_first_frame_idx",
        "edge_coord",
        "multi_coord",
        "coords",
        "anomalies",
    ]
    with (output_dir / "records.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row["coords"] = json.dumps(record.coords, ensure_ascii=False)
            row["anomalies"] = ";".join(record.anomalies)
            writer.writerow({key: row[key] for key in fields})

    anomaly_records = [record for record in records if record.is_anomaly]
    with (output_dir / "anomalies.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in anomaly_records:
            row = asdict(record)
            row["coords"] = json.dumps(record.coords, ensure_ascii=False)
            row["anomalies"] = ";".join(record.anomalies)
            writer.writerow({key: row[key] for key in fields})


def build_summary(records: list[AuditRecord], datasets: list[str]) -> list[dict[str, Any]]:
    summary = []
    for dataset in datasets:
        items = [record for record in records if record.dataset == dataset]
        anomaly_counts = Counter(
            anomaly for record in items for anomaly in record.anomalies
        )
        summary.append(
            {
                "dataset": dataset,
                "files": len(items),
                "read_errors": sum(record.status != "ok" for record in items),
                "files_with_coord": sum(record.coord_count > 0 for record in items),
                "files_without_coord": sum(record.coord_count == 0 for record in items),
                "anomaly_files": sum(record.is_anomaly for record in items),
                "out_of_range_files": sum(
                    "coord_out_of_range" in record.anomalies for record in items
                ),
                "low_hand_visibility_files": sum(
                    "low_first_frame_hand_visibility" in record.anomalies
                    for record in items
                ),
                "no_valid_hand_bbox_files": sum(
                    "no_valid_first_frame_hand_bbox" in record.anomalies
                    for record in items
                ),
                "edge_coord_files": sum(record.edge_coord for record in items),
                "multi_coord_files": sum(record.multi_coord for record in items),
                "anomaly_counts": dict(sorted(anomaly_counts.items())),
            }
        )
    return summary


def write_summary(summary: list[dict[str, Any]], output_dir: Path) -> None:
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    csv_fields = [key for key in summary[0] if key != "anomaly_counts"] if summary else []
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({key: row[key] for key in csv_fields})

    lines = [
        "# First-frame coordinate audit",
        "",
        "| dataset | files | with coord | anomalies | out of range | low hand vis | no hand bbox |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['dataset']} | {row['files']} | {row['files_with_coord']} | "
            f"{row['anomaly_files']} | {row['out_of_range_files']} | "
            f"{row['low_hand_visibility_files']} | {row['no_valid_hand_bbox_files']} |"
        )
    lines.extend(["", "## Anomaly breakdown", ""])
    for row in summary:
        detail = ", ".join(
            f"{key}={value}" for key, value in row["anomaly_counts"].items()
        ) or "none"
        lines.append(f"- {row['dataset']}: {detail}")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.edge_threshold < 0.5:
        raise SystemExit("--edge-threshold must be in [0, 0.5)")
    if not 0.0 <= args.min_hand_visibility <= 1.0:
        raise SystemExit("--min-hand-visibility must be in [0, 1]")
    if args.samples_per_dataset < 0 or args.egodex_samples < 0:
        raise SystemExit("sample counts must be non-negative")

    records: list[AuditRecord] = []
    for dataset_index, dataset in enumerate(args.datasets):
        data_dir = args.root / dataset / args.split
        paths = sorted(data_dir.glob("*.h5"))
        if args.limit_per_dataset is not None:
            paths = paths[: args.limit_per_dataset]
        if not paths:
            print(f"[warn] no HDF5 files: {data_dir}", file=sys.stderr)
            continue
        print(f"[{dataset}] scanning {len(paths)} files", flush=True)
        dataset_records = []
        for index, path in enumerate(paths, start=1):
            dataset_records.append(
                scan_file(
                    dataset,
                    path,
                    edge_threshold=args.edge_threshold,
                    min_hand_visibility=args.min_hand_visibility,
                )
            )
            if args.progress_every > 0 and index % args.progress_every == 0:
                print(f"[{dataset}] {index}/{len(paths)}", flush=True)
        records.extend(dataset_records)

        if not args.no_visuals:
            sample_count = (
                args.egodex_samples if dataset in NO_COORD_EXPECTED else args.samples_per_dataset
            )
            selected = select_records(
                dataset_records,
                count=sample_count,
                seed=args.seed + dataset_index,
            )
            make_contact_sheet(dataset, selected, args.output)

    write_records(records, args.output)
    summary = build_summary(records, args.datasets)
    write_summary(summary, args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"Reports: {args.output.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
