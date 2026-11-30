#!/usr/bin/env python3
"""Rank and render qualitative ARCTIC all-gap infill comparisons.

The video uses the exact frozen manifest and cached predictions behind the
quantitative comparison.  Each selected two-sided gap is shown as RGB plus
fixed-C0 skeleton panels for GT, Ours regression/interpolation, HaWoR, and the
three Dyn-HaMR variants.  No model inference is run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.common import write_browser_compatible_rgb_video  # noqa: E402
from model.mano_endecoder import MANOEnDecoder  # noqa: E402
from script.eval_metrics.eval_arctic_regression_infill_metrics import (  # noqa: E402
    build_case_protocol,
    gt_joints_c0,
    params_to_joints,
    prediction_directory,
    prediction_params,
)
from script.eval_metrics.reconstruction_infill import (  # noqa: E402
    load_pt,
    resolve_image_paths,
)
from script.eval_metrics.score_dynhamr_full_infill import (  # noqa: E402
    prediction_joints as full_prediction_joints,
)
from script.eval_metrics.score_dynhamr_hmp_infill import (  # noqa: E402
    prediction_joints_c0 as hmp_prediction_joints,
)


EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
METHODS = (
    "ours_regression",
    "ours_interpolation",
    "hawor",
    "dynhamr_slerp",
    "dynhamr_hmp",
    "dynhamr_full",
)
LABELS = {
    "gt": "GT",
    "ours_regression": "Ours regression",
    "ours_interpolation": "Interpolation",
    "hawor": "HaWoR",
    "dynhamr_slerp": "Dyn SLERP",
    "dynhamr_hmp": "Dyn HMP",
    "dynhamr_full": "Dyn-HaMR full",
}
COLORS = {
    "gt": (42, 178, 75),
    "ours_regression": (221, 66, 55),
    "ours_interpolation": (238, 143, 38),
    "hawor": (61, 113, 212),
    "dynhamr_slerp": (139, 91, 203),
    "dynhamr_hmp": (182, 77, 168),
    "dynhamr_full": (31, 155, 164),
}
PANEL_W, PANEL_H = 480, 400


@dataclass
class Sources:
    comparison: Path
    manifest: Path
    ours_report: dict[str, Any]
    hawor_root: Path
    hmp_root: Path
    full_root: Path


@dataclass
class CaseData:
    row: dict[str, Any]
    gt: torch.Tensor
    predictions: dict[str, torch.Tensor]
    image_paths: list[str]
    masks: dict[str, torch.Tensor]
    boxes: torch.Tensor


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def latest_comparison() -> Path:
    candidates = list(
        (ROOT / "reports/arctic_regression_infill").glob(
            "**/arctic_allgap_infill_comparison.json"
        )
    )
    if not candidates:
        raise FileNotFoundError("No ARCTIC all-gap comparison report found")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def resolve_sources(path: Path) -> Sources:
    comparison = read_json(path)
    source_paths = {key: Path(value) for key, value in comparison["sources"].items()}
    ours_report = read_json(source_paths["ours"])
    hawor_report = read_json(source_paths["hawor"])
    hmp_metrics = source_paths["dynhamr_hmp"]
    full_metrics = source_paths["dynhamr_full"]
    manifest = Path(hawor_report["manifest"])
    if Path(read_json(hmp_metrics)["manifest"]) != manifest:
        raise RuntimeError("HMP and HaWoR manifests differ")
    if Path(read_json(full_metrics)["manifest"]) != manifest:
        raise RuntimeError("Full and HaWoR manifests differ")
    return Sources(
        comparison=path,
        manifest=manifest,
        ours_report=ours_report,
        hawor_root=source_paths["hawor"].parent,
        hmp_root=hmp_metrics.parent.parent / "hmp_predictions",
        full_root=full_metrics.parent.parent / "full_predictions",
    )


def row_masks(row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    length = int(row["length"])
    target = torch.zeros(length, 2, dtype=torch.bool)
    observed = torch.zeros_like(target)
    for side_index, side in enumerate(("left", "right")):
        target[row["target_indices"][side], side_index] = True
        observed[row["observed_indices"][side], side_index] = True
    return target, observed


def segment_signature(segment: dict[str, Any]) -> tuple[int, int, int, str]:
    return (
        int(segment["start"]),
        int(segment["end_exclusive"]),
        int(segment["side_index"]),
        str(segment["context"]),
    )


def load_case(
    sources: Sources,
    row: dict[str, Any],
    endecoder: MANOEnDecoder,
) -> CaseData:
    case_id = str(row["case_id"])
    ours_dir = prediction_directory(
        Path(sources.ours_report["source_run"]),
        case_id,
        str(sources.ours_report["prediction_name"]),
    )
    prediction = load_pt(ours_dir / "predict_output.pt")
    sample = load_pt(ours_dir / "sample.pt")
    gt, gt_finite = gt_joints_c0(sample, endecoder)
    protocol_row, masks = build_case_protocol(
        sample, prediction, gt_finite=gt_finite
    )
    expected = [segment_signature(value) for value in row["segments"]]
    actual = [segment_signature(value) for value in protocol_row["segments"]]
    if expected != actual:
        raise RuntimeError(f"{case_id}: regression and baseline segments differ")

    methods: dict[str, torch.Tensor] = {}
    for method, key in (
        ("regression", "ours_regression"),
        ("interpolation", "ours_interpolation"),
    ):
        params, valid = prediction_params(
            prediction,
            sample,
            protocol_row,
            masks["all_targets"],
            masks["observed"],
            method,
        )
        methods[key] = params_to_joints(endecoder, params, valid)

    hawor_path = (
        sources.hawor_root
        / "predictions"
        / f"seq_{row['seq']}"
        / "predict_output.pt"
    )
    hawor = load_pt(hawor_path)
    hawor_joints = torch.as_tensor(hawor["pred_joints_c0"]).float()
    hawor_valid = torch.as_tensor(hawor["valid"]).bool()
    hawor_joints[~hawor_valid] = float("nan")
    methods["hawor"] = hawor_joints

    hmp_path = sources.hmp_root / f"seq_{row['seq']}.npz"
    methods["dynhamr_slerp"] = hmp_prediction_joints(
        row, hmp_path, "slerp", endecoder
    )
    methods["dynhamr_hmp"] = hmp_prediction_joints(
        row, hmp_path, "hmp", endecoder
    )
    methods["dynhamr_full"] = full_prediction_joints(
        row, sources.full_root / f"seq_{row['seq']}.npz"
    )
    return CaseData(
        row=row,
        gt=gt,
        predictions=methods,
        image_paths=resolve_image_paths(sample, int(row["length"])),
        masks={key: value.detach().cpu() for key, value in masks.items()},
        boxes=torch.as_tensor(sample["bbx_xys"]).detach().cpu().float(),
    )


def gap_error(
    prediction: torch.Tensor,
    gt: torch.Tensor,
    segment: dict[str, Any],
) -> tuple[float | None, int]:
    start = int(segment["start"])
    end = int(segment["end_exclusive"])
    side = int(segment["side_index"])
    pred = prediction[start:end, side]
    truth = gt[start:end, side]
    valid = (
        torch.isfinite(pred).reshape(end - start, -1).all(-1)
        & torch.isfinite(truth).reshape(end - start, -1).all(-1)
    )
    if not bool(valid.any()):
        return None, 0
    error = torch.linalg.vector_norm(pred[valid] - truth[valid], dim=-1)
    return float(error.mean() * 1000.0), int(valid.sum())


def rank_candidates(
    sources: Sources,
    rows: list[dict[str, Any]],
    endecoder: MANOEnDecoder,
    min_length: int,
    max_length: int,
) -> list[dict[str, Any]]:
    ranked = []
    relevant = [
        row
        for row in rows
        if any(
            segment["context"] == "two_sided"
            and min_length <= int(segment["length"]) <= max_length
            for segment in row["segments"]
        )
    ]
    for position, row in enumerate(relevant, 1):
        data = load_case(sources, row, endecoder)
        for index, segment in enumerate(row["segments"]):
            length = int(segment["length"])
            if (
                segment["context"] != "two_sided"
                or not min_length <= length <= max_length
            ):
                continue
            errors, counts = {}, {}
            for method in METHODS:
                errors[method], counts[method] = gap_error(
                    data.predictions[method], data.gt, segment
                )
            if any(errors[method] is None or counts[method] != length for method in METHODS):
                continue
            ours = float(errors["ours_regression"])
            comparison = [
                float(errors[key])
                for key in ("ours_interpolation", "hawor", "dynhamr_full")
            ]
            gain_mean = float(np.mean(comparison)) - ours
            gain_best = min(comparison) - ours
            score = ours - 0.25 * gain_mean - 0.35 * min(length, 45)
            ranked.append(
                {
                    "case_id": str(row["case_id"]),
                    "seq": str(row["seq"]),
                    "source_sequence": str(row.get("source_sequence", "")),
                    "segment_index": index,
                    "start": int(segment["start"]),
                    "end_exclusive": int(segment["end_exclusive"]),
                    "side": ("left", "right")[int(segment["side_index"])],
                    "length": length,
                    "ours_gain_vs_mean_baseline_mm": gain_mean,
                    "ours_gain_vs_best_baseline_mm": gain_best,
                    "showcase_score": score,
                    "mpjpe_mm": errors,
                }
            )
        print(f"[arctic-vis-rank] {position}/{len(relevant)} {row['case_id']}", flush=True)
    return sorted(ranked, key=lambda value: float(value["showcase_score"]))


def diverse_top(ranked: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    selected, seen = [], set()
    for value in ranked:
        source = value["source_sequence"]
        if source in seen:
            continue
        selected.append(value)
        seen.add(source)
        if len(selected) == count:
            break
    return selected


def write_ranking(path: Path, ranked: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema": "arctic_infill_visual_candidates_v1", "candidates": ranked},
                   indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# ARCTIC infill visualization candidates",
        "",
        (
            "Lower showcase score is preferred; candidates require complete "
            "predictions from every method."
        ),
        "",
        "| Rank | Case:gap | Frames | Side | Ours | Interp | HaWoR | Dyn full | Gain vs mean |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(ranked[:30], 1):
        metric = row["mpjpe_mm"]
        lines.append(
            f"| {index} | `{row['case_id']}:{row['segment_index']}` | "
            f"{row['start']}:{row['end_exclusive']} ({row['length']}) | {row['side']} | "
            f"{metric['ours_regression']:.1f} | {metric['ours_interpolation']:.1f} | "
            f"{metric['hawor']:.1f} | {metric['dynhamr_full']:.1f} | "
            f"{row['ours_gain_vs_mean_baseline_mm']:.1f} |"
        )
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def project(
    point: np.ndarray,
    bounds: tuple[float, float, float, float],
    rect: tuple[int, int, int, int],
) -> tuple[int, int]:
    x0, x1, y0, y1 = bounds
    left, top, width, height = rect
    u = left + int(np.clip((point[0] - x0) / (x1 - x0), 0, 1) * width)
    v = top + height - int(np.clip((point[1] - y0) / (y1 - y0), 0, 1) * height)
    return u, v


def draw_pose(
    image: np.ndarray,
    joints: np.ndarray,
    axes: tuple[int, int],
    bounds: tuple[float, float, float, float],
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    if not np.isfinite(joints).all():
        return
    points = [project(joints[index, list(axes)], bounds, rect) for index in range(21)]
    for parent, child in EDGES:
        cv2.line(image, points[parent], points[child], color, thickness, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, max(2, thickness), color, -1, cv2.LINE_AA)


def draw_trajectory(
    image: np.ndarray,
    wrists: np.ndarray,
    axes: tuple[int, int],
    bounds: tuple[float, float, float, float],
    rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    finite = np.isfinite(wrists).all(axis=-1)
    runs: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for point, valid in zip(wrists, finite):
        if valid:
            current.append(project(point[list(axes)], bounds, rect))
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    for run in runs:
        if len(run) > 1:
            cv2.polylines(image, [np.asarray(run)], False, color, 1, cv2.LINE_AA)


def view_bounds(
    data: CaseData,
    segment: dict[str, Any],
    clip_start: int,
    clip_end: int,
) -> dict[str, tuple[float, float, float, float]]:
    side = int(segment["side_index"])
    arrays = [data.gt[clip_start:clip_end, side].numpy()]
    arrays.extend(value[clip_start:clip_end, side].numpy() for value in data.predictions.values())
    points = np.concatenate(arrays, axis=0).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=-1)]
    result = {}
    for name, axes in (("xy", (0, 1)), ("xz", (0, 2))):
        values = points[:, list(axes)]
        low, high = np.percentile(values, [1, 99], axis=0)
        center = (low + high) * 0.5
        half = max(float(np.max(high - low)) * 0.60, 0.12)
        result[name] = (
            float(center[0] - half), float(center[0] + half),
            float(center[1] - half), float(center[1] + half),
        )
    return result


def letterbox(
    image: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, float, int, int]:
    output = np.full((height, width, 3), 245, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)))
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    output[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return output, scale, x, y


def frame_status(
    data: CaseData, frame: int, side: int
) -> tuple[str, tuple[int, int, int], str]:
    side_label = ("LEFT", "RIGHT")[side]
    if bool(data.masks["observed"][frame, side]):
        return "observed", (55, 125, 225), f"{side_label}: DETECTED / MODEL INPUT"
    if bool(data.masks["true_offimage"][frame, side]):
        return "offimage", (228, 63, 58), f"{side_label}: OFF-IMAGE TARGET / NO INPUT"
    if bool(data.masks["detector_missing"][frame, side]):
        return (
            "detector_missing",
            (157, 78, 205),
            f"{side_label}: DETECTOR MISS TARGET / NO INPUT",
        )
    if bool(data.masks["all_targets"][frame, side]):
        return "target", (228, 63, 58), f"{side_label}: MISSING TARGET / NO INPUT"
    return "other", (115, 115, 115), f"{side_label}: OTHER CONTEXT"


def draw_timeline(
    panel: np.ndarray,
    data: CaseData,
    frame: int,
    side: int,
    clip_start: int,
    clip_end: int,
) -> None:
    left, right = 12, PANEL_W - 12
    top, height = PANEL_H - 31, 13
    width = right - left
    count = clip_end - clip_start
    for local, source_frame in enumerate(range(clip_start, clip_end)):
        status, color, _ = frame_status(data, source_frame, side)
        if status == "other":
            color = (170, 170, 170)
        x0 = left + round(local * width / count)
        x1 = left + round((local + 1) * width / count)
        cv2.rectangle(panel, (x0, top), (max(x0 + 1, x1), top + height), color, -1)
    marker = left + round((frame - clip_start + 0.5) * width / count)
    cv2.line(panel, (marker, top - 4), (marker, top + height + 4), (255, 220, 40), 3)
    cv2.putText(
        panel, "blue=detected  red=off-image  purple=detector miss",
        (12, PANEL_H - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.37,
        (255, 255, 255), 1, cv2.LINE_AA,
    )


def rgb_panel(
    data: CaseData,
    frame: int,
    segment: dict[str, Any],
    clip_start: int,
    clip_end: int,
) -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), 245, dtype=np.uint8)
    bgr = cv2.imread(data.image_paths[frame], cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(data.image_paths[frame])
    panel_value, scale, offset_x, offset_y = letterbox(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), PANEL_W, PANEL_H
    )
    panel[:] = panel_value
    side = int(segment["side_index"])
    status, status_color, status_label = frame_status(data, frame, side)
    if status == "observed":
        center_x, center_y, size = data.boxes[frame, side].tolist()
        if all(math.isfinite(value) for value in (center_x, center_y, size)) and size > 0:
            x0 = round(offset_x + (center_x - size * 0.5) * scale)
            y0 = round(offset_y + (center_y - size * 0.5) * scale)
            x1 = round(offset_x + (center_x + size * 0.5) * scale)
            y1 = round(offset_y + (center_y + size * 0.5) * scale)
            cv2.rectangle(panel, (x0, y0), (x1, y1), status_color, 3, cv2.LINE_AA)
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (PANEL_W, 58), (15, 15, 15), -1)
    panel = cv2.addWeighted(overlay, 0.72, panel, 0.28, 0)
    cv2.putText(
        panel, "ARCTIC RGB", (12, 23), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"frame {frame} | {status_label}", (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX, 0.43, status_color, 1, cv2.LINE_AA,
    )
    overlay = panel.copy()
    cv2.rectangle(
        overlay, (0, PANEL_H - 38), (PANEL_W, PANEL_H), (15, 15, 15), -1
    )
    panel = cv2.addWeighted(overlay, 0.76, panel, 0.24, 0)
    draw_timeline(panel, data, frame, side, clip_start, clip_end)
    return panel


def method_panel(
    data: CaseData,
    method: str,
    frame: int,
    segment: dict[str, Any],
    clip_start: int,
    bounds: dict[str, tuple[float, float, float, float]],
) -> np.ndarray:
    side = int(segment["side_index"])
    status, _status_color, _status_label = frame_status(data, frame, side)
    background = {
        "observed": (244, 248, 255),
        "offimage": (255, 245, 245),
        "detector_missing": (252, 245, 255),
        "target": (255, 245, 245),
    }.get(status, (250, 250, 250))
    panel = np.full((PANEL_H, PANEL_W, 3), background, dtype=np.uint8)
    prediction = data.gt if method == "gt" else data.predictions[method]
    color = COLORS[method]
    error, _ = gap_error(prediction[frame:frame + 1], data.gt[frame:frame + 1], {
        "start": 0, "end_exclusive": 1, "side_index": side
    })
    title = LABELS[method]
    subtitle = (
        "GT reference"
        if method == "gt"
        else f"MPJPE {error:.1f} mm"
        if error is not None
        else "invalid"
    )
    cv2.putText(panel, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    cv2.putText(
        panel, subtitle, (12, 46), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (55, 55, 55), 1, cv2.LINE_AA,
    )
    views = (("xy", (0, 1), (12, 72, 218, 300)), ("xz", (0, 2), (250, 72, 218, 300)))
    for name, axes, rect in views:
        cv2.rectangle(
            panel, (rect[0], rect[1]),
            (rect[0] + rect[2], rect[1] + rect[3]), (205, 205, 205), 1,
        )
        cv2.putText(
            panel, name.upper(), (rect[0] + 5, rect[1] + 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA,
        )
        draw_trajectory(
            panel, data.gt[clip_start:frame + 1, side, 0].numpy(),
            axes, bounds[name], rect, (151, 215, 163),
        )
        if method != "gt":
            draw_trajectory(
                panel, prediction[clip_start:frame + 1, side, 0].numpy(),
                axes, bounds[name], rect, color,
            )
        draw_pose(panel, data.gt[frame, side].numpy(), axes, bounds[name], rect, COLORS["gt"], 2)
        if method != "gt":
            draw_pose(panel, prediction[frame, side].numpy(), axes, bounds[name], rect, color, 2)
    return panel


def render_gap(
    data: CaseData,
    segment_index: int,
    output_dir: Path,
    context: int,
    frame_stride: int,
    fps: float,
) -> Path:
    segment = data.row["segments"][segment_index]
    start, end = int(segment["start"]), int(segment["end_exclusive"])
    clip_start = max(0, start - context)
    clip_end = min(int(data.row["length"]), end + context)
    bounds = view_bounds(data, segment, clip_start, clip_end)
    frames = list(range(clip_start, clip_end, frame_stride))
    rendered = []
    panel_methods = ("gt", *METHODS)
    for position, frame in enumerate(frames, 1):
        panels = [rgb_panel(data, frame, segment, clip_start, clip_end)]
        panels.extend(
            method_panel(data, method, frame, segment, clip_start, bounds)
            for method in panel_methods
        )
        top = np.concatenate(panels[:4], axis=1)
        bottom = np.concatenate(panels[4:8], axis=1)
        body = np.concatenate((top, bottom), axis=0)
        canvas = np.zeros((body.shape[0] + 58, body.shape[1], 3), dtype=np.uint8)
        canvas[58:] = body
        side_label = ("left", "right")[int(segment["side_index"])]
        header = (
            f"{data.row['case_id']} gap {segment_index} | {side_label} | "
            f"target {start}:{end}"
        )
        cv2.putText(
            canvas, header, (500, 23), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (255, 255, 255), 2, cv2.LINE_AA,
        )
        _status, status_color, status_label = frame_status(
            data, frame, int(segment["side_index"])
        )
        cv2.putText(
            canvas, status_label, (650, 48), cv2.FONT_HERSHEY_SIMPLEX,
            0.58, status_color, 2, cv2.LINE_AA,
        )
        rendered.append(canvas)
        if position == 1 or position == len(frames) or position % 20 == 0:
            print(f"[arctic-vis] {position}/{len(frames)} frame={frame}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{data.row['case_id']}_gap{segment_index:03d}_{start}_{end}.mp4"
    write_browser_compatible_rgb_video(output, rendered, fps)
    errors = {
        method: gap_error(value, data.gt, segment)[0]
        for method, value in data.predictions.items()
    }
    output.with_suffix(".json").write_text(
        json.dumps({
            "case_id": data.row["case_id"], "segment_index": segment_index,
            "segment": segment, "rendered_frames": frames, "mpjpe_mm": errors,
            "video": str(output.resolve()),
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"[arctic-vis] wrote {output}", flush=True)
    return output


def parse_gap(value: str) -> tuple[str, int]:
    case_id, separator, index = value.rpartition(":")
    if not separator or not case_id:
        raise argparse.ArgumentTypeError("Expected CASE_ID:SEGMENT_INDEX")
    try:
        return case_id.removeprefix("seq_"), int(index)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Segment index must be an integer") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--gap", action="append", type=parse_gap, default=[])
    parser.add_argument("--auto-count", type=int, default=3)
    parser.add_argument("--min-gap-length", type=int, default=8)
    parser.add_argument("--max-gap-length", type=int, default=60)
    parser.add_argument("--rank-only", action="store_true")
    parser.add_argument("--context", type=int, default=8)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mano-assets-root", type=Path, default=ROOT / "assets/mano_v1_2")
    args = parser.parse_args()
    args.comparison = (args.comparison or latest_comparison()).expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = args.comparison.parent / "visualizations/allgap_methods"
    args.output_dir = args.output_dir.expanduser().resolve()
    args.mano_assets_root = args.mano_assets_root.expanduser().resolve()
    if args.auto_count <= 0 or args.min_gap_length <= 0:
        parser.error("--auto-count and --min-gap-length must be positive")
    if args.max_gap_length < args.min_gap_length:
        parser.error("--max-gap-length must be >= --min-gap-length")
    if args.context < 0 or args.frame_stride <= 0 or args.fps <= 0:
        parser.error("context >= 0, frame-stride > 0, and fps > 0 are required")
    return args


def main() -> None:
    args = parse_args()
    sources = resolve_sources(args.comparison)
    manifest = read_json(sources.manifest)
    rows = list(manifest["sequences"])
    by_case = {str(row["case_id"]).removeprefix("seq_"): row for row in rows}
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).cpu().eval()
    requested = list(args.gap)
    if not requested:
        ranking_path = args.output_dir / "candidate_ranking.json"
        ranked = rank_candidates(
            sources, rows, endecoder, args.min_gap_length, args.max_gap_length
        )
        write_ranking(ranking_path, ranked)
        selected = diverse_top(ranked, args.auto_count)
        requested = [
            (row["case_id"].removeprefix("seq_"), row["segment_index"])
            for row in selected
        ]
        print(f"[arctic-vis] ranking: {ranking_path.with_suffix('.md')}", flush=True)
    if args.rank_only:
        return
    cache: dict[str, CaseData] = {}
    for case_id, segment_index in requested:
        if case_id not in by_case:
            raise KeyError(f"Unknown case: {case_id}")
        if case_id not in cache:
            cache[case_id] = load_case(sources, by_case[case_id], endecoder)
        data = cache[case_id]
        if not 0 <= segment_index < len(data.row["segments"]):
            raise IndexError(f"{case_id}: segment index {segment_index} is out of range")
        if data.row["segments"][segment_index]["context"] != "two_sided":
            raise ValueError(f"{case_id}:{segment_index} is not a two-sided gap")
        render_gap(
            data, segment_index, args.output_dir, args.context,
            args.frame_stride, args.fps,
        )


if __name__ == "__main__":
    main()
