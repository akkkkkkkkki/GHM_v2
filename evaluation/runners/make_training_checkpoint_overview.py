#!/usr/bin/env python3
"""Summarize monitored checkpoints using official-v7 common70 metrics."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.auto_eval_best_keeper import composite_score  # noqa: E402


DEFAULT_RUNS_ROOT = Path("/inspire/hdd/global_user/ky26130/outputs/runs")
DEFAULT_REPORT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/reports"
)
OFFICIAL_METRIC_KEYS = ("mpjpe", "pa_mpjpe", "w_mpjpe", "wa_mpjpe")
STEP_PATTERN = re.compile(r"step0*(\d+)")


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def read_pool(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = raw.split("\t")
        if len(fields) < 3:
            raise ValueError(f"Malformed pool row {path}:{line_number}: {raw!r}")
        key, run_name, cutover = fields[:3]
        rows.append(
            {
                "key": key,
                "run_name": run_name,
                "official_v7_min_step": int(cutover),
            }
        )
    return rows


def report_metrics(report: dict[str, Any]) -> dict[str, float | int | None]:
    metrics = report.get("metrics", {})
    detected = metrics.get("detected_only", {}) if isinstance(metrics, dict) else {}
    both = detected.get("both", {}) if isinstance(detected, dict) else {}
    scopes = report.get("comparison_scopes", {})
    scope_both = scopes.get("both", {}) if isinstance(scopes, dict) else {}
    world = (
        scope_both.get("world_grounded_shared_yolo", {})
        if isinstance(scope_both, dict)
        else {}
    )
    ours_world = world.get("ours_native_c0", {}) if isinstance(world, dict) else {}
    return {
        "valid_hand_frames": both.get("valid_hand_frames"),
        "mpjpe_mm": both.get("mpjpe_mm"),
        "root_mpjpe_mm": both.get("root_relative_mpjpe_mm"),
        "pa_mpjpe_mm": both.get("pa_mpjpe_mm"),
        "w_mpjpe_mm": ours_world.get("w_mpjpe_mm"),
        "wa_mpjpe_mm": ours_world.get("wa_mpjpe_mm"),
        "accel_error_mps2": both.get("accel_error_mps2"),
    }


def step_from_path(path: Path) -> int | None:
    match = STEP_PATTERN.search(path.stem)
    return int(match.group(1)) if match else None


def checkpoint_files(run_dir: Path) -> dict[int, list[Path]]:
    roots = (
        run_dir / "checkpoints/eval_keep/official_v7_best3",
        run_dir / "auto_eval/best_keeper_official_v7/candidates",
        run_dir / "checkpoints/eval_keep/best3",
        run_dir / "checkpoints/recovery",
        run_dir / "auto_eval/snapshots",
    )
    result: dict[int, list[Path]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.ckpt")):
            step = step_from_path(path)
            if step is not None:
                result.setdefault(step, []).append(path)
    return result


def preferred_checkpoint(paths: list[Path]) -> Path | None:
    priorities = (
        "/checkpoints/eval_keep/official_v7_best3/",
        "/checkpoints/eval_keep/best3/",
        "/auto_eval/best_keeper_official_v7/candidates/",
        "/checkpoints/recovery/",
        "/auto_eval/snapshots/",
    )
    for marker in priorities:
        for path in paths:
            if marker in str(path):
                return path
    return paths[0] if paths else None


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def summarize_run(pool_row: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    run_dir = runs_root / pool_row["run_name"]
    metrics_path = run_dir / "auto_eval/official_v7/metrics.json"
    metrics_payload = read_json(metrics_path)
    reports: dict[int, dict[str, Any]] = {}
    for report in metrics_payload.get("reports", []):
        if isinstance(report, dict) and isinstance(report.get("step"), int):
            reports[int(report["step"])] = report

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for step, report in reports.items():
        score_result = composite_score(report, metric_keys=OFFICIAL_METRIC_KEYS)
        if score_result is not None:
            scored.append((float(score_result[0]), step, report))
    scored.sort(key=lambda item: (item[0], -item[1]))

    files = checkpoint_files(run_dir)
    available_steps = sorted(files)
    official_keeper = read_json(
        run_dir / "auto_eval/best_keeper_official_v7/state.json"
    )
    configured_keys = tuple(
        official_keeper.get("score_definition", {}).get("metrics", [])
    )
    keeper_config_ok = configured_keys == OFFICIAL_METRIC_KEYS

    result: dict[str, Any] = {
        **pool_row,
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "evaluated_steps": sorted(reports),
        "available_checkpoint_steps": available_steps,
        "latest_evaluated_step": max(reports) if reports else None,
        "latest_available_checkpoint_step": max(available_steps) if available_steps else None,
        "official_keeper_metric_keys": list(configured_keys),
        "official_keeper_config_ok": keeper_config_ok,
        "official_keeper_status": official_keeper.get("status"),
        "best": None,
        "top3": [],
    }
    for score, step, report in scored[:3]:
        checkpoint = preferred_checkpoint(files.get(step, []))
        entry = {
            "step": step,
            "score": score,
            "metrics": report_metrics(report),
            "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "report": report.get("report"),
        }
        result["top3"].append(entry)
    if result["top3"]:
        result["best"] = result["top3"][0]
    return result


def fmt_step(value: int | None) -> str:
    if value is None:
        return "—"
    return f"{value // 1000}k" if value % 1000 == 0 else str(value)


def fmt_number(value: Any, digits: int = 2) -> str:
    number = as_float(value)
    return "—" if number is None else f"{number:.{digits}f}"


def render_markdown(payload: dict[str, Any]) -> str:
    ranked = [row for row in payload["runs"] if row.get("best") is not None]
    ranked.sort(key=lambda row: row["best"]["score"])
    missing = [row for row in payload["runs"] if row.get("best") is None]

    lines = [
        "# Training checkpoint overview — HOT3D common70 official v7",
        "",
        f"Updated: `{payload['updated_utc']}`",
        "",
        (
            "Score is the weighted geometric mean of Ours/HandFlow ratios for "
            "official-v7 MPJPE, PA-MPJPE, W-MPJPE and WA-MPJPE across Both/Left/Right. "
            "Lower is better; `<1` means better than HandFlow on the composite. "
            "Acceleration is shown but is not part of this official-v7 score."
        ),
        "",
        "## Ranked checkpoints",
        "",
        "| Rank | Run | Eval range | Best | Score ↓ | MPJPE ↓ | PA ↓ | W ↓ | WA ↓ | Accel ↓ | Official top-3 | Checkpoint |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for rank, row in enumerate(ranked, 1):
        best = row["best"]
        metrics = best["metrics"]
        evaluated = row["evaluated_steps"]
        eval_range = (
            f"{fmt_step(min(evaluated))}–{fmt_step(max(evaluated))} ({len(evaluated)})"
            if evaluated
            else "—"
        )
        top3 = ", ".join(fmt_step(item["step"]) for item in row["top3"])
        checkpoint = "yes" if best.get("checkpoint") else "**missing**"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(rank),
                    f"`{row['key']}`",
                    eval_range,
                    fmt_step(best["step"]),
                    fmt_number(best["score"], 4),
                    fmt_number(metrics.get("mpjpe_mm")),
                    fmt_number(metrics.get("pa_mpjpe_mm")),
                    fmt_number(metrics.get("w_mpjpe_mm")),
                    fmt_number(metrics.get("wa_mpjpe_mm")),
                    fmt_number(metrics.get("accel_error_mps2")),
                    top3,
                    checkpoint,
                ]
            )
            + " |"
        )

    if missing:
        lines.extend(
            [
                "",
                "## Missing official-v7 checkpoint metrics",
                "",
            ]
        )
        for row in missing:
            lines.append(
                f"- `{row['key']}`: no scored official-v7 report under `{row['metrics_path']}`."
            )

    broken_keeper = [
        row
        for row in payload["runs"]
        if row["official_keeper_metric_keys"]
        and not row["official_keeper_config_ok"]
    ]
    lines.extend(
        [
            "",
            "## Checkpoint paths for the leading candidates",
            "",
        ]
    )
    for row in ranked[:5]:
        best = row["best"]
        lines.append(
            f"- `{row['key']}` {fmt_step(best['step'])}: `{best.get('checkpoint') or 'MISSING'}`"
        )

    lines.extend(
        [
            "",
            "## Keeper audit",
            "",
            (
                f"- `{len(broken_keeper)}` run(s) have an older official keeper configuration "
                "that still requests acceleration; those reports cannot be scored by that daemon. "
                "The ranking above recomputes the intended four-metric official-v7 score directly."
                if broken_keeper
                else "- All official keepers use the intended four-metric official-v7 score."
            ),
        ]
    )
    if broken_keeper:
        lines.append(
            "- Affected runs: "
            + ", ".join(f"`{row['key']}`" for row in broken_keeper)
            + "."
        )
    lines.extend(
        [
            "- HandFlow reference used by every report: MPJPE 24.51 mm, PA-MPJPE 5.45 mm, W-MPJPE 39.66 mm, WA-MPJPE 14.77 mm (Both).",
            "- This overview ranks existing held-out common70 results. Selecting a finetune start from it is model selection on common70; for the final HandFlow-style adaptation claim, freeze the chosen start before training on other263 and do not select the final finetuned checkpoint on common70.",
            "",
            f"Machine-readable report: `{payload['json_path']}`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool",
        type=Path,
        default=ROOT_DIR / "script/0916_training_watcher_pool.tsv",
    )
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_REPORT_ROOT / "training_checkpoint_official_v7_overview.md",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_REPORT_ROOT / "training_checkpoint_official_v7_overview.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs = [summarize_run(row, args.runs_root) for row in read_pool(args.pool)]
    payload = {
        "schema": "genhand_training_checkpoint_overview_v1",
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pool": str(args.pool.resolve()),
        "runs_root": str(args.runs_root.resolve()),
        "score_metric_keys": list(OFFICIAL_METRIC_KEYS),
        "runs": runs,
        "json_path": str(args.output_json.resolve()),
    }
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(render_markdown(payload), encoding="utf-8")
    print(args.output_md)
    print(args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
