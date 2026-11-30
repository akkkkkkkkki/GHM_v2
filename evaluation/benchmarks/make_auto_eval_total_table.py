#!/usr/bin/env python3
"""Build a cross-run auto-eval table with per-hand metrics.

The checkpoint watcher already writes a flattened ``metrics.csv`` per run, but
that file is intentionally machine-oriented and contains many implementation
keys.  This report keeps the paper-style metrics together and makes the hand
and protocol explicit:

* one long CSV row per run/checkpoint/protocol/hand;
* a readable Markdown report with latest values and recent trends;
* a small self-contained HTML viewer for the complete CSV-sized table.

W/WA in the primary columns are the model's native-C0 metrics (the "naive C0"
route requested for this summary).  GT-ext-C0 W/WA are included separately
because they use a different, evaluator-side coordinate construction.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import sys
from pathlib import Path
from typing import Any, Iterable


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


PROTOCOLS = (
    ("detector", "detected_only", "world_grounded_shared_yolo", "Detector bbox"),
    ("all_gt", "all_gt_oracle_bbox", "world_grounded_all_gt", "GT bbox"),
)
HANDS = ("both", "left", "right")

CSV_FIELDS = (
    "run",
    "step",
    "protocol",
    "hand",
    "valid_frames",
    "valid_accel_triplets",
    "detection_recall",
    "mpvpe_abs_mm",
    "mpvpe_root_mm",
    "mpjpe_abs_mm",
    "mpjpe_root_mm",
    "pa_mpjpe_mm",
    "w_mpjpe_mm_gt_ext_c0",
    "wa_mpjpe_mm_gt_ext_c0",
    "cam_rte_percent",
    "accel_mps2",
    "pa_auc_0_50",
    "native_c0_w_mpjpe_mm",
    "native_c0_wa_mpjpe_mm",
    "report",
)

DISPLAY_FIELDS = (
    ("Valid", "valid_frames", "int"),
    ("MPVPE abs", "mpvpe_abs_mm", "mm"),
    ("MPVPE root", "mpvpe_root_mm", "mm"),
    ("MPJPE abs", "mpjpe_abs_mm", "mm"),
    ("MPJPE root", "mpjpe_root_mm", "mm"),
    ("PA-MPJPE", "pa_mpjpe_mm", "mm"),
    ("W-MPJPE\nNaive C0", "native_c0_w_mpjpe_mm", "mm"),
    ("WA-MPJPE\nNaive C0", "native_c0_wa_mpjpe_mm", "mm"),
    ("W-MPJPE\nGT-ext C0", "w_mpjpe_mm_gt_ext_c0", "mm"),
    ("WA-MPJPE\nGT-ext C0", "wa_mpjpe_mm_gt_ext_c0", "mm"),
    ("Cam RTE", "cam_rte_percent", "pct"),
    ("Accel", "accel_mps2", "accel"),
    ("PA-AUC", "pa_auc_0_50", "auc"),
)

COMPARISON_METRICS = (
    ("MPJPE", "mpjpe_mm", "mm", False),
    ("Root-MPJPE", "root_mpjpe_mm", "mm", False),
    ("PA-MPJPE", "pa_mpjpe_mm", "mm", False),
    ("W-MPJPE (naive C0)", "w_mpjpe_mm", "mm", False),
    ("WA-MPJPE (naive C0)", "wa_mpjpe_mm", "mm", False),
    ("Accel", "accel_mps2", "m/s²", False),
    ("Cam RTE", "cam_rte_percent", "%", False),
    ("PA-AUC", "pa_auc_0_50", "", True),
)

COMPARISON_CSV_FIELDS = (
    "run",
    "step",
    "hand",
    "valid_frames",
    *(
        f"{key}_{suffix}"
        for _, key, _, _ in COMPARISON_METRICS
        for suffix in ("ours", "handflow", "delta")
    ),
)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, type=Path)
    parser.add_argument(
        "--label",
        action="append",
        help="Short label for each --run-dir; repeat in the same order.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        required=True,
        help="Output path without the .csv/.md/.html suffixes.",
    )
    parser.add_argument(
        "--recent",
        type=int,
        default=10,
        help="Number of recent checkpoints shown per run/protocol in Markdown.",
    )
    parser.add_argument("--min-step", type=int, default=10000)
    parser.add_argument("--step-interval", type=int, default=10000)
    return parser.parse_args()


def short_label(run_dir: Path) -> str:
    name = run_dir.name
    replacements = (
        ("_xperience_no_show3d_sliding10_frame_scene_abs_go_", " "),
        ("_xperience_no_show3d_sliding10_frame_scene_", " "),
        ("_xperience_holoassist_lt120_frame_scene_abs_go_", " "),
    )
    for old, new in replacements:
        if old in name:
            prefix, suffix = name.split(old, 1)
            return f"{prefix} {suffix}".strip()
    return name


def number(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_rows(run_dir: Path, label: str) -> list[dict[str, Any]]:
    metrics_path = run_dir / "auto_eval/metrics.json"
    payload = load_json(metrics_path)
    reports = payload.get("reports")
    if not isinstance(reports, list):
        raise ValueError(f"{metrics_path} has no reports list")
    rows: list[dict[str, Any]] = []
    for report in reports:
        if not isinstance(report, dict):
            continue
        step = number(report.get("step"))
        if not isinstance(step, int):
            continue
        for protocol, metric_key, native_key, _ in PROTOCOLS:
            protocol_metrics = report.get("metrics", {}).get(metric_key)
            scopes = report.get("comparison_scopes", {})
            if not isinstance(protocol_metrics, dict):
                continue
            if not isinstance(scopes, dict):
                scopes = {}
            for hand in HANDS:
                values = protocol_metrics.get(hand)
                if not isinstance(values, dict):
                    continue
                scope = scopes.get(hand) if isinstance(scopes.get(hand), dict) else {}
                world = scope.get(native_key) if isinstance(scope, dict) else {}
                native = world.get("ours_native_c0") if isinstance(world, dict) else {}
                if not isinstance(native, dict):
                    native = {}
                row: dict[str, Any] = {
                    "run": label,
                    "step": step,
                    "protocol": protocol,
                    "hand": hand,
                    "valid_frames": number(values.get("valid_hand_frames")),
                    "valid_accel_triplets": number(values.get("valid_accel_triplets")),
                    "detection_recall": number(values.get("detection_recall")),
                    "mpvpe_abs_mm": number(values.get("mpvpe_mm")),
                    "mpvpe_root_mm": number(values.get("root_relative_mpvpe_mm")),
                    "mpjpe_abs_mm": number(values.get("mpjpe_mm")),
                    "mpjpe_root_mm": number(values.get("root_relative_mpjpe_mm")),
                    "pa_mpjpe_mm": number(values.get("pa_mpjpe_mm")),
                    "w_mpjpe_mm_gt_ext_c0": number(values.get("w_mpjpe_mm")),
                    "wa_mpjpe_mm_gt_ext_c0": number(values.get("wa_mpjpe_mm")),
                    "cam_rte_percent": number(values.get("rte_percent")),
                    "accel_mps2": number(values.get("accel_error_mps2")),
                    "pa_auc_0_50": number(values.get("pa_auc_0_50")),
                    "native_c0_w_mpjpe_mm": number(native.get("w_mpjpe_mm")),
                    "native_c0_wa_mpjpe_mm": number(native.get("wa_mpjpe_mm")),
                    "report": report.get("report", ""),
                }
                rows.append(row)
    rows.sort(key=lambda row: (str(row["run"]), int(row["step"]), str(row["protocol"]), HANDS.index(str(row["hand"]))))
    return rows


def mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def extract_comparison_rows(run_dir: Path, label: str) -> list[dict[str, Any]]:
    """Extract detector-mask Ours/HandFlow rows with matching metric routes.

    Camera-space reconstruction/temporal metrics use the shared-YOLO mask for
    both methods. W/WA deliberately use Ours native-C0 versus HandFlow native
    ViPE world on that same mask.
    """
    payload = load_json(run_dir / "auto_eval/metrics.json")
    rows: list[dict[str, Any]] = []
    for report in payload.get("reports", []):
        if not isinstance(report, dict):
            continue
        step = number(report.get("step"))
        if not isinstance(step, int):
            continue
        detected = mapping(mapping(report.get("metrics")).get("detected_only"))
        scopes = mapping(report.get("comparison_scopes"))
        for hand in HANDS:
            ours = mapping(detected.get(hand))
            scope = mapping(scopes.get(hand))
            handflow = mapping(scope.get("handflow_shared_yolo"))
            hf_camera = mapping(mapping(handflow.get("coordinates")).get("camera"))
            world = mapping(scope.get("world_grounded_shared_yolo"))
            ours_native = mapping(world.get("ours_native_c0"))
            hf_native = mapping(world.get("handflow_native_vipe_world"))
            if not ours or not handflow:
                continue
            row: dict[str, Any] = {
                "run": label,
                "step": step,
                "hand": hand,
                "valid_frames": number(ours.get("valid_hand_frames")),
                "mpjpe_mm_ours": number(ours.get("mpjpe_mm")),
                "mpjpe_mm_handflow": number(handflow.get("mpjpe_mm")),
                "root_mpjpe_mm_ours": number(ours.get("root_relative_mpjpe_mm")),
                "root_mpjpe_mm_handflow": number(hf_camera.get("root_relative_mpjpe_mm")),
                "pa_mpjpe_mm_ours": number(ours.get("pa_mpjpe_mm")),
                "pa_mpjpe_mm_handflow": number(handflow.get("pa_mpjpe_mm")),
                "w_mpjpe_mm_ours": number(ours_native.get("w_mpjpe_mm")),
                "w_mpjpe_mm_handflow": number(hf_native.get("w_mpjpe_mm")),
                "wa_mpjpe_mm_ours": number(ours_native.get("wa_mpjpe_mm")),
                "wa_mpjpe_mm_handflow": number(hf_native.get("wa_mpjpe_mm")),
                "accel_mps2_ours": number(ours.get("accel_error_mps2")),
                "accel_mps2_handflow": number(handflow.get("accel_error_mps2")),
                "cam_rte_percent_ours": number(ours.get("rte_percent")),
                "cam_rte_percent_handflow": number(handflow.get("rte_percent")),
                "pa_auc_0_50_ours": number(ours.get("pa_auc_0_50")),
                "pa_auc_0_50_handflow": number(hf_camera.get("pa_auc_0_50")),
            }
            for _, key, _, _ in COMPARISON_METRICS:
                ours_value = row.get(f"{key}_ours")
                hf_value = row.get(f"{key}_handflow")
                row[f"{key}_delta"] = (
                    float(ours_value) - float(hf_value)
                    if ours_value is not None and hf_value is not None
                    else None
                )
            rows.append(row)
    rows.sort(key=lambda row: (str(row["run"]), int(row["step"]), HANDS.index(str(row["hand"]))))
    return rows


def csv_value(value: Any) -> Any:
    return "" if value is None else value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in CSV_FIELDS})


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {field: csv_value(row.get(field)) for field in COMPARISON_CSV_FIELDS}
            )


def fmt(value: Any, kind: str) -> str:
    if value is None or value == "":
        return "—"
    if kind == "int":
        return f"{int(value)}"
    if kind == "pct":
        return f"{float(value):.2f}"
    if kind == "auc":
        return f"{float(value):.3f}"
    if kind == "accel":
        return f"{float(value):.2f}"
    return f"{float(value):.2f}"


def comparison_fmt(value: Any, key: str, *, delta: bool = False) -> str:
    if value is None or value == "":
        return "—"
    digits = 3 if key == "pa_auc_0_50" else 2
    prefix = "+" if delta and float(value) > 0 else ""
    return f"{prefix}{float(value):.{digits}f}"


def comparison_value_cells(
    row: dict[str, Any] | None,
    key: str,
    higher_is_better: bool,
) -> tuple[str, str, str]:
    if row is None:
        return "—", "—", "—"
    ours = row.get(f"{key}_ours")
    handflow = row.get(f"{key}_handflow")
    delta = row.get(f"{key}_delta")
    ours_text = comparison_fmt(ours, key)
    handflow_text = comparison_fmt(handflow, key)
    if ours is not None and handflow is not None and float(ours) != float(handflow):
        ours_wins = float(ours) > float(handflow) if higher_is_better else float(ours) < float(handflow)
        if ours_wins:
            ours_text = f"**{ours_text}**"
        else:
            handflow_text = f"**{handflow_text}**"
    return ours_text, handflow_text, comparison_fmt(delta, key, delta=True)


def write_comparison_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    labels: list[str],
) -> None:
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Auto-eval: Ours vs HandFlow",
        "",
        f"Generated: `{generated}`",
        "",
        "All comparisons use the same shared-YOLO detector mask. MPJPE, Root-MPJPE, PA-MPJPE, Accel, Cam RTE, and PA-AUC use camera-space outputs; W/WA compare Ours naive/native-C0 against HandFlow native-ViPE world on the same hand frames.",
        "",
        "`Δ = Ours - HandFlow`. Negative is favorable for all error metrics; positive is favorable only for PA-AUC. The better value is bold. HandFlow has no comparable vertex output here, so MPVPE is intentionally omitted.",
        "",
    ]
    for label in labels:
        run_rows = [row for row in rows if row["run"] == label]
        if not run_rows:
            continue
        latest_step = max(int(row["step"]) for row in run_rows)
        latest = {
            str(row["hand"]): row
            for row in run_rows
            if int(row["step"]) == latest_step
        }
        lines.extend(
            [
                f"## {label} — {latest_step // 1000}k",
                "",
                "| Metric | Unit | Left Ours | Left HF | Left Δ | Right Ours | Right HF | Right Δ | Both Ours | Both HF | Both Δ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for title, key, unit, higher_is_better in COMPARISON_METRICS:
            cells: list[str] = []
            for hand in ("left", "right", "both"):
                cells.extend(
                    comparison_value_cells(latest.get(hand), key, higher_is_better)
                )
            lines.append(f"| {title} | {unit or '—'} | " + " | ".join(cells) + " |")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(rows: Iterable[dict[str, Any]], *, include_run: bool = True) -> str:
    columns: list[tuple[str, str, str]] = []
    if include_run:
        columns.extend((("Run", "run", "text"), ("Step", "step", "int")))
    else:
        columns.append(("Step", "step", "int"))
    columns.extend((("Protocol", "protocol", "text"), ("Hand", "hand", "text")))
    columns.extend(DISPLAY_FIELDS)
    header = "| " + " | ".join(name.replace("\n", "<br>") for name, _, _ in columns) + " |"
    divider = "| " + " | ".join("---:" if kind in {"int", "mm", "pct", "accel", "auc"} else "---" for _, _, kind in columns) + " |"
    body = []
    for row in rows:
        cells = []
        for _, key, kind in columns:
            value = row.get(key)
            if key == "protocol":
                value = "Detector" if value == "detector" else "GT bbox"
            elif key == "hand":
                value = {"both": "Both", "left": "Left", "right": "Right"}.get(str(value), value)
            elif kind != "text":
                value = fmt(value, kind)
            cells.append(str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, divider, *body])


def group_rows(rows: list[dict[str, Any]], run: str | None = None, protocol: str | None = None) -> list[dict[str, Any]]:
    selected = [row for row in rows if (run is None or row["run"] == run) and (protocol is None or row["protocol"] == protocol)]
    selected.sort(key=lambda row: (int(row["step"]), HANDS.index(str(row["hand"]))))
    return selected


def coverage(rows: list[dict[str, Any]], labels: list[str], min_step: int, interval: int) -> list[dict[str, Any]]:
    result = []
    for label in labels:
        steps = sorted({int(row["step"]) for row in rows if row["run"] == label})
        if not steps:
            result.append({"run": label, "min": None, "max": None, "missing": []})
            continue
        expected = set(range(min_step, steps[-1] + 1, interval))
        result.append({"run": label, "min": steps[0], "max": steps[-1], "missing": sorted(expected - set(steps))})
    return result


def write_markdown(path: Path, rows: list[dict[str, Any]], labels: list[str], recent: int, min_step: int, interval: int) -> None:
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    lines = [
        "# Auto-eval total table",
        "",
        f"Generated: `{generated}`",
        "",
        "Primary W/WA columns are model native-C0 metrics (the requested naive-C0 route). GT-ext-C0 W/WA are separate evaluator-side diagnostic columns and must not be mixed with native-C0 W/WA.",
        "All values are Ours; `both` is the frame-weighted aggregate and Left/Right are separate hand subsets. Lower is better except PA-AUC.",
        "",
        "## Coverage",
        "",
        "| Run | First completed | Latest completed | Missing 10k steps up to latest |",
        "|---|---:|---:|---|",
    ]
    for item in coverage(rows, labels, min_step, interval):
        missing = ", ".join(f"{step // 10000:g}w" for step in item["missing"]) or "None"
        first = "—" if item["min"] is None else f"{item['min'] // 10000:g}w"
        latest = "—" if item["max"] is None else f"{item['max'] // 10000:g}w"
        lines.append(f"| {item['run']} | {first} | {latest} | {missing} |")
    lines.extend(["", "## Latest checkpoint", ""])
    latest_rows: list[dict[str, Any]] = []
    for label in labels:
        run_rows = [row for row in rows if row["run"] == label]
        if not run_rows:
            continue
        latest_step = max(int(row["step"]) for row in run_rows)
        latest_rows.extend(row for row in run_rows if int(row["step"]) == latest_step)
    for protocol, _, _, title in PROTOCOLS:
        lines.extend([f"### {title}", "", markdown_table([row for row in latest_rows if row["protocol"] == protocol]), ""])
    lines.extend(["## Recent trends", ""])
    for label in labels:
        lines.extend([f"### {label}", ""])
        for protocol, _, _, title in PROTOCOLS:
            selected = group_rows(rows, run=label, protocol=protocol)
            steps = sorted({int(row["step"]) for row in selected})[-recent:]
            selected = [row for row in selected if int(row["step"]) in set(steps)]
            lines.extend([f"#### {title}", "", markdown_table(selected), ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def html_table(rows: Iterable[dict[str, Any]]) -> str:
    columns: list[tuple[str, str, str]] = [
        ("Run", "run", "text"),
        ("Step", "step", "int"),
        ("Protocol", "protocol", "text"),
        ("Hand", "hand", "text"),
        *DISPLAY_FIELDS,
    ]
    head = "".join(f"<th>{html.escape(name).replace(chr(10), '<br>')}</th>" for name, _, _ in columns)
    body = []
    for row in rows:
        cells = []
        for _, key, kind in columns:
            value = row.get(key)
            if key == "protocol":
                value = "Detector" if value == "detector" else "GT bbox"
            elif key == "hand":
                value = {"both": "Both", "left": "Left", "right": "Right"}.get(str(value), value)
            elif kind != "text":
                value = fmt(value, kind)
            cells.append(f"<td>{html.escape(str(value))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_html(path: Path, rows: list[dict[str, Any]]) -> None:
    generated = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    content = f"""<!doctype html>
<meta charset="utf-8">
<title>Auto-eval total table</title>
<style>
body {{ font: 14px system-ui, sans-serif; margin: 24px; color: #222; }}
input {{ padding: 7px; width: 360px; margin-bottom: 12px; }}
table {{ border-collapse: collapse; white-space: nowrap; }}
th {{ position: sticky; top: 0; background: #eee; }}
th, td {{ border: 1px solid #ccc; padding: 4px 7px; text-align: right; }}
th:nth-child(-n+4), td:nth-child(-n+4) {{ text-align: left; }}
tbody tr:nth-child(even) {{ background: #fafafa; }}
</style>
<h1>Auto-eval total table</h1>
<p>Generated {html.escape(generated)} UTC. Primary W/WA are model native-C0 (naive-C0) metrics; GT-ext-C0 W/WA are separate diagnostic definitions.</p>
<input id="filter" placeholder="Filter run / protocol / hand / step" oninput="filterRows()">
{html_table(rows)}
<script>
function filterRows() {{
  const q = document.getElementById('filter').value.toLowerCase();
  document.querySelectorAll('tbody tr').forEach(r => r.style.display = r.innerText.toLowerCase().includes(q) ? '' : 'none');
}}
</script>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.recent <= 0 or args.min_step < 0 or args.step_interval <= 0:
        raise SystemExit("--recent must be positive; --min-step non-negative; --step-interval positive")
    if args.label and len(args.label) != len(args.run_dir):
        raise SystemExit("Repeat --label exactly once per --run-dir, or omit --label")
    labels = args.label or [short_label(path) for path in args.run_dir]
    rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for run_dir, label in zip(args.run_dir, labels):
        resolved = run_dir.resolve()
        rows.extend(extract_rows(resolved, label))
        comparison_rows.extend(extract_comparison_rows(resolved, label))
    if not rows:
        raise SystemExit("No completed auto-eval reports found")
    prefix = args.out_prefix
    write_csv(prefix.with_suffix(".csv"), rows)
    write_markdown(prefix.with_suffix(".md"), rows, labels, args.recent, args.min_step, args.step_interval)
    write_html(prefix.with_suffix(".html"), rows)
    comparison_prefix = prefix.with_name(prefix.name + "_vs_handflow")
    write_comparison_csv(comparison_prefix.with_suffix(".csv"), comparison_rows)
    write_comparison_markdown(
        comparison_prefix.with_suffix(".md"), comparison_rows, labels
    )
    print(f"rows={len(rows)} checkpoints={len({(r['run'], r['step']) for r in rows})}")
    print(f"csv={prefix.with_suffix('.csv')}")
    print(f"markdown={prefix.with_suffix('.md')}")
    print(f"html={prefix.with_suffix('.html')}")
    print(f"comparison_csv={comparison_prefix.with_suffix('.csv')}")
    print(f"comparison_markdown={comparison_prefix.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
