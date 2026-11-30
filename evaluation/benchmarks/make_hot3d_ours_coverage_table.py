from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_ours_missing_coverage_manifest.json"
DEFAULT_REPORT = ROOT_DIR / "reports/hot3d_ours_missing_coverage_metrics.json"
DEFAULT_JSON = ROOT_DIR / "reports/hot3d_ours_missing_coverage.json"
DEFAULT_MD = ROOT_DIR / "reports/hot3d_ours_missing_coverage.md"
DEFAULT_COMPARISON_JSON = ROOT_DIR / "reports/hot3d_anchored_le30_ours_vs_hawor.json"
DEFAULT_COMPARISON_MD = ROOT_DIR / "reports/hot3d_anchored_le30_ours_vs_hawor.md"
COMBINED_SECTION_TITLE = "## Ours coverage beyond the HaWoR-compatible subset"

ANCHOR_ROWS = (
    ("All missing runs", "all"),
    ("Two-sided anchor", "anchor_two_sided"),
    ("Left anchor only", "anchor_left_only"),
    ("Right anchor only", "anchor_right_only"),
    ("No temporal anchor", "anchor_neither"),
)
LENGTH_ROWS = (
    ("1-15", "length_1_15"),
    ("16-30", "length_16_30"),
    ("31+", "length_31_plus"),
)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def metric(report: dict[str, Any], suffix: str) -> dict[str, Any]:
    value = report["aggregate"][f"coverage_{suffix}"]
    frames = int(value["hand_frames"])
    evaluable = int(value["evaluable_hand_frames"])
    return {
        "segments": int(value["segments"]),
        "hand_frames": frames,
        "evaluable_hand_frames": evaluable,
        "coverage_ratio": evaluable / max(frames, 1),
        "ra_mpjpe_mm": value["mpjpe_root_relative_mm"],
        "pa_mpjpe_mm": value["pa_mpjpe_mm"],
    }


def table(
    title: str, rows: dict[str, dict[str, Any]], *, heading_level: int = 2
) -> list[str]:
    lines = [
        f"{'#' * heading_level} {title}",
        "",
        "| Subset | Segments | GT frames | Evaluated | Coverage | RA-MPJPE (mm) | PA-MPJPE (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, value in rows.items():
        ra = value["ra_mpjpe_mm"]
        pa = value["pa_mpjpe_mm"]
        ra_text = f"{ra:.2f}" if ra is not None else "N/A"
        pa_text = f"{pa:.2f}" if pa is not None else "N/A"
        lines.append(
            f"| {label} | {value['segments']} | {value['hand_frames']} | "
            f"{value['evaluable_hand_frames']} | {100 * value['coverage_ratio']:.1f}% | "
            f"{ra_text} | {pa_text} |"
        )
    return lines


def combined_section(payload: dict[str, Any]) -> list[str]:
    lines = [
        COMBINED_SECTION_TITLE,
        "",
        (
            "Ours is additionally evaluated on every GT out-of-view missing run, "
            "without requiring two-sided temporal anchors or a <=30-frame limit. "
            "This section reports Ours coverage and is not a same-frame HaWoR comparison."
        ),
        "",
    ]
    lines.extend(
        table(
            "By temporal anchor availability",
            payload["by_anchor_type"],
            heading_level=3,
        )
    )
    lines.append("")
    lines.extend(
        table("By missing-run length", payload["by_length"], heading_level=3)
    )
    lines.append("")
    return lines


def attach_to_comparison(
    payload: dict[str, Any], comparison_json: Path, comparison_md: Path
) -> None:
    if not comparison_json.is_file() or not comparison_md.is_file():
        return
    comparison = load_json(comparison_json)
    comparison["ours_all_missing_coverage"] = payload
    comparison_json.write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown = comparison_md.read_text(encoding="utf-8")
    marker = f"\n{COMBINED_SECTION_TITLE}"
    if marker in markdown:
        markdown = markdown.split(marker, 1)[0].rstrip() + "\n"
    markdown = markdown.rstrip() + "\n\n" + "\n".join(combined_section(payload))
    comparison_md.write_text(markdown, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MD)
    parser.add_argument(
        "--comparison-json", type=Path, default=DEFAULT_COMPARISON_JSON
    )
    parser.add_argument("--comparison-md", type=Path, default=DEFAULT_COMPARISON_MD)
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    report = load_json(args.report)
    by_anchor = {label: metric(report, key) for label, key in ANCHOR_ROWS}
    by_length = {label: metric(report, key) for label, key in LENGTH_ROWS}
    payload = {
        "protocol": manifest["protocol"],
        "sequence_count": int(manifest["sequence_count"]),
        "all_missing_runs": by_anchor["All missing runs"],
        "by_anchor_type": by_anchor,
        "by_length": by_length,
        "source_manifest": str(args.manifest),
        "source_report": str(args.report),
        "gt_h5_root": report.get("gt_h5_root"),
        "gt_geometry_schemas": report.get("gt_geometry_schemas", []),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Ours on all HOT3D-Clips out-of-view missing runs",
        "",
        (
            "This coverage evaluation does not require two-sided temporal anchors "
            "and does not impose HaWoR's <=30-frame comparison restriction."
        ),
        "",
    ]
    lines.extend(table("By temporal anchor availability", by_anchor))
    lines.append("")
    lines.extend(table("By missing-run length", by_length))
    lines.append("")
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    attach_to_comparison(payload, args.comparison_json, args.comparison_md)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
