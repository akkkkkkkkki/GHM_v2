from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
GROUPS = {
    "all missing runs": ("coverage_all", None),
    "two-sided GT": ("coverage_anchor_two_sided", "two_sided"),
    "left-only GT": ("coverage_anchor_left_only", "left_only"),
    "right-only GT": ("coverage_anchor_right_only", "right_only"),
    "no-side GT": ("coverage_anchor_neither", "neither"),
    "length 1-15": ("coverage_length_1_15", "length_1_15"),
    "length 16-30": ("coverage_length_16_30", "length_16_30"),
    "length 31+": ("coverage_length_31_plus", "length_31_plus"),
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def metric(report: dict[str, Any], key: str) -> dict[str, Any]:
    row = report["aggregate"][key]
    return {
        "frames": int(row["evaluable_hand_frames"]),
        "ra_mpjpe_mm": row["mpjpe_root_relative_mm"],
        "pa_mpjpe_mm": row["pa_mpjpe_mm"],
    }


def fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def count(manifest: dict[str, Any], group: str | None) -> dict[str, int]:
    if group is None:
        return {
            "segments": int(manifest["segment_count"]),
            "hand_frames": int(manifest["hand_frames"]),
        }
    source = "by_anchor_type" if group in {"two_sided", "left_only", "right_only", "neither"} else "by_length"
    row = manifest[source][group]
    return {"segments": int(row["segments"]), "hand_frames": int(row["hand_frames"])}


def markdown(payload: dict[str, Any]) -> str:
    lines = [
        "## Extended one-sided / long-run infill coverage",
        "",
        (
            "HaWoR uses the fixed 120-frame official infiller window, chosen to maximize "
            "available image-regressor context while containing the whole missing run. "
            "Ours-all is evaluated on every GT-missing frame; common columns use exactly "
            "the complete segments for which HaWoR produced finite output."
        ),
        "",
        "| Group | Total seg/frame | HaWoR runnable seg/frame | Coverage | Ours-all RA/PA | Ours-common RA/PA | HaWoR-common RA/PA |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in GROUPS:
        row = payload["groups"][name]
        total = row["total"]
        runnable = row["hawor_runnable"]
        oa, oc, hc = row["ours_all"], row["ours_common"], row["hawor_common"]
        coverage = 100.0 * runnable["hand_frames"] / total["hand_frames"] if total["hand_frames"] else 0.0
        lines.append(
            f"| {name} | {total['segments']}/{total['hand_frames']} | "
            f"{runnable['segments']}/{runnable['hand_frames']} | {coverage:.1f}% | "
            f"{fmt(oa['ra_mpjpe_mm'])}/{fmt(oa['pa_mpjpe_mm'])} | "
            f"{fmt(oc['ra_mpjpe_mm'])}/{fmt(oc['pa_mpjpe_mm'])} | "
            f"{fmt(hc['ra_mpjpe_mm'])}/{fmt(hc['pa_mpjpe_mm'])} |"
        )
    lines.extend([
        "",
        "RA/PA values are millimetres. Ours uses refit-left GT; HaWoR uses original-beta corrected-left-shapedirs GT, consistent with the main table.",
        "",
        "Skipped HaWoR segments: " + ", ".join(f"{key}={value}" for key, value in payload["skip_reasons"].items()) + ".",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--runnable-manifest", type=Path, required=True)
    parser.add_argument("--ours-all", type=Path, required=True)
    parser.add_argument("--ours-common", type=Path, required=True)
    parser.add_argument("--hawor-common", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--combined-json", type=Path)
    parser.add_argument("--combined-md", type=Path)
    args = parser.parse_args()
    full, runnable = load(args.full_manifest), load(args.runnable_manifest)
    ours_all, ours_common, hawor_common = load(args.ours_all), load(args.ours_common), load(args.hawor_common)
    groups: dict[str, Any] = {}
    for label, (metric_key, count_key) in GROUPS.items():
        groups[label] = {
            "total": count(full, count_key),
            "hawor_runnable": count(runnable, count_key),
            "ours_all": metric(ours_all, metric_key),
            "ours_common": metric(ours_common, metric_key),
            "hawor_common": metric(hawor_common, metric_key),
        }
    payload = {
        "protocol": "hawor_maximum_coverage_fixed_120_window_method_specific_gt",
        "groups": groups,
        "skip_reasons": runnable.get("skip_reasons", {}),
        "sources": {"full_manifest": str(args.full_manifest), "runnable_manifest": str(args.runnable_manifest)},
    }
    text = markdown(payload)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    args.out_md.write_text(text)
    if args.combined_json and args.combined_json.is_file():
        combined = load(args.combined_json)
        combined["extended_infill_coverage"] = payload
        args.combined_json.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
    if args.combined_md and args.combined_md.is_file():
        begin, end = "<!-- extended-infill-begin -->", "<!-- extended-infill-end -->"
        current = args.combined_md.read_text(encoding="utf-8")
        block = f"{begin}\n{text}{end}"
        if begin in current and end in current:
            current = current.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n"
        else:
            current = current.rstrip() + "\n\n" + block + "\n"
        args.combined_md.write_text(current, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
