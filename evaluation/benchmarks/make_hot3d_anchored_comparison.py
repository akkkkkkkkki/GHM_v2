from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.make_hot3d_ours_coverage_table import (  # noqa: E402
    combined_section,
)
from script.eval_metrics.make_hot3d_hawor_extended_table import (  # noqa: E402
    markdown as extended_coverage_markdown,
)


DEFAULT_MANIFEST = ROOT_DIR / "reports/hot3d_hawor_anchored_le30_manifest.json"
DEFAULT_OURS = ROOT_DIR / "reports/hot3d_anchored_le30_epoch64_strict.json"
DEFAULT_HAWOR_E2E = (
    ROOT_DIR / "reports/hot3d_anchored_le30_hawor_infiller_maxctx120_v7gt.json"
)
DEFAULT_HAWOR_ORACLE = (
    ROOT_DIR / "reports/hot3d_anchored_le30_hawor_infiller_oracle_anchors.json"
)
DEFAULT_BASE_ROOT = ROOT_DIR / "outputs/hawor_base_anchored"
DEFAULT_OUT_JSON = ROOT_DIR / "reports/hot3d_anchored_le30_ours_vs_hawor.json"
DEFAULT_OUT_MD = ROOT_DIR / "reports/hot3d_anchored_le30_ours_vs_hawor.md"
DEFAULT_OURS_COVERAGE = ROOT_DIR / "reports/hot3d_ours_missing_coverage.json"
DEFAULT_TRANSLATION_BRIDGE = (
    ROOT_DIR
    / "reports/hot3d_anchored_le30_translation_bridge_method_specific_gt.json"
)
DEFAULT_EXTENDED_COVERAGE = (
    ROOT_DIR / "reports/hot3d_hawor_extended_coverage.json"
)

BINS = {
    "short_1_15": "anchored_short_1_15",
    "medium_16_30": "anchored_medium_16_30",
    "combined_le30": "anchored_le30",
}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def metric_rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for label, key in BINS.items():
        value = report["aggregate"][key]
        rows[label] = {
            "hand_frames": int(value["hand_frames"]),
            "evaluable_hand_frames": int(value["evaluable_hand_frames"]),
            "ra_mpjpe_mm": float(value["mpjpe_root_relative_mm"]),
            "pa_mpjpe_mm": float(value["pa_mpjpe_mm"]),
        }
    return rows


def method_row(
    report: dict[str, Any], *, kind: str
) -> dict[str, Any]:
    return {
        "kind": kind,
        "gt_reference_root": report.get("gt_h5_root"),
        "gt_geometry_schemas": report.get("gt_geometry_schemas", []),
        "bins": metric_rows(report),
    }


def anchor_availability(
    manifest: dict[str, Any], base_root: Path
) -> dict[str, Any]:
    overall: Counter[str] = Counter()
    per_bin: dict[str, Counter[str]] = {
        "short_1_15": Counter(),
        "medium_16_30": Counter(),
    }
    for row in manifest["sequences"]:
        prediction = torch.load(
            base_root / f"seq_{row['seq']}/hawor_base_prediction.pt",
            map_location="cpu",
            weights_only=False,
        )
        valid = torch.as_tensor(prediction["valid"]).bool()
        for segment in row["segments"]:
            hand_index = int(segment["side_index"])
            left = bool(valid[int(segment["left_anchor"]), hand_index])
            right = bool(valid[int(segment["right_anchor"]), hand_index])
            category = (
                "both"
                if left and right
                else "left_only"
                if left
                else "right_only"
                if right
                else "neither"
            )
            overall[category] += 1
            per_bin[str(segment["bin"])][category] += 1
    categories = ("both", "left_only", "right_only", "neither")
    return {
        "overall": {key: overall[key] for key in categories},
        "per_bin": {
            key: {category: counts[category] for category in categories}
            for key, counts in per_bin.items()
        },
        "note": (
            "GT defines all 118 segments as temporally two-sided anchored. "
            "This table records whether HaWoR's min_chunk_len=16 image "
            "regressor actually emitted a prediction at those two GT anchors."
        ),
    }


def markdown_table(methods: dict[str, Any], bin_name: str) -> list[str]:
    lines = [
        f"### {bin_name}",
        "",
        "| Method | Frames | RA-MPJPE (mm) | PA-MPJPE (mm) |",
        "|---|---:|---:|---:|",
    ]
    for name, values in methods.items():
        row = values["bins"][bin_name]
        lines.append(
            f"| {name} | {row['evaluable_hand_frames']} | "
            f"{row['ra_mpjpe_mm']:.2f} | {row['pa_mpjpe_mm']:.2f} |"
        )
    return lines


def format_optional(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def translation_section(payload: dict[str, Any]) -> list[str]:
    lines = [
        "## Absolute translation on the anchored subset",
        "",
        (
            "Ours uses pred_cam+bbox endpoint anchors plus transl_vel_c0 rollout "
            "with linear endpoint-drift correction. Metrics are evaluated on the "
            "intersection of finite Ours and HaWoR outputs; each method uses its "
            "native HOT3D GT geometry."
        ),
        "",
        "| Bin | Common frames | Ours Abs MPJPE | HaWoR Abs MPJPE | Ours Abs MPVPE | HaWoR Abs MPVPE | Ours Wrist L2 | HaWoR Wrist L2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bin_name in ("short_1_15", "medium_16_30", "combined_le30"):
        row = payload["aggregate"][bin_name]
        ours = row["methods"]["ours_velocity_bridge"]
        hawor = row["methods"]["hawor_base_infiller"]
        lines.append(
            f"| {bin_name} | {row['common_hand_frames']} | "
            f"{format_optional(ours['mpjpe_abs_mm'])} | "
            f"{format_optional(hawor['mpjpe_abs_mm'])} | "
            f"{format_optional(ours['mpvpe_abs_mm'])} | "
            f"{format_optional(hawor['mpvpe_abs_mm'])} | "
            f"{format_optional(ours['wrist_l2_mm'])} | "
            f"{format_optional(hawor['wrist_l2_mm'])} |"
        )
    lines.extend(["", "All errors are millimetres; lower is better.", ""])
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ours", type=Path, default=DEFAULT_OURS)
    parser.add_argument("--hawor-e2e", type=Path, default=DEFAULT_HAWOR_E2E)
    parser.add_argument("--hawor-oracle", type=Path, default=DEFAULT_HAWOR_ORACLE)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--ours-coverage", type=Path, default=DEFAULT_OURS_COVERAGE)
    parser.add_argument(
        "--translation-bridge", type=Path, default=DEFAULT_TRANSLATION_BRIDGE
    )
    parser.add_argument(
        "--extended-coverage", type=Path, default=DEFAULT_EXTENDED_COVERAGE
    )
    args = parser.parse_args()

    manifest = load_json(args.manifest)
    ours = load_json(args.ours)
    hawor_e2e = load_json(args.hawor_e2e)
    hawor_oracle = load_json(args.hawor_oracle)
    methods = {
        "Ours strict no-visual": method_row(ours, kind="evaluated_method"),
        "HaWoR base+infiller (max-context 120)": method_row(
            hawor_e2e, kind="evaluated_method"
        ),
        "HaWoR infiller, GT MANO anchors": method_row(
            hawor_oracle, kind="oracle_upper_bound"
        ),
    }
    payload = {
        "gt_protocol": "method_specific_native",
        "protocol": manifest["protocol"],
        "sequence_count": int(manifest["sequence_count"]),
        "segments": int(manifest["selected_segments"]),
        "hand_frames": int(manifest["selected_frames"]),
        "methods": methods,
        "cross_method_numeric_delta": {
            "reported": False,
            "reason": "Ours and HaWoR use different method-specific HOT3D GT geometry",
        },
        "hawor_base_anchor_availability": anchor_availability(
            manifest, args.base_root
        ),
        "paper_reference_not_same_data": {
            "dataset": "original HOT3D, not HOT3D-Clips",
            "method": "HaWoR infiller paper row",
            "ra_mpjpe_mm": 36.91,
            "pa_mpjpe_mm": 6.22,
            "comparable_as_same_test_set": False,
        },
        "source_reports": {
            "ours": str(args.ours),
            "hawor_e2e": str(args.hawor_e2e),
            "hawor_oracle": str(args.hawor_oracle),
            "manifest": str(args.manifest),
        },
    }
    coverage = load_json(args.ours_coverage) if args.ours_coverage.is_file() else None
    translation = (
        load_json(args.translation_bridge)
        if args.translation_bridge.is_file()
        else None
    )
    extended_coverage = (
        load_json(args.extended_coverage)
        if args.extended_coverage.is_file()
        else None
    )
    if coverage is not None:
        payload["ours_all_missing_coverage"] = coverage
    if translation is not None:
        payload["absolute_translation_bridge"] = translation
    if extended_coverage is not None:
        payload["extended_infill_coverage"] = extended_coverage
    args.out_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# HOT3D-Clips anchored short/medium missing comparison",
        "",
        (
            f"Fixed subset: {payload['sequence_count']} sequences, "
            f"{payload['segments']} segments, {payload['hand_frames']} "
            "missing hand-frames. Whole-sequence/edge-unanchored and >30-frame "
            "runs are excluded."
        ),
        "",
        (
            "GT protocol: method-specific native HOT3D geometry. Ours uses the "
            "completed left-beta refit with normal MANO left shapedirs; HaWoR "
            "uses original beta with corrected official left shapedirs, matching "
            "the shared-detector evaluation. Cross-method numeric deltas/ranks are "
            "therefore not reported."
        ),
        "",
    ]
    for bin_name in BINS:
        lines.extend(markdown_table(methods, bin_name))
        lines.append("")
    availability = payload["hawor_base_anchor_availability"]["overall"]
    lines.extend(
        [
            "## HaWoR anchor availability",
            "",
            (
                "Although all segments have two GT-visible temporal anchors, "
                "HaWoR's image regressor emitted both endpoint predictions for "
                f"{availability['both']}/{payload['segments']} segments; left-only "
                f"{availability['left_only']}, right-only "
                f"{availability['right_only']}, neither {availability['neither']}."
            ),
            "",
            (
                "The GT-MANO-anchor HaWoR row is an oracle upper bound, not a "
                "method-level comparison. The paper's 36.91/6.22 row uses "
                "original HOT3D rather than HOT3D-Clips and is retained only "
                "as a cross-dataset reference."
            ),
            "",
        ]
    )
    if translation is not None:
        lines.extend(translation_section(translation))
    if coverage is not None:
        lines.extend(combined_section(coverage))
    if extended_coverage is not None:
        lines.extend(extended_coverage_markdown(extended_coverage).splitlines())
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
