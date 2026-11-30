#!/usr/bin/env python3
"""Combine the two all-gap HOT3D infill protocols into JSON and Markdown."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any


SCHEMA = "hot3d_test_right_allgap_dual_input_comparison_v3"
METHODS = ("regression", "interpolation", "ddim")
LENGTH_SCOPES = (
    ("short_1_15", "1–15"),
    ("medium_16_30", "16–30"),
    ("long_31_60", "31–60"),
    ("extra_long_61_plus", "61+"),
)
METRICS = (
    "prediction_coverage",
    "mpjpe_abs_mm",
    "wrist_l2_mm",
    "mpjpe_root_relative_mm",
    "pa_mpjpe_mm",
    "gap_w_mpjpe_mm",
    "gap_wa_mpjpe_mm",
    "boundary_velocity_error_mm",
)
SELECTION_KEYS = (
    "selection_sha256",
    "split",
    "selected_segments",
    "selected_frames",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    atomic_text(
        path,
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def observation_source(report: dict[str, Any]) -> str:
    explicit = report.get("observation_source")
    if explicit is not None:
        return str(explicit)
    schema = str(report.get("schema", ""))
    return "gt_bbox" if "gt_bbox" in schema or "gtbbox" in schema else "shared_yolo"


def validate_selection(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    selections = {name: report.get("selection", {}) for name, report in reports.items()}
    reference_name, reference = next(iter(selections.items()))
    for name, selection in selections.items():
        for key in SELECTION_KEYS:
            if selection.get(key) != reference.get(key):
                raise ValueError(
                    f"Selection mismatch {name}.{key}={selection.get(key)!r}; "
                    f"{reference_name}.{key}={reference.get(key)!r}"
                )
    if reference.get("split") != "all_test":
        raise ValueError("The dual-protocol report requires split=all_test")
    if int(reference.get("selected_segments", 0)) <= 0:
        raise ValueError("The selected all-test population has no gaps")
    return {key: reference[key] for key in SELECTION_KEYS}


def ours_rows(
    report: dict[str, Any], scope: str | None = None
) -> dict[str, dict[str, Any]]:
    scope = scope or str(report["primary_scope"])
    rows = {}
    for method in METHODS:
        source = report["methods"][method][scope]
        rows[method] = {
            key: source.get(key)
            for key in (
                "requested_hand_frames",
                "valid_hand_frames",
                *METRICS,
            )
        }
    return rows


def hawor_row(report: dict[str, Any], scope: str | None = None) -> dict[str, Any]:
    source = report["scopes"][scope or str(report["primary_scope"])]
    return {
        key: source.get(key)
        for key in (
            "requested_hand_frames",
            "valid_hand_frames",
            *METRICS,
        )
    }


def scope_block(
    ours: dict[str, Any], hawor: dict[str, Any], scope: str | None = None
) -> dict[str, Any]:
    return {
        "ours": ours_rows(ours, scope),
        "hawor": hawor_row(hawor, scope),
    }


def protocol_block(ours: dict[str, Any], hawor: dict[str, Any]) -> dict[str, Any]:
    primary = scope_block(ours, hawor)
    return {
        **primary,
        "by_gap_length": {
            scope: scope_block(ours, hawor, scope) for scope, _ in LENGTH_SCOPES
        },
    }


def gap_length_population(report: dict[str, Any]) -> dict[str, dict[str, int | str]]:
    manifest_path = Path(str(report["manifest"])).expanduser().resolve()
    manifest = read_json(manifest_path)
    selected_sequences = {
        str(seq) for seq in report.get("first_seed_per_sequence", {}).keys()
    }
    counts = {
        scope: {"label": label, "gap_count": 0, "target_hand_frames": 0}
        for scope, label in LENGTH_SCOPES
    }
    for row in manifest["sequences"]:
        if selected_sequences and str(row["seq"]) not in selected_sequences:
            continue
        for segment in row["segments"]:
            scope = str(segment["length_bin"])
            if scope not in counts:
                raise ValueError(f"Unknown gap length bin {scope!r}")
            counts[scope]["gap_count"] += 1
            counts[scope]["target_hand_frames"] += int(segment["length"])
    return counts


def validate_length_population(
    population: dict[str, dict[str, int | str]],
    selection: dict[str, Any],
    protocols: dict[str, dict[str, Any]],
) -> None:
    gaps = sum(int(row["gap_count"]) for row in population.values())
    frames = sum(int(row["target_hand_frames"]) for row in population.values())
    if gaps != int(selection["selected_segments"]):
        raise ValueError(f"Length-bin gap total {gaps} != selection {selection['selected_segments']}")
    if frames != int(selection["selected_frames"]):
        raise ValueError(f"Length-bin frame total {frames} != selection {selection['selected_frames']}")
    for protocol_name, protocol in protocols.items():
        for scope, _ in LENGTH_SCOPES:
            expected = int(population[scope]["target_hand_frames"])
            rows = [*protocol["by_gap_length"][scope]["ours"].values()]
            rows.append(protocol["by_gap_length"][scope]["hawor"])
            for row in rows:
                if int(row["requested_hand_frames"]) != expected:
                    raise ValueError(
                        f"{protocol_name}/{scope} requested frames "
                        f"{row['requested_hand_frames']} != {expected}"
                    )


def finite_delta(after: Any, before: Any) -> float | None:
    if after is None or before is None:
        return None
    values = (float(after), float(before))
    return values[0] - values[1] if all(math.isfinite(value) for value in values) else None


def build_payload(
    paths: dict[str, Path],
    reports: dict[str, dict[str, Any]],
    matched_shared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected_sources = {
        "ours_shared": "shared_yolo",
        "ours_gt_bbox": "gt_bbox",
        "hawor_shared": "shared_yolo",
        "hawor_gt_bbox": "gt_bbox",
    }
    for name, expected in expected_sources.items():
        actual = observation_source(reports[name])
        if actual != expected:
            raise ValueError(f"{name} observation source is {actual!r}, expected {expected!r}")
    selection = validate_selection(reports)
    shared = protocol_block(reports["ours_shared"], reports["hawor_shared"])
    gt_bbox = protocol_block(reports["ours_gt_bbox"], reports["hawor_gt_bbox"])
    degradation = {}
    for method, shared_row, gt_row in (
        ("ours_ddim", shared["ours"]["ddim"], gt_bbox["ours"]["ddim"]),
        ("hawor", shared["hawor"], gt_bbox["hawor"]),
    ):
        degradation[method] = {
            key: finite_delta(shared_row.get(key), gt_row.get(key)) for key in METRICS
        }
    protocols = {
        "shared_yolo": {
            "role": "primary claim",
            "input": "shared detector boxes; method-native image frontend",
            **shared,
        },
        "gt_bbox": {
            "role": "controlled detector-oracle ablation",
            "input": "same canonical GT boxes on GT-frustum visible frames only",
            **gt_bbox,
        },
    }
    length_population = gap_length_population(reports["ours_shared"])
    validate_length_population(length_population, selection, protocols)
    if matched_shared is not None:
        matched_selection = matched_shared.get("selection", {})
        if matched_selection.get("selection_sha256") != selection["selection_sha256"]:
            raise ValueError("HaWoR-matched report uses a different target population")
        if int(matched_shared.get("population", {}).get("total_target_frames", -1)) != int(
            selection["selected_frames"]
        ):
            raise ValueError("HaWoR-matched report has a different target-frame count")
    return {
        "schema": SCHEMA,
        "selection": selection,
        "gap_length_population": length_population,
        "protocols": protocols,
        "shared_yolo_hawor_matched_support": matched_shared,
        "shared_minus_gt_bbox": degradation,
        "sources": {name: str(path.resolve()) for name, path in paths.items()},
        "notes": [
            "Both protocols score the identical complete right-hand off-image all-test gap population.",
            "No gap-length cap or prediction-success intersection is applied.",
            "All off-image local-hand observations are removed for both hands in GT-bbox mode.",
            "HaWoR missing predictions remain in the requested-frame coverage denominator.",
            "W/WA are diagnostic per-gap GT-aligned metrics; unaligned MPJPE and wrist error are primary.",
        ],
    }


def show(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def coverage(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.2f}%"


def matched_support_tables(matched: dict[str, Any]) -> list[str]:
    labels = {
        "regression": "Ours Regression",
        "interpolation": "Ours regression interpolation/hold",
        "ddim": "Ours DDIM",
        "hawor": "HaWoR released infiller",
    }
    common = matched["subsets"]["common_hawor_valid"]
    unsupported = matched["subsets"]["ours_only_hawor_unsupported"]
    population = matched["population"]
    full = matched["full_population"]
    gap_macro = matched["gap_macro"]
    total = int(population["total_target_frames"])
    lines = [
        "## Recommended paired reporting: shared detector",
        "",
        "### Accuracy on the exact HaWoR-valid intersection",
        "",
        f"Every method below is scored on the same `{population['common_hawor_valid_frames']}` "
        "target frames. This table compares prediction quality without coverage mismatch.",
        "",
        "| Method | Frames | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [(method, common["ours"][method]) for method in METHODS]
    rows.append(("hawor", common["hawor"]))
    for method, row in rows:
        lines.append(
            f"| {labels[method]} | {row['valid_hand_frames']} | "
            f"{show(row['mpjpe_abs_mm'])} | {show(row['wrist_l2_mm'])} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} |"
        )
    lines.extend(
        [
            "",
            "### Gap-macro accuracy (every gap has equal weight)",
            "",
            "Frame-micro above gives every frame equal weight. Gap-macro first averages "
            "within each gap, then averages gaps equally.",
            "",
            "| Support | Method | Gaps | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    macro_rows = [
        *(
            ("HaWoR-valid", method, gap_macro["common_hawor_valid"]["ours"][method])
            for method in METHODS
        ),
        ("HaWoR-valid", "hawor", gap_macro["common_hawor_valid"]["hawor"]),
        *(
            ("All targets", method, gap_macro["full_population"]["ours"][method])
            for method in METHODS
        ),
    ]
    for support, method, row in macro_rows:
        lines.append(
            f"| {support} | {labels[method]} | {row['gap_count']} | "
            f"{show(row['mpjpe_abs_mm'])} | {show(row['wrist_l2_mm'])} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} |"
        )
    lines.extend(
        [
            "",
            "### Coverage on the fixed complete target population",
            "",
            f"| Method | Valid frames / {total} | Frame coverage | Gap coverage | Accuracy support |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for method in METHODS:
        row = full["ours"][method]
        lines.append(
            f"| {labels[method]} | {row['valid_hand_frames']} / "
            f"{row['requested_hand_frames']} | {coverage(row['prediction_coverage'])} | "
            "100.00% | complete fixed population |"
        )
    hawor = full["hawor"]
    lines.append(
        f"| {labels['hawor']} | {hawor['valid_hand_frames']} / "
        f"{hawor['requested_hand_frames']} | {coverage(hawor['prediction_coverage'])} | "
        f"{coverage(population['hawor_gap_coverage'])} | errors conditional on valid outputs |"
    )
    lines.extend(
        [
            "",
            "### Ours on additional frames unsupported by HaWoR",
            "",
            f"HaWoR has no output on these `{population['ours_only_hawor_unsupported_frames']}` "
            "fixed target frames; Ours retains full coverage.",
            "",
            "| Method | Frames | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method in METHODS:
        row = unsupported["ours"][method]
        lines.append(
            f"| {labels[method]} | {row['valid_hand_frames']} | "
            f"{show(row['mpjpe_abs_mm'])} | {show(row['wrist_l2_mm'])} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} |"
        )
    lines.extend(
        [
            "",
            "The matched table and coverage table must be reported together: the intersection "
            "alone excludes every HaWoR failure and is therefore not a complete-system score.",
        ]
    )
    return lines


def table(title: str, block: dict[str, Any]) -> list[str]:
    labels = {
        "regression": "Ours Regression",
        "interpolation": "Ours regression interpolation/hold",
        "ddim": "Ours DDIM",
        "hawor": "HaWoR released infiller",
    }
    rows = [(name, block["ours"][name]) for name in METHODS]
    rows.append(("hawor", block["hawor"]))
    lines = [
        f"## {title}",
        "",
        "| Method | Requested | Valid | Coverage | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows:
        lines.append(
            f"| {labels[name]} | {row['requested_hand_frames']} | "
            f"{row['valid_hand_frames']} | {coverage(row['prediction_coverage'])} | "
            f"{show(row['mpjpe_abs_mm'])} | {show(row['wrist_l2_mm'])} | "
            f"{show(row['mpjpe_root_relative_mm'])} | {show(row['pa_mpjpe_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} |"
        )
    return lines


def length_table(title: str, block: dict[str, Any], population: dict[str, Any]) -> list[str]:
    labels = {
        "regression": "Ours Regression",
        "interpolation": "Ours regression interpolation/hold",
        "ddim": "Ours DDIM",
        "hawor": "HaWoR released infiller",
    }
    lines = [
        f"### {title}",
        "",
        "| Gap length | Gaps | Method | Requested | Valid | Coverage | MPJPE mm ↓ | Wrist mm ↓ | Root-rel mm ↓ | PA mm ↓ | W mm ↓ | WA mm ↓ |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, length_label in LENGTH_SCOPES:
        scope_block = block["by_gap_length"][scope]
        rows = [(name, scope_block["ours"][name]) for name in METHODS]
        rows.append(("hawor", scope_block["hawor"]))
        for name, row in rows:
            lines.append(
                f"| {length_label} | {population[scope]['gap_count']} | {labels[name]} | "
                f"{row['requested_hand_frames']} | {row['valid_hand_frames']} | "
                f"{coverage(row['prediction_coverage'])} | {show(row['mpjpe_abs_mm'])} | "
                f"{show(row['wrist_l2_mm'])} | {show(row['mpjpe_root_relative_mm'])} | "
                f"{show(row['pa_mpjpe_mm'])} | {show(row['gap_w_mpjpe_mm'])} | "
                f"{show(row['gap_wa_mpjpe_mm'])} |"
            )
    return lines


def render_markdown(payload: dict[str, Any]) -> str:
    selection = payload["selection"]
    lines = [
        "# HOT3D test right-hand off-image all-gap infill",
        "",
        f"Fixed population: `{selection['selected_segments']}` gaps / "
        f"`{selection['selected_frames']}` target hand-frames. No length cap and no "
        "prediction-success filtering.",
        "",
    ]
    matched = payload.get("shared_yolo_hawor_matched_support")
    if matched is not None:
        lines.extend(matched_support_tables(matched))
        lines.append("")
    lines.extend(table("Primary: shared-detector all-test", payload["protocols"]["shared_yolo"]))
    lines.append("")
    lines.extend(table("Controlled ablation: GT-bbox all-test", payload["protocols"]["gt_bbox"]))
    lines.extend(["", "## Results by gap length", ""])
    lines.extend(
        length_table(
            "Primary: shared-detector",
            payload["protocols"]["shared_yolo"],
            payload["gap_length_population"],
        )
    )
    lines.append("")
    lines.extend(
        length_table(
            "Controlled ablation: GT-bbox",
            payload["protocols"]["gt_bbox"],
            payload["gap_length_population"],
        )
    )
    lines.extend(
        [
            "",
            "## Detector sensitivity (shared minus GT-bbox)",
            "",
            "| Method | ΔMPJPE mm | ΔWrist mm | ΔW mm | ΔWA mm | ΔCoverage pp |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method, label in (("ours_ddim", "Ours DDIM"), ("hawor", "HaWoR")):
        row = payload["shared_minus_gt_bbox"][method]
        coverage_pp = (
            None
            if row["prediction_coverage"] is None
            else 100.0 * float(row["prediction_coverage"])
        )
        lines.append(
            f"| {label} | {show(row['mpjpe_abs_mm'])} | {show(row['wrist_l2_mm'])} | "
            f"{show(row['gap_w_mpjpe_mm'])} | {show(row['gap_wa_mpjpe_mm'])} | "
            f"{show(coverage_pp)} |"
        )
    lines.extend(
        [
            "",
            "Shared-detector is the claim protocol. GT-bbox is detector-oracle context only: "
            "target off-image slots remain hidden. HaWoR errors are conditional on valid "
            "predictions, so coverage must be reported beside accuracy.",
            "",
            "W/WA are diagnostic per-gap GT-aligned metrics. Unaligned C0 MPJPE and wrist "
            "error are the primary accuracy metrics.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours-shared", type=Path, required=True)
    parser.add_argument("--ours-gt-bbox", type=Path, required=True)
    parser.add_argument("--hawor-shared", type=Path, required=True)
    parser.add_argument("--hawor-gt-bbox", type=Path, required=True)
    parser.add_argument(
        "--shared-hawor-matched",
        type=Path,
        help="Optional matched-support JSON produced by make_hot3d_hawor_matched_support",
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    for key in (
        "ours_shared",
        "ours_gt_bbox",
        "hawor_shared",
        "hawor_gt_bbox",
        "out_json",
        "out_md",
    ):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.shared_hawor_matched is not None:
        args.shared_hawor_matched = args.shared_hawor_matched.expanduser().resolve()
    return args


def main() -> None:
    args = parse_args()
    paths = {
        "ours_shared": args.ours_shared,
        "ours_gt_bbox": args.ours_gt_bbox,
        "hawor_shared": args.hawor_shared,
        "hawor_gt_bbox": args.hawor_gt_bbox,
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    reports = {name: read_json(path) for name, path in paths.items()}
    matched_shared = None
    if args.shared_hawor_matched is not None:
        if not args.shared_hawor_matched.is_file():
            raise FileNotFoundError(args.shared_hawor_matched)
        matched_shared = read_json(args.shared_hawor_matched)
        paths["shared_hawor_matched"] = args.shared_hawor_matched
    payload = build_payload(paths, reports, matched_shared)
    atomic_json(args.out_json, payload)
    atomic_text(args.out_md, render_markdown(payload))
    print(f"[allgap-comparison] {args.out_json}")
    print(f"[allgap-comparison] {args.out_md}")


if __name__ == "__main__":
    main()
