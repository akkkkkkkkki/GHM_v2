from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from typing import Any, Callable


SCOPE_FILENAMES = {
    "all_predictable": "hot3d_abs_all_predictable_le{max_gap}_manifest.json",
    "two_sided": "hot3d_abs_two_sided_le{max_gap}_manifest.json",
    "left_available": "hot3d_abs_left_available_le{max_gap}_manifest.json",
    "right_available": "hot3d_abs_right_available_le{max_gap}_manifest.json",
    "left_edge_only": "hot3d_abs_left_edge_only_le{max_gap}_manifest.json",
    "right_edge_only": "hot3d_abs_right_edge_only_le{max_gap}_manifest.json",
}


def gap_length_bin(length: int) -> str:
    if 1 <= length <= 15:
        return "short_1_15"
    if length <= 30:
        return "medium_16_30"
    if length <= 60:
        return "long_31_60"
    return "over_60"


def anchor_segment(raw_segment: dict[str, Any], sequence_length: int) -> dict[str, Any]:
    segment = copy.deepcopy(raw_segment)
    start = int(segment["start"])
    end = int(segment["end_exclusive"])
    side_index = int(segment["side_index"])
    if not (0 <= start < end <= sequence_length and side_index in (0, 1)):
        raise ValueError(
            f"Invalid missing segment for length {sequence_length}: {raw_segment}"
        )
    left_anchor = start - 1 if start > 0 else None
    right_anchor = end if end < sequence_length else None
    anchor_type = (
        "two_sided"
        if left_anchor is not None and right_anchor is not None
        else (
            "left_only"
            if left_anchor is not None
            else "right_only" if right_anchor is not None else "neither"
        )
    )
    length = end - start
    segment.update(
        {
            "length": length,
            "bin": gap_length_bin(length),
            "left_anchor": left_anchor,
            "right_anchor": right_anchor,
            "anchor_type": anchor_type,
        }
    )
    return segment


def scope_predicate(scope: str) -> Callable[[dict[str, Any]], bool]:
    predicates: dict[str, Callable[[dict[str, Any]], bool]] = {
        "all_predictable": lambda segment: segment["anchor_type"] != "neither",
        "two_sided": lambda segment: segment["anchor_type"] == "two_sided",
        "left_available": lambda segment: segment["left_anchor"] is not None,
        "right_available": lambda segment: segment["right_anchor"] is not None,
        "left_edge_only": lambda segment: segment["anchor_type"] == "left_only",
        "right_edge_only": lambda segment: segment["anchor_type"] == "right_only",
    }
    try:
        return predicates[scope]
    except KeyError as error:
        raise ValueError(f"Unknown abs-anchor manifest scope: {scope!r}") from error


def build_scope_payload(
    missing: dict[str, Any],
    *,
    scope: str,
    max_gap: int | None,
) -> dict[str, Any]:
    if max_gap is not None and max_gap < 1:
        raise ValueError("max_gap must be positive when provided")
    selected_by_scope = scope_predicate(scope)
    rows: list[dict[str, Any]] = []
    anchor_counts = {name: 0 for name in ("two_sided", "left_only", "right_only")}
    anchor_frames = {name: 0 for name in anchor_counts}
    for raw_row in missing.get("sequences", []):
        sequence_length = int(raw_row["length"])
        segments = []
        for raw_segment in raw_row.get("segments", []):
            segment = anchor_segment(raw_segment, sequence_length)
            if (
                max_gap is not None
                and segment["length"] > max_gap
            ) or not selected_by_scope(segment):
                continue
            segments.append(segment)
            anchor_type = str(segment["anchor_type"])
            anchor_counts[anchor_type] += 1
            anchor_frames[anchor_type] += int(segment["length"])
        if not segments:
            continue
        row = {
            key: copy.deepcopy(value)
            for key, value in raw_row.items()
            if key not in ("frames", "segments")
        }
        row["segments"] = sorted(
            segments,
            key=lambda item: (
                int(item["side_index"]),
                int(item["start"]),
                int(item["end_exclusive"]),
            ),
        )
        row["selected_frames"] = sum(int(item["length"]) for item in segments)
        rows.append(row)

    return {
        "manifest_kind": "hot3d_independent_abs_translation_single_anchor",
        "manifest_version": 1,
        "source": missing.get("source"),
        "source_protocol": copy.deepcopy(missing.get("protocol")),
        "processed_root": missing.get("processed_root"),
        "scope": scope,
        "protocol": {
            "scope": scope,
            "max_gap": max_gap,
            "left_anchor": "immediately preceding visible frame, when present",
            "right_anchor": "immediately following visible frame, when present",
            "translation": "decode_dict.transl_c0 is used per frame without anchoring or integration",
            "orientation": "decode_dict.delta_global_orient_prev is composed from exactly one direct GO anchor",
            "fusion": False,
        },
        "sequence_count": len(rows),
        "selected_segments": sum(anchor_counts.values()),
        "selected_frames": sum(anchor_frames.values()),
        "by_anchor_type": {
            name: {
                "segments": anchor_counts[name],
                "hand_frames": anchor_frames[name],
            }
            for name in anchor_counts
        },
        "sequences": rows,
    }


def write_manifests(
    missing_manifest: Path,
    output_dir: Path,
    *,
    max_gap: int | None,
) -> dict[str, Path]:
    missing = json.loads(missing_manifest.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for scope, template in SCOPE_FILENAMES.items():
        payload = build_scope_payload(missing, scope=scope, max_gap=max_gap)
        payload["source_manifest"] = str(missing_manifest.resolve())
        gap_label = "all" if max_gap is None else str(max_gap)
        destination = output_dir / template.format(max_gap=gap_label)
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        if (
            not destination.is_file()
            or destination.read_text(encoding="utf-8") != serialized
        ):
            temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
            temporary.write_text(serialized, encoding="utf-8")
            os.replace(temporary, destination)
        outputs[scope] = destination
        print(
            f"[{scope}] seqs={payload['sequence_count']} "
            f"gaps={payload['selected_segments']} frames={payload['selected_frames']} "
            f"manifest={destination}",
            flush=True,
        )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split the HOT3D missing-gap manifest into independent left-forward "
            "and right-backward evaluation scopes."
        )
    )
    parser.add_argument("--missing-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    gap_group = parser.add_mutually_exclusive_group()
    gap_group.add_argument("--max-gap", type=int, default=60)
    gap_group.add_argument(
        "--no-max-gap",
        action="store_true",
        help="Keep every anchored gap regardless of length.",
    )
    args = parser.parse_args()
    write_manifests(
        args.missing_manifest,
        args.output_dir,
        max_gap=None if args.no_max_gap else args.max_gap,
    )


if __name__ == "__main__":
    main()
