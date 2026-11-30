from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROWS = (
    ("1–15", "anchored_short_1_15", "disjoint"),
    ("16–30", "anchored_medium_16_30", "disjoint"),
    ("31–60", "anchored_long_31_60", "disjoint"),
    ("≤15", "anchored_le15", "cumulative"),
    ("≤30", "anchored_le30", "cumulative"),
    ("≤60", "anchored_le60", "cumulative"),
)


def format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def format_coverage(evaluable: int, selected: int) -> str:
    if selected == 0:
        return "—"
    return f"{100.0 * evaluable / selected:.1f}%"


def render_report(
    payload: dict[str, Any],
    checkpoint_path: str | None = None,
    hot3d_root: str | None = None,
    visual_sidecar_root: str | None = None,
    processed_root: str | None = None,
) -> str:
    aggregate = payload.get("aggregate", {})
    checkpoint = checkpoint_path or payload.get("checkpoint_path") or "unknown"
    hot3d_data = hot3d_root or payload.get("hot3d_root") or "unknown"
    visual_sidecar = (
        visual_sidecar_root or payload.get("visual_sidecar_root") or "unknown"
    )
    processed_data = processed_root or payload.get("processed_root") or "unknown"
    lines = [
        "# HOT3D C0 Infill — Invisible Frames Only",
        "",
        "Regression predictions are used on visible frames. Selected invisible "
        "hand-frames are reconstructed from the checkpoint's decoded C0 motion "
        "representation using the nearest earlier YOLO-valid regression anchor. "
        "Representation-specific motion is rolled forward, or backward for leading "
        "gaps, without right-endpoint or post correction.",
        "",
        f"- Sequences: {int(payload.get('sequence_count', 0))}",
        f"- Checkpoint: `{checkpoint}`",
        f"- HOT3D root: `{hot3d_data}`",
        f"- Visual sidecar root: `{visual_sidecar}`",
        f"- Processed annotation root: `{processed_data}`",
        f"- Prediction run: `{payload.get('run_root', 'unknown')}`",
        f"- Metric coordinate system: fixed first-camera frame C0 (computed through an equivalent sequence-constant rigid transform)",
        "",
        "## Accuracy and coverage",
        "",
        "| Range | Hand-frames | Evaluable | Coverage | Segments | Abs (mm) | Wrist (mm) | Root-rel. (mm) | PA (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key, _row_type in ROWS:
        values = aggregate.get(key, {})
        selected = int(values.get("hand_frames", 0))
        evaluable = int(values.get("evaluable_hand_frames", 0))
        lines.append(
            "| "
            + " | ".join(
                (
                    label,
                    str(selected),
                    str(evaluable),
                    format_coverage(evaluable, selected),
                    str(int(values.get("segments", 0))),
                    format_number(values.get("mpjpe_abs_mm")),
                    format_number(values.get("wrist_l2_mm")),
                    format_number(values.get("mpjpe_root_relative_mm")),
                    format_number(values.get("pa_mpjpe_mm")),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Gap-level trajectory alignment",
            "",
            "| Range | W Sim(3) (mm) | WA Sim(3) (mm) | W SE(3) (mm) | WA SE(3) (mm) | RTE (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key, _row_type in ROWS:
        values = aggregate.get(key, {})
        lines.append(
            "| "
            + " | ".join(
                (
                    label,
                    format_number(values.get("c0_w_mpjpe_mm")),
                    format_number(values.get("c0_wa_mpjpe_mm")),
                    format_number(values.get("c0_w_se3_mpjpe_mm")),
                    format_number(values.get("c0_wa_se3_mpjpe_mm")),
                    format_number(values.get("c0_rte_percent")),
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The first three rows are mutually exclusive length bins. The last "
            "three rows are cumulative thresholds over the same two-sided anchored gaps.",
            "Metrics are averaged over `Evaluable`, not all selected `Hand-frames`; "
            "non-evaluable gaps have no valid regression translation anchor.",
            "Absolute MPJPE and Wrist L2 compare the unaligned rollout directly with "
            "HOT3D GT. Root-relative MPJPE subtracts the predicted and GT wrists "
            "independently, without Sim(3) alignment. PA-MPJPE performs one per-frame "
            "Sim(3) alignment. C0-W/WA-MPJPE use Sim(3), fitted on the first two "
            "frames or the whole gap respectively. C0-W/WA-SE3-MPJPE use the same "
            "fitting scopes but fix scale to 1. C0-RTE rigidly "
            "aligns the wrist trajectory without scale and "
            "normalizes by the full GT wrist path length; static/one-frame gaps do not "
            "contribute to RTE.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a compact Markdown table from HOT3D invisible-frame metrics."
    )
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument(
        "--checkpoint-path",
        help=(
            "Checkpoint used to produce the predictions. Written verbatim into "
            "the Markdown report; falls back to input JSON checkpoint_path."
        ),
    )
    parser.add_argument(
        "--hot3d-root",
        help="HOT3D H5 root used by the evaluation.",
    )
    parser.add_argument(
        "--visual-sidecar-root",
        help="Visual-condition sidecar root used by the regression model.",
    )
    parser.add_argument(
        "--processed-root",
        help="Processed HOT3D annotation root used for segment selection and GT.",
    )
    args = parser.parse_args()

    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object in {args.input_json}")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(
        render_report(
            payload,
            checkpoint_path=args.checkpoint_path,
            hot3d_root=args.hot3d_root,
            visual_sidecar_root=args.visual_sidecar_root,
            processed_root=args.processed_root,
        ),
        encoding="utf-8",
    )
    print(args.out_md)


if __name__ == "__main__":
    main()
