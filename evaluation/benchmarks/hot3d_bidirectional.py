from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
GENMO_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "hot3d_filled_yolo_fixed_imgspan_prev_local_mano_only_2gpu_b32_"
    "20260820_150136/checkpoints/epoch99-val_loss_total553.3120.ckpt"
)
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/"
    "hot3d"
)
DEFAULT_VISUAL_SIDECAR_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "hamer_gtaug_h5_hot3d_left_refit"
)
DEFAULT_PROCESSED_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_processed"
)
DEFAULT_MANO_ROOT = ROOT_DIR / "assets/mano_v1_2"
DEFAULT_COMPARISON_GT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v7"
)
DEFAULT_HAWOR_RUN = ROOT_DIR / "outputs/hawor_infiller_extended_v7gt/run"
DEFAULT_HAWOR_ROOT = Path("/inspire/hdd/project/robot-dna/ky26130/HaWoR")
DEFAULT_HAWOR_CHECKPOINT = (
    DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/hawor.ckpt"
)
DEFAULT_HAWOR_INFILLER_WEIGHT = (
    DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt"
)
DEFAULT_HAWOR_PREDICTION = "hawor_infiller_extended"
HAWOR_COMPARISON_HAND = "right"
DEFAULT_PACKAGE_LABEL = "gtsidecar_hawor_visibility"
SOURCE_PREDICTION = "ours_diffusion_inpaint_all"
NO_POST_PREDICTION = "ours_diffusion_inpaint_c0_no_post"
BIDIRECTIONAL_PREDICTION = "ours_diffusion_inpaint_c0_bidirectional"


@dataclass(frozen=True)
class Experiment:
    checkpoint: Path
    checkpoint_label: str
    package_label: str
    steps: int
    seed: int
    max_gap: int
    hot3d_root: Path
    visual_sidecar_root: Path
    processed_root: Path
    mano_root: Path
    outputs_root: Path
    reports_root: Path
    manifest: Path
    missing_manifest: Path
    all_anchor_manifest: Path
    visualization_manifest: Path
    source_run: Path
    no_post_run: Path
    bidirectional_run: Path
    metric_json: Path
    segment_comparison_json: Path
    report_md: Path
    hybrid_metric_json: Path
    hybrid_report_md: Path
    hawor_common_manifest: Path
    ours_hawor_metric_json: Path
    hawor_metric_json: Path
    hawor_comparison_json: Path
    hawor_comparison_md: Path
    visualization_dir: Path


@dataclass(frozen=True)
class EvaluationArtifacts:
    anchor_scope: str
    manifest: Path
    metric_json: Path
    segment_comparison_json: Path
    report_md: Path
    hybrid_metric_json: Path
    hybrid_report_md: Path
    hawor_common_manifest: Path
    ours_hawor_metric_json: Path
    hawor_metric_json: Path
    hawor_comparison_json: Path
    hawor_comparison_md: Path


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    checkpoint = args.ckpt.expanduser().resolve()
    checkpoint_label = args.label or checkpoint.stem
    package_label = os.environ.get("HOT3D_PACKAGE_LABEL", DEFAULT_PACKAGE_LABEL)
    hot3d_root = Path(os.environ.get("HOT3D_ROOT", DEFAULT_HOT3D_ROOT)).resolve()
    visual_sidecar_root = Path(
        os.environ.get("VISUAL_SIDECAR_ROOT", DEFAULT_VISUAL_SIDECAR_ROOT)
    ).resolve()
    processed_root = Path(
        os.environ.get("PROCESSED_ROOT", DEFAULT_PROCESSED_ROOT)
    ).resolve()
    mano_root = Path(os.environ.get("MANO_ASSETS_ROOT", DEFAULT_MANO_ROOT)).resolve()
    method_label = f"ddim{args.steps}_seed{args.seed}"
    outputs_root = (
        ROOT_DIR
        / "outputs/hot3d_diffusion_inpaint_no_post"
        / package_label
        / checkpoint_label
        / method_label
    )
    reports_root = (
        ROOT_DIR
        / "reports/hot3d_diffusion_inpaint_no_post"
        / package_label
        / checkpoint_label
        / method_label
    )
    return Experiment(
        checkpoint=checkpoint,
        checkpoint_label=checkpoint_label,
        package_label=package_label,
        steps=args.steps,
        seed=args.seed,
        max_gap=args.max_gap,
        hot3d_root=hot3d_root,
        visual_sidecar_root=visual_sidecar_root,
        processed_root=processed_root,
        mano_root=mano_root,
        outputs_root=outputs_root,
        reports_root=reports_root,
        manifest=reports_root
        / f"hot3d_hawor_anchored_le{args.max_gap}_manifest.json",
        missing_manifest=reports_root / "hot3d_hawor_missing_manifest.json",
        all_anchor_manifest=reports_root
        / (
            f"hot3d_anchored_le{args.max_gap}_all_anchors_manifest.json"
        ),
        visualization_manifest=reports_root
        / (
            f"hot3d_visualization_anchored_le{args.max_gap}"
            "_with_edge_extrapolation_manifest.json"
        ),
        source_run=outputs_root / "diffusion_inpaint_source/run",
        no_post_run=outputs_root / "c0_missing_only/run",
        bidirectional_run=outputs_root / "c0_bidirectional_anchored/run",
        metric_json=reports_root
        / f"hot3d_anchored_le{args.max_gap}_diffusion_inpaint_c0_bidirectional.json",
        segment_comparison_json=reports_root
        / "hot3d_no_post_vs_bidirectional_full_segment_w_wa.json",
        report_md=reports_root
        / f"hot3d_anchored_le{args.max_gap}_diffusion_inpaint_c0_bidirectional.md",
        hybrid_metric_json=reports_root
        / "hot3d_direct_infill_hybrid_metrics.json",
        hybrid_report_md=reports_root
        / "hot3d_direct_infill_hybrid_metrics.md",
        hawor_common_manifest=reports_root
        / (
            f"hot3d_anchored_le{args.max_gap}"
            "_bidirectional_hawor_common_right_manifest.json"
        ),
        ours_hawor_metric_json=reports_root
        / "ours_bidirectional_common_right_worldmetrics.json",
        hawor_metric_json=reports_root
        / "hawor_e2e_common_right_worldmetrics.json",
        hawor_comparison_json=reports_root
        / (
            f"hot3d_anchored_le{args.max_gap}"
            "_bidirectional_vs_hawor_common_right.json"
        ),
        hawor_comparison_md=reports_root
        / (
            f"hot3d_anchored_le{args.max_gap}"
            "_bidirectional_vs_hawor_common_right.md"
        ),
        visualization_dir=(
            ROOT_DIR
            / "visualizations/hot3d_c0_hybrid_world"
            / f"{package_label}_{checkpoint_label}_{method_label}_bidirectional"
        ),
    )


def evaluation_artifacts(
    experiment: Experiment,
    anchor_scope: str,
) -> EvaluationArtifacts:
    if anchor_scope == "two-sided":
        return EvaluationArtifacts(
            anchor_scope=anchor_scope,
            manifest=experiment.manifest,
            metric_json=experiment.metric_json,
            segment_comparison_json=experiment.segment_comparison_json,
            report_md=experiment.report_md,
            hybrid_metric_json=experiment.hybrid_metric_json,
            hybrid_report_md=experiment.hybrid_report_md,
            hawor_common_manifest=experiment.hawor_common_manifest,
            ours_hawor_metric_json=experiment.ours_hawor_metric_json,
            hawor_metric_json=experiment.hawor_metric_json,
            hawor_comparison_json=experiment.hawor_comparison_json,
            hawor_comparison_md=experiment.hawor_comparison_md,
        )
    if anchor_scope != "all":
        raise ValueError(f"Unsupported anchor scope: {anchor_scope!r}")
    stem = f"hot3d_anchored_le{experiment.max_gap}"
    reports_root = experiment.reports_root
    return EvaluationArtifacts(
        anchor_scope=anchor_scope,
        manifest=experiment.all_anchor_manifest,
        metric_json=reports_root
        / f"{stem}_diffusion_inpaint_c0_all_anchors.json",
        segment_comparison_json=reports_root
        / "hot3d_no_post_vs_bidirectional_all_anchors_full_segment_w_wa.json",
        report_md=reports_root
        / f"{stem}_diffusion_inpaint_c0_all_anchors.md",
        hybrid_metric_json=reports_root
        / "hot3d_direct_infill_hybrid_all_anchors_metrics.json",
        hybrid_report_md=reports_root
        / "hot3d_direct_infill_hybrid_all_anchors_metrics.md",
        hawor_common_manifest=reports_root
        / f"{stem}_bidirectional_hawor_common_right_all_anchors_manifest.json",
        ours_hawor_metric_json=reports_root
        / "ours_bidirectional_common_right_all_anchors_worldmetrics.json",
        hawor_metric_json=reports_root
        / "hawor_e2e_common_right_all_anchors_worldmetrics.json",
        hawor_comparison_json=reports_root
        / f"{stem}_bidirectional_vs_hawor_common_right_all_anchors.json",
        hawor_comparison_md=reports_root
        / f"{stem}_bidirectional_vs_hawor_common_right_all_anchors.md",
    )


def command_environment(
    experiment: Experiment,
    *,
    force: bool,
) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "GENMO_PYTHON": str(GENMO_PYTHON),
            "OURS_CKPT": str(experiment.checkpoint),
            "CKPT_LABEL": experiment.checkpoint_label,
            "HOT3D_ROOT": str(experiment.hot3d_root),
            "HOT3D_PACKAGE_LABEL": experiment.package_label,
            "VISUAL_SIDECAR_ROOT": str(experiment.visual_sidecar_root),
            "PROCESSED_ROOT": str(experiment.processed_root),
            "MANO_ASSETS_ROOT": str(experiment.mano_root),
            "DIFFUSION_STEPS": str(experiment.steps),
            "DIFFUSION_SEED": str(experiment.seed),
            "MAX_GAP_LENGTH": str(experiment.max_gap),
            "FORCE": "1" if force else "0",
        }
    )
    return env


def run_command(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    stdout_path: Path | None = None,
) -> None:
    print(f"[run] {shlex.join(command)}", flush=True)
    if stdout_path is None:
        subprocess.run(command, cwd=ROOT_DIR, env=env, check=True)
        return
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as output:
        subprocess.run(
            command,
            cwd=ROOT_DIR,
            env=env,
            check=True,
            stdout=output,
            text=True,
        )


def load_manifest_seqs(
    experiment: Experiment,
    manifest: Path | None = None,
) -> list[str]:
    selected_manifest = manifest or experiment.manifest
    if not selected_manifest.is_file():
        return []
    payload = json.loads(selected_manifest.read_text(encoding="utf-8"))
    return [str(row["seq"]) for row in payload["sequences"]]


def edge_extrapolation_segment(
    raw_segment: dict[str, object],
    length: int,
) -> dict[str, object] | None:
    """Convert a leading or trailing missing run to a one-anchor vis target."""
    start = int(raw_segment["start"])
    end = int(raw_segment["end_exclusive"])
    side_index = int(raw_segment["side_index"])
    if not (0 <= start < end <= length and side_index in (0, 1)):
        return None
    touches_start = start == 0
    touches_end = end == length
    if touches_start == touches_end:
        return None

    segment = copy.deepcopy(raw_segment)
    segment["bin"] = "edge_extrapolation"
    if touches_start:
        segment.update(
            {
                "left_anchor": None,
                "right_anchor": end,
                "anchor_type": "right_only",
                "extrapolation_mode": "backward_from_right",
            }
        )
    else:
        segment.update(
            {
                "left_anchor": start - 1,
                "right_anchor": None,
                "anchor_type": "left_only",
                "extrapolation_mode": "forward_from_left",
            }
        )
    return segment


def gap_length_bin(length: int) -> str:
    if length <= 15:
        return "short_1_15"
    if length <= 30:
        return "medium_16_30"
    if length <= 60:
        return "long_31_60"
    raise ValueError(f"Gap length exceeds supported metric range: {length}")


def segment_anchor_type(segment: dict[str, object]) -> str:
    declared = segment.get("anchor_type")
    if declared in ("two_sided", "left_only", "right_only", "neither"):
        return str(declared)
    has_left = segment.get("left_anchor") is not None
    has_right = segment.get("right_anchor") is not None
    if has_left and has_right:
        return "two_sided"
    if has_left:
        return "left_only"
    if has_right:
        return "right_only"
    return "neither"


def build_visualization_manifest_payload(
    anchored: dict[str, object],
    missing: dict[str, object],
) -> dict[str, object]:
    """Merge official two-anchor targets with visualization-only edge gaps."""
    anchored_rows = {
        str(row["seq"]): copy.deepcopy(row)
        for row in anchored.get("sequences", [])
    }
    edge_segment_count = 0
    edge_hand_frames = 0
    for raw_row in missing.get("sequences", []):
        length = int(raw_row["length"])
        edge_segments = [
            segment
            for raw_segment in raw_row.get("segments", [])
            if (
                segment := edge_extrapolation_segment(raw_segment, length)
            )
            is not None
        ]
        if not edge_segments:
            continue

        seq = str(raw_row["seq"])
        if seq in anchored_rows:
            row = anchored_rows[seq]
        else:
            row = {
                key: copy.deepcopy(value)
                for key, value in raw_row.items()
                if key != "frames"
            }
            row["segments"] = []
            anchored_rows[seq] = row

        existing = {
            (
                int(segment["start"]),
                int(segment["end_exclusive"]),
                int(segment["side_index"]),
            )
            for segment in row.get("segments", [])
        }
        for segment in edge_segments:
            key = (
                int(segment["start"]),
                int(segment["end_exclusive"]),
                int(segment["side_index"]),
            )
            if key in existing:
                continue
            row["segments"].append(segment)
            existing.add(key)
            edge_segment_count += 1
            edge_hand_frames += int(segment["length"])

    rows = sorted(anchored_rows.values(), key=lambda row: int(row["seq"]))
    for row in rows:
        row["segments"] = sorted(
            row.get("segments", []),
            key=lambda segment: (
                int(segment["side_index"]),
                int(segment["start"]),
                int(segment["end_exclusive"]),
            ),
        )
        row["selected_frames"] = sum(
            int(segment["length"]) for segment in row["segments"]
        )

    metric_protocol = copy.deepcopy(anchored.get("protocol", {}))
    return {
        "manifest_kind": "visualization_with_one_sided_edge_extrapolation",
        "visualization_manifest_version": 1,
        "processed_root": anchored.get(
            "processed_root", missing.get("processed_root")
        ),
        "protocol": {
            "official_two_anchor_subset": metric_protocol,
            "leading_edge": "roll backward from the nearest later valid anchor",
            "trailing_edge": "roll forward from the nearest earlier valid anchor",
            "edge_length_limit": None,
            "metric_inclusion": False,
        },
        "official_metric_sequence_count": int(
            anchored.get("sequence_count", len(anchored_rows))
        ),
        "official_metric_selected_frames": int(
            anchored.get("selected_frames", 0)
        ),
        "edge_extrapolation_segments": edge_segment_count,
        "edge_extrapolation_frames": edge_hand_frames,
        "sequence_count": len(rows),
        "selected_segments": sum(len(row["segments"]) for row in rows),
        "selected_frames": sum(int(row["selected_frames"]) for row in rows),
        "sequences": rows,
    }


def build_all_anchor_metric_manifest_payload(
    anchored: dict[str, object],
    missing: dict[str, object],
    *,
    max_length: int,
) -> dict[str, object]:
    """Build a metric manifest with two-sided and one-sided anchored gaps."""
    merged = build_visualization_manifest_payload(anchored, missing)
    anchor_types = ("two_sided", "left_only", "right_only")
    segment_counts = {name: 0 for name in anchor_types}
    frame_counts = {name: 0 for name in anchor_types}
    rows: list[dict[str, object]] = []
    for raw_row in merged["sequences"]:
        segments: list[dict[str, object]] = []
        for raw_segment in raw_row.get("segments", []):
            segment = copy.deepcopy(raw_segment)
            start = int(segment["start"])
            end = int(segment["end_exclusive"])
            length = end - start
            anchor_type = segment_anchor_type(segment)
            if anchor_type not in anchor_types or length > max_length:
                continue
            segment["length"] = length
            segment["bin"] = gap_length_bin(length)
            segment["anchor_type"] = anchor_type
            segments.append(segment)
            segment_counts[anchor_type] += 1
            frame_counts[anchor_type] += length
        if not segments:
            continue
        row = copy.deepcopy(raw_row)
        row["segments"] = segments
        row["selected_frames"] = sum(int(item["length"]) for item in segments)
        rows.append(row)

    one_sided_segments = (
        segment_counts["left_only"] + segment_counts["right_only"]
    )
    one_sided_frames = frame_counts["left_only"] + frame_counts["right_only"]
    return {
        "manifest_kind": "metric_with_two_and_one_sided_anchors",
        "metric_manifest_version": 1,
        "source": anchored.get("source"),
        "processed_root": anchored.get(
            "processed_root", missing.get("processed_root")
        ),
        "protocol": {
            "official_two_anchor_subset": copy.deepcopy(
                anchored.get("protocol", {})
            ),
            "anchor_scope": "all",
            "anchor_types": list(anchor_types),
            "max_length": max_length,
            "leading_edge": "roll backward from the nearest later valid anchor",
            "trailing_edge": "roll forward from the nearest earlier valid anchor",
            "metric_inclusion": True,
        },
        "official_metric_sequence_count": int(
            anchored.get("sequence_count", 0)
        ),
        "official_metric_selected_segments": int(
            anchored.get("selected_segments", 0)
        ),
        "official_metric_selected_frames": int(
            anchored.get("selected_frames", 0)
        ),
        "one_sided_segments": one_sided_segments,
        "one_sided_frames": one_sided_frames,
        "by_anchor_type": {
            name: {
                "segments": segment_counts[name],
                "hand_frames": frame_counts[name],
            }
            for name in anchor_types
        },
        "sequence_count": len(rows),
        "selected_segments": sum(segment_counts.values()),
        "selected_frames": sum(frame_counts.values()),
        "sequences": rows,
    }


def ensure_all_anchor_manifest(experiment: Experiment) -> Path:
    for path, label in (
        (experiment.manifest, "official anchored manifest"),
        (experiment.missing_manifest, "missing-segment manifest"),
    ):
        if not path.is_file():
            raise SystemExit(f"Missing {label}: {path}. Run the model command first.")

    anchored = json.loads(experiment.manifest.read_text(encoding="utf-8"))
    missing = json.loads(experiment.missing_manifest.read_text(encoding="utf-8"))
    payload = build_all_anchor_metric_manifest_payload(
        anchored,
        missing,
        max_length=experiment.max_gap,
    )
    payload["source_manifests"] = {
        "official_anchored": str(experiment.manifest.resolve()),
        "all_missing": str(experiment.missing_manifest.resolve()),
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    destination = experiment.all_anchor_manifest
    if (
        not destination.is_file()
        or destination.read_text(encoding="utf-8") != serialized
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.tmp-{os.getpid()}"
        )
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, destination)
    counts = payload["by_anchor_type"]
    print(
        "[metric] all-anchor manifest: "
        f"{payload['sequence_count']} seqs, {payload['selected_segments']} gaps, "
        f"{payload['selected_frames']} frames "
        f"(two-sided={counts['two_sided']['segments']}, "
        f"left-only={counts['left_only']['segments']}, "
        f"right-only={counts['right_only']['segments']})",
        flush=True,
    )
    return destination


def ensure_visualization_manifest(experiment: Experiment) -> Path:
    for path, label in (
        (experiment.manifest, "official anchored manifest"),
        (experiment.missing_manifest, "missing-segment manifest"),
    ):
        if not path.is_file():
            raise SystemExit(f"Missing {label}: {path}. Run the model command first.")

    anchored = json.loads(experiment.manifest.read_text(encoding="utf-8"))
    missing = json.loads(experiment.missing_manifest.read_text(encoding="utf-8"))
    payload = build_visualization_manifest_payload(anchored, missing)
    payload["source_manifests"] = {
        "official_anchored": str(experiment.manifest.resolve()),
        "all_missing": str(experiment.missing_manifest.resolve()),
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    destination = experiment.visualization_manifest
    if (
        not destination.is_file()
        or destination.read_text(encoding="utf-8") != serialized
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.tmp-{os.getpid()}"
        )
        temporary.write_text(serialized, encoding="utf-8")
        os.replace(temporary, destination)
    sequence_count = int(payload["sequence_count"])
    edge_gap_count = int(payload["edge_extrapolation_segments"])
    print(
        f"[vis] target manifest: {destination} "
        f"({sequence_count} seqs, {edge_gap_count} edge gaps)",
        flush=True,
    )
    return destination


def prediction_path(run: Path, seq: str, prediction_name: str) -> Path:
    return (
        run
        / "hot3d/test"
        / f"seq_{seq}"
        / "predictions"
        / prediction_name
        / "predict_output.pt"
    )


def prediction_count(run: Path, prediction_name: str, seqs: list[str]) -> int:
    return sum(
        prediction_path(run, seq, prediction_name).is_file() for seq in seqs
    )


def active_bidirectional_pids(experiment: Experiment) -> list[int]:
    markers = (
        "build_hot3d_c0_infill_bidirectional.py",
        "probe_hot3d_invisible_masks.py",
        "compare_hot3d_c0_infill_segment_w_wa.py",
        "make_hot3d_bidirectional_inpaint_report.py",
    )
    experiment_path = str(experiment.outputs_root)
    pids: list[int] = []
    for process_dir in Path("/proc").glob("[0-9]*"):
        try:
            command = (
                (process_dir / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode("utf-8", errors="replace")
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if experiment_path in command and any(marker in command for marker in markers):
            pids.append(int(process_dir.name))
    return sorted(pids)


def require_model_cache(experiment: Experiment, seqs: list[str]) -> None:
    if not experiment.manifest.is_file():
        raise SystemExit(
            "No anchored manifest. Run the model command for this checkpoint first."
        )
    missing_source = [
        seq
        for seq in seqs
        if not prediction_path(
            experiment.source_run, seq, SOURCE_PREDICTION
        ).is_file()
    ]
    missing_no_post = [
        seq
        for seq in seqs
        if not prediction_path(
            experiment.no_post_run, seq, NO_POST_PREDICTION
        ).is_file()
    ]
    if missing_source or missing_no_post:
        raise SystemExit(
            "Model cache is incomplete "
            f"(source missing={len(missing_source)}, "
            f"no-post missing={len(missing_no_post)}). "
            "Run the model command first."
        )


def require_source_cache(experiment: Experiment, seqs: list[str]) -> None:
    missing_source: list[str] = []
    for seq in seqs:
        output = prediction_path(experiment.source_run, seq, SOURCE_PREDICTION)
        direct_sample = output.parent / "sample.pt"
        fallback_sample = (
            experiment.source_run
            / "hot3d/test"
            / f"seq_{seq}"
            / "inputs/gt/sample.pt"
        )
        if not output.is_file() or not (
            direct_sample.is_file() or fallback_sample.is_file()
        ):
            missing_source.append(seq)
    if missing_source:
        raise SystemExit(
            "Diffusion source cache is incomplete for sequences "
            f"{missing_source}. Run the model command first."
        )


def run_model(args: argparse.Namespace, experiment: Experiment) -> None:
    if not experiment.checkpoint.is_file():
        raise FileNotFoundError(experiment.checkpoint)
    env = command_environment(experiment, force=args.force)
    env["GPU_IDS"] = args.gpus
    env["RUN_HAWOR_COMPARISON"] = "0"
    print(
        "[model] Runs checkpoint inference, creates diffusion source/no-post "
        "cache, and writes the baseline report.",
        flush=True,
    )
    run_command(
        ["bash", "script/eval_metrics/run_hot3d_diffusion_inpaint_eval.sh"],
        env=env,
    )


def run_metric(args: argparse.Namespace, experiment: Experiment) -> None:
    if args.anchor_scope == "all":
        ensure_all_anchor_manifest(experiment)
    artifacts = evaluation_artifacts(experiment, args.anchor_scope)
    seqs = load_manifest_seqs(experiment, artifacts.manifest)
    if args.anchor_scope == "all":
        require_source_cache(experiment, seqs)
    else:
        require_model_cache(experiment, seqs)
    active_pids = active_bidirectional_pids(experiment)
    if active_pids:
        raise SystemExit(
            "A bidirectional evaluation for this experiment is already running "
            f"(PID {active_pids}). Use the status command instead."
        )
    env = command_environment(experiment, force=args.force)
    env.update(
        {
            "BLEND_CURVE": args.blend_curve,
            "ANCHOR_SCOPE": args.anchor_scope,
            "ANCHORED_MANIFEST": str(artifacts.manifest),
            "METRIC_JSON": str(artifacts.metric_json),
            "SEGMENT_COMPARISON_JSON": str(
                artifacts.segment_comparison_json
            ),
            "METRIC_MD": str(artifacts.report_md),
        }
    )
    print(
        f"[metric] Builds/reuses outputs for {len(seqs)} sequences "
        f"(anchor-scope={args.anchor_scope}), then evaluates combined and "
        "per-gap metrics.",
        flush=True,
    )
    run_command(
        [
            "bash",
            "script/eval_metrics/run_hot3d_diffusion_inpaint_bidirectional_eval.sh",
        ],
        env=env,
    )
    try:
        run_hybrid_metric(args, experiment)
    except subprocess.CalledProcessError as error:
        print(
            "[hybrid] auxiliary evaluator failed "
            f"(exit={error.returncode}); anchored metrics remain valid and "
            "the pipeline will continue.",
            file=sys.stderr,
            flush=True,
        )

    if args.compare_hawor:
        run_hawor_comparison(args, experiment)


def run_hybrid_metric(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    manifest = experiment.missing_manifest
    seqs = load_manifest_seqs(experiment, manifest)
    require_source_cache(experiment, seqs)
    force_args: list[str] = []
    if getattr(args, "force", False):
        force_args.append("--force")
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/build_hot3d_c0_infill_no_post.py",
            "--manifest",
            str(manifest),
            "--source-run",
            str(experiment.source_run),
            "--source-prediction-name",
            SOURCE_PREDICTION,
            "--output-run",
            str(experiment.no_post_run),
            "--output-prediction-name",
            NO_POST_PREDICTION,
            "--mano-assets-root",
            str(experiment.mano_root),
            *force_args,
        ]
    )
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/build_hot3d_c0_infill_bidirectional.py",
            "--manifest",
            str(manifest),
            "--source-run",
            str(experiment.source_run),
            "--source-prediction-name",
            SOURCE_PREDICTION,
            "--no-post-run",
            str(experiment.no_post_run),
            "--no-post-prediction-name",
            NO_POST_PREDICTION,
            "--output-run",
            str(experiment.bidirectional_run),
            "--output-prediction-name",
            BIDIRECTIONAL_PREDICTION,
            "--mano-assets-root",
            str(experiment.mano_root),
            "--blend-curve",
            args.blend_curve,
            *force_args,
        ]
    )
    missing_bidirectional = [
        seq
        for seq in seqs
        if not prediction_path(
            experiment.bidirectional_run,
            seq,
            BIDIRECTIONAL_PREDICTION,
        ).is_file()
    ]
    if missing_bidirectional:
        raise SystemExit(
            "Bidirectional cache is incomplete "
            f"({len(missing_bidirectional)}/{len(seqs)} sequences missing). "
            "Run the metric command first."
        )
    print(
        f"[hybrid] Evaluating direct/infill routing on {len(seqs)} full sequences.",
        flush=True,
    )
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/eval_sequence_hybrid_metrics.py",
            "--manifest",
            str(manifest),
            "--source-run",
            str(experiment.source_run),
            "--source-prediction-name",
            SOURCE_PREDICTION,
            "--infill-run",
            str(experiment.bidirectional_run),
            "--infill-prediction-name",
            BIDIRECTIONAL_PREDICTION,
            "--dataset",
            "hot3d",
            "--split",
            "test",
            "--case-field",
            "seq",
            "--mano-assets-root",
            str(experiment.mano_root),
            "--require-reference-visibility",
            "--out-json",
            str(experiment.hybrid_metric_json),
            "--out-md",
            str(experiment.hybrid_report_md),
        ]
    )

def run_hawor_comparison(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    if args.anchor_scope == "all":
        ensure_all_anchor_manifest(experiment)
    artifacts = evaluation_artifacts(experiment, args.anchor_scope)
    seqs = load_manifest_seqs(experiment, artifacts.manifest)
    if not artifacts.metric_json.is_file():
        raise SystemExit(
            f"Bidirectional {args.anchor_scope} metric is missing. Run metric before "
            "compare-hawor."
        )
    missing_bidirectional = [
        seq
        for seq in seqs
        if not prediction_path(
            experiment.bidirectional_run,
            seq,
            BIDIRECTIONAL_PREDICTION,
        ).is_file()
    ]
    if missing_bidirectional:
        raise SystemExit(
            "Bidirectional cache is incomplete "
            f"({len(missing_bidirectional)}/{len(seqs)} sequences missing). "
            "Run the metric command first."
        )

    comparison_gt_root = args.comparison_gt_root.expanduser().resolve()
    hawor_run = args.hawor_run.expanduser().resolve()
    hawor_checkpoint = args.hawor_checkpoint.expanduser().resolve()
    hawor_infiller_weight = args.hawor_infiller_weight.expanduser().resolve()
    required_directories = (
        (comparison_gt_root / "hot3d/test", "comparison GT split"),
        (hawor_run / "hot3d/test", "HaWoR cached run"),
    )
    for path, label in required_directories:
        if not path.is_dir():
            raise FileNotFoundError(f"Missing {label}: {path}")
    for path, label in (
        (hawor_checkpoint, "HaWoR image-regressor checkpoint"),
        (hawor_infiller_weight, "HaWoR infiller checkpoint"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")

    print(
        "[compare-hawor] Selects complete finite right-hand gaps shared by "
        "bidirectional Ours and HaWoR, then recomputes both methods with the "
        "same v7 GT camera/metric protocol.",
        flush=True,
    )
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/build_hot3d_infill_common_manifest.py",
            "--source",
            str(artifacts.manifest),
            "--ours-run",
            str(experiment.bidirectional_run),
            "--ours-prediction-name",
            BIDIRECTIONAL_PREDICTION,
            "--hawor-run",
            str(hawor_run),
            "--hawor-prediction-name",
            args.hawor_prediction_name,
            "--hand",
            HAWOR_COMPARISON_HAND,
            "--out-json",
            str(artifacts.hawor_common_manifest),
        ]
    )
    common = json.loads(
        artifacts.hawor_common_manifest.read_text(encoding="utf-8")
    )
    common_sequences = int(common.get("sequence_count", 0))
    common_segments = int(common.get("selected_segments", 0))
    common_frames = int(common.get("selected_frames", 0))
    if common_segments == 0:
        raise SystemExit(
            "Ours and the configured HaWoR cache have no complete finite "
            "right-hand gaps in common."
        )
    print(
        "[compare-hawor] common scope: "
        f"{common_sequences} clips, {common_segments} gaps, "
        f"{common_frames} missing frames",
        flush=True,
    )

    logs_root = experiment.outputs_root / "logs"
    probe_common = [
        "--processed-root",
        str(experiment.processed_root),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--gt-h5-root",
        str(comparison_gt_root),
        "--anchored-manifest",
        str(artifacts.hawor_common_manifest),
        "--progress-every",
        "10",
    ]
    scope_label = args.anchor_scope.replace("-", "_")
    if args.anchor_scope == "all":
        ours_context = (
            "two-anchor bidirectional endpoint blending; one-sided gaps retain "
            "the matching forward/backward no-post rollout"
        )
    else:
        ours_context = (
            f"two-anchor bidirectional {args.blend_curve} endpoint blending"
        )
    for label, run_root, prediction_name, output_json in (
        (
            "ours",
            experiment.bidirectional_run,
            BIDIRECTIONAL_PREDICTION,
            artifacts.ours_hawor_metric_json,
        ),
        (
            "hawor",
            hawor_run,
            args.hawor_prediction_name,
            artifacts.hawor_metric_json,
        ),
    ):
        print(f"[compare-hawor] evaluating {label}", flush=True)
        run_command(
            [
                str(GENMO_PYTHON),
                "script/eval_metrics/probe_hot3d_invisible_masks.py",
                "--run-root",
                str(run_root),
                "--prediction-name",
                prediction_name,
                *probe_common,
                "--out-json",
                str(output_json),
            ],
            stdout_path=logs_root / f"hot3d_compare_hawor_{scope_label}_{label}.log",
        )

    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/make_hot3d_c0_infill_comparison.py",
            "--manifest",
            str(artifacts.hawor_common_manifest),
            "--ours",
            str(artifacts.ours_hawor_metric_json),
            "--hawor",
            str(artifacts.hawor_metric_json),
            "--ours-label",
            f"Ours {experiment.checkpoint_label} bidirectional",
            "--ours-context",
            ours_context,
            "--hawor-label",
            "HaWoR regressor + infiller",
            "--ours-checkpoint",
            str(experiment.checkpoint),
            "--hawor-checkpoint",
            str(hawor_checkpoint),
            "--hawor-infiller-weight",
            str(hawor_infiller_weight),
            "--out-json",
            str(artifacts.hawor_comparison_json),
            "--out-md",
            str(artifacts.hawor_comparison_md),
        ]
    )
    print(
        f"[compare-hawor] completed: {artifacts.hawor_comparison_md}",
        flush=True,
    )


def visualization_seqs(
    args: argparse.Namespace,
    experiment: Experiment,
) -> tuple[list[str], Path]:
    manifest = ensure_visualization_manifest(experiment)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    available = {str(row["seq"]) for row in payload["sequences"]}
    seqs = [str(value).removeprefix("seq_") for value in args.seq]
    absent = sorted(set(seqs) - available)
    if absent:
        raise SystemExit(
            "Sequences have neither an official two-anchor gap nor an eligible "
            f"one-sided edge gap: {absent}"
        )
    require_source_cache(experiment, seqs)
    return seqs, manifest


def build_visualization_sequences(
    args: argparse.Namespace,
    experiment: Experiment,
    seqs: list[str],
    manifest: Path,
) -> None:
    no_post_command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_c0_infill_no_post.py",
        "--manifest",
        str(manifest),
        "--source-run",
        str(experiment.source_run),
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--output-run",
        str(experiment.no_post_run),
        "--output-prediction-name",
        NO_POST_PREDICTION,
        "--mano-assets-root",
        str(experiment.mano_root),
        "--no-summary",
        "--seq",
        *seqs,
    ]
    build_command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_c0_infill_bidirectional.py",
        "--run-root",
        str(experiment.outputs_root),
        "--manifest",
        str(manifest),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--blend-curve",
        args.blend_curve,
        "--no-summary",
        "--seq",
        *seqs,
    ]
    if args.force:
        no_post_command.append("--force")
        build_command.append("--force")
    run_command(no_post_command)
    run_command(build_command)


def rerun_output_path(
    args: argparse.Namespace,
    experiment: Experiment,
    seqs: list[str],
) -> Path:
    if args.rerun_output is not None:
        return args.rerun_output.expanduser().resolve()
    if len(seqs) == 1:
        sequence_label = f"seq_{seqs[0]}"
    else:
        sequence_label = "seqs_" + "_".join(seqs)
    preview_label = "" if args.max_frames == 0 else f"_preview{args.max_frames}"
    return (
        experiment.visualization_dir
        / f"{sequence_label}_hybrid_c0_first_pointcloud{preview_label}.rrd"
    )


def export_rerun_visualization(
    args: argparse.Namespace,
    experiment: Experiment,
    seqs: list[str],
    manifest: Path,
) -> Path:
    output = rerun_output_path(args, experiment, seqs)
    command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/export_hot3d_c0_hybrid_rerun.py",
        "--run-root",
        str(experiment.outputs_root),
        "--manifest",
        str(manifest),
        "--processed-root",
        str(experiment.processed_root),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--source-subdir",
        "diffusion_inpaint_source",
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--rollout-subdir",
        "c0_bidirectional_anchored",
        "--rollout-prediction-name",
        BIDIRECTIONAL_PREDICTION,
        "--seq",
        *seqs,
        "--fps",
        str(args.fps),
        "--frame-stride",
        str(args.rerun_frame_stride),
        "--max-frames",
        str(args.max_frames),
        "--max-points",
        str(args.rerun_max_points),
        "--output",
        str(output),
    ]
    if args.rerun_spawn:
        command.append("--spawn")
    print(
        "[rerun] Exports the first-frame c0 point cloud with simultaneous "
        "GT and hybrid pred/infill MANO meshes.",
        flush=True,
    )
    run_command(command)
    return output


def run_visualization(args: argparse.Namespace, experiment: Experiment) -> None:
    seqs, manifest = visualization_seqs(args, experiment)
    print(
        "[vis] Builds/reuses only the requested bidirectional sequence, then "
        "renders a world-space MP4.",
        flush=True,
    )
    build_visualization_sequences(args, experiment, seqs, manifest)

    suffix = (
        "bidirectional_full"
        if args.max_frames == 0
        else f"bidirectional_preview{args.max_frames}"
    )
    run_command(
        [
            str(GENMO_PYTHON),
            "script/eval_metrics/visualize_hot3d_c0_hybrid_world.py",
            "--run-root",
            str(experiment.outputs_root),
            "--manifest",
            str(manifest),
            "--processed-root",
            str(experiment.processed_root),
            "--mano-assets-root",
            str(experiment.mano_root),
            "--source-subdir",
            "diffusion_inpaint_source",
            "--source-prediction-name",
            SOURCE_PREDICTION,
            "--rollout-subdir",
            "c0_bidirectional_anchored",
            "--rollout-prediction-name",
            BIDIRECTIONAL_PREDICTION,
            "--seq",
            *seqs,
            "--fps",
            str(args.fps),
            "--max-frames",
            str(args.max_frames),
            "--suffix",
            suffix,
            "--out-dir",
            str(experiment.visualization_dir),
        ]
    )
    if args.with_rerun:
        output = export_rerun_visualization(args, experiment, seqs, manifest)
        print(f"[vis] Rerun recording: {output}", flush=True)


def run_rerun_visualization(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    seqs, manifest = visualization_seqs(args, experiment)
    print(
        "[rerun] Builds/reuses only the requested bidirectional sequence, then "
        "writes the first-frame-c0 point-cloud recording.",
        flush=True,
    )
    build_visualization_sequences(args, experiment, seqs, manifest)
    output = export_rerun_visualization(args, experiment, seqs, manifest)
    print(f"[rerun] completed: {output}", flush=True)


def show_status(experiment: Experiment) -> None:
    seqs = load_manifest_seqs(experiment)
    total = len(seqs)
    source_count = prediction_count(
        experiment.source_run, SOURCE_PREDICTION, seqs
    )
    no_post_count = prediction_count(
        experiment.no_post_run, NO_POST_PREDICTION, seqs
    )
    bidirectional_count = prediction_count(
        experiment.bidirectional_run, BIDIRECTIONAL_PREDICTION, seqs
    )
    active_pids = active_bidirectional_pids(experiment)
    all_artifacts = evaluation_artifacts(experiment, "all")
    all_seqs = load_manifest_seqs(experiment, all_artifacts.manifest)
    all_total = len(all_seqs)
    all_bidirectional_count = prediction_count(
        experiment.bidirectional_run, BIDIRECTIONAL_PREDICTION, all_seqs
    )
    print(f"checkpoint: {experiment.checkpoint}")
    print(f"experiment: {experiment.outputs_root}")
    print(
        f"manifest: {'ready' if experiment.manifest.is_file() else 'missing'} "
        f"({total} seqs)"
    )
    print(f"model source cache: {source_count}/{total}")
    print(f"model no-post cache: {no_post_count}/{total}")
    print(f"bidirectional cache: {bidirectional_count}/{total}")
    print(
        "bidirectional job: "
        + (f"running (PID {active_pids})" if active_pids else "not running")
    )
    print(
        "full metric: "
        + ("ready" if experiment.metric_json.is_file() else "missing")
    )
    print(
        "full report: "
        + ("ready" if experiment.report_md.is_file() else "missing")
    )
    print(
        "hybrid metric: "
        + ("ready" if experiment.hybrid_metric_json.is_file() else "missing")
    )
    print(
        "hybrid report: "
        + ("ready" if experiment.hybrid_report_md.is_file() else "missing")
    )
    print(
        "HaWoR comparison: "
        + ("ready" if experiment.hawor_comparison_md.is_file() else "missing")
    )
    print(
        "all-anchor manifest: "
        + (
            f"ready ({all_total} seqs)"
            if all_artifacts.manifest.is_file()
            else "missing"
        )
    )
    if all_artifacts.manifest.is_file():
        print(
            "all-anchor bidirectional cache: "
            f"{all_bidirectional_count}/{all_total}"
        )
    print(
        "all-anchor metric/report: "
        + (
            "ready"
            if all_artifacts.metric_json.is_file()
            and all_artifacts.report_md.is_file()
            else "missing"
        )
    )
    print(
        "all-anchor HaWoR comparison: "
        + (
            "ready"
            if all_artifacts.hawor_comparison_md.is_file()
            else "missing"
        )
    )
    if active_pids:
        print("next: wait; use status again later")
    elif (
        not experiment.manifest.is_file()
        or source_count < total
        or no_post_count < total
    ):
        print("next: model")
    elif not experiment.metric_json.is_file():
        print("next: metric")
    elif not experiment.hawor_comparison_md.is_file():
        print("next: compare-hawor, vis --seq <id>, or rerun --seq <id>")
    elif not (
        all_artifacts.metric_json.is_file()
        and all_artifacts.report_md.is_file()
    ):
        print("next: metric --anchor-scope all [--compare-hawor]")
    elif not all_artifacts.hawor_comparison_md.is_file():
        print("next: compare-hawor --anchor-scope all")
    else:
        print("next: vis --seq <id>, rerun --seq <id>, or inspect the report")
    if not (
        experiment.hybrid_metric_json.is_file()
        and experiment.hybrid_report_md.is_file()
    ):
        print(
            "optional: full-sequence hybrid diagnostic is unavailable; "
            "legacy caches may lack reference_has_bbx_mask"
        )


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path(os.environ.get("OURS_CKPT", DEFAULT_CHECKPOINT)),
        help="Checkpoint path; defaults to the current epoch99 experiment.",
    )
    parser.add_argument(
        "--label",
        default=os.environ.get("CKPT_LABEL"),
        help="Optional unique cache label; defaults to the checkpoint filename.",
    )
    parser.add_argument(
        "--steps", type=int, default=int(os.environ.get("DIFFUSION_STEPS", "10"))
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.environ.get("DIFFUSION_SEED", "1234"))
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        choices=(30, 60),
        default=int(os.environ.get("MAX_GAP_LENGTH", "60")),
    )

def add_anchor_scope_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--anchor-scope",
        choices=("two-sided", "all"),
        default=os.environ.get("HOT3D_ANCHOR_SCOPE", "two-sided"),
        help=(
            "two-sided preserves the historical metric; all additionally includes "
            "left-only/right-only gaps and reports combined plus separate groups."
        ),
    )



def add_hawor_comparison_arguments(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument(
        "--comparison-gt-root",
        type=Path,
        default=Path(
            os.environ.get(
                "HOT3D_COMPARISON_GT_ROOT",
                DEFAULT_COMPARISON_GT_ROOT,
            )
        ),
        help="Common v7 GT root used to rescore both methods.",
    )
    parser.add_argument(
        "--hawor-run",
        type=Path,
        default=Path(
            os.environ.get("HAWOR_COMPARISON_RUN", DEFAULT_HAWOR_RUN)
        ),
        help="Cached HaWoR image-regressor + infiller run root.",
    )
    parser.add_argument(
        "--hawor-prediction-name",
        default=os.environ.get(
            "HAWOR_COMPARISON_PREDICTION_NAME",
            DEFAULT_HAWOR_PREDICTION,
        ),
    )
    parser.add_argument(
        "--hawor-checkpoint",
        type=Path,
        default=Path(
            os.environ.get("HAWOR_CKPT", DEFAULT_HAWOR_CHECKPOINT)
        ),
    )
    parser.add_argument(
        "--hawor-infiller-weight",
        type=Path,
        default=Path(
            os.environ.get(
                "HAWOR_INFILLER_WEIGHT",
                DEFAULT_HAWOR_INFILLER_WEIGHT,
            )
        ),
    )


def add_sequence_visualization_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 keeps every frame; positive values make a uniform preview.",
    )
    parser.add_argument(
        "--blend-curve", choices=("linear", "smoothstep"), default="smoothstep"
    )
    parser.add_argument("--force", action="store_true")


def add_rerun_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rerun-output",
        type=Path,
        default=None,
        help="Override the default .rrd path under the experiment vis directory.",
    )
    parser.add_argument(
        "--rerun-max-points",
        type=int,
        default=100000,
        help="Maximum number of colored first-frame xyzmap points; 0 keeps all.",
    )
    parser.add_argument(
        "--rerun-frame-stride",
        type=int,
        default=1,
        help="Log every Nth MANO frame; the final frame is always retained.",
    )
    parser.add_argument(
        "--rerun-spawn",
        action="store_true",
        help="Open the Rerun viewer while also saving the .rrd file.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HOT3D bidirectional 统一入口：model、metric、compare-hawor、vis、rerun 和 status。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "当前默认 epoch99：\n"
            "  ./script/hot3d_infill status\n"
            "  ./script/hot3d_infill metric\n"
            "  ./script/hot3d_infill metric --anchor-scope all\n"
            "  ./script/hot3d_infill compare-hawor\n"
            "  ./script/hot3d_infill metric --compare-hawor\n"
            "  ./script/hot3d_infill vis --seq 216\n"
            "  ./script/hot3d_infill rerun --seq 216\n\n"
            "切换 checkpoint：先 export OURS_CKPT=/path/to/checkpoint.ckpt"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser(
        "status", help="只查看已有产物，不运行模型或指标。"
    )
    add_common_arguments(status_parser)

    model_parser = subparsers.add_parser(
        "model", help="GPU 推理：checkpoint -> diffusion source/no-post cache。"
    )
    add_common_arguments(model_parser)
    model_parser.add_argument("--gpus", default="0")
    model_parser.add_argument("--force", action="store_true")

    metric_parser = subparsers.add_parser(
        "metric", help="全量评测：cache -> bidirectional -> W/WA 等指标。"
    )
    add_common_arguments(metric_parser)
    metric_parser.add_argument(
        "--blend-curve", choices=("linear", "smoothstep"), default="smoothstep"
    )
    metric_parser.add_argument(
        "--compare-hawor",
        action="store_true",
        help="metric 完成后追加受控的右手同 gap HaWoR 对比。",
    )
    add_anchor_scope_argument(metric_parser)
    add_hawor_comparison_arguments(metric_parser)
    metric_parser.add_argument("--force", action="store_true")

    hawor_parser = subparsers.add_parser(
        "compare-hawor",
        aliases=("hawor",),
        help="metric 后评测：bidirectional Ours vs HaWoR 同右手 gaps。",
    )
    add_common_arguments(hawor_parser)
    hawor_parser.add_argument(
        "--blend-curve",
        choices=("linear", "smoothstep"),
        default="smoothstep",
        help="必须与已生成的 bidirectional metric 设置一致。",
    )
    add_hawor_comparison_arguments(hawor_parser)
    add_anchor_scope_argument(hawor_parser)

    vis_parser = subparsers.add_parser(
        "vis", help="可视化：生成 world-space MP4，并默认追加 c0 点云 Rerun。"
    )
    add_sequence_visualization_arguments(vis_parser)
    add_rerun_arguments(vis_parser)
    vis_parser.add_argument(
        "--no-rerun",
        dest="with_rerun",
        action="store_false",
        help="Only render the legacy MP4 and skip the appended Rerun export.",
    )
    vis_parser.set_defaults(with_rerun=True)

    rerun_parser = subparsers.add_parser(
        "rerun",
        help="3D 点云：首帧 c0 坐标系同时显示 GT 与 pred/infill，输出 .rrd。",
    )
    add_sequence_visualization_arguments(rerun_parser)
    add_rerun_arguments(rerun_parser)

    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if hasattr(args, "fps") and args.fps <= 0:
        parser.error("--fps must be positive")
    if hasattr(args, "max_frames") and args.max_frames < 0:
        parser.error("--max-frames cannot be negative")
    if hasattr(args, "rerun_frame_stride") and args.rerun_frame_stride < 1:
        parser.error("--rerun-frame-stride must be >= 1")
    if hasattr(args, "rerun_max_points") and args.rerun_max_points < 0:
        parser.error("--rerun-max-points cannot be negative")
    experiment = experiment_from_args(args)
    if args.command == "status":
        show_status(experiment)
    elif args.command == "model":
        run_model(args, experiment)
    elif args.command == "metric":
        run_metric(args, experiment)
    elif args.command in ("compare-hawor", "hawor"):
        run_hawor_comparison(args, experiment)
    elif args.command == "vis":
        run_visualization(args, experiment)
    elif args.command == "rerun":
        run_rerun_visualization(args, experiment)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
