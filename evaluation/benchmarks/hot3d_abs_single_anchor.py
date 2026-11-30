from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
GENMO_PYTHON = Path(
    os.environ.get("GENMO_PYTHON", "/root/miniconda3/envs/genmo/bin/python")
)
DEFAULT_CHECKPOINT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/runs/"
    "0830_rel_cam_full_normal_20260830_171538/checkpoints/"
    "epoch24-val_loss_total1399.0258.ckpt"
)
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d"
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
DEFAULT_HAWOR_CHECKPOINT = DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/hawor.ckpt"
DEFAULT_HAWOR_INFILLER = DEFAULT_HAWOR_ROOT / "weights/hawor/checkpoints/infiller.pt"
DEFAULT_HAWOR_PREDICTION = "hawor_infiller_extended"
DEFAULT_PACKAGE_LABEL = "gtsidecar_hawor_visibility"
SOURCE_PREDICTION = "ours_diffusion_inpaint_all"
DIRECTION_CONFIG = {
    "left_forward": {
        "subdir": "c0_abs_left_forward",
        "prediction": "ours_diffusion_inpaint_c0_abs_left_forward",
        "build_scope": "left_available",
        "metric_scopes": ("two_sided", "left_available", "left_edge_only"),
        "label": "Left-forward single GO anchor + absolute transl_c0",
    },
    "right_backward": {
        "subdir": "c0_abs_right_backward",
        "prediction": "ours_diffusion_inpaint_c0_abs_right_backward",
        "build_scope": "right_available",
        "metric_scopes": ("two_sided", "right_available", "right_edge_only"),
        "label": "Right-backward single GO anchor + absolute transl_c0",
    },
}
ALL_PREDICTABLE_CONFIG = {
    "all_predictable": {
        "subdir": "c0_abs_all_predictable",
        "prediction": "ours_diffusion_inpaint_c0_abs_all_predictable",
        "build_scope": "all_predictable",
        "metric_scopes": ("all_predictable",),
        "label": "All predictable gaps (left-preferred single GO anchor) + absolute transl_c0",
    }
}
PREDICTION_CONFIG = {**DIRECTION_CONFIG, **ALL_PREDICTABLE_CONFIG}
SCOPE_FILENAMES = {
    "all_predictable": "hot3d_abs_all_predictable_le{max_gap}_manifest.json",
    "two_sided": "hot3d_abs_two_sided_le{max_gap}_manifest.json",
    "left_available": "hot3d_abs_left_available_le{max_gap}_manifest.json",
    "right_available": "hot3d_abs_right_available_le{max_gap}_manifest.json",
    "left_edge_only": "hot3d_abs_left_edge_only_le{max_gap}_manifest.json",
    "right_edge_only": "hot3d_abs_right_edge_only_le{max_gap}_manifest.json",
}


@dataclass(frozen=True)
class Experiment:
    checkpoint: Path
    checkpoint_label: str
    package_label: str
    steps: int
    seed: int
    max_gap: int
    hot3d_root: Path
    package_root: Path
    visual_sidecar_root: Path
    processed_root: Path
    mano_root: Path
    comparison_gt_root: Path
    outputs_root: Path
    reports_root: Path
    missing_manifest: Path
    missing_seqs: Path
    source_output_root: Path
    source_run: Path
    visualization_dir: Path

    def manifest(self, scope: str) -> Path:
        return self.reports_root / SCOPE_FILENAMES[scope].format(max_gap=self.max_gap)

    def direction_run(self, direction: str) -> Path:
        return self.outputs_root / str(PREDICTION_CONFIG[direction]["subdir"]) / "run"

    def metric_json(self, direction: str, scope: str) -> Path:
        stem = (
            "all_predictable_total"
            if direction == scope == "all_predictable"
            else f"{direction}_{scope}"
        )
        return self.reports_root / "metrics" / f"{stem}.json"

    def metric_md(self, direction: str, scope: str) -> Path:
        stem = (
            "all_predictable_total"
            if direction == scope == "all_predictable"
            else f"{direction}_{scope}"
        )
        return self.reports_root / "reports" / f"{stem}.md"


def experiment_from_args(args: argparse.Namespace) -> Experiment:
    checkpoint = args.ckpt.expanduser().resolve()
    checkpoint_label = args.label or checkpoint.stem
    package_label = os.environ.get("HOT3D_PACKAGE_LABEL", DEFAULT_PACKAGE_LABEL)
    hot3d_root = Path(os.environ.get("HOT3D_ROOT", DEFAULT_HOT3D_ROOT)).resolve()
    package_root = hot3d_root.parent
    visual_sidecar_root = Path(
        os.environ.get("VISUAL_SIDECAR_ROOT", DEFAULT_VISUAL_SIDECAR_ROOT)
    ).resolve()
    processed_root = Path(
        os.environ.get("PROCESSED_ROOT", DEFAULT_PROCESSED_ROOT)
    ).resolve()
    mano_root = Path(os.environ.get("MANO_ASSETS_ROOT", DEFAULT_MANO_ROOT)).resolve()
    comparison_gt_root = Path(
        os.environ.get("HOT3D_COMPARISON_GT_ROOT", DEFAULT_COMPARISON_GT_ROOT)
    ).resolve()
    method_label = f"ddim{args.steps}_seed{args.seed}"
    outputs_root = (
        ROOT_DIR
        / "outputs/hot3d_diffusion_inpaint_abs_single_anchor"
        / package_label
        / checkpoint_label
        / method_label
    )
    reports_root = (
        ROOT_DIR
        / "reports/hot3d_diffusion_inpaint_abs_single_anchor"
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
        package_root=package_root,
        visual_sidecar_root=visual_sidecar_root,
        processed_root=processed_root,
        mano_root=mano_root,
        comparison_gt_root=comparison_gt_root,
        outputs_root=outputs_root,
        reports_root=reports_root,
        missing_manifest=reports_root / "hot3d_hawor_missing_manifest.json",
        missing_seqs=reports_root / "hot3d_hawor_missing_seqs.txt",
        source_output_root=outputs_root / "diffusion_inpaint_source",
        source_run=outputs_root / "diffusion_inpaint_source/run",
        visualization_dir=(
            ROOT_DIR
            / "visualizations/hot3d_abs_single_anchor"
            / f"{package_label}_{checkpoint_label}_{method_label}"
        ),
    )


def run_command(
    command: list[str],
    *,
    dry_run: bool = False,
    env: dict[str, str] | None = None,
    stdout_path: Path | None = None,
) -> None:
    prefix = "[dry-run]" if dry_run else "[run]"
    print(f"{prefix} {shlex.join(command)}", flush=True)
    if dry_run:
        return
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


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_seqs(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [str(row["seq"]) for row in load_manifest(path).get("sequences", [])]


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
    return sum(prediction_path(run, seq, prediction_name).is_file() for seq in seqs)


def force_args(args: argparse.Namespace) -> list[str]:
    return ["--force"] if getattr(args, "force", False) else []


def limit_args(args: argparse.Namespace) -> list[str]:
    limit = getattr(args, "limit", None)
    return ["--limit", str(limit)] if limit is not None else []


def missing_manifest_commands(experiment: Experiment) -> tuple[list[str], list[str]]:
    missing = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_hawor_missing_manifest.py",
        "--h5-root",
        str(experiment.hot3d_root / "test"),
        "--processed-root",
        str(experiment.processed_root),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--out-json",
        str(experiment.missing_manifest),
        "--out-seqs",
        str(experiment.missing_seqs),
    ]
    scopes = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_abs_anchor_manifests.py",
        "--missing-manifest",
        str(experiment.missing_manifest),
        "--output-dir",
        str(experiment.reports_root),
        "--max-gap",
        str(experiment.max_gap),
    ]
    return missing, scopes


def ensure_manifests(
    experiment: Experiment,
    *,
    dry_run: bool,
) -> None:
    missing_command, scope_command = missing_manifest_commands(experiment)
    if dry_run or not (
        experiment.missing_manifest.is_file() and experiment.missing_seqs.is_file()
    ):
        run_command(missing_command, dry_run=dry_run)
    else:
        print(f"[reuse] missing manifest: {experiment.missing_manifest}", flush=True)
    run_command(scope_command, dry_run=dry_run)


def parse_gpus(value: str) -> list[str]:
    gpus = [item.strip() for item in value.split(",") if item.strip()]
    if not gpus or any(not item.isdigit() for item in gpus):
        raise ValueError("--gpus must be a comma-separated list such as 3,4,5")
    return gpus


def source_inference_command(
    experiment: Experiment,
    args: argparse.Namespace,
    *,
    shard_count: int,
    shard_index: int,
) -> list[str]:
    return [
        str(GENMO_PYTHON),
        "script/eval_metrics/run_hot3d_diffusion_inpaint_model.py",
        "--manifest",
        str(experiment.missing_manifest),
        "--ckpt-path",
        str(experiment.checkpoint),
        "--packages-root",
        str(experiment.package_root),
        "--visual-sidecar-root",
        str(experiment.visual_sidecar_root),
        "--output-root",
        str(experiment.source_output_root),
        "--run-name",
        f"{experiment.checkpoint_label}_ddim{experiment.steps}_seed{experiment.seed}",
        "--prediction-name",
        SOURCE_PREDICTION,
        "--diffusion-steps",
        str(experiment.steps),
        "--seed",
        str(experiment.seed),
        "--device",
        "cuda",
        "--shard-count",
        str(shard_count),
        "--shard-index",
        str(shard_index),
        *limit_args(args),
        *force_args(args),
    ]


def run_source_inference(args: argparse.Namespace, experiment: Experiment) -> None:
    gpus = parse_gpus(args.gpus)
    commands = [
        source_inference_command(
            experiment,
            args,
            shard_count=len(gpus),
            shard_index=index,
        )
        for index in range(len(gpus))
    ]
    if args.dry_run:
        for gpu, command in zip(gpus, commands):
            print(f"[dry-run env] CUDA_VISIBLE_DEVICES={gpu}", flush=True)
            run_command(command, dry_run=True)
        return

    logs_root = experiment.outputs_root / "logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    processes: list[tuple[subprocess.Popen[str], Path, str]] = []
    for shard_index, (gpu, command) in enumerate(zip(gpus, commands)):
        log_path = logs_root / f"diffusion_inpaint_shard{shard_index}_gpu{gpu}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        print(f"[model] shard={shard_index} gpu={gpu} log={log_path}", flush=True)
        output = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output.close()
        processes.append((process, log_path, gpu))
    failures: list[str] = []
    for process, log_path, gpu in processes:
        returncode = process.wait()
        if returncode:
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="replace").splitlines()[
                    -80:
                ]
            )
            failures.append(f"gpu={gpu} exit={returncode} log={log_path}\n{tail}")
    if failures:
        raise RuntimeError("One or more model shards failed:\n" + "\n".join(failures))


def direction_build_command(
    experiment: Experiment,
    direction: str,
    *,
    force: bool,
    seqs: list[str] | None = None,
    limit: int | None = None,
) -> list[str]:
    config = PREDICTION_CONFIG[direction]
    command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/build_hot3d_c0_abs_single_anchor.py",
        "--manifest",
        str(experiment.manifest(str(config["build_scope"]))),
        "--direction",
        direction,
        "--source-run",
        str(experiment.source_run),
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--output-run",
        str(experiment.direction_run(direction)),
        "--output-prediction-name",
        str(config["prediction"]),
        "--mano-assets-root",
        str(experiment.mano_root),
    ]
    if seqs:
        command.extend(("--no-summary", "--seq", *seqs))
    if limit is not None:
        command.extend(("--limit", str(limit)))
    if force:
        command.append("--force")
    return command


def require_source_cache(experiment: Experiment, manifest: Path) -> None:
    require_source_seqs(experiment, manifest_seqs(manifest))


def require_source_seqs(experiment: Experiment, seqs: list[str]) -> None:
    missing = [
        seq
        for seq in seqs
        if not prediction_path(experiment.source_run, seq, SOURCE_PREDICTION).is_file()
    ]
    if missing:
        raise SystemExit(
            f"Source model cache is incomplete ({len(missing)}/{len(seqs)} missing). "
            "Run model first."
        )


def build_directions(
    args: argparse.Namespace,
    experiment: Experiment,
    *,
    directions: tuple[str, ...] = tuple(PREDICTION_CONFIG),
    seqs_by_direction: dict[str, list[str]] | None = None,
) -> None:
    for direction in directions:
        manifest = experiment.manifest(str(PREDICTION_CONFIG[direction]["build_scope"]))
        if not args.dry_run:
            if not manifest.is_file():
                raise SystemExit(
                    f"Missing directional manifest: {manifest}. Run model first."
                )
            selected = (
                None
                if seqs_by_direction is None
                else seqs_by_direction.get(direction, [])
            )
            if selected == []:
                continue
            if selected is None:
                require_source_cache(experiment, manifest)
            else:
                available = set(manifest_seqs(manifest))
                absent = sorted(set(selected) - available)
                if absent:
                    raise SystemExit(
                        f"Sequences are absent from {manifest.name}: {absent}"
                    )
                require_source_seqs(experiment, selected)
        command = direction_build_command(
            experiment,
            direction,
            force=getattr(args, "force", False),
            seqs=(
                None if seqs_by_direction is None else seqs_by_direction.get(direction)
            ),
            limit=getattr(args, "limit", None) if seqs_by_direction is None else None,
        )
        run_command(command, dry_run=args.dry_run)


def require_direction_cache(
    experiment: Experiment,
    direction: str,
    manifest: Path,
) -> None:
    prediction_name = str(PREDICTION_CONFIG[direction]["prediction"])
    seqs = manifest_seqs(manifest)
    missing = [
        seq
        for seq in seqs
        if not prediction_path(
            experiment.direction_run(direction), seq, prediction_name
        ).is_file()
    ]
    if missing:
        raise SystemExit(
            f"{direction} cache is incomplete ({len(missing)}/{len(seqs)} missing). "
            "Run model or metric first."
        )


def probe_command(
    experiment: Experiment,
    *,
    direction: str,
    scope: str,
    output_json: Path,
    gt_root: Path | None = None,
    manifest: Path | None = None,
) -> list[str]:
    return [
        str(GENMO_PYTHON),
        "script/eval_metrics/probe_hot3d_invisible_masks.py",
        "--run-root",
        str(experiment.direction_run(direction)),
        "--prediction-name",
        str(PREDICTION_CONFIG[direction]["prediction"]),
        "--processed-root",
        str(experiment.processed_root),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--gt-h5-root",
        str(gt_root or experiment.package_root),
        "--anchored-manifest",
        str(manifest or experiment.manifest(scope)),
        "--anchored-report-only",
        "--gt-cache-dir",
        str(experiment.reports_root / "metric_gt_cache"),
        "--progress-every",
        "10",
        "--out-json",
        str(output_json),
    ]


def metric_output_current(
    experiment: Experiment,
    *,
    direction: str,
    scope: str,
    metric_json: Path,
) -> bool:
    if not metric_json.is_file():
        return False
    try:
        payload = load_manifest(metric_json)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if payload.get("evaluation_profile") != "anchored_report_only":
        return False
    if payload.get("run_root") != str(experiment.direction_run(direction)):
        return False

    manifest = experiment.manifest(scope)
    seqs = manifest_seqs(manifest)
    dependencies = [
        manifest,
        Path(__file__),
        ROOT_DIR / "script/eval_metrics/probe_hot3d_invisible_masks.py",
        ROOT_DIR / "script/eval_metrics/model_metrics.py",
        ROOT_DIR / "script/eval_metrics/cam_metrics.py",
    ]
    prediction_name = str(PREDICTION_CONFIG[direction]["prediction"])
    dependencies.extend(
        prediction_path(
            experiment.direction_run(direction),
            seq,
            prediction_name,
        )
        for seq in seqs
    )
    dependencies.extend(
        experiment.package_root / "hot3d/test" / f"seq_{seq}.h5"
        for seq in seqs
    )
    if any(not path.is_file() for path in dependencies):
        return False
    newest_input = max(path.stat().st_mtime_ns for path in dependencies)
    return metric_json.stat().st_mtime_ns >= newest_input


def single_report_command(
    experiment: Experiment,
    *,
    direction: str,
    scope: str,
) -> list[str]:
    return [
        str(GENMO_PYTHON),
        "script/eval_metrics/make_hot3d_abs_anchor_report.py",
        "single",
        "--manifest",
        str(experiment.manifest(scope)),
        "--metric-json",
        str(experiment.metric_json(direction, scope)),
        "--method-label",
        str(PREDICTION_CONFIG[direction]["label"]),
        "--checkpoint",
        str(experiment.checkpoint),
        "--out-md",
        str(experiment.metric_md(direction, scope)),
    ]


def compare_directions_command(experiment: Experiment) -> list[str]:
    return [
        str(GENMO_PYTHON),
        "script/eval_metrics/make_hot3d_abs_anchor_report.py",
        "comparison",
        "--manifest",
        str(experiment.manifest("two_sided")),
        "--left",
        str(experiment.metric_json("left_forward", "two_sided")),
        "--right",
        str(experiment.metric_json("right_backward", "two_sided")),
        "--checkpoint",
        str(experiment.checkpoint),
        "--out-json",
        str(
            experiment.reports_root
            / "comparisons/left_forward_vs_right_backward_two_sided.json"
        ),
        "--out-md",
        str(
            experiment.reports_root
            / "comparisons/left_forward_vs_right_backward_two_sided.md"
        ),
    ]


def merge_metric_command(
    experiment: Experiment,
    *,
    inputs: tuple[tuple[str, str], ...],
    output_direction: str,
    output_scope: str,
) -> list[str]:
    return [
        str(GENMO_PYTHON),
        "script/eval_metrics/merge_hot3d_abs_metric_reports.py",
        "--input",
        *(str(experiment.metric_json(direction, scope)) for direction, scope in inputs),
        "--out-json",
        str(experiment.metric_json(output_direction, output_scope)),
    ]


def derive_union_scope_reports(
    args: argparse.Namespace,
    experiment: Experiment,
) -> None:
    derived = (
        (
            "left_forward",
            "left_available",
            (("left_forward", "two_sided"), ("left_forward", "left_edge_only")),
        ),
        (
            "right_backward",
            "right_available",
            (("right_backward", "two_sided"), ("right_backward", "right_edge_only")),
        ),
        (
            "all_predictable",
            "all_predictable",
            (
                ("left_forward", "two_sided"),
                ("left_forward", "left_edge_only"),
                ("right_backward", "right_edge_only"),
            ),
        ),
    )
    for direction, scope, inputs in derived:
        run_command(
            merge_metric_command(
                experiment,
                inputs=inputs,
                output_direction=direction,
                output_scope=scope,
            ),
            dry_run=args.dry_run,
        )
        run_command(
            single_report_command(
                experiment,
                direction=direction,
                scope=scope,
            ),
            dry_run=args.dry_run,
        )


def evaluate_scopes(
    args: argparse.Namespace,
    experiment: Experiment,
    scopes_by_direction: dict[str, tuple[str, ...]],
) -> None:
    for direction, scopes in scopes_by_direction.items():
        for scope in scopes:
            manifest = experiment.manifest(scope)
            if not args.dry_run:
                require_direction_cache(experiment, direction, manifest)
            metric_json = experiment.metric_json(direction, scope)
            log = experiment.outputs_root / "logs" / f"metric_{direction}_{scope}.log"
            reuse_metric = (
                not args.dry_run
                and not getattr(args, "force", False)
                and metric_output_current(
                    experiment,
                    direction=direction,
                    scope=scope,
                    metric_json=metric_json,
                )
            )
            if reuse_metric:
                print(f"[reuse] metric: {direction}/{scope}", flush=True)
            else:
                run_command(
                    probe_command(
                        experiment,
                        direction=direction,
                        scope=scope,
                        output_json=metric_json,
                    ),
                    dry_run=args.dry_run,
                    stdout_path=log,
                )
            run_command(
                single_report_command(
                    experiment,
                    direction=direction,
                    scope=scope,
                ),
                dry_run=args.dry_run,
            )
    if all(
        "two_sided" in scopes_by_direction.get(direction, ())
        for direction in ("left_forward", "right_backward")
    ):
        run_command(compare_directions_command(experiment), dry_run=args.dry_run)


def validate_model_inputs(experiment: Experiment) -> None:
    for path, label in (
        (experiment.checkpoint, "checkpoint"),
        (experiment.hot3d_root / "test", "HOT3D test split"),
        (experiment.visual_sidecar_root, "visual sidecar root"),
        (experiment.processed_root, "processed HOT3D root"),
        (experiment.mano_root, "MANO assets root"),
    ):
        exists = path.is_file() if label == "checkpoint" else path.is_dir()
        if not exists:
            raise FileNotFoundError(f"Missing {label}: {path}")


def run_model(args: argparse.Namespace, experiment: Experiment) -> None:
    if not args.dry_run:
        validate_model_inputs(experiment)
    print(
        "[model] One DDIM source pass, then left_forward, right_backward, and "
        "one all_predictable left-preferred routing output. No fusion is created.",
        flush=True,
    )
    ensure_manifests(experiment, dry_run=args.dry_run)
    run_source_inference(args, experiment)
    build_directions(args, experiment)
    if args.limit is not None:
        print(
            "[model] --limit produced a debug subset; skip official baseline reports. "
            "Run model without --limit, then metric, for complete reports.",
            flush=True,
        )
        return
    print(
        "[model] Writing same-two-sided directional reports and the "
        "all-predictable total report.",
        flush=True,
    )
    evaluate_scopes(
        args,
        experiment,
        {
            "left_forward": ("two_sided",),
            "right_backward": ("two_sided",),
            "all_predictable": ("all_predictable",),
        },
    )


def run_metric(args: argparse.Namespace, experiment: Experiment) -> None:
    if not args.dry_run:
        for scope in SCOPE_FILENAMES:
            if not experiment.manifest(scope).is_file():
                raise SystemExit(f"Missing {scope} manifest. Run model first.")
    print(
        "[metric] Rebuild/reuse both independent directions and the unified "
        "all-predictable output; evaluate four disjoint base scopes with shared "
        "GT cache, derive three union reports, then write the fair two-sided "
        "left-vs-right comparison.",
        flush=True,
    )
    build_directions(args, experiment)
    evaluate_scopes(
        args,
        experiment,
        {
            "left_forward": ("two_sided", "left_edge_only"),
            "right_backward": ("two_sided", "right_edge_only"),
        },
    )
    derive_union_scope_reports(args, experiment)


def selected_directions(value: str) -> tuple[str, ...]:
    if value == "both":
        return ("left_forward", "right_backward")
    return (value,)


def visualization_selection(
    experiment: Experiment,
    directions: tuple[str, ...],
    requested_seqs: list[str],
    *,
    dry_run: bool,
) -> dict[str, list[str]]:
    selection: dict[str, list[str]] = {}
    for direction in directions:
        manifest = experiment.manifest(str(PREDICTION_CONFIG[direction]["build_scope"]))
        if dry_run:
            selection[direction] = requested_seqs
            continue
        if not manifest.is_file():
            raise SystemExit(f"Missing {manifest}. Run model first.")
        available = set(manifest_seqs(manifest))
        chosen = [seq for seq in requested_seqs if seq in available]
        skipped = [seq for seq in requested_seqs if seq not in available]
        if skipped:
            print(f"[vis] {direction} has no eligible gap in seqs {skipped}; skipped.")
        if chosen:
            selection[direction] = chosen
    if not selection:
        raise SystemExit(
            "No requested sequence has an eligible gap for the selected direction(s)."
        )
    return selection


def visualization_common_args(
    args: argparse.Namespace, experiment: Experiment, direction: str, seqs: list[str]
) -> list[str]:
    config = PREDICTION_CONFIG[direction]
    return [
        "--run-root",
        str(experiment.outputs_root),
        "--manifest",
        str(experiment.manifest(str(config["build_scope"]))),
        "--processed-root",
        str(experiment.processed_root),
        "--mano-assets-root",
        str(experiment.mano_root),
        "--source-subdir",
        "diffusion_inpaint_source",
        "--source-prediction-name",
        SOURCE_PREDICTION,
        "--rollout-subdir",
        str(config["subdir"]),
        "--rollout-prediction-name",
        str(config["prediction"]),
        "--seq",
        *seqs,
    ]


def rerun_path(
    args: argparse.Namespace, experiment: Experiment, direction: str, seqs: list[str]
) -> Path:
    sequence_label = f"seq_{seqs[0]}" if len(seqs) == 1 else "seqs_" + "_".join(seqs)
    preview = "" if args.max_frames == 0 else f"_preview{args.max_frames}"
    return (
        experiment.visualization_dir
        / f"{sequence_label}_{direction}_abs_c0{preview}.rrd"
    )


def export_rerun(
    args: argparse.Namespace,
    experiment: Experiment,
    direction: str,
    seqs: list[str],
) -> None:
    command = [
        str(GENMO_PYTHON),
        "script/eval_metrics/export_hot3d_c0_hybrid_rerun.py",
        *visualization_common_args(args, experiment, direction, seqs),
        "--fps",
        str(args.fps),
        "--frame-stride",
        str(args.rerun_frame_stride),
        "--max-frames",
        str(args.max_frames),
        "--max-points",
        str(args.rerun_max_points),
        "--output",
        str(rerun_path(args, experiment, direction, seqs)),
    ]
    if args.rerun_spawn:
        command.append("--spawn")
    run_command(command, dry_run=args.dry_run)


def run_visualization(
    args: argparse.Namespace, experiment: Experiment, *, rerun_only: bool
) -> None:
    requested = [str(value).removeprefix("seq_") for value in args.seq]
    directions = selected_directions(args.direction)
    selection = visualization_selection(
        experiment,
        directions,
        requested,
        dry_run=args.dry_run,
    )
    build_directions(
        args,
        experiment,
        directions=tuple(selection),
        seqs_by_direction=selection,
    )
    for direction, seqs in selection.items():
        if not rerun_only:
            suffix = (
                direction
                if args.max_frames == 0
                else f"{direction}_preview{args.max_frames}"
            )
            command = [
                str(GENMO_PYTHON),
                "script/eval_metrics/visualize_hot3d_c0_hybrid_world.py",
                *visualization_common_args(args, experiment, direction, seqs),
                "--fps",
                str(args.fps),
                "--max-frames",
                str(args.max_frames),
                "--suffix",
                suffix,
                "--out-dir",
                str(experiment.visualization_dir / direction),
            ]
            run_command(command, dry_run=args.dry_run)
        if rerun_only or args.with_rerun:
            export_rerun(args, experiment, direction, seqs)


def hawor_paths(experiment: Experiment, direction: str, scope: str) -> dict[str, Path]:
    root = (
        experiment.reports_root / "hawor/all_predictable_total"
        if direction == scope == "all_predictable"
        else experiment.reports_root / "hawor" / direction / scope
    )
    return {
        "common": root / "common_right_manifest.json",
        "ours": root / "ours_worldmetrics.json",
        "hawor": root / "hawor_worldmetrics.json",
        "json": root / "comparison.json",
        "md": root / "comparison.md",
    }


def write_empty_hawor_report(
    experiment: Experiment,
    *,
    direction: str,
    scope: str,
    common: dict[str, Any],
) -> None:
    paths = hawor_paths(experiment, direction, scope)
    payload = {
        "status": "no_common_complete_right_hand_gap",
        "direction": direction,
        "scope": scope,
        "common_manifest": str(paths["common"]),
        "skip_reasons": common.get("skip_reasons", {}),
    }
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["md"].write_text(
        f"# {direction} / {scope} vs HaWoR\n\n"
        "No complete finite right-hand gap is shared by both predictions in this scope.\n",
        encoding="utf-8",
    )


def run_hawor(args: argparse.Namespace, experiment: Experiment) -> None:
    hawor_run = args.hawor_run.expanduser().resolve()
    hawor_checkpoint = args.hawor_checkpoint.expanduser().resolve()
    hawor_infiller = args.hawor_infiller_weight.expanduser().resolve()
    if not args.dry_run:
        for path, label, is_file in (
            (hawor_run / "hot3d/test", "HaWoR cached run", False),
            (experiment.comparison_gt_root / "hot3d/test", "comparison GT", False),
            (hawor_checkpoint, "HaWoR checkpoint", True),
            (hawor_infiller, "HaWoR infiller", True),
        ):
            exists = path.is_file() if is_file else path.is_dir()
            if not exists:
                raise FileNotFoundError(f"Missing {label}: {path}")

    for direction, config in PREDICTION_CONFIG.items():
        for scope in config["metric_scopes"]:
            paths = hawor_paths(experiment, direction, str(scope))
            manifest = experiment.manifest(str(scope))
            if not args.dry_run:
                require_direction_cache(experiment, direction, manifest)
            common_command = [
                str(GENMO_PYTHON),
                "script/eval_metrics/build_hot3d_infill_common_manifest.py",
                "--source",
                str(manifest),
                "--ours-run",
                str(experiment.direction_run(direction)),
                "--ours-prediction-name",
                str(config["prediction"]),
                "--hawor-run",
                str(hawor_run),
                "--hawor-prediction-name",
                args.hawor_prediction_name,
                "--hand",
                "right",
                "--out-json",
                str(paths["common"]),
            ]
            run_command(common_command, dry_run=args.dry_run)
            if not args.dry_run:
                common = load_manifest(paths["common"])
                if int(common.get("selected_segments", 0)) == 0:
                    write_empty_hawor_report(
                        experiment,
                        direction=direction,
                        scope=str(scope),
                        common=common,
                    )
                    print(f"[hawor] no common gap: {direction}/{scope}", flush=True)
                    continue

            for label, run_root, prediction_name, output in (
                (
                    "ours",
                    experiment.direction_run(direction),
                    str(config["prediction"]),
                    paths["ours"],
                ),
                ("hawor", hawor_run, args.hawor_prediction_name, paths["hawor"]),
            ):
                command = [
                    str(GENMO_PYTHON),
                    "script/eval_metrics/probe_hot3d_invisible_masks.py",
                    "--run-root",
                    str(run_root),
                    "--prediction-name",
                    prediction_name,
                    "--processed-root",
                    str(experiment.processed_root),
                    "--mano-assets-root",
                    str(experiment.mano_root),
                    "--gt-h5-root",
                    str(experiment.comparison_gt_root),
                    "--anchored-manifest",
                    str(paths["common"]),
                    "--progress-every",
                    "10",
                    "--out-json",
                    str(output),
                ]
                log = (
                    experiment.outputs_root
                    / "logs"
                    / f"hawor_{direction}_{scope}_{label}.log"
                )
                run_command(command, dry_run=args.dry_run, stdout_path=log)

            comparison = [
                str(GENMO_PYTHON),
                "script/eval_metrics/make_hot3d_c0_infill_comparison.py",
                "--manifest",
                str(paths["common"]),
                "--ours",
                str(paths["ours"]),
                "--hawor",
                str(paths["hawor"]),
                "--ours-checkpoint",
                str(experiment.checkpoint),
                "--ours-label",
                f"Ours {direction} abs transl_c0",
                "--ours-context",
                (
                    "direct left GO anchor; forward adjacent GO composition; absolute transl_c0"
                    if direction == "left_forward"
                    else (
                        "direct right GO anchor; backward adjacent GO inversion; absolute transl_c0"
                        if direction == "right_backward"
                        else "all predictable gaps; prefer direct left GO anchor and forward composition, with right-backward only for leading gaps; absolute transl_c0"
                    )
                ),
                "--hawor-checkpoint",
                str(hawor_checkpoint),
                "--hawor-infiller-weight",
                str(hawor_infiller),
                "--hawor-label",
                "HaWoR regressor + infiller",
                "--out-json",
                str(paths["json"]),
                "--out-md",
                str(paths["md"]),
            ]
            run_command(comparison, dry_run=args.dry_run)


def active_pids(experiment: Experiment) -> list[int]:
    markers = (
        "hot3d_abs_single_anchor.py",
        "build_hot3d_c0_abs_single_anchor.py",
        "run_hot3d_diffusion_inpaint_model.py",
        "probe_hot3d_invisible_masks.py",
    )
    target = str(experiment.outputs_root)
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
        if target in command and any(marker in command for marker in markers):
            pids.append(int(process_dir.name))
    return sorted(pids)


def show_status(experiment: Experiment) -> None:
    missing_seqs = manifest_seqs(experiment.missing_manifest)
    print(f"checkpoint: {experiment.checkpoint}")
    print(f"experiment: {experiment.outputs_root}")
    print(
        f"missing manifest: {'ready' if experiment.missing_manifest.is_file() else 'missing'} "
        f"({len(missing_seqs)} seqs)"
    )
    print(
        f"source cache: {prediction_count(experiment.source_run, SOURCE_PREDICTION, missing_seqs)}/{len(missing_seqs)}"
    )
    for scope in SCOPE_FILENAMES:
        path = experiment.manifest(scope)
        seqs = manifest_seqs(path)
        gaps = (
            int(load_manifest(path).get("selected_segments", 0))
            if path.is_file()
            else 0
        )
        print(
            f"manifest {scope}: {'ready' if path.is_file() else 'missing'} ({len(seqs)} seqs, {gaps} gaps)"
        )
    for direction, config in PREDICTION_CONFIG.items():
        manifest = experiment.manifest(str(config["build_scope"]))
        seqs = manifest_seqs(manifest)
        count = prediction_count(
            experiment.direction_run(direction), str(config["prediction"]), seqs
        )
        ready_reports = sum(
            experiment.metric_json(direction, str(scope)).is_file()
            and experiment.metric_md(direction, str(scope)).is_file()
            for scope in config["metric_scopes"]
        )
        print(f"{direction} cache: {count}/{len(seqs)}")
        print(f"{direction} reports: {ready_reports}/{len(config['metric_scopes'])}")
    comparison = (
        experiment.reports_root
        / "comparisons/left_forward_vs_right_backward_two_sided.md"
    )
    hawor_reports = [
        hawor_paths(experiment, direction, str(scope))["md"]
        for direction, config in PREDICTION_CONFIG.items()
        for scope in config["metric_scopes"]
    ]
    print(
        f"left-vs-right two-sided comparison: {'ready' if comparison.is_file() else 'missing'}"
    )
    print(
        f"HaWoR reports: {sum(path.is_file() for path in hawor_reports)}/{len(hawor_reports)}"
    )
    pids = active_pids(experiment)
    print("job: " + (f"running (PID {pids})" if pids else "not running"))
    if not experiment.missing_manifest.is_file() or not missing_seqs:
        print("next: model --gpus 3,4,5")
    elif not comparison.is_file():
        print("next: metric")
    else:
        print("next: hawor, vis --seq 216, or rerun --seq 216")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path(os.environ.get("OURS_CKPT", DEFAULT_CHECKPOINT)),
        help="cam0_prev_go_abs_transl checkpoint; defaults to the current epoch24 run.",
    )
    parser.add_argument("--label", default=os.environ.get("CKPT_LABEL"))
    parser.add_argument(
        "--steps",
        type=int,
        default=int(os.environ.get("DIFFUSION_STEPS", "2")),
        help="DDIM sampling steps; defaults to 2 (or DIFFUSION_STEPS when set).",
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


def add_dry_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令。")


def add_visualization_arguments(parser: argparse.ArgumentParser) -> None:
    add_common_arguments(parser)
    add_dry_run(parser)
    parser.add_argument("--seq", nargs="+", required=True)
    parser.add_argument(
        "--direction",
        choices=("both", "left_forward", "right_backward", "all_predictable"),
        default="all_predictable",
        help=(
            "默认只生成 all_predictable 统一总结果；left_forward、"
            "right_backward、both 仅用于显式对照。"
        ),
    )
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rerun-max-points", type=int, default=100000)
    parser.add_argument("--rerun-frame-stride", type=int, default=1)
    parser.add_argument("--rerun-spawn", action="store_true")


def add_hawor_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hawor-run",
        type=Path,
        default=Path(os.environ.get("HAWOR_COMPARISON_RUN", DEFAULT_HAWOR_RUN)),
    )
    parser.add_argument(
        "--hawor-prediction-name",
        default=os.environ.get(
            "HAWOR_COMPARISON_PREDICTION_NAME", DEFAULT_HAWOR_PREDICTION
        ),
    )
    parser.add_argument(
        "--hawor-checkpoint",
        type=Path,
        default=Path(os.environ.get("HAWOR_CKPT", DEFAULT_HAWOR_CHECKPOINT)),
    )
    parser.add_argument(
        "--hawor-infiller-weight",
        type=Path,
        default=Path(os.environ.get("HAWOR_INFILLER_WEIGHT", DEFAULT_HAWOR_INFILLER)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "HOT3D 独立单 anchor 流程：绝对 transl_c0；left-forward/right-backward "
            "分别评测，绝不融合。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "只需设置一次：\n"
            "  export OURS_CKPT=/path/to/cam0_prev_go_abs_transl.ckpt\n\n"
            "然后：\n"
            "  ./script/hot3d_infill_abs status\n"
            "  ./script/hot3d_infill_abs model --gpus 3,4,5\n"
            "  ./script/hot3d_infill_abs metric\n"
            "  ./script/hot3d_infill_abs vis --seq 216\n"
            "  ./script/hot3d_infill_abs vis --seq 216 --direction all_predictable\n"
            "  ./script/hot3d_infill_abs rerun --seq 216\n"
            "  ./script/hot3d_infill_abs hawor"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="只检查两个方向和全部 reports。")
    add_common_arguments(status)

    model = subparsers.add_parser(
        "model",
        help="GPU 推理并构建左右独立结果；最后自动写 two-sided 基准报告。",
    )
    add_common_arguments(model)
    add_dry_run(model)
    model.add_argument("--gpus", default="0")
    model.add_argument("--limit", type=int)
    model.add_argument("--force", action="store_true")

    metric = subparsers.add_parser(
        "metric",
        help="生成左右六组 reports，并额外生成 all_predictable 总 report。",
    )
    add_common_arguments(metric)
    add_dry_run(metric)
    metric.add_argument("--force", action="store_true")
    metric.set_defaults(limit=None)

    hawor = subparsers.add_parser(
        "hawor",
        aliases=("compare-hawor",),
        help="左右方向在各自三个 scope 上分别与 HaWoR 做同 gap 对照。",
    )
    add_common_arguments(hawor)
    add_dry_run(hawor)
    add_hawor_arguments(hawor)

    vis = subparsers.add_parser("vis", help="分别渲染左右独立 world-space MP4。")
    add_visualization_arguments(vis)
    vis.add_argument("--with-rerun", action="store_true")

    rerun = subparsers.add_parser("rerun", help="分别导出左右独立首帧 C0 点云 .rrd。")
    add_visualization_arguments(rerun)
    rerun.set_defaults(with_rerun=True)

    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if getattr(args, "limit", None) is not None and args.limit <= 0:
        parser.error("--limit must be positive")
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
    elif args.command in ("hawor", "compare-hawor"):
        run_hawor(args, experiment)
    elif args.command == "vis":
        run_visualization(args, experiment, rerun_only=False)
    elif args.command == "rerun":
        run_visualization(args, experiment, rerun_only=True)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
