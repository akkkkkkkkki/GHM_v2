from __future__ import annotations

import argparse
import html
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.eval_ckpt_vs_hamer import (  # noqa: E402
    DEFAULT_DATASETS,
    DEFAULT_EGODEX_ROOT,
    DEFAULT_EGODEX_VIDEO_ROOT,
    DEFAULT_EGO_ROOT,
    DEFAULT_HOT3D_FILTER,
    DEFAULT_IMAGE_H5_ROOT,
    default_run_tag,
    parse_dataset_specs,
    sample_cases,
    sanitize_name,
)
from script.eval_metrics.cam_metrics import (  # noqa: E402
    has_current_cam_metric_schema,
    resolve_eval_fps,
)
from script.eval_metrics.baseline_sequence_cache import (  # noqa: E402
    SCHEMA_VERSION as BASELINE_SEQUENCE_CACHE_SCHEMA_VERSION,
)
from script.eval_metrics.rgb_overlay import (  # noqa: E402
    RGB_OVERLAY_ENV,
    configure_rgb_overlay,
    sequence_overlay_signature,
)
from script.eval_metrics.h5_sample import (  # noqa: E402
    EGODEX_BBOX_POLICY_VERSION,
    load_eval_sample,
    override_bbox_from_sample,
)
from script.eval_metrics.model_metrics import (  # noqa: E402
    PSEUDO_WORLD_ALIGNMENT_SCHEMA,
    PSEUDO_WORLD_COORDINATE_FRAME,
    gt_geometry_schema,
    has_current_global_metric_schema,
)
from script.eval_metrics.shared_detector_frontend import (  # noqa: E402
    SCHEMA_VERSION as SHARED_DETECTOR_SCHEMA_VERSION,
    sha256_file,
    shared_detector_cache_current,
    reuse_reference_detector_cache,
)
from script.eval_metrics.shared_detector_protocol import (  # noqa: E402
    METRIC_KEYS,
    build_oracle_infill,
    evaluate_prediction,
    files_current,
    prepare_samples,
    reusable_metrics,
    weighted_average,
    write_report,
)


REPORT_PREFIX_MAX_LENGTH = 180


def materialize_command_prefix() -> list[str]:
    """Launch the wrapper without letting ``script/demo.py`` shadow ``demo``."""
    return [sys.executable, "-m", "script.materialize_reconstruction_samples"]


def bounded_report_prefix(value: str) -> str:
    clean = sanitize_name(value)
    if len(clean) <= REPORT_PREFIX_MAX_LENGTH:
        return clean
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:12]
    head_length = REPORT_PREFIX_MAX_LENGTH - len(digest) - 2
    head = clean[:head_length].rstrip("_.-")
    return f"{head}__{digest}"


FRONTEND_VERSION = f"shared_hawor_yolo_v{SHARED_DETECTOR_SCHEMA_VERSION}_direct_rgb"
BASELINE_CACHE_SCHEMA_VERSION = 7
BASELINE_SEQUENCE_CACHE_VERSION = f"v{BASELINE_SEQUENCE_CACHE_SCHEMA_VERSION}"
DEFAULT_HAWOR_ROOT = ROOT_DIR / "thirdparty/HaWoR"
DEFAULT_WILOR_ROOT = ROOT_DIR / "thirdparty/WiLoR"
DEFAULT_HAMER_ROOT = ROOT_DIR / "thirdparty/hamer"
SYSTEM_CONDA_ENVS_ROOT = Path("/root/miniconda3/envs")
DEFAULT_ENVS_ROOT = ROOT_DIR / ".conda_envs"
DEFAULT_MANOTORCH_SITE_PACKAGES = (
    Path(sys.prefix)
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
)
DEFAULT_ARCTIC_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "staging/arctic_abs40_min60_20260807/ego"
)
DEFAULT_SHARED_HOT3D_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/"
    "mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval"
)
DEFAULT_GLOBAL_DETECTOR_REFERENCE = Path(
    "/inspire/hdd/global_user/ky26130/outputs/shared_detector_reference"
)
TABLE_GROUPS = {
    "detector": {
        "title": "Detector bbox",
        "methods": (
            ("Ours-Detector", "Ours"),
            ("HaMeR", "HaMeR"),
            ("HaWoR", "HaWoR"),
            ("WiLoR", "WiLoR"),
        ),
    },
    "gt_bbox": {
        "title": "GT bbox",
        "methods": (
            ("Ours-GTBox", "Ours"),
            ("HaMeR-GTBox", "HaMeR"),
            ("HaWoR-GTBox", "HaWoR"),
            ("WiLoR-GTBox", "WiLoR"),
        ),
    },
    "missing": {
        "title": "Missing-frame evaluation",
        "methods": (
            ("Ours-Infill-OracleBBox", "Ours-Infill-OracleBBox"),
            (
                "Ours-Infill-OracleBBox-MissedOnly",
                "Ours-Infill-OracleBBox-MissedOnly",
            ),
        ),
    },
}
PAPER_METRICS = (
    ("MPVPE abs ↓", "mpvpe_abs_mm"),
    ("MPVPE root ↓", "mpvpe_root_relative_mm"),
    ("MPJPE abs ↓", "mpjpe_abs_mm"),
    ("MPJPE root ↓", "mpjpe_root_relative_mm"),
    ("PA-MPJPE ↓", "pa_mpjpe_mm"),
    ("W-MPJPE (GT-ext C0) ↓", "w_mpjpe_mm"),
    ("WA-MPJPE (GT-ext C0) ↓", "wa_mpjpe_mm"),
    ("Cam RTE (%) ↓", "cam_rte_percent"),
    ("Accel. ↓", "cam_accel_error_mps2"),
    ("PA-AUC ↑", "pa_joint_auc_0_50"),
)
HIGHER_IS_BETTER = frozenset({"pa_joint_auc_0_50"})
HAND_LABELS = (("left", "Left"), ("right", "Right"))
DATASET_LABELS = {
    ("taco", "test"): "TACO/test",
    ("oakink2clip", "val"): "OakInk2Clip/val",
    ("arctic", "train"): "ARCTIC/train",
    ("arctic", "test"): "ARCTIC/test",
    ("h2o", "test"): "H2O/test",
    ("hot3d", "test"): "HOT3D/test",
    ("hot3d", "train"): "HOT3D/train",
    ("egodex", "test"): "EgoDex/test",
}
SHARED_DETECTOR_DEFAULT_DATASETS = DEFAULT_DATASETS
CORE_SPECS = {
    "ours_detector": ("Ours-Detector", "detected"),
    "ours_gtbox": ("Ours-GTBox", "gt_bbox"),
    "ours_infill_oraclebbox": ("Ours-Infill-OracleBBox", "all_gt"),
    "ours_infill_oraclebbox_missedonly": (
        "Ours-Infill-OracleBBox-MissedOnly",
        "missed_only",
    ),
    "hamer": ("HaMeR", "detected"),
    "hamer_gtbox": ("HaMeR-GTBox", "gt_bbox"),
}
CORE_DATA_NAMES = {
    "ours_detector": "ours_detector",
    "ours_gtbox": "ours_gt",
    "ours_infill_oraclebbox": "ours_infill_all",
    "ours_infill_oraclebbox_missedonly": "ours_infill_missed",
    "hamer": "hamer_detector",
    "hamer_gtbox": "hamer_gt",
}


def ours_inference_tag(args: argparse.Namespace) -> str:
    """Return the cache/report identity for the selected Ours inference path."""

    mode = getattr(args, "ours_inference_mode", "regression")
    sparse_stride = getattr(args, "ours_kp2d_frame_stride", None)
    sparse_suffix = (
        "" if sparse_stride is None else f"_kp2dstride{int(sparse_stride)}"
    )
    if mode == "regression":
        return "regression" + sparse_suffix
    if mode == "diffusion":
        steps = getattr(args, "diffusion_steps", None)
        if steps is None or int(steps) <= 0:
            raise ValueError(
                "--diffusion-steps must be positive when "
                "--ours-inference-mode=diffusion"
            )
        return f"diffusion{int(steps)}" + sparse_suffix
    raise ValueError(f"Unsupported Ours inference mode: {mode!r}")


def core_data_name(args: argparse.Namespace, slug: str) -> str:
    """Keep legacy regression paths while isolating every diffusion sweep."""

    name = CORE_DATA_NAMES[slug]
    if slug.startswith("ours_") and ours_inference_tag(args) != "regression":
        return f"{name}__{ours_inference_tag(args)}"
    return name


def core_metric_name(args: argparse.Namespace, slug: str) -> str:
    """Return a per-run metric cache name matching ``core_data_name``."""

    if slug.startswith("ours_") and ours_inference_tag(args) != "regression":
        return f"{slug}__{ours_inference_tag(args)}"
    return slug


def parse_shared_detector_dataset_specs(
    raw_specs: list[str] | None,
) -> list[tuple[str, str]]:
    if not raw_specs:
        return list(SHARED_DETECTOR_DEFAULT_DATASETS)
    return parse_dataset_specs(raw_specs)


def normalize_hot3d_package_root(root: Path) -> Path:
    """Accept either a package root or its nested hot3d dataset directory."""

    resolved = root.expanduser().resolve()
    return resolved.parent if resolved.name == "hot3d" else resolved


def package_root_for_dataset(args: argparse.Namespace, dataset: str) -> Path:
    if dataset == "arctic":
        return Path(getattr(args, "arctic_root", args.ego_root))
    if dataset == "hot3d":
        return args.hot3d_root
    if dataset == "egodex":
        return args.egodex_root
    return args.ego_root


def ours_gt_root_for_dataset(args: argparse.Namespace, dataset: str) -> Path:
    """Resolve the GT package used by Ours independently from other methods."""

    if dataset != "hot3d":
        return package_root_for_dataset(args, dataset)
    override = getattr(args, "hot3d_ours_gt_root", None)
    return Path(override) if override is not None else args.hot3d_root


def baseline_gt_root_for_dataset(
    args: argparse.Namespace,
    baseline: str,
    dataset: str,
) -> Path:
    """Resolve evaluation GT independently from the shared image/detector input."""

    if baseline not in {"hawor", "wilor"}:
        raise ValueError(f"Unsupported baseline: {baseline}")
    if dataset != "hot3d":
        return package_root_for_dataset(args, dataset)
    override = getattr(args, f"hot3d_{baseline}_gt_root", None)
    return Path(override) if override is not None else args.hot3d_root


def method_gt_family(method: str) -> str:
    if method.startswith("Ours"):
        return "ours"
    if method.startswith("HaWoR"):
        return "hawor"
    if method.startswith("WiLoR"):
        return "wilor"
    return "core"


def method_gt_root_for_dataset(
    args: argparse.Namespace,
    method: str,
    dataset: str,
) -> Path:
    if method.startswith("Ours"):
        return ours_gt_root_for_dataset(args, dataset)
    if method.startswith("HaWoR"):
        return baseline_gt_root_for_dataset(args, "hawor", dataset)
    if method.startswith("WiLoR"):
        return baseline_gt_root_for_dataset(args, "wilor", dataset)
    return package_root_for_dataset(args, dataset)


def method_gt_key(dataset: str, split: str, method: str) -> str:
    return f"{dataset}:{split}:{method_gt_family(method)}"


def image_h5_root_for_dataset(args: argparse.Namespace, dataset: str) -> Path:
    if dataset == "arctic":
        return Path(getattr(args, "arctic_root", args.image_h5_root))
    if dataset == "hot3d":
        return args.hot3d_root
    return args.egodex_root if dataset == "egodex" else args.image_h5_root


def image_root_for_dataset(args: argparse.Namespace, dataset: str) -> Path:
    return args.egodex_raw_root if dataset == "egodex" else Path("/")


def egodex_frame_cache_root(
    args: argparse.Namespace, dataset: str, split: str
) -> Path | None:
    if dataset != "egodex":
        return None
    frontend_root = getattr(args, "frontend_root", None)
    if frontend_root is None:
        return None
    return Path(frontend_root) / dataset / split / "egodex_frames"


def run(cmd: list[str], dry_run: bool = False) -> None:
    print(
        "[cmd] " + " ".join(subprocess.list2cmdline([part]) for part in cmd), flush=True
    )
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def baseline_python(args: argparse.Namespace, baseline: str) -> Path:
    override = getattr(args, f"{baseline}_python", None)
    if override is not None:
        return Path(override)

    primary = args.conda_envs_root / baseline / "bin/python"
    if primary.is_file():
        # The legacy env may import its model package but lack h5py, which
        # this evaluator needs before model loading. Use the healthy launcher
        # interpreter in that case.
        if primary.stat().st_mode & 0o111 and not _baseline_python_usable(
            primary, baseline
        ):
            candidates = [Path(sys.executable).resolve()]
            if args.conda_envs_root == SYSTEM_CONDA_ENVS_ROOT:
                candidates.append(SYSTEM_CONDA_ENVS_ROOT / "hawor/bin/python")
            fallback = next(
                (
                    path
                    for path in candidates
                    if _baseline_python_usable(path, baseline)
                ),
                None,
            )
            if fallback is not None:
                print(
                    f"[baseline-env] {primary} is incomplete; using {fallback}",
                    flush=True,
                )
                return fallback
        return primary

    # With the default configuration, prefer the regular root miniconda
    # environments and fall back to checkout-local migrated environments.
    if args.conda_envs_root == SYSTEM_CONDA_ENVS_ROOT:
        fallback = DEFAULT_ENVS_ROOT / baseline / "bin/python"
        if fallback.is_file():
            return fallback
    return primary


_BASELINE_PYTHON_HEALTH: dict[str, bool] = {}


def _baseline_python_usable(python: Path, baseline: str = "") -> bool:
    path = python.expanduser().resolve()
    cache_key = f"{path}::{baseline}"
    if cache_key in _BASELINE_PYTHON_HEALTH:
        return _BASELINE_PYTHON_HEALTH[cache_key]
    if not path.is_file() or not os.access(path, os.X_OK):
        _BASELINE_PYTHON_HEALTH[cache_key] = False
        return False
    required = "import torch, h5py"
    if baseline == "wilor":
        required += "; import manotorch, pytorch_lightning"
    env = {
        "HOME": os.environ.get("HOME", "/root"),
        "PATH": f"{path.parent}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYGLET_HEADLESS": "true",
        "PYOPENGL_PLATFORM": "egl",
    }
    try:
        result = subprocess.run(
            [str(path), "-c", required],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        usable = result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        usable = False
    _BASELINE_PYTHON_HEALTH[cache_key] = usable
    return usable


def isolated_python(
    env_name: str,
    envs_root: Path,
    extra: list[str],
    python_override: Path | None = None,
    hide_cuda: bool = False,
) -> list[str]:
    python = python_override or envs_root / env_name / "bin/python"
    if not python.is_file():
        raise FileNotFoundError(python)
    path = f"{python.parent}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
    cache = ROOT_DIR / ".cache" / env_name
    worker_id = os.environ.get("GEN_HAND_GPU_WORKER_ID")
    worker_suffix = f"_gpu_{sanitize_name(worker_id)}" if worker_id is not None else ""
    mpl_config_dir = Path("/tmp") / f"matplotlib{worker_suffix}"
    yolo_config_dir = cache / f"ultralytics{worker_suffix}"
    command = [
        "env",
        "-i",
        f"HOME={os.environ.get('HOME', '/root')}",
        f"USER={os.environ.get('USER', 'root')}",
        f"LANG={os.environ.get('LANG', 'C.UTF-8')}",
        f"PATH={path}",
        "PYTHONNOUSERSITE=1",
        f"MPLCONFIGDIR={mpl_config_dir}",
        f"HF_HOME={cache / 'huggingface'}",
        f"YOLO_CONFIG_DIR={yolo_config_dir}",
        "PYGLET_HEADLESS=true",
    ]
    visible_devices = "" if hide_cuda else os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible_devices is not None:
        command.append(f"CUDA_VISIBLE_DEVICES={visible_devices}")
    if os.environ.get(RGB_OVERLAY_ENV):
        command.append(f"{RGB_OVERLAY_ENV}={os.environ[RGB_OVERLAY_ENV]}")
    return [*command, str(python), *extra]


def resolve_gpu_ids(
    device: str,
    raw_gpu_ids: str,
    max_workers: int | None,
) -> tuple[str, ...]:
    """Resolve physical GPU tokens before workers remap each one to cuda:0."""

    if max_workers is not None and max_workers < 1:
        raise ValueError("--max-gpu-workers must be positive")
    if device == "cpu":
        return ()

    raw = raw_gpu_ids.strip()
    if not raw:
        raise ValueError("--gpu-ids cannot be empty")
    if raw.lower() == "auto":
        count = torch.cuda.device_count()
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            gpu_ids = [str(index) for index in range(count)]
        else:
            configured = [
                value.strip() for value in visible.split(",") if value.strip()
            ]
            gpu_ids = configured[:count]
    else:
        gpu_ids = [value.strip() for value in raw.split(",") if value.strip()]

    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"--gpu-ids contains duplicates: {raw_gpu_ids!r}")
    if max_workers is not None:
        gpu_ids = gpu_ids[:max_workers]
    if device == "cuda" and not gpu_ids:
        raise RuntimeError(
            "CUDA was requested but no GPU is visible. Check CUDA_VISIBLE_DEVICES "
            "or use --device cpu."
        )
    return tuple(gpu_ids)


def iter_worker_jobs(job_queue: Any):
    while True:
        job = job_queue.get()
        if job is None:
            return
        yield job


class PrefetchedJobQueue:
    """Give every worker one job before it competes for remaining queue items."""

    def __init__(self, first_job: Any, shared_queue: Any) -> None:
        self.first_job = first_job
        self.shared_queue = shared_queue

    def get(self) -> Any:
        if self.first_job is not None:
            job = self.first_job
            self.first_job = None
            return job
        return self.shared_queue.get()


def gpu_worker_entry(
    stage: str,
    gpu_id: str,
    first_job: Any,
    worker: Any,
    job_queue: Any,
    error_queue: Any,
    args: argparse.Namespace,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["GEN_HAND_GPU_WORKER_ID"] = gpu_id
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args.device = "cuda"
    print(f"[shared-eval] {stage}: GPU {gpu_id} worker started", flush=True)
    try:
        worker(PrefetchedJobQueue(first_job, job_queue), args)
    except BaseException:  # Propagate a useful traceback to the orchestrator.
        error_queue.put((gpu_id, traceback.format_exc()))
        raise


def run_adaptive_stage(
    stage: str,
    jobs: list[Any],
    worker: Any,
    args: argparse.Namespace,
) -> None:
    """Run independent jobs serially on CPU or dynamically across visible GPUs."""

    if not jobs:
        return
    gpu_ids = tuple(getattr(args, "resolved_gpu_ids", ()))
    if not gpu_ids:
        print(
            f"[shared-eval] {stage}: jobs={len(jobs)}, serial device={args.device}",
            flush=True,
        )
        local_queue: queue.Queue[Any] = queue.Queue()
        for job in jobs:
            local_queue.put(job)
        local_queue.put(None)
        worker(local_queue, args)
        return

    worker_count = min(len(gpu_ids), len(jobs))
    selected_gpu_ids = gpu_ids[:worker_count]
    initial_jobs = jobs[:worker_count]
    print(
        f"[shared-eval] {stage}: jobs={len(jobs)}, gpu_workers={worker_count}, "
        f"gpus={','.join(selected_gpu_ids)}",
        flush=True,
    )
    context = mp.get_context("spawn")
    job_queue = context.Queue()
    error_queue = context.Queue()
    for job in jobs[worker_count:]:
        job_queue.put(job)
    for _ in selected_gpu_ids:
        job_queue.put(None)
    processes = [
        context.Process(
            target=gpu_worker_entry,
            args=(
                stage,
                gpu_id,
                first_job,
                worker,
                job_queue,
                error_queue,
                args,
            ),
            name=f"{stage}-gpu-{gpu_id}",
        )
        for gpu_id, first_job in zip(selected_gpu_ids, initial_jobs)
    ]
    for process in processes:
        process.start()

    errors: list[tuple[str, str]] = []
    interrupted = False
    try:
        while any(process.is_alive() for process in processes):
            try:
                errors.append(error_queue.get(timeout=0.25))
            except queue.Empty:
                continue
            for process in processes:
                if process.is_alive():
                    process.terminate()
            break
    except KeyboardInterrupt:
        interrupted = True
        for process in processes:
            if process.is_alive():
                process.terminate()
    finally:
        for process in processes:
            process.join()

    while True:
        try:
            errors.append(error_queue.get_nowait())
        except queue.Empty:
            break
    failed = [
        (process.name, process.exitcode)
        for process in processes
        if process.exitcode not in (0, None)
    ]
    unsuccessful = interrupted or bool(errors) or bool(failed)
    if unsuccessful:
        job_queue.cancel_join_thread()
    job_queue.close()
    if not unsuccessful:
        job_queue.join_thread()
    error_queue.close()
    error_queue.join_thread()
    for process in processes:
        process.close()

    if interrupted:
        raise KeyboardInterrupt
    if errors:
        gpu_id, worker_traceback = errors[0]
        raise RuntimeError(
            f"{stage} worker on GPU {gpu_id} failed:\n{worker_traceback}"
        )
    if failed:
        raise RuntimeError(f"{stage} workers exited unsuccessfully: {failed}")


def detector_worker(job_queue: Any, args: argparse.Namespace) -> None:
    # Use --hawor-python / --conda-envs-root. Do not inherit the temporary
    # GENHAND_DETECTOR_PYTHON workaround from already-running supervisors.
    detector_python = baseline_python(args, "hawor")
    for (
        dataset,
        source_h5,
        detector_dir,
        detector_weights,
        image_root,
        frame_cache_dir,
    ) in iter_worker_jobs(job_queue):
        cmd = isolated_python(
            "hawor",
            args.conda_envs_root,
            [
                "script/eval_metrics/shared_detector_frontend.py",
                "--source-h5",
                str(source_h5),
                "--out-dir",
                str(detector_dir),
                "--weights",
                str(detector_weights),
                "--threshold",
                str(args.detector_threshold),
                "--image-root",
                str(image_root),
            ],
            python_override=detector_python,
            hide_cuda=args.device == "cpu",
        )
        if dataset == "egodex" and frame_cache_dir is not None:
            cmd.extend(["--frame-cache-dir", str(frame_cache_dir)])
        if args.force_frontend:
            cmd.append("--force")
        run(cmd, args.dry_run)


def hamer_worker(job_queue: Any, args: argparse.Namespace) -> None:
    from script.eval_metrics.shared_hamer_frontend import load_model, run_stream

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    hamer_checkpoint = args.hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
    hamer_args = argparse.Namespace(
        hamer_root=args.hamer_root,
        checkpoint=hamer_checkpoint,
    )
    hamer_model, hamer_cfg = load_model(hamer_args, device)
    for (
        dataset,
        split,
        seq,
        stream,
        source_h5,
        bbox_path,
        out,
        rescale_factor,
        bbox_policy_version,
    ) in iter_worker_jobs(job_queue):
        sample = override_bbox_from_sample(load_eval_sample(source_h5), bbox_path)
        payload = run_stream(
            hamer_model,
            hamer_cfg,
            sample,
            image_root_for_dataset(args, dataset),
            device,
            args.hamer_batch_size,
            rescale_factor,
            frame_cache_dir=(
                egodex_frame_cache_root(args, dataset, split) / f"seq_{seq}"
                if dataset == "egodex"
                else None
            ),
        )
        save_hamer_frontend(
            payload,
            out,
            stream,
            source_h5,
            bbox_path,
            hamer_checkpoint,
            rescale_factor,
            bbox_policy_version,
        )


def ours_worker(job_queue: Any, args: argparse.Namespace) -> None:
    from demo.common import compose_config, instantiate_model
    from script.eval_metrics.full_image_eval import EvaluationFullImageFrontend
    from script.eval_metrics.direct_regression import (
        resolve_device,
        run_one as run_regression_one,
        vipe_c2w_path_for_data_dir,
    )

    model_device = resolve_device(args.device)
    config_args = argparse.Namespace(
        exp=None,
        ckpt_path=args.ckpt,
        disable_kp2d=bool(getattr(args, "ours_disable_kp2d", False)),
        scene_local_repo_path=str(ROOT_DIR / "checkpoint/dinov2"),
        scene_local_checkpoint_path=str(
            ROOT_DIR / "checkpoint/dinov2_vitl14_pretrain.pth"
        ),
        text_local_pretrained_path=str(
            ROOT_DIR
            / "checkpoint/models--t5-3b/snapshots/bed96aab9ee46012a5046386105ee5fd0ac572f0"
        ),
        text_cache_dir=str(ROOT_DIR / "checkpoint"),
        text_local_files_only=True,
    )
    config = compose_config(config_args)
    if args.ours_inference_mode == "diffusion":
        from script.eval_metrics.diffusion_steps import override_diffusion_steps

        override_diffusion_steps(config, args.diffusion_steps)
    ours_model, _ = instantiate_model(config, args.ckpt, model_device)
    full_image_frontend = EvaluationFullImageFrontend(
        config.model.model_cfg.get("full_image_condition", {}),
        config.model.pipeline.scene_encoder,
        args.output_root / "eval_out/full_image_eval/v1",
    )
    for data_dir, out_dir in iter_worker_jobs(job_queue):
        if args.ours_inference_mode == "diffusion":
            from script.eval_metrics.diffusion_steps import run_one as run_diffusion_one

            run_diffusion_one(
                ours_model,
                data_dir,
                out_dir,
                model_device,
                None,
                "reconstruction",
                args.diffusion_steps,
                args.seed,
                checkpoint_path=args.ckpt,
                full_image_frontend=full_image_frontend,
            )
        else:
            camera_c2w_path = (
                vipe_c2w_path_for_data_dir(data_dir, args.ours_vipe_c2w_root)
                if getattr(args, "ours_vipe_c2w_root", None) is not None
                else None
            )
            run_regression_one(
                ours_model,
                data_dir,
                out_dir,
                model_device,
                None,
                checkpoint_path=args.ckpt,
                full_image_frontend=full_image_frontend,
                camera_c2w_path=camera_c2w_path,
                disable_f_imgseq=bool(
                    getattr(args, "ours_disable_f_imgseq", False)
                ),
                disable_scene=bool(getattr(args, "ours_disable_scene", False)),
                kp2d_frame_stride=getattr(args, "ours_kp2d_frame_stride", None),
            )
    full_image_frontend.close()


def oracle_worker(job_queue: Any, args: argparse.Namespace) -> None:
    from model.mano_endecoder import MANOEnDecoder

    device = torch.device(
        args.device
        if args.device != "auto"
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    endecoder = MANOEnDecoder(mano_assets_root=args.mano_assets_root).to(device).eval()
    for detector_data_dir, gt_sample_path, out_all, out_missed in iter_worker_jobs(
        job_queue
    ):
        build_oracle_infill(
            detector_data_dir,
            gt_sample_path,
            out_all,
            out_missed,
            args.mano_assets_root,
            str(device),
            force=args.force_predictions,
            endecoder=endecoder,
        )


def metrics_worker(job_queue: Any, args: argparse.Namespace) -> None:
    for data_dir, out_json, dataset, protocol_mask in iter_worker_jobs(job_queue):
        evaluate_prediction(
            data_dir,
            out_json,
            dataset,
            args.device,
            args.mano_assets_root,
            protocol_mask,
            force=True,
        )


def baseline_worker(job_queue: Any, args: argparse.Namespace) -> None:
    for (
        baseline,
        dataset,
        split,
        seqs,
        eval_root,
        bbox_root,
        protocol,
    ) in iter_worker_jobs(job_queue):
        ensure_baseline_report(
            args,
            baseline,
            dataset,
            split,
            seqs,
            eval_root,
            bbox_root,
            protocol,
        )


def validate_external_dependencies(args: argparse.Namespace) -> None:
    """Fail before expensive materialization when external eval assets are absent."""

    missing: list[tuple[str, Path, str]] = []
    missing_paths: set[Path] = set()

    def require(label: str, path: Path, option: str) -> None:
        if not path.is_file() and path not in missing_paths:
            missing.append((label, path, option))
            missing_paths.add(path)

    full_pipeline = not args.metrics_only and not args.baselines_only
    if full_pipeline:
        require(
            "shared HaWoR YOLO detector",
            args.hawor_root / "weights/external/detector.pt",
            "--hawor-root",
        )
        require(
            "HaWoR Python environment",
            baseline_python(args, "hawor"),
            "--hawor-python/--conda-envs-root",
        )
        require(
            "HaMeR package",
            args.hamer_root / "hamer/__init__.py",
            "--hamer-root",
        )
        require(
            "HaMeR checkpoint",
            args.hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt",
            "--hamer-root",
        )

    if not args.skip_baselines:
        for baseline in selected_baseline_methods(args):
            root = args.hawor_root if baseline == "hawor" else args.wilor_root
            package = root / f"{baseline}/configs/__init__.py"
            require(f"{baseline} package", package, f"--{baseline}-root")
            require(
                f"{baseline} checkpoint",
                baseline_checkpoint(args, baseline),
                f"--{baseline}-root",
            )
            require(
                f"{baseline} Python environment",
                baseline_python(args, baseline),
                f"--{baseline}-python/--conda-envs-root",
            )

    if missing:
        details = "\n".join(
            f"  - {label}: {path} (configure {option})"
            for label, path, option in missing
        )
        raise FileNotFoundError(
            "Missing shared-eval external dependencies:\n"
            f"{details}\n"
            "Install/migrate them before rerunning; already materialized samples remain reusable."
        )


def materialized_sample(
    eval_out_root: Path, dataset: str, split: str, run_tag: str, seq: str
) -> Path:
    return (
        eval_out_root
        / dataset
        / split
        / run_tag
        / f"seq_{seq}"
        / ".work"
        / "reconstruction"
        / "sample.pt"
    )


def seq_run_dir(run_root: Path, dataset: str, split: str, seq: str) -> Path:
    return run_root / dataset / split / f"seq_{seq}"


def materialized_sample_current(output: Path, source_h5: Path) -> bool:
    metadata_path = output.parent / "input_sample.info.json"
    if not output.is_file() or not source_h5.is_file() or not metadata_path.is_file():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        cached_source = Path(str(metadata["sample_path"])).expanduser().resolve()
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False
    return (
        cached_source == source_h5.expanduser().resolve()
        and output.stat().st_mtime_ns >= source_h5.stat().st_mtime_ns
    )


def save_hamer_frontend(
    payload: dict[str, Any],
    out: Path,
    stream: str,
    source_h5: Path,
    bbox_path: Path,
    checkpoint: Path,
    rescale_factor: float,
    bbox_policy_version: str | None = None,
) -> None:
    payload.update(
        {
            "schema_version": 1,
            "stream": stream,
            "source_h5": str(source_h5),
            "bbox_sample_path": str(bbox_path),
            "checkpoint": str(checkpoint),
            "rescale_factor": float(rescale_factor),
            "bbox_policy_version": bbox_policy_version,
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if not isinstance(value, (torch.Tensor, dict))
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def frontend_current(
    out: Path,
    bbox_path: Path,
    checkpoint: Path,
    force: bool,
    rescale_factor: float,
    bbox_policy_version: str | None = None,
    rgb_overlay_signature: str | None = None,
) -> bool:
    if (
        force
        or not out.is_file()
        or out.stat().st_mtime_ns < bbox_path.stat().st_mtime_ns
    ):
        return False
    metadata_path = out.with_suffix(".json")
    payload: dict[str, Any]
    if metadata_path.is_file():
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
    else:
        try:
            payload = torch.load(out, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(out, map_location="cpu")
    cached_bbox = payload.get("bbox_sample_path")
    bbox_matches = cached_bbox == str(bbox_path)
    # Detector frontend directories may be moved as one self-contained tree.
    # Accept the relocated sibling overlay without recomputing HaMeR.
    if not bbox_matches and payload.get("stream") == "detector" and cached_bbox:
        bbox_matches = (
            Path(str(cached_bbox)).name == bbox_path.name
            and out.parent == bbox_path.parent
        )
    return (
        bbox_matches
        and payload.get("checkpoint") == str(checkpoint)
        # Legacy shared-detector caches were always generated with factor 2.
        and float(payload.get("rescale_factor", 2.0)) == float(rescale_factor)
        and payload.get("bbox_policy_version") == bbox_policy_version
        and payload.get("rgb_overlay_signature") == rgb_overlay_signature
    )


def rescale_tag(value: float) -> str:
    return f"{float(value):.8g}".replace("-", "m").replace(".", "p")


def hamer_stream_cache_path(
    detector_dir: Path,
    stream: str,
    gt_rescale_factor: float,
) -> Path:
    if stream == "detector" or math.isclose(float(gt_rescale_factor), 2.0):
        return detector_dir / f"hamer_{stream}.pt"
    return detector_dir / (
        f"hamer_{stream}_rescale_{rescale_tag(gt_rescale_factor)}.pt"
    )


def baseline_report_path(
    args: argparse.Namespace,
    baseline: str,
    dataset: str,
    split: str,
    protocol: str,
) -> Path:
    return (
        args.reports_dir
        / f"{args.report_prefix}_{dataset}_{split}_{baseline}_{protocol}.json"
    )


def baseline_command(
    args: argparse.Namespace,
    baseline: str,
    dataset: str,
    split: str,
    seqs: list[str],
    eval_root: Path,
    bbox_root: Path,
    protocol: str,
) -> list[str]:
    out_json = baseline_report_path(args, baseline, dataset, split, protocol)
    output_dir = (
        args.reports_dir
        / "shared_detector_per_seq"
        / args.report_prefix
        / dataset
        / split
        / baseline
        / protocol
    )
    image_h5_root = image_h5_root_for_dataset(args, dataset)
    gt_h5_root = baseline_gt_root_for_dataset(args, baseline, dataset)
    image_root = image_root_for_dataset(args, dataset)
    extra = [
        "script/eval_image_baseline_existing_samples.py",
        "--baseline",
        baseline,
        "--eval-root",
        str(eval_root),
        "--h5-root",
        str(image_h5_root),
        "--gt-h5-root",
        str(gt_h5_root),
        "--image-root",
        str(image_root),
        "--bbox-h5-root",
        str(bbox_root),
        "--dataset",
        dataset,
        "--split",
        split,
        "--protocol",
        protocol,
        "--hand",
        "both",
        "--device",
        args.device,
        "--mano-assets-root",
        str(args.mano_assets_root),
        "--output-dir",
        str(output_dir),
        "--out-json",
        str(out_json),
        "--sequence-cache-root",
        str(
            args.reports_dir
            / "baseline_sequence_cache"
            / BASELINE_SEQUENCE_CACHE_VERSION
        ),
        "--eval-world",
    ]
    frame_cache_root = egodex_frame_cache_root(args, dataset, split)
    if frame_cache_root is not None:
        extra.extend(["--frame-cache-root", str(frame_cache_root)])
    for seq in seqs:
        extra.extend(["--seq", str(seq)])
    if not args.force_baselines and not args.force_frontend:
        extra.append("--reuse-existing")
    if args.force_baselines:
        extra.append("--force")
    if baseline == "hawor":
        extra.extend(
            [
                "--hawor-root",
                str(args.hawor_root),
                "--hawor-checkpoint",
                str(baseline_checkpoint(args, baseline)),
                "--min-chunk-len",
                str(args.hawor_min_chunk_len),
            ]
        )
    else:
        extra.extend(
            [
                "--wilor-root",
                str(args.wilor_root),
                "--wilor-checkpoint",
                str(baseline_checkpoint(args, baseline)),
                "--batch-size",
                str(args.wilor_batch_size),
                "--rescale-factor",
                "2.0",
                "--camera-mode",
                "true-k",
                "--manotorch-site-packages",
                str(args.manotorch_site_packages),
            ]
        )
    return isolated_python(
        baseline,
        args.conda_envs_root,
        extra,
        python_override=baseline_python(args, baseline),
        hide_cuda=args.device == "cpu",
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def canonical_path(value: str | Path) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT_DIR / path
    return str(path.resolve())


def canonical_seqs(seqs: list[str]) -> list[str]:
    values = [str(seq).removeprefix("seq_") for seq in seqs]
    return sorted(
        values,
        key=lambda value: (int(value), value) if value.isdigit() else (10**12, value),
    )


def baseline_checkpoint(args: argparse.Namespace, baseline: str) -> Path:
    if baseline == "hawor":
        return args.hawor_root / "weights/hawor/checkpoints/hawor.ckpt"
    if baseline == "wilor":
        return args.wilor_root / "pretrained_models/wilor_final.ckpt"
    raise ValueError(f"Unsupported baseline: {baseline}")


def baseline_cache_identity(
    args: argparse.Namespace,
    baseline: str,
    dataset: str,
    split: str,
    seqs: list[str],
    bbox_root: Path,
    protocol: str,
) -> dict[str, Any]:
    estimator: dict[str, Any] = {
        "checkpoint": canonical_path(baseline_checkpoint(args, baseline)),
        "root": canonical_path(
            args.hawor_root if baseline == "hawor" else args.wilor_root
        ),
        "python": canonical_path(baseline_python(args, baseline)),
    }
    if baseline == "hawor":
        estimator["min_chunk_len"] = int(args.hawor_min_chunk_len)
    else:
        estimator.update(
            {
                "camera_mode": "true-k",
                "fast": False,
                "rescale_factor": 2.0,
                "manotorch_site_packages": canonical_path(args.manotorch_site_packages),
            }
        )
    identity = {
        "schema_version": BASELINE_CACHE_SCHEMA_VERSION,
        "baseline": baseline,
        "dataset": dataset,
        "split": split,
        "seqs": canonical_seqs(seqs),
        "protocol": protocol,
        "image_h5_root": canonical_path(image_h5_root_for_dataset(args, dataset)),
        "gt_h5_root": canonical_path(
            baseline_gt_root_for_dataset(args, baseline, dataset)
        ),
        "image_root": canonical_path(image_root_for_dataset(args, dataset)),
        "bbox_h5_root": canonical_path(bbox_root),
        "hand": "both",
        "eval_world": True,
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "mano_assets_root": canonical_path(args.mano_assets_root),
        "estimator": estimator,
    }
    if dataset == "hot3d":
        # HOT3D v7 and the beta-refit package declare distinct geometry
        # conventions in H5 metadata.  This prevents older metadata-unaware
        # reports from being reused under the method-specific protocol.
        identity["gt_geometry_policy"] = "hot3d_package_metadata_v2"
    if dataset == "egodex":
        identity["egodex_bbox_policy_version"] = EGODEX_BBOX_POLICY_VERSION
    overlays = {
        str(seq): signature
        for seq in canonical_seqs(seqs)
        if (signature := sequence_overlay_signature(dataset, split, seq)) is not None
    }
    if overlays:
        identity["rgb_overlay_signatures"] = overlays
    return identity


def baseline_source_file(bbox_root: Path, dataset: str, split: str, seq: str) -> Path:
    h5_path = bbox_root / dataset / split / f"seq_{seq}.h5"
    if h5_path.is_file():
        return h5_path
    return bbox_root / dataset / split / f"seq_{seq}" / "bbox_overlay.h5"


def report_computation_path(path: Path, payload: dict[str, Any]) -> Path:
    cache = payload.get("baseline_cache")
    if isinstance(cache, dict) and cache.get("computed_report"):
        return Path(str(cache["computed_report"]))
    if payload.get("reused_from_report"):
        return Path(str(payload["reused_from_report"]))
    return path


def report_inputs_are_older(
    path: Path,
    payload: dict[str, Any],
    identity: dict[str, Any],
) -> bool:
    computed_report = report_computation_path(path, payload)
    if not computed_report.is_file():
        return False
    report_mtime = computed_report.stat().st_mtime_ns
    input_paths = [
        Path(identity["estimator"]["checkpoint"]),
        *(
            Path(identity["image_h5_root"])
            / identity["dataset"]
            / identity["split"]
            / f"seq_{seq}.h5"
            for seq in identity["seqs"]
        ),
        *(
            Path(identity["gt_h5_root"])
            / identity["dataset"]
            / identity["split"]
            / f"seq_{seq}.h5"
            for seq in identity["seqs"]
        ),
        *(
            baseline_source_file(
                Path(identity["bbox_h5_root"]),
                identity["dataset"],
                identity["split"],
                seq,
            )
            for seq in identity["seqs"]
        ),
    ]
    return all(
        source.is_file() and report_mtime >= source.stat().st_mtime_ns
        for source in input_paths
    )


def legacy_report_matches(
    args: argparse.Namespace,
    payload: dict[str, Any],
    identity: dict[str, Any],
) -> bool:
    """Validate reports produced before explicit baseline-cache metadata existed."""
    if identity.get("rgb_overlay_signatures"):
        return False
    if identity.get("gt_h5_root") is not None:
        # Legacy reports did not distinguish image inputs from authoritative
        # evaluation GT, so they cannot prove which MANO package was scored.
        return False
    if identity.get("egodex_bbox_policy_version") is not None:
        # Legacy EgoDex reports predate projected-bbox sanity filtering and may
        # contain enormous crops from near/behind-camera joints.
        return False
    if payload.get("baseline") != identity["baseline"]:
        return False
    if (
        payload.get("dataset") != identity["dataset"]
        or payload.get("split") != identity["split"]
    ):
        return False
    if canonical_seqs(payload.get("seqs", [])) != identity["seqs"]:
        return False
    try:
        if canonical_path(payload["h5_root"]) != identity["image_h5_root"]:
            return False
        if canonical_path(payload["bbox_h5_root"]) != identity["bbox_h5_root"]:
            return False
    except (KeyError, TypeError):
        return False
    if bool(payload.get("eval_world", False)) != identity["eval_world"]:
        return False

    rows = payload.get("per_seq")
    aggregate = payload.get("aggregate")
    if not isinstance(rows, list) or not isinstance(aggregate, dict):
        return False
    if (
        canonical_seqs([row.get("seq", "") for row in rows if isinstance(row, dict)])
        != identity["seqs"]
    ):
        return False
    if any(
        key not in aggregate
        for key in (*METRIC_KEYS, "valid_hand_frames", "valid_accel_triplets")
    ):
        return False
    _, expected_fps, _ = resolve_eval_fps(identity["dataset"])
    if any(
        not isinstance(row, dict)
        or not has_current_cam_metric_schema(row, expected_fps)
        for row in rows
    ):
        return False

    estimator = identity["estimator"]
    for row in rows:
        try:
            if row.get("hand") != identity["hand"]:
                return False
            if canonical_path(row["checkpoint"]) != estimator["checkpoint"]:
                return False
            root_key = "hawor_root" if identity["baseline"] == "hawor" else "wilor_root"
            if canonical_path(row[root_key]) != estimator["root"]:
                return False
        except (KeyError, TypeError):
            return False
        if identity["baseline"] == "wilor":
            if row.get("camera_mode") != estimator["camera_mode"]:
                return False
            if (
                float(row.get("rescale_factor", float("nan")))
                != estimator["rescale_factor"]
            ):
                return False
            if bool(row.get("fast", False)) != estimator["fast"]:
                return False

    # Old HaWoR reports did not record this option.  Only the historical default is provably reusable.
    if identity["baseline"] == "hawor" and estimator["min_chunk_len"] != 16:
        return False
    # The old command used this default and did not expose it in the report.
    if identity["mano_assets_root"] != canonical_path("assets/mano_v1_2"):
        return False
    return True


def reusable_baseline_report(
    args: argparse.Namespace,
    identity: dict[str, Any],
    target: Path,
) -> tuple[Path, dict[str, Any]] | None:
    pattern = (
        f"*_{identity['dataset']}_{identity['split']}_"
        f"{identity['baseline']}_{identity['protocol']}.json"
    )
    candidates = list(args.reports_dir.glob(pattern))
    candidates.sort(
        key=lambda path: (path != target, -path.stat().st_mtime_ns, path.name)
    )
    for path in candidates:
        try:
            payload = load_json(path)
            if (
                payload.get("world_alignment_schema")
                != identity["world_alignment_schema"]
            ):
                continue
            rows = payload.get("per_seq")
            if not isinstance(rows, list) or any(
                not isinstance(row, dict) or not has_current_global_metric_schema(row)
                for row in rows
            ):
                continue
            cache = payload.get("baseline_cache")
            if isinstance(cache, dict) and isinstance(cache.get("identity"), dict):
                matches = cache["identity"] == identity
            else:
                matches = legacy_report_matches(args, payload, identity)
            if matches and report_inputs_are_older(path, payload, identity):
                return path, payload
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    return None


def record_baseline_cache(
    target: Path,
    payload: dict[str, Any],
    identity: dict[str, Any],
    computed_report: Path,
    reused_from: Path | None,
) -> None:
    result = dict(payload)
    result["baseline_cache"] = {
        "identity": identity,
        "computed_report": str(computed_report),
    }
    if reused_from is not None:
        result["reused_from_report"] = str(reused_from)
    else:
        result.pop("reused_from_report", None)
    save_json(target, result)


def ensure_baseline_report(
    args: argparse.Namespace,
    baseline: str,
    dataset: str,
    split: str,
    seqs: list[str],
    eval_root: Path,
    bbox_root: Path,
    protocol: str,
    *,
    cache_only: bool = False,
) -> Path | None:
    target = baseline_report_path(args, baseline, dataset, split, protocol)
    identity = baseline_cache_identity(
        args, baseline, dataset, split, seqs, bbox_root, protocol
    )
    if not args.force_baselines and not args.force_frontend:
        cached = reusable_baseline_report(args, identity, target)
        if cached is not None:
            source, payload = cached
            if source == target:
                print(f"[baseline-cache] hit: {target}", flush=True)
            else:
                print(f"[baseline-cache] reuse: {source}", flush=True)
                print(f"[baseline-cache] alias: {target}", flush=True)
                if not args.dry_run:
                    computed_report = report_computation_path(source, payload)
                    record_baseline_cache(
                        target, payload, identity, computed_report, source
                    )
            return target

    if cache_only:
        return None
    print(
        f"[baseline-cache] miss: {baseline} {dataset}/{split} {protocol}; running inference",
        flush=True,
    )
    run(
        baseline_command(
            args, baseline, dataset, split, seqs, eval_root, bbox_root, protocol
        ),
        args.dry_run,
    )
    if not args.dry_run:
        if not target.is_file():
            raise FileNotFoundError(f"Baseline command did not create {target}")
        payload = load_json(target)
        record_baseline_cache(target, payload, identity, target, None)
    return target


def method_report_path(
    args: argparse.Namespace,
    dataset: str,
    split: str,
    method: str,
) -> Path:
    slug = method.lower().replace("-", "_")
    path = args.reports_dir / f"{args.report_prefix}_{dataset}_{split}_{slug}.json"
    if path.is_file():
        return path
    # Baseline reports use estimator_protocol ordering.
    baseline = (
        "hawor"
        if method.startswith("HaWoR")
        else "wilor" if method.startswith("WiLoR") else None
    )
    if baseline:
        return args.reports_dir / (
            f"{args.report_prefix}_{dataset}_{split}_{baseline}_"
            f"{'gt' if 'GTBox' in method else 'detector'}.json"
        )
    return path


def as_finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def metric_ranks(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    values = []
    for row in rows:
        value = as_finite_float(row.get(key))
        if value is not None:
            values.append((value, row["method"]))
    values.sort(key=lambda item: item[0], reverse=key in HIGHER_IS_BETTER)

    ranks: dict[str, int] = {}
    last_value: float | None = None
    current_rank = 0
    for index, (value, method) in enumerate(values, start=1):
        if last_value is None or value != last_value:
            current_rank = index
            last_value = value
        ranks[method] = current_rank
    return ranks


def format_metric(value: Any, key: str, rank: int | None) -> str:
    number = as_finite_float(value)
    if number is None:
        return "n/a"
    precision = 3 if key in HIGHER_IS_BETTER else 2
    text = f"{number:.{precision}f}"
    if rank == 1:
        return f"<b>{text}</b>"
    if rank == 2:
        return f"<u>{text}</u>"
    return text


def format_valid(value: Any) -> str:
    number = as_finite_float(value)
    return "n/a" if number is None else str(int(round(number)))


def paper_table(rows_by_dataset: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "<table>",
        "<thead><tr><th>Dataset</th><th>Method</th><th>Valid</th>"
        + "".join(f"<th>{html.escape(name)}</th>" for name, _ in PAPER_METRICS)
        + "</tr></thead>",
        "<tbody>",
    ]
    for dataset_label, rows in rows_by_dataset.items():
        gt_references = {
            (row["gt_geometry_schema"], row.get("gt_reference_root")) for row in rows
        }
        rankable = len(gt_references) == 1
        ranks = {
            key: metric_ranks(rows, key) if rankable else {} for _, key in PAPER_METRICS
        }
        for index, row in enumerate(rows):
            cells = []
            if index == 0:
                cells.append(
                    f'<td rowspan="{len(rows)}"><b>{html.escape(dataset_label)}</b></td>'
                )
            cells.append(f"<td>{html.escape(row['display_method'])}</td>")
            cells.append(
                f'<td align="right">{format_valid(row.get("valid_hand_frames"))}</td>'
            )
            for _, key in PAPER_METRICS:
                value = format_metric(row.get(key), key, ranks[key].get(row["method"]))
                cells.append(f'<td align="right">{value}</td>')
            lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def aggregate_per_hand(
    payload: dict[str, Any],
    hand: str,
) -> dict[str, Any] | None:
    """Hand-frame-weight one hand across the report's per-sequence rows."""
    hand_rows = []
    for row in payload.get("per_seq", []):
        per_hand = row.get("per_hand") if isinstance(row, dict) else None
        hand_metrics = per_hand.get(hand) if isinstance(per_hand, dict) else None
        if isinstance(hand_metrics, dict):
            hand_rows.append(hand_metrics)
    if not hand_rows:
        return None
    aggregate = weighted_average(
        hand_rows,
        tuple(key for _, key in PAPER_METRICS),
    )
    retained_keys = {
        *(key for _, key in PAPER_METRICS),
        "valid_hand_frames",
        "valid_accel_triplets",
        "valid_rte_frames",
        "w_valid_hand_frames",
        "wa_valid_hand_frames",
    }
    return {key: aggregate.get(key) for key in retained_keys}


def per_hand_paper_table(
    rows_by_dataset: dict[str, list[dict[str, Any]]],
) -> str:
    lines = [
        "<table>",
        "<thead><tr><th>Dataset</th><th>Method</th><th>Hand</th><th>Valid</th>"
        + "".join(f"<th>{html.escape(name)}</th>" for name, _ in PAPER_METRICS)
        + "</tr></thead>",
        "<tbody>",
    ]
    for dataset_label, rows in rows_by_dataset.items():
        ranks_by_hand: dict[str, dict[str, dict[str, int]]] = {}
        for hand, _ in HAND_LABELS:
            hand_rows = [row for row in rows if row["hand"] == hand]
            gt_references = {
                (row["gt_geometry_schema"], row.get("gt_reference_root"))
                for row in hand_rows
            }
            rankable = len(gt_references) == 1
            ranks_by_hand[hand] = {
                key: metric_ranks(hand_rows, key) if rankable else {}
                for _, key in PAPER_METRICS
            }

        for index, row in enumerate(rows):
            cells = []
            if index == 0:
                cells.append(
                    f'<td rowspan="{len(rows)}"><b>{html.escape(dataset_label)}</b></td>'
                )
            cells.append(f"<td>{html.escape(row['display_method'])}</td>")
            cells.append(f"<td>{html.escape(row['display_hand'])}</td>")
            cells.append(
                f'<td align="right">{format_valid(row.get("valid_hand_frames"))}</td>'
            )
            for _, key in PAPER_METRICS:
                rank = ranks_by_hand[row["hand"]][key].get(row["method"])
                cells.append(
                    f'<td align="right">{format_metric(row.get(key), key, rank)}</td>'
                )
            lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def standalone_paper_html(
    run_tag: str,
    gt_protocol: str,
    table_sections: list[tuple[str, str]],
    source_rows: list[tuple[str, dict[str, Any]]],
) -> str:
    sections = "\n".join(
        f"<h2>{html.escape(title)}</h2>\n{table_text}"
        for title, table_text in table_sections
    )
    sources = "\n".join(
        "<li>"
        + html.escape(f"{title} — {row['dataset']} {row['display_method']}: ")
        + f"<code>{html.escape(row['source'])}</code>"
        + html.escape(
            f" — GT schema: {row['gt_geometry_schema']}; "
            f"GT root: {row.get('gt_reference_root') or 'unrecorded'}"
        )
        + "</li>"
        for title, row in source_rows
    )
    protocol_notice = (
        "<p><strong>Method-specific HOT3D GT protocol.</strong> Ours/HaMeR and image "
        "baselines may use different GT references. Cross-method best/second "
        "formatting is disabled wherever reference roots or schemas differ.</p>"
        if gt_protocol == "method_specific_native"
        else ""
    )
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shared-detector evaluation</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#111827;}}
h1{{font-size:22px;margin:0 0 10px;}}
h2{{font-size:18px;margin:26px 0 10px;}}
table{{border-collapse:collapse;width:100%;font-size:13px;}}
th,td{{border:1px solid #d1d5db;padding:7px 9px;}}
th{{background:#f3f4f6;}}
tbody tr:nth-child(8n+1),tbody tr:nth-child(8n+2),tbody tr:nth-child(8n+3),tbody tr:nth-child(8n+4){{background:#fcfcfd;}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;}}
ul{{font-size:12px;line-height:1.45;}}
</style>
</head>
<body>
<h1>Shared-detector evaluation</h1>
<p>Run: <code>{html.escape(run_tag)}</code></p>
{protocol_notice}
<p>Abs/root/PA metrics use each moving camera frame Ct. W/WA (GT-ext C0) are evaluator-side diagnostics: both prediction and GT are transformed from every Ct into the fixed first raw-camera frame C0 using the sequence's time-varying GT camera extrinsics (<code>T_w2c_raw</code>, with <code>T_w2c</code> only as a legacy fallback). They are not native-C0/world predictions. One independent sequence-wide Sim(3) is fitted per hand: W fits each hand's first two valid frames and WA fits all valid frames for that hand. Geometry is mm; Cam RTE is %; acceleration is m/s²; PA-AUC is unitless in [0,1]. Arrows show ranking direction. <b>Bold</b> = best, <u>underlined</u> = second best within each dataset and input protocol.</p>
<p>Framewise and temporal methods share each table. Detector and GT-bbox inputs are reported separately; missing-frame evaluation is kept in its own table. Each combined table is followed by a per-hand breakdown.</p>
{sections}
<h2>Source Files</h2>
<ul>
{sources}
</ul>
</body>
</html>
"""


def build_tables(
    args: argparse.Namespace, cases: list[tuple[str, str, list[str]]]
) -> None:
    expected_geometry_schemas = getattr(args, "expected_gt_geometry_schemas", {})
    expected_reference_roots = {
        key: str(value)
        for key, value in getattr(args, "expected_gt_reference_roots", {}).items()
    }
    method_specific_hot3d_gt = bool(getattr(args, "method_specific_hot3d_gt", False))
    gt_protocol = (
        "method_specific_native" if method_specific_hot3d_gt else "shared_reference"
    )
    tables: dict[str, Any] = {
        "table_schema_version": 8,
        "run_tag": args.run_tag,
        "world_alignment_schema": PSEUDO_WORLD_ALIGNMENT_SCHEMA,
        "world_metric_coordinate_frame": PSEUDO_WORLD_COORDINATE_FRAME,
        "world_metric_coordinate_construction": (
            "evaluator_transforms_prediction_and_gt_from_each_Ct_to_fixed_C0_"
            "using_time_varying_gt_camera_extrinsics"
        ),
        "world_alignment_transform": "Sim(3)",
        "gt_protocol": gt_protocol,
        "gt_geometry_schemas": expected_geometry_schemas,
        "gt_reference_roots": expected_reference_roots,
        "tables": {},
    }
    md = [
        "# Shared-detector evaluation",
        "",
        f"Run: `{args.run_tag}`",
        "",
        (
            "Abs/root/PA metrics use each moving camera frame Ct. W/WA (GT-ext C0) are "
            "evaluator-side diagnostics: both prediction and GT are transformed from every "
            "Ct into the fixed first raw-camera frame C0 using the sequence's time-varying "
            "GT camera extrinsics (`T_w2c_raw`, with `T_w2c` only as a legacy fallback). "
            "They are not native-C0/world predictions. One independent sequence-wide "
            "Sim(3) is fitted per hand: W fits each hand's first two valid frames and WA "
            "fits all valid frames for that hand. "
            "Geometry is mm; Cam RTE is %; acceleration is m/s²; "
            "PA-AUC is unitless in [0,1]. Arrows show ranking direction. **Bold** = best, "
            "<u>underlined</u> = second best within each dataset and input protocol."
        ),
        "",
        (
            "Framewise and temporal methods share each table. Detector and GT-bbox inputs are "
            "reported separately; missing-frame evaluation is kept in its own table. Each "
            "combined table is followed by a per-hand breakdown."
        ),
        "",
    ]
    if method_specific_hot3d_gt:
        md.extend(
            [
                (
                    "**Method-specific HOT3D GT protocol:** Ours/HaMeR and image baselines "
                    "may use different GT references. Cross-method best/second formatting "
                    "is disabled wherever reference roots or schemas differ."
                ),
                "",
            ]
        )
    table_sections: list[tuple[str, str]] = []
    source_rows: list[tuple[str, dict[str, Any]]] = []
    for group, spec in TABLE_GROUPS.items():
        rows: list[dict[str, Any]] = []
        rows_by_dataset: dict[str, list[dict[str, Any]]] = {}
        per_hand_rows: list[dict[str, Any]] = []
        per_hand_rows_by_dataset: dict[str, list[dict[str, Any]]] = {}
        for dataset, split, _ in cases:
            label = DATASET_LABELS.get((dataset, split), f"{dataset}/{split}")
            dataset_rows = []
            dataset_per_hand_rows = []
            for method, display_method in spec["methods"]:
                path = method_report_path(args, dataset, split, method)
                if not path.is_file():
                    continue
                payload = load_json(path)
                if (
                    payload.get("world_alignment_schema")
                    != PSEUDO_WORLD_ALIGNMENT_SCHEMA
                ):
                    raise ValueError(
                        f"Report uses a stale or missing W/WA alignment schema: {path}"
                    )
                report_geometry_schema = payload.get("gt_geometry_schema")
                if (
                    not isinstance(report_geometry_schema, str)
                    or not report_geometry_schema
                ):
                    raise ValueError(
                        f"Report has no GT geometry schema and cannot be compared safely: {path}"
                    )
                geometry_key = method_gt_key(dataset, split, method)
                if (
                    dataset == "hot3d"
                    and method_specific_hot3d_gt
                    and geometry_key not in expected_geometry_schemas
                ):
                    raise ValueError(
                        f"No method-specific expected GT geometry schema for {method}: "
                        f"{geometry_key}"
                    )
                expected_geometry_schema = expected_geometry_schemas.get(
                    geometry_key,
                    expected_geometry_schemas.get(f"{dataset}:{split}"),
                )
                if (
                    expected_geometry_schema is not None
                    and report_geometry_schema != expected_geometry_schema
                ):
                    raise ValueError(
                        f"GT geometry schema mismatch for {path}: "
                        f"report={report_geometry_schema!r}, "
                        f"selected_reference={expected_geometry_schema!r}. "
                        "Recompute this method with the selected dataset root."
                    )
                report_reference_root = payload.get(
                    "gt_reference_root", payload.get("gt_h5_root")
                )
                expected_reference_root = expected_reference_roots.get(
                    geometry_key,
                    expected_reference_roots.get(f"{dataset}:{split}"),
                )
                if expected_reference_root is not None:
                    if report_reference_root is None:
                        raise ValueError(
                            f"Report has no GT reference root and cannot be matched to "
                            f"{expected_reference_root}: {path}"
                        )
                    if canonical_path(report_reference_root) != canonical_path(
                        expected_reference_root
                    ):
                        raise ValueError(
                            f"GT reference root mismatch for {path}: "
                            f"report={report_reference_root!r}, "
                            f"selected_reference={expected_reference_root!r}."
                        )
                row = {
                    "dataset": label,
                    "method": method,
                    "display_method": display_method,
                    "source": str(path),
                    "gt_geometry_schema": report_geometry_schema,
                    "gt_reference_root": report_reference_root,
                    **payload["aggregate"],
                }
                dataset_rows.append(row)
                rows.append(row)
                for hand, display_hand in HAND_LABELS:
                    hand_aggregate = aggregate_per_hand(payload, hand)
                    if hand_aggregate is None:
                        continue
                    hand_row = {
                        "dataset": label,
                        "method": method,
                        "display_method": display_method,
                        "hand": hand,
                        "display_hand": display_hand,
                        "source": str(path),
                        "gt_geometry_schema": report_geometry_schema,
                        "gt_reference_root": report_reference_root,
                        **hand_aggregate,
                    }
                    dataset_per_hand_rows.append(hand_row)
                    per_hand_rows.append(hand_row)
            if dataset_rows:
                dataset_geometry_schemas = {
                    row["gt_geometry_schema"] for row in dataset_rows
                }
                allow_mixed_geometry = dataset == "hot3d" and method_specific_hot3d_gt
                if len(dataset_geometry_schemas) != 1 and not allow_mixed_geometry:
                    raise ValueError(
                        f"Mixed GT geometry schemas in {label} {spec['title']}: "
                        f"{sorted(dataset_geometry_schemas)}"
                    )
                rows_by_dataset[label] = dataset_rows
            if dataset_per_hand_rows:
                per_hand_rows_by_dataset[label] = dataset_per_hand_rows
        tables["tables"][group] = {
            "title": spec["title"],
            "rows": rows,
            "per_hand_rows": per_hand_rows,
        }
        if not rows:
            continue
        rendered_table = paper_table(rows_by_dataset)
        md.extend([f"## {spec['title']}", "", rendered_table, ""])
        table_sections.append((spec["title"], rendered_table))
        if per_hand_rows:
            rendered_per_hand_table = per_hand_paper_table(per_hand_rows_by_dataset)
            md.extend(["### Per-hand breakdown", "", rendered_per_hand_table, ""])
            table_sections.append(
                (f"{spec['title']} — Per-hand breakdown", rendered_per_hand_table)
            )
        source_rows.extend((spec["title"], row) for row in rows)

    md.extend(["## Source Files", ""])
    for title, row in source_rows:
        md.append(
            f"- {title} — {row['dataset']} {row['display_method']}: `{row['source']}` "
            f"— GT schema `{row['gt_geometry_schema']}`, "
            f"root `{row.get('gt_reference_root') or 'unrecorded'}`"
        )
    md.append("")
    args.table_json.write_text(
        json.dumps(tables, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.table_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    args.table_html.write_text(
        standalone_paper_html(args.run_tag, gt_protocol, table_sections, source_rows),
        encoding="utf-8",
    )


def print_table_outputs(args: argparse.Namespace) -> None:
    """Keep final report paths as the last, easy-to-copy console output."""
    print("", flush=True)
    print("[shared-eval] completed; summary tables:", flush=True)
    print(f"[shared-eval] MD:   {args.table_md}", flush=True)
    print(f"[shared-eval] HTML: {args.table_html}", flush=True)
    print(f"[shared-eval] JSON: {args.table_json}", flush=True)


def evaluate_core_reports(
    args: argparse.Namespace,
    cases: list[tuple[str, str, list[str]]],
    run_root: Path,
) -> None:
    reused = 0
    metric_jobs: list[tuple[Path, Path, str, str]] = []
    for dataset, split, seqs in cases:
        for slug, (_, protocol_mask) in CORE_SPECS.items():
            for seq in seqs:
                seq_dir = seq_run_dir(run_root, dataset, split, seq)
                data_dir = seq_dir / "predictions" / core_data_name(args, slug)
                out_json = seq_dir / "metrics" / f"{core_metric_name(args, slug)}.json"
                metrics = (
                    None
                    if args.force_metrics
                    else reusable_metrics(data_dir, out_json, dataset, protocol_mask)
                )
                if metrics is None:
                    metric_jobs.append((data_dir, out_json, dataset, protocol_mask))
                else:
                    reused += 1

    run_adaptive_stage("core-metrics", metric_jobs, metrics_worker, args)

    for dataset, split, seqs in cases:
        for slug, (method, protocol_mask) in CORE_SPECS.items():
            rows = []
            for seq in seqs:
                seq_dir = seq_run_dir(run_root, dataset, split, seq)
                data_dir = seq_dir / "predictions" / core_data_name(args, slug)
                out_json = seq_dir / "metrics" / f"{core_metric_name(args, slug)}.json"
                metrics = reusable_metrics(data_dir, out_json, dataset, protocol_mask)
                if metrics is None:
                    raise RuntimeError(
                        f"Metric worker did not create a reusable result: {out_json}"
                    )
                metrics["seq"] = seq
                rows.append(metrics)
            write_report(
                method,
                dataset,
                split,
                rows,
                seqs,
                args.reports_dir
                / f"{args.report_prefix}_{dataset}_{split}_{slug}.json",
                protocol_mask,
                method_gt_root_for_dataset(args, method, dataset),
            )
    print(
        f"[shared-eval] core metrics: reused={reused}, " f"computed={len(metric_jobs)}",
        flush=True,
    )


def ensure_selected_baseline_reports(
    args: argparse.Namespace,
    cases: list[tuple[str, str, list[str]]],
    run_root: Path,
    frontend_root: Path,
) -> None:
    baseline_jobs = []
    for dataset, split, seqs in selected_baseline_cases(args, cases):
        eval_root = run_root / dataset / split
        for baseline in selected_baseline_methods(args):
            reference_root = baseline_gt_root_for_dataset(args, baseline, dataset)
            for protocol, bbox_root in (
                ("detector", frontend_root),
                ("gt", reference_root),
            ):
                cached = ensure_baseline_report(
                    args,
                    baseline,
                    dataset,
                    split,
                    seqs,
                    eval_root,
                    bbox_root,
                    protocol,
                    cache_only=True,
                )
                if cached is None:
                    baseline_jobs.append(
                        (
                            baseline,
                            dataset,
                            split,
                            seqs,
                            eval_root,
                            bbox_root,
                            protocol,
                        )
                    )
    run_adaptive_stage("baselines", baseline_jobs, baseline_worker, args)


def finish_evaluation(
    args: argparse.Namespace,
    cases: list[tuple[str, str, list[str]]],
    run_root: Path,
    frontend_root: Path,
) -> None:
    evaluate_core_reports(args, cases, run_root)
    if not args.skip_baselines:
        ensure_selected_baseline_reports(args, cases, run_root, frontend_root)
    build_tables(args, cases)
    print_table_outputs(args)


def selected_baseline_methods(args: argparse.Namespace) -> tuple[str, ...]:
    values = getattr(args, "baseline_methods", None)
    return tuple(values) if values else ("hawor", "wilor")


def selected_baseline_cases(
    args: argparse.Namespace,
    cases: list[tuple[str, str, list[str]]],
) -> list[tuple[str, str, list[str]]]:
    raw = getattr(args, "baseline_cases", None)
    if not raw:
        return cases
    selected = set(parse_shared_detector_dataset_specs(raw))
    available = {(dataset, split) for dataset, split, _ in cases}
    missing = selected - available
    if missing:
        raise ValueError(
            f"--baseline-case selected cases outside this run: {sorted(missing)}; "
            f"available={sorted(available)}"
        )
    return [case for case in cases if (case[0], case[1]) in selected]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Ours/HaMeR/HaWoR/WiLoR with one shared HaWoR YOLO detector."
    )
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--num-seqs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--datasets", action="append")
    parser.add_argument(
        "--seq",
        dest="explicit_seqs",
        action="append",
        help=(
            "Explicit sequence id; may be repeated. This requires exactly one "
            "selected dataset/split and bypasses random sequence sampling."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--ours-inference-mode",
        choices=["regression", "diffusion"],
        default="regression",
        help=(
            "Ours reconstruction path. Regression preserves the historical "
            "shared-eval behavior; diffusion requires --diffusion-steps."
        ),
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        help="DDIM sampling steps used by --ours-inference-mode=diffusion.",
    )
    parser.add_argument(
        "--ours-vipe-c2w-root",
        type=Path,
        help=(
            "Optional seq_N/vipe.npz root. For regression Ours inference, "
            "inverse ViPE c2w replaces only the model camera-condition input; "
            "GT T_w2c_raw remains the evaluation target geometry."
        ),
    )
    parser.add_argument(
        "--ours-disable-kp2d",
        action="store_true",
        help=(
            "Disable Ours' kp2d condition during reconstruction inference. "
            "The shared detector boxes and all evaluation masks are unchanged."
        ),
    )
    parser.add_argument(
        "--ours-kp2d-source",
        choices=["package", "hamer", "hamer_native"],
        default="package",
        help=(
            "Source of Ours' 2D hand-keypoint condition. 'package' keeps the "
            "keypoints stored in the evaluation package; 'hamer' projects the "
            "21 camera-space joints from the cached HaMeR frontend using "
            "K_fullimg. 'hamer_native' decodes native crop predictions from the "
            "same cached frontend tokens into pixel cond_kp2d, retaining GT targets."
        ),
    )
    parser.add_argument(
        "--ours-kp2d-frame-stride",
        type=int,
        help="Keep Ours' kp2d only at frames 0, N, 2N, ... for a sparse-control eval.",
    )
    parser.add_argument(
        "--ours-disable-f-imgseq",
        action="store_true",
        help=(
            "Disable Ours' cached per-hand image-sequence features while "
            "retaining kp2d, detector bbox/CLIFF, and camera conditions."
        ),
    )
    parser.add_argument(
        "--ours-disable-scene",
        action="store_true",
        help="Disable Ours' RGB+XYZ scene tokens during reconstruction inference.",
    )
    parser.add_argument(
        "--gpu-ids",
        default="auto",
        help=(
            "Comma-separated physical GPU ids/UUIDs. 'auto' uses every device "
            "currently exposed by CUDA_VISIBLE_DEVICES (default: auto)."
        ),
    )
    parser.add_argument(
        "--max-gpu-workers",
        type=int,
        help=(
            "Cap concurrent per-GPU workers. Defaults to all resolved GPUs; use "
            "1 to retain serial GPU execution."
        ),
    )
    parser.add_argument("--ego-root", type=Path, default=DEFAULT_EGO_ROOT)
    parser.add_argument("--arctic-root", type=Path, default=DEFAULT_ARCTIC_ROOT)
    parser.add_argument(
        "--hot3d-root",
        type=Path,
        default=DEFAULT_SHARED_HOT3D_ROOT,
        help=(
            "HOT3D package root or its nested hot3d dataset directory. This is "
            "used for shared detector images and as the default GT/reference for "
            "all methods. Ours may override it with --hot3d-ours-gt-root."
        ),
    )
    parser.add_argument(
        "--hot3d-ours-gt-root",
        type=Path,
        default=None,
        help=(
            "Optional Ours-only HOT3D GT/reference root. Defaults to --hot3d-root. "
            "Either a package root or its nested hot3d dataset directory is accepted."
        ),
    )

    parser.add_argument(
        "--hot3d-hawor-gt-root",
        type=Path,
        default=None,
        help=(
            "Optional HaWoR-only HOT3D GT/reference root. Defaults to --hot3d-root. "
            "Use the v7 package to evaluate original HOT3D beta with corrected official "
            "left shapedirs; shared detector images/boxes remain unchanged."
        ),
    )
    parser.add_argument(
        "--hot3d-wilor-gt-root",
        type=Path,
        default=None,
        help=("Optional WiLoR-only HOT3D GT/reference root. Defaults to --hot3d-root."),
    )
    parser.add_argument("--egodex-root", type=Path, default=DEFAULT_EGODEX_ROOT)
    parser.add_argument(
        "--egodex-raw-root",
        type=Path,
        default=DEFAULT_EGODEX_VIDEO_ROOT,
        help="Raw EgoDex test root containing matching source HDF5 and MP4 files.",
    )
    parser.add_argument("--image-h5-root", type=Path, default=DEFAULT_IMAGE_H5_ROOT)
    parser.add_argument(
        "--rgb-overlay-root",
        type=Path,
        help=(
            "Optional sparse RGB repair root: <dataset>/<split>/seq_N/000094.png. "
            "All evaluation readers prefer these files over read-only source RGB. "
            f"Also accepts the {RGB_OVERLAY_ENV} environment variable."
        ),
    )
    parser.add_argument("--hot3d-filter", type=Path, default=DEFAULT_HOT3D_FILTER)
    parser.add_argument(
        "--skip-hot3d-filter",
        action="store_true",
        help=(
            "Sample HOT3D sequences from every seq_*.h5 in the selected split "
            "instead of the default inside95/all-valid-hands sequence list. "
            "--num-seqs still controls the sample size."
        ),
    )
    parser.add_argument("--hawor-root", type=Path, default=DEFAULT_HAWOR_ROOT)
    parser.add_argument("--wilor-root", type=Path, default=DEFAULT_WILOR_ROOT)
    parser.add_argument("--hamer-root", type=Path, default=DEFAULT_HAMER_ROOT)
    parser.add_argument(
        "--conda-envs-root",
        type=Path,
        default=SYSTEM_CONDA_ENVS_ROOT,
        help=(
            "Primary root containing the hawor/wilor environments. The default "
            "uses /root/miniconda3/envs and falls back to checkout-local .conda_envs."
        ),
    )
    parser.add_argument(
        "--hawor-python",
        type=Path,
        help="Exact Python executable for HaWoR/YOLO; overrides --conda-envs-root.",
    )
    parser.add_argument(
        "--wilor-python",
        type=Path,
        help="Exact Python executable for WiLoR; overrides --conda-envs-root.",
    )
    parser.add_argument(
        "--manotorch-site-packages",
        type=Path,
        default=DEFAULT_MANOTORCH_SITE_PACKAGES,
    )
    parser.add_argument("--detector-threshold", type=float, default=0.2)
    parser.add_argument("--wilor-batch-size", type=int, default=32)
    parser.add_argument("--hamer-batch-size", type=int, default=16)
    parser.add_argument(
        "--hamer-gt-rescale-factor",
        type=float,
        default=4.0 / 3.0,
        help=(
            "HaMeR crop expansion used only for the GT-bbox stream. Non-2.0 "
            "values use an isolated frontend cache and an auto-suffixed run tag."
        ),
    )
    parser.add_argument("--hawor-min-chunk-len", type=int, default=16)
    parser.add_argument("--mano-assets-root", default="assets/mano_v1_2")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Root for eval_out caches and reports; defaults to qb-ilm2 outputs storage.",
    )
    parser.add_argument("--run-tag")
    parser.add_argument("--report-prefix")
    parser.add_argument("--force-frontend", action="store_true")
    parser.add_argument(
        "--force-predictions",
        action="store_true",
        help="Recompute Ours predictions and oracle-infill artifacts even when current outputs exist.",
    )
    parser.add_argument(
        "--force-metrics",
        action="store_true",
        help="Recompute per-sequence core metrics instead of resuming current JSON outputs.",
    )
    parser.add_argument("--force-baselines", action="store_true")
    parser.add_argument(
        "--baseline-method",
        dest="baseline_methods",
        action="append",
        choices=["hawor", "wilor"],
        help="Limit baseline inference to this method; may be repeated.",
    )
    parser.add_argument(
        "--baseline-case",
        dest="baseline_cases",
        action="append",
        help=(
            "Limit baseline inference to dataset:split while retaining the sequence sample "
            "selected by the full run; may be repeated."
        ),
    )
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Resume HaWoR/WiLoR reports and tables from existing shared-detector outputs.",
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Skip sample/frontend/prediction preparation and evaluate existing core artifacts.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.rgb_overlay_root = configure_rgb_overlay(args.rgb_overlay_root)
    if args.rgb_overlay_root is not None:
        print(f"[rgb-overlay] prefer repairs in {args.rgb_overlay_root}", flush=True)
    args.ckpt = args.ckpt.expanduser().resolve()
    if not args.ckpt.is_file():
        raise FileNotFoundError(args.ckpt)
    if args.ours_vipe_c2w_root is not None:
        args.ours_vipe_c2w_root = args.ours_vipe_c2w_root.expanduser().resolve()
        if not args.ours_vipe_c2w_root.is_dir():
            raise NotADirectoryError(args.ours_vipe_c2w_root)
        if args.ours_inference_mode != "regression":
            raise ValueError("--ours-vipe-c2w-root currently requires regression inference")
    inference_tag = ours_inference_tag(args)
    if args.ours_inference_mode == "regression" and args.diffusion_steps is not None:
        raise ValueError(
            "--diffusion-steps is only valid with --ours-inference-mode=diffusion"
        )
    if args.ours_disable_kp2d and args.ours_kp2d_source != "package":
        raise ValueError(
            "--ours-disable-kp2d cannot be combined with --ours-kp2d-source=hamer"
        )
    if args.ours_kp2d_frame_stride is not None and args.ours_kp2d_frame_stride <= 0:
        raise ValueError("--ours-kp2d-frame-stride must be positive")
    args.resolved_gpu_ids = resolve_gpu_ids(
        args.device,
        args.gpu_ids,
        args.max_gpu_workers,
    )
    if (
        not math.isfinite(args.hamer_gt_rescale_factor)
        or args.hamer_gt_rescale_factor <= 0
    ):
        raise ValueError("--hamer-gt-rescale-factor must be finite and positive")
    args.hot3d_root = normalize_hot3d_package_root(args.hot3d_root)
    args.hot3d_ours_gt_root = (
        args.hot3d_root
        if args.hot3d_ours_gt_root is None
        else normalize_hot3d_package_root(args.hot3d_ours_gt_root)
    )
    for baseline in ("hawor", "wilor"):
        option = getattr(args, f"hot3d_{baseline}_gt_root")
        root = (
            args.hot3d_root if option is None else normalize_hot3d_package_root(option)
        )
        setattr(args, f"hot3d_{baseline}_gt_root", root)
    selected_dataset_specs = parse_shared_detector_dataset_specs(args.datasets)
    args.method_specific_hot3d_gt = any(
        dataset == "hot3d" for dataset, _ in selected_dataset_specs
    ) and (
        ours_gt_root_for_dataset(args, "hot3d") != args.hot3d_root
        or any(
            baseline_gt_root_for_dataset(args, baseline, "hot3d") != args.hot3d_root
            for baseline in ("hawor", "wilor")
        )
    )
    generated_run_tag = (
        default_run_tag(args.ckpt, args.seed, args.num_seqs) + "__shared_detector"
    )
    if not math.isclose(args.hamer_gt_rescale_factor, 2.0):
        generated_run_tag += "__hamer_gt_rescale_" + rescale_tag(
            args.hamer_gt_rescale_factor
        )
    if args.method_specific_hot3d_gt:
        native_gt_tags = [
            f"{family}_{sanitize_name(root.name)}"
            for family, root in (
                ("ours", ours_gt_root_for_dataset(args, "hot3d")),
                ("hawor", baseline_gt_root_for_dataset(args, "hawor", "hot3d")),
                ("wilor", baseline_gt_root_for_dataset(args, "wilor", "hot3d")),
            )
            if root != args.hot3d_root
        ]
        generated_run_tag += "__hot3d_method_gt_" + "_".join(native_gt_tags)
    if args.skip_hot3d_filter:
        generated_run_tag += "__hot3d_unfiltered"
    if args.ours_kp2d_source != "package":
        generated_run_tag += f"__ours_kp2d_{args.ours_kp2d_source}"
    if args.ours_kp2d_frame_stride is not None:
        generated_run_tag += f"__ours_kp2d_stride{args.ours_kp2d_frame_stride}"
    if args.run_tag is None:
        args.run_tag = generated_run_tag
    allow_legacy_checkpoint_cache = args.run_tag == generated_run_tag
    default_report_prefix = args.run_tag
    if inference_tag != "regression":
        default_report_prefix += f"__{inference_tag}"
    args.report_prefix = bounded_report_prefix(
        args.report_prefix or default_report_prefix
    )
    args.output_root = args.output_root.expanduser().resolve()
    args.ego_root = args.ego_root.expanduser().resolve()
    args.arctic_root = args.arctic_root.expanduser().resolve()
    args.egodex_root = args.egodex_root.expanduser().resolve()
    args.egodex_raw_root = args.egodex_raw_root.expanduser().resolve()
    args.image_h5_root = args.image_h5_root.expanduser().resolve()
    args.hawor_root = args.hawor_root.expanduser().resolve()
    args.wilor_root = args.wilor_root.expanduser().resolve()
    args.hamer_root = args.hamer_root.expanduser().resolve()
    args.conda_envs_root = args.conda_envs_root.expanduser().resolve()
    for baseline in ("hawor", "wilor"):
        python_override = getattr(args, f"{baseline}_python")
        if python_override is not None:
            setattr(
                args,
                f"{baseline}_python",
                python_override.expanduser().resolve(),
            )
    args.manotorch_site_packages = args.manotorch_site_packages.expanduser().resolve()
    eval_out_root = args.output_root / "eval_out"
    args.reports_dir = args.output_root / "reports"
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.table_json = (
        args.reports_dir / f"{args.report_prefix}_shared_detector_tables.json"
    )
    args.table_md = args.reports_dir / f"{args.report_prefix}_shared_detector_tables.md"
    args.table_html = (
        args.reports_dir / f"{args.report_prefix}_shared_detector_tables.html"
    )
    cases = sample_cases(
        args.ego_root,
        args.seed,
        args.num_seqs,
        args.hot3d_filter,
        selected_dataset_specs,
        hot3d_root=args.hot3d_root,
        arctic_root=args.arctic_root,
        egodex_root=args.egodex_root,
        skip_hot3d_filter=args.skip_hot3d_filter,
    )
    if args.explicit_seqs:
        if len(selected_dataset_specs) != 1:
            raise ValueError("--seq requires exactly one selected dataset/split")
        dataset, split = selected_dataset_specs[0]
        seqs = []
        for value in args.explicit_seqs:
            seq = str(value).removeprefix("seq_")
            if seq not in seqs:
                seqs.append(seq)
        packages_root = package_root_for_dataset(args, dataset)
        missing = [
            seq
            for seq in seqs
            if not (packages_root / dataset / split / f"seq_{seq}.h5").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing explicit {dataset}/{split} sequences: {missing}"
            )
        cases = [(dataset, split, seqs)]
    run_root = eval_out_root / "shared_detector_runs" / args.run_tag
    frontend_root = eval_out_root / "shared_detector_frontend" / FRONTEND_VERSION
    args.frontend_root = frontend_root
    detector_weights = args.hawor_root / "weights/external/detector.pt"
    hamer_checkpoint = args.hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
    validate_external_dependencies(args)

    print(f"[shared-eval] run_tag={args.run_tag}", flush=True)
    print(f"[shared-eval] Ours inference={inference_tag}", flush=True)
    if args.resolved_gpu_ids:
        print(
            "[shared-eval] adaptive GPUs=" + ",".join(args.resolved_gpu_ids),
            flush=True,
        )
    else:
        print(f"[shared-eval] adaptive device={args.device} (serial)", flush=True)
    print(
        f"[shared-eval] HaMeR GT rescale={args.hamer_gt_rescale_factor:g}",
        flush=True,
    )
    args.expected_gt_geometry_schemas = {}
    args.expected_gt_reference_roots = {}
    if any(dataset == "hot3d" for dataset, _, _ in cases):
        for dataset, split, seqs in cases:
            if dataset != "hot3d":
                continue
            family_roots = {
                "core": args.hot3d_root,
                "ours": ours_gt_root_for_dataset(args, dataset),
                "hawor": baseline_gt_root_for_dataset(args, "hawor", dataset),
                "wilor": baseline_gt_root_for_dataset(args, "wilor", dataset),
            }
            for family, reference_root in family_roots.items():
                missing = [
                    seq
                    for seq in seqs
                    if not (
                        reference_root / dataset / split / f"seq_{seq}.h5"
                    ).is_file()
                ]
                if missing:
                    raise FileNotFoundError(
                        f"Missing HOT3D {family} GT sequences under "
                        f"{reference_root}: {missing}"
                    )
                hot3d_sample = load_eval_sample(
                    reference_root / dataset / split / f"seq_{seqs[0]}.h5"
                )
                geometry_schema = gt_geometry_schema(hot3d_sample, dataset)
                key = f"{dataset}:{split}:{family}"
                args.expected_gt_geometry_schemas[key] = geometry_schema
                args.expected_gt_reference_roots[key] = canonical_path(reference_root)
                print(
                    f"[shared-eval] HOT3D {split} {family} GT root={reference_root}",
                    flush=True,
                )
                print(
                    f"[shared-eval] HOT3D {split} {family} GT geometry={geometry_schema}",
                    flush=True,
                )
    for dataset, split, seqs in cases:
        print(f"[shared-eval] {dataset}/{split}: {','.join(seqs)}", flush=True)

    if args.baselines_only:
        if args.metrics_only:
            raise ValueError(
                "--baselines-only and --metrics-only cannot be used together"
            )
        if args.skip_baselines:
            raise ValueError(
                "--baselines-only and --skip-baselines cannot be used together"
            )
        ensure_selected_baseline_reports(args, cases, run_root, frontend_root)
        if not args.dry_run:
            build_tables(args, cases)
            print_table_outputs(args)
        return

    if args.metrics_only:
        print(
            "[shared-eval] metrics-only: reusing existing prediction artifacts",
            flush=True,
        )
        finish_evaluation(args, cases, run_root, frontend_root)
        return

    # Materialize the checkpoint-independent GT/reference packages used by Ours.
    for packages_root in {
        ours_gt_root_for_dataset(args, dataset) for dataset, _, _ in cases
    }:
        selected = [
            (d, s, q)
            for d, s, seqs in cases
            for q in seqs
            if ours_gt_root_for_dataset(args, d) == packages_root
            and not materialized_sample_current(
                materialized_sample(eval_out_root, d, s, args.run_tag, q),
                packages_root / d / s / f"seq_{q}.h5",
            )
        ]
        if not selected:
            print(f"[materialize] reuse all samples under {packages_root}", flush=True)
            continue
        cmd = [
            *materialize_command_prefix(),
            "--ckpt-path",
            str(args.ckpt),
            "--packages-root",
            str(packages_root),
            "--out-root",
            str(eval_out_root),
            "--run-name",
            args.run_tag,
        ]
        if packages_root == args.egodex_root:
            cmd.extend(["--egodex-raw-root", str(args.egodex_raw_root)])
        for dataset, split, seq in selected:
            cmd.extend(["--case", f"{dataset}:{split}:{seq}"])
        run(cmd, args.dry_run)
    if args.dry_run:
        print(
            "[shared-eval] dry-run stops after printing materialization commands",
            flush=True,
        )
        return

    # Shared detector: cache checks stay in the parent; misses are spread over GPUs.
    detector_sha256 = sha256_file(detector_weights)
    detector_jobs: list[tuple[str, Path, Path, Path, Path, Path | None]] = []
    for dataset, split, seqs in cases:
        for seq in seqs:
            source_h5 = (
                image_h5_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            detector_dir = frontend_root / dataset / split / f"seq_{seq}"
            frame_cache_dir = egodex_frame_cache_root(args, dataset, split)
            seq_frame_cache_dir = (
                frame_cache_dir / f"seq_{seq}" if frame_cache_dir is not None else None
            )
            image_root = image_root_for_dataset(args, dataset)
            reference_dirs = (
                DEFAULT_GLOBAL_DETECTOR_REFERENCE / FRONTEND_VERSION / dataset / split / f"seq_{seq}",
                DEFAULT_OUTPUT_ROOT / "eval_out/shared_detector_frontend" / FRONTEND_VERSION
                / dataset / split / f"seq_{seq}",
            )
            if not args.force_frontend and any(
                reuse_reference_detector_cache(
                    source_h5, detector_dir, reference_dir, detector_weights,
                    image_root=image_root, frame_cache_dir=seq_frame_cache_dir,
                    threshold=args.detector_threshold, detector_sha256=detector_sha256,
                )
                for reference_dir in reference_dirs
            ):
                print(f"[shared-detector] verified historical inputs {detector_dir}", flush=True)
                continue
            if shared_detector_cache_current(
                source_h5,
                detector_dir,
                detector_weights,
                image_root=image_root,
                frame_cache_dir=seq_frame_cache_dir,
                threshold=args.detector_threshold,
                force=args.force_frontend,
                detector_sha256=detector_sha256,
            ):
                print(f"[shared-detector] reuse {detector_dir}", flush=True)
                continue
            detector_jobs.append(
                (
                    dataset,
                    source_h5,
                    detector_dir,
                    detector_weights,
                    image_root,
                    seq_frame_cache_dir,
                )
            )
    run_adaptive_stage("shared-detector", detector_jobs, detector_worker, args)

    # HaMeR predictions and token_out features share the exact same crop pass.
    hamer_jobs: list[tuple[str, str, str, str, Path, Path, Path, float, str | None]] = (
        []
    )
    for dataset, split, seqs in cases:
        for seq in seqs:
            source_h5 = (
                image_h5_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            reference_h5 = (
                package_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            ours_reference_h5 = (
                ours_gt_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            detector_dir = frontend_root / dataset / split / f"seq_{seq}"
            stream_specs = [
                ("detector", detector_dir / "bbox_overlay.h5"),
                ("gt", reference_h5),
            ]
            if ours_reference_h5 != reference_h5:
                stream_specs.append(("ours_gt", ours_reference_h5))
            for stream, bbox_path in stream_specs:
                rescale_factor = (
                    2.0 if stream == "detector" else args.hamer_gt_rescale_factor
                )
                out = hamer_stream_cache_path(
                    detector_dir,
                    stream,
                    args.hamer_gt_rescale_factor,
                )
                bbox_policy_version = (
                    EGODEX_BBOX_POLICY_VERSION
                    if dataset == "egodex" and stream == "gt"
                    else None
                )
                if frontend_current(
                    out,
                    bbox_path,
                    hamer_checkpoint,
                    args.force_frontend,
                    rescale_factor,
                    bbox_policy_version,
                    sequence_overlay_signature(dataset, split, seq),
                ):
                    continue
                hamer_jobs.append(
                    (
                        dataset,
                        split,
                        seq,
                        stream,
                        source_h5,
                        bbox_path,
                        out,
                        rescale_factor,
                        bbox_policy_version,
                    )
                )

    if hamer_jobs:
        run_adaptive_stage("shared-hamer", hamer_jobs, hamer_worker, args)
    else:
        print("[shared-hamer] reuse all cached streams", flush=True)

    for dataset, split, seqs in cases:
        for seq in seqs:
            detector_dir = frontend_root / dataset / split / f"seq_{seq}"
            reference_h5 = (
                package_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            ours_reference_h5 = (
                ours_gt_root_for_dataset(args, dataset)
                / dataset
                / split
                / f"seq_{seq}.h5"
            )
            ours_gt_stream = "ours_gt" if ours_reference_h5 != reference_h5 else "gt"
            prepare_samples(
                materialized_sample(eval_out_root, dataset, split, args.run_tag, seq),
                detector_dir / "bbox_overlay.h5",
                detector_dir / "hamer_detector.pt",
                hamer_stream_cache_path(
                    detector_dir,
                    ours_gt_stream,
                    args.hamer_gt_rescale_factor,
                ),
                seq_run_dir(run_root, dataset, split, seq) / "inputs",
                hamer_base_h5=reference_h5,
                hamer_gt_frontend=hamer_stream_cache_path(
                    detector_dir,
                    "gt",
                    args.hamer_gt_rescale_factor,
                ),
                ours_kp2d_source=args.ours_kp2d_source,
                force=args.force_frontend,
            )

    # Ours: each GPU loads the checkpoint once and consumes prediction jobs.
    from script.eval_metrics.diffusion_steps import (
        prediction_current as diffusion_prediction_current,
    )
    from script.eval_metrics.direct_regression import (
        prediction_current as regression_prediction_current,
    )

    prediction_jobs: list[tuple[Path, Path]] = []
    for dataset, split, seqs in cases:
        for seq in seqs:
            seq_dir = seq_run_dir(run_root, dataset, split, seq)
            for stream in ("detector", "gt"):
                data_dir = seq_dir / "inputs" / stream
                out_dir = (
                    seq_dir
                    / "predictions"
                    / core_data_name(
                        args,
                        "ours_detector" if stream == "detector" else "ours_gtbox",
                    )
                )
                if args.ours_inference_mode == "diffusion":
                    current = diffusion_prediction_current(
                        data_dir,
                        out_dir,
                        args.ckpt,
                        mode="reconstruction",
                        steps=args.diffusion_steps,
                        seed=args.seed,
                        force=args.force_predictions,
                    )
                else:
                    current = regression_prediction_current(
                        data_dir,
                        out_dir,
                        args.ckpt,
                        force=args.force_predictions,
                        allow_legacy_checkpoint=allow_legacy_checkpoint_cache,
                    )
                if not current:
                    prediction_jobs.append((data_dir, out_dir))

    if prediction_jobs:
        run_adaptive_stage(inference_tag, prediction_jobs, ours_worker, args)
    else:
        print(
            f"[{inference_tag}] reuse all cached Ours predictions",
            flush=True,
        )

    oracle_jobs: list[tuple[Path, Path, Path, Path]] = []
    for dataset, split, seqs in cases:
        for seq in seqs:
            seq_dir = seq_run_dir(run_root, dataset, split, seq)
            detector_data_dir = (
                seq_dir / "predictions" / core_data_name(args, "ours_detector")
            )
            gt_sample_path = seq_dir / "inputs/gt/sample.pt"
            out_all = (
                seq_dir / "predictions" / core_data_name(args, "ours_infill_oraclebbox")
            )
            out_missed = (
                seq_dir
                / "predictions"
                / core_data_name(args, "ours_infill_oraclebbox_missedonly")
            )
            sources = (
                detector_data_dir / "sample.pt",
                detector_data_dir / "predict_output.pt",
                gt_sample_path,
            )
            outputs = (
                out_all / "sample.pt",
                out_all / "predict_output.pt",
                out_missed / "sample.pt",
                out_missed / "predict_output.pt",
            )
            if files_current(outputs, sources, args.force_predictions):
                print(f"[oracle-infill] reuse {out_all.parent}", flush=True)
                continue
            oracle_jobs.append((detector_data_dir, gt_sample_path, out_all, out_missed))
    run_adaptive_stage("oracle-infill", oracle_jobs, oracle_worker, args)

    finish_evaluation(args, cases, run_root, frontend_root)


if __name__ == "__main__":
    main()
