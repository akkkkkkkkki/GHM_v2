from __future__ import annotations

import argparse
import os
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_EGO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego"
)
DEFAULT_HOT3D_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/"
    "mano_hand_transl_v5_hamer_v4"
)
DEFAULT_EGODEX_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v5"
)
DEFAULT_EGODEX_VIDEO_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/egodex/test"
)
DEFAULT_HOT3D_FILTER = (
    ROOT_DIR
    / "reports"
    / "hot3d_visible_sequences"
    / "inside95_all_valid_hands_all_frames.txt"
)
DEFAULT_BASELINE_PREFIX = "image_baselines_full6_hot3dv4_rand12_seed20260626"
DEFAULT_IMAGE_H5_ROOT = Path(
    "/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/ego_img"
)
DEFAULT_BASELINE_BBOX_H5_ROOT = DEFAULT_HOT3D_ROOT
DEFAULT_CONDA_ENVS_ROOT = Path("/root/miniconda3/envs")
DEFAULT_MANOTORCH_SITE_PACKAGES = (
    DEFAULT_CONDA_ENVS_ROOT / "genmo/lib/python3.10/site-packages"
)
DEFAULT_DATASETS = (
    ("taco", "test"),
    ("oakink2clip", "val"),
    ("arctic", "test"),
    ("h2o", "test"),
    ("hot3d", "test"),
    ("hot3d", "train"),
    ("egodex", "test"),
)
DEFAULT_DATASET_SPLITS: dict[str, str] = {}
for _dataset, _split in DEFAULT_DATASETS:
    DEFAULT_DATASET_SPLITS.setdefault(_dataset, _split)
VALID_SPLITS = {"train", "val", "test"}
REQUIRED_CAM_METRIC_KEYS = {
    "cam_rte_percent",
    "cam_accel_error_mps2",
    "pa_joint_auc_0_50",
}


def sanitize_name(value: str) -> str:
    value = value.rsplit(".", 1)[0]
    value = re.sub(r"[^0-9A-Za-z_.-]+", "_", value).strip("_")
    return value or "run"


def infer_run_name_from_ckpt(path: Path) -> str:
    parts = path.parts
    if "runs" in parts:
        index = parts.index("runs")
        if index + 1 < len(parts):
            return parts[index + 1]
    ckpt_dir = path.parent
    if ckpt_dir.name == "checkpoints":
        return ckpt_dir.parent.name
    return ckpt_dir.name


def infer_ckpt_label(path: Path) -> str:
    match = re.search(r"epoch=?([0-9]+)", str(path))
    if match:
        return f"epoch{match.group(1)}"
    return sanitize_name(path.name)


def default_run_tag(ckpt_path: Path, seed: int, num_seqs: int) -> str:
    run = sanitize_name(infer_run_name_from_ckpt(ckpt_path))
    ckpt = sanitize_name(infer_ckpt_label(ckpt_path))
    return f"{run}__{ckpt}_ego_rand{num_seqs}_seed{seed}"


def resolve_baseline_bbox_h5_root(
    configured_root: Path | None,
    hot3d_root: Path,
) -> Path:
    """Keep image-baseline reference boxes on the same HOT3D protocol."""
    if configured_root is None:
        return hot3d_root
    return configured_root.expanduser().resolve()


def load_hot3d_filtered_seqs(filter_path: Path, split: str) -> list[int]:
    if not filter_path.is_file():
        raise FileNotFoundError(
            f"HOT3D filtered sequence list not found: {filter_path}. "
            "Run script/filter_hot3d_visible_sequences.py first."
        )

    seqs: list[int] = []
    for line_no, raw_line in enumerate(
        filter_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(
                f"Expected tab-separated HOT3D filter line at {filter_path}:{line_no}, got {raw_line!r}"
            )
        row_split = parts[1].strip()
        seq = parts[2].strip()
        if row_split != split:
            continue
        if not seq.isdigit():
            raise ValueError(
                f"Invalid HOT3D dataset seq id at {filter_path}:{line_no}: {seq!r}"
            )
        seqs.append(int(seq))

    seqs = sorted(set(seqs))
    if not seqs:
        raise ValueError(
            f"No HOT3D {split} seq ids found in filtered list: {filter_path}"
        )
    return seqs


def candidate_seqs_for_dataset(
    ego_root: Path,
    dataset: str,
    split: str,
    hot3d_filter: Path,
    skip_hot3d_filter: bool = False,
) -> list[int]:
    dataset_root = ego_root / dataset / split
    if dataset == "hot3d" and not skip_hot3d_filter:
        seqs = load_hot3d_filtered_seqs(hot3d_filter, split)
        missing = [
            seq for seq in seqs if not (dataset_root / f"seq_{seq}.h5").is_file()
        ]
        if missing:
            print(
                f"[eval] warning: ignoring {len(missing)} HOT3D {split} filtered seqs missing "
                f"under {dataset_root}; first missing seqs: {missing[:10]}",
                file=sys.stderr,
            )
        available = [seq for seq in seqs if seq not in set(missing)]
        if not available:
            raise FileNotFoundError(
                f"No filtered HOT3D {split} seq H5 files under {dataset_root}"
            )
        return available

    seq_paths = sorted(dataset_root.glob("seq_*.h5"))
    if not seq_paths:
        raise FileNotFoundError(f"No seq_*.h5 under {dataset_root}")
    return sorted(int(path.stem.removeprefix("seq_")) for path in seq_paths)


def parse_dataset_specs(raw_specs: list[str] | None) -> list[tuple[str, str]]:
    if not raw_specs:
        return list(DEFAULT_DATASETS)

    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_specs:
        for token in raw.replace(",", " ").split():
            spec = token.strip()
            if not spec:
                continue
            if ":" in spec:
                dataset, split = spec.split(":", 1)
            elif "/" in spec:
                dataset, split = spec.split("/", 1)
            else:
                dataset = spec
                if dataset not in DEFAULT_DATASET_SPLITS:
                    raise ValueError(
                        f"Dataset {dataset!r} needs an explicit split, e.g. {dataset}:test. "
                        f"Known defaults: {DEFAULT_DATASET_SPLITS}"
                    )
                split = DEFAULT_DATASET_SPLITS[dataset]
            dataset = dataset.strip()
            split = split.strip()
            if not dataset or split not in VALID_SPLITS:
                raise ValueError(
                    f"Expected dataset[:split] with split in {sorted(VALID_SPLITS)}, got {spec!r}"
                )
            key = (dataset, split)
            if key not in seen:
                selected.append(key)
                seen.add(key)
    if not selected:
        raise ValueError("--datasets selected no datasets")
    return selected


def sample_cases(
    ego_root: Path,
    seed: int,
    num_seqs: int,
    hot3d_filter: Path,
    datasets: list[tuple[str, str]],
    hot3d_root: Path | None = None,
    arctic_root: Path | None = None,
    egodex_root: Path | None = None,
    skip_hot3d_filter: bool = False,
) -> list[tuple[str, str, list[str]]]:
    rng = random.Random(seed)
    cases = []
    for dataset, split in datasets:
        if dataset == "arctic" and arctic_root is not None:
            packages_root = arctic_root
        elif dataset == "hot3d" and hot3d_root is not None:
            packages_root = hot3d_root
        elif dataset == "egodex" and egodex_root is not None:
            packages_root = egodex_root
        else:
            packages_root = ego_root
        seqs = candidate_seqs_for_dataset(
            packages_root,
            dataset,
            split,
            hot3d_filter,
            skip_hot3d_filter=skip_hot3d_filter,
        )
        picked = sorted(rng.sample(seqs, min(num_seqs, len(seqs))))
        cases.append((dataset, split, [str(seq) for seq in picked]))
    return cases


def run_command(cmd: list[str], *, dry_run: bool) -> None:
    quoted = " ".join(subprocess.list2cmdline([part]) for part in cmd)
    print(f"[cmd] {quoted}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def image_baseline_command(
    *,
    baseline: str,
    dataset: str,
    split: str,
    eval_root: Path,
    out_json: Path,
    device: str,
    h5_root: Path,
    image_root: Path,
    bbox_h5_root: Path,
    conda_envs_root: Path,
    manotorch_site_packages: Path,
    wilor_batch_size: int,
    fps: float | None,
    eval_world: bool,
    reuse_existing: bool,
) -> list[str]:
    if baseline not in {"hawor", "wilor"}:
        raise ValueError(f"Unsupported image baseline: {baseline}")
    python_bin = conda_envs_root / baseline / "bin/python"
    project_name = "HaWoR" if baseline == "hawor" else "WiLoR"
    cache_root = (
        Path("/inspire/hdd/project/robot-dna/ky26130") / project_name / ".cache"
    )
    path_value = f"{conda_envs_root / baseline / 'bin'}:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
    command = [
        "env",
        "-i",
        f"HOME={os.environ.get('HOME', '/root')}",
        f"USER={os.environ.get('USER', 'root')}",
        f"LANG={os.environ.get('LANG', 'C.UTF-8')}",
        f"PATH={path_value}",
        "PYTHONNOUSERSITE=1",
        "MPLCONFIGDIR=/tmp/matplotlib",
        f"HF_HOME={cache_root / 'huggingface'}",
        f"YOLO_CONFIG_DIR={cache_root / 'ultralytics'}",
        "PYGLET_HEADLESS=true",
    ]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        command.append(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
    command.extend(
        [
            str(python_bin),
            "script/eval_image_baseline_existing_samples.py",
            "--baseline",
            baseline,
            "--eval-root",
            str(eval_root),
            "--h5-root",
            str(h5_root),
            "--image-root",
            str(image_root),
            "--dataset",
            dataset,
            "--split",
            split,
            "--hand",
            "both",
            "--device",
            device,
            "--out-json",
            str(out_json),
        ]
    )
    if dataset == "hot3d":
        command.extend(["--bbox-h5-root", str(bbox_h5_root)])
    if baseline == "wilor":
        command.extend(
            [
                "--batch-size",
                str(wilor_batch_size),
                "--rescale-factor",
                "2.0",
                "--camera-mode",
                "true-k",
                "--manotorch-site-packages",
                str(manotorch_site_packages),
            ]
        )
    if fps is not None:
        command.extend(["--fps", str(fps)])
    if eval_world:
        command.append("--eval-world")
    if reuse_existing:
        command.append("--reuse-existing")
    return command


def data_dir(dataset: str, split: str, run_tag: str, seq: str) -> Path:
    return (
        ROOT_DIR
        / "eval_out"
        / dataset
        / split
        / run_tag
        / f"seq_{seq}"
        / ".work"
        / "reconstruction"
    )


def report_path(prefix: str, dataset: str, split: str, kind: str) -> Path:
    return ROOT_DIR / "reports" / f"{prefix}_{dataset}_{split}_{kind}.json"


def load_json(path: Path) -> dict:
    import json

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def report_seqs(path: Path) -> list[str]:
    payload = load_json(path)
    seqs = payload.get("seqs")
    if not isinstance(seqs, list):
        return []
    return [str(seq).removeprefix("seq_") for seq in seqs]


def core_reports_ready(
    *,
    reports_dir: Path,
    report_prefix: str,
    run_tag: str,
    cases: list[tuple[str, str, list[str]]],
    include_hamer: bool,
    eval_out_dir: Path = ROOT_DIR / "eval_out",
    hot3d_root: Path | None = None,
) -> tuple[bool, str | None]:
    kinds = ("ours", "hamer") if include_hamer else ("ours",)
    for dataset, split, expected_seqs in cases:
        expected = [str(seq).removeprefix("seq_") for seq in expected_seqs]
        eval_root = eval_out_dir / dataset / split / run_tag
        missing_seq_dirs = [
            seq for seq in expected if not (eval_root / f"seq_{seq}").is_dir()
        ]
        if missing_seq_dirs:
            return False, f"missing eval dirs for {dataset}/{split}: {missing_seq_dirs}"
        if dataset == "arctic" and arctic_root is not None:
            packages_root = arctic_root
        elif dataset == "hot3d" and hot3d_root is not None:
            for seq in expected:
                manifest_path = eval_root / f"seq_{seq}" / "manifest.json"
                if not manifest_path.is_file():
                    return False, f"missing HOT3D manifest: {manifest_path}"
                manifest = load_json(manifest_path)
                actual_h5 = manifest.get("h5_path")
                expected_h5 = (hot3d_root / dataset / split / f"seq_{seq}.h5").resolve()
                if (
                    not isinstance(actual_h5, str)
                    or Path(actual_h5).expanduser().resolve() != expected_h5
                ):
                    return (
                        False,
                        f"HOT3D source mismatch in {manifest_path}: "
                        f"expected={expected_h5}, found={actual_h5}",
                    )
        for kind in kinds:
            path = reports_dir / f"{report_prefix}_{dataset}_{split}_{kind}.json"
            if not path.is_file():
                return False, f"missing {kind} report: {path}"
            payload = load_json(path)
            seqs = [str(seq).removeprefix("seq_") for seq in payload.get("seqs", [])]
            if seqs != expected:
                return (
                    False,
                    f"seq mismatch in {path}: expected={expected}, found={seqs}",
                )
            metric_keys = set(payload.get("metric_keys", []))
            if not REQUIRED_CAM_METRIC_KEYS.issubset(metric_keys):
                missing = sorted(REQUIRED_CAM_METRIC_KEYS - metric_keys)
                return False, f"stale metric schema in {path}; missing={missing}"
            if dataset == "egodex":
                per_seq = payload.get("per_seq", [])
                if not per_seq or any(
                    not isinstance(row, dict)
                    or row.get("gt_supervision") != "joints_3d_c"
                    for row in per_seq
                ):
                    return False, f"stale EgoDex GT supervision in {path}"
    return True, None


def baseline_paths_for_dataset(
    reports_dir: Path, baseline_prefix: str, dataset: str, split: str
) -> tuple[Path, Path]:
    return (
        reports_dir / f"{baseline_prefix}_{dataset}_{split}_hawor_image_baseline.json",
        reports_dir / f"{baseline_prefix}_{dataset}_{split}_wilor_image_baseline.json",
    )


def baseline_table_ready(
    *,
    reports_dir: Path,
    report_prefix: str,
    baseline_prefix: str,
    cases: list[tuple[str, str, list[str]]],
    require_ours_json: bool,
    include_hamer: bool = False,
    hot3d_bbox_h5_root: Path | None = None,
) -> tuple[bool, str | None]:
    for dataset, split, expected_seqs in cases:
        expected = [str(seq).removeprefix("seq_") for seq in expected_seqs]
        ours_json = reports_dir / f"{report_prefix}_{dataset}_{split}_ours.json"
        if require_ours_json:
            if not ours_json.is_file():
                return False, f"missing Ours report: {ours_json}"
            ours_seqs = report_seqs(ours_json)
            if not ours_seqs:
                return False, f"missing seq metadata in Ours report: {ours_json}"
            if ours_seqs != expected:
                return (
                    False,
                    f"seq mismatch for {dataset}/{split}: current={expected}, ours={ours_seqs} ({ours_json})",
                )
        if include_hamer and require_ours_json:
            hamer_json = reports_dir / f"{report_prefix}_{dataset}_{split}_hamer.json"
            if not hamer_json.is_file():
                return False, f"missing HaMeR report: {hamer_json}"
            hamer_seqs = report_seqs(hamer_json)
            if not hamer_seqs:
                return False, f"missing seq metadata in HaMeR report: {hamer_json}"
            if hamer_seqs != expected:
                return (
                    False,
                    f"seq mismatch for {dataset}/{split}: current={expected}, hamer={hamer_seqs} ({hamer_json})",
                )

        hawor_json, wilor_json = baseline_paths_for_dataset(
            reports_dir, baseline_prefix, dataset, split
        )
        for path in (hawor_json, wilor_json):
            if not path.is_file():
                return False, f"missing baseline report: {path}"
            if dataset == "hot3d" and hot3d_bbox_h5_root is not None:
                payload = load_json(path)
                bbox_root = payload.get("bbox_h5_root")
                expected_bbox_root = hot3d_bbox_h5_root.expanduser().resolve()
                if (
                    not isinstance(bbox_root, str)
                    or Path(bbox_root).expanduser().resolve() != expected_bbox_root
                ):
                    return (
                        False,
                        f"HOT3D baseline bbox-root mismatch in {path}: "
                        f"expected={expected_bbox_root}, found={bbox_root}",
                    )
            seqs = report_seqs(path)
            if not seqs:
                return False, f"missing seq metadata in baseline report: {path}"
            if seqs != expected:
                missing = [seq for seq in expected if seq not in set(seqs)]
                if missing:
                    return (
                        False,
                        f"seq mismatch for {dataset}/{split}: current={expected}, baseline={seqs}, "
                        f"missing={missing} ({path})",
                    )
                print(
                    f"[eval] baseline report is a seq superset for {dataset}/{split}; "
                    f"table will select the current {len(expected)} seqs from {path}",
                    flush=True,
                )
    return True, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-command ego direct-regression eval and HaMeR tokenout comparison.",
    )
    parser.add_argument(
        "--ckpt", "--ckpt-path", dest="ckpt_path", type=Path, required=True
    )
    parser.add_argument("--name", "--run-tag", dest="run_tag", default=None)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--num-seqs", type=int, default=4)
    parser.add_argument("--ego-root", type=Path, default=DEFAULT_EGO_ROOT)
    parser.add_argument(
        "--hot3d-root",
        type=Path,
        default=DEFAULT_HOT3D_ROOT,
        help=(
            "Package root containing hot3d/{train,test}; defaults to the HOT3D v4 "
            "GT-reference bbox package. "
            "Other datasets continue to use --ego-root."
        ),
    )
    parser.add_argument(
        "--egodex-root",
        type=Path,
        default=DEFAULT_EGODEX_ROOT,
        help="Package root containing egodex/test from mano_hand_transl_v5.",
    )
    parser.add_argument(
        "--egodex-video-root",
        type=Path,
        default=DEFAULT_EGODEX_VIDEO_ROOT,
        help="Raw EgoDex test-video root used by HaWoR/WiLoR image evaluation.",
    )
    parser.add_argument(
        "--hot3d-filter",
        type=Path,
        default=DEFAULT_HOT3D_FILTER,
        help=(
            "Tab-separated HOT3D filtered seq list. Defaults to the list produced by "
            "script/filter_hot3d_visible_sequences.py where every hand_valid hand has "
            ">=95%% of its bbox inside the image."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cpu")
    parser.add_argument(
        "--fps",
        type=float,
        help="Override FPS for acceleration error on every selected dataset.",
    )
    parser.add_argument(
        "--eval-world",
        action="store_true",
        help="Also compute c0 pseudo-world HaWoR W/WA-MPJPE with Sim(3).",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--report-prefix", default=None)
    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="dataset_specs",
        action="append",
        help=(
            "Dataset list to evaluate. Accepts comma/space separated values and may be repeated. "
            "Use dataset or dataset:split, e.g. --datasets hot3d,h2o or --dataset oakink2clip:val. "
            "Only the selected dataset/split directories are inspected. "
            "Defaults to taco/test, oakink2clip/val, arctic/test, h2o/test, "
            "hot3d/test, hot3d/train, egodex/test."
        ),
    )
    parser.add_argument(
        "--baseline-prefix",
        default=None,
        help=(
            "Prefix for checkpoint-independent HaWoR/WiLoR image-baseline reports. "
            "With --all-methods it defaults to the automatically derived run tag; "
            f"otherwise it defaults to {DEFAULT_BASELINE_PREFIX!r}."
        ),
    )
    parser.add_argument(
        "--all-methods",
        "--run-image-baselines",
        dest="all_methods",
        action="store_true",
        help="Run Ours, HaMeR, HaWoR, and WiLoR on the same samples and build the four-method table.",
    )
    parser.add_argument("--image-h5-root", type=Path, default=DEFAULT_IMAGE_H5_ROOT)
    parser.add_argument(
        "--baseline-bbox-h5-root",
        type=Path,
        default=None,
        help=(
            "HOT3D reference-bbox root for HaWoR/WiLoR. By default this inherits "
            "--hot3d-root so every method uses the same GT protocol."
        ),
    )
    parser.add_argument("--conda-envs-root", type=Path, default=DEFAULT_CONDA_ENVS_ROOT)
    parser.add_argument(
        "--manotorch-site-packages", type=Path, default=DEFAULT_MANOTORCH_SITE_PACKAGES
    )
    parser.add_argument("--wilor-batch-size", type=int, default=32)
    parser.add_argument(
        "--force-image-baselines",
        action="store_true",
        help="Ignore reusable per-sequence HaWoR/WiLoR metric caches.",
    )
    parser.add_argument(
        "--force-core-eval",
        action="store_true",
        help="Re-run Ours and HaMeR even when matching current reports already exist.",
    )
    parser.add_argument("--skip-baseline-table", action="store_true")
    parser.add_argument("--skip-hamer", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = args.ckpt_path.expanduser().resolve()
    ego_root = args.ego_root.expanduser().resolve()
    hot3d_root = args.hot3d_root.expanduser().resolve()
    baseline_bbox_h5_root = resolve_baseline_bbox_h5_root(
        args.baseline_bbox_h5_root,
        hot3d_root,
    )
    egodex_root = args.egodex_root.expanduser().resolve()
    egodex_video_root = args.egodex_video_root.expanduser().resolve()
    hot3d_filter = args.hot3d_filter.expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    selected_datasets = parse_dataset_specs(args.dataset_specs)
    if (
        any(dataset not in {"hot3d", "egodex"} for dataset, _ in selected_datasets)
        and not ego_root.is_dir()
    ):
        raise FileNotFoundError(ego_root)
    if (
        any(dataset == "hot3d" for dataset, _ in selected_datasets)
        and not hot3d_root.is_dir()
    ):
        raise FileNotFoundError(hot3d_root)
    if (
        any(dataset == "egodex" for dataset, _ in selected_datasets)
        and not egodex_root.is_dir()
    ):
        raise FileNotFoundError(egodex_root)
    if (
        any(dataset == "egodex" for dataset, _ in selected_datasets)
        and not (egodex_root / "egodex" / "test").is_dir()
    ):
        raise FileNotFoundError(egodex_root / "egodex" / "test")

    run_tag = args.run_tag or default_run_tag(ckpt_path, args.seed, args.num_seqs)
    report_prefix = sanitize_name(args.report_prefix or run_tag)
    baseline_prefix = sanitize_name(
        args.baseline_prefix
        or (report_prefix if args.all_methods else DEFAULT_BASELINE_PREFIX)
    )
    cases = sample_cases(
        ego_root,
        args.seed,
        args.num_seqs,
        hot3d_filter,
        selected_datasets,
        hot3d_root=hot3d_root,
        egodex_root=egodex_root,
    )
    reports_dir = ROOT_DIR / "reports"
    reuse_core_reports = False
    if args.all_methods and not args.force_core_eval:
        reuse_core_reports, reuse_reason = core_reports_ready(
            reports_dir=reports_dir,
            report_prefix=report_prefix,
            run_tag=run_tag,
            cases=cases,
            include_hamer=not args.skip_hamer,
            hot3d_root=hot3d_root,
        )
        if reuse_core_reports:
            print(
                "[eval] reusing matching Ours/HaMeR reports; continuing with HaWoR/WiLoR",
                flush=True,
            )
        else:
            print(f"[eval] cannot reuse Ours/HaMeR reports: {reuse_reason}", flush=True)

    if args.all_methods and not args.dry_run:
        image_h5_root = args.image_h5_root.expanduser().resolve()
        conda_envs_root = args.conda_envs_root.expanduser().resolve()
        if not image_h5_root.is_dir():
            raise FileNotFoundError(image_h5_root)
        if (
            any(dataset == "egodex" for dataset, _, _ in cases)
            and not egodex_video_root.is_dir()
        ):
            raise FileNotFoundError(egodex_video_root)
        if (
            any(dataset == "hot3d" for dataset, _, _ in cases)
            and not (baseline_bbox_h5_root / "hot3d").is_dir()
        ):
            raise FileNotFoundError(baseline_bbox_h5_root / "hot3d")
        for baseline in ("hawor", "wilor"):
            python_bin = conda_envs_root / baseline / "bin/python"
            if not python_bin.is_file():
                raise FileNotFoundError(python_bin)

    print(f"[eval] run_tag={run_tag}", flush=True)
    if any(dataset == "hot3d" for dataset, _, _ in cases):
        print(f"[eval] HOT3D reference root={hot3d_root}", flush=True)
        if args.all_methods:
            print(
                f"[eval] HOT3D image-baseline bbox root={baseline_bbox_h5_root}",
                flush=True,
            )
    for dataset, split, seqs in cases:
        print(f"[eval] {dataset}/{split}: {','.join(seqs)}", flush=True)

    if not reuse_core_reports:
        materialize_cases: dict[Path, list[tuple[str, str, str]]] = {}
        for dataset, split, seqs in cases:
            for seq in seqs:
                if dataset == "hot3d":
                    packages_root = hot3d_root
                elif dataset == "egodex":
                    packages_root = egodex_root
                else:
                    packages_root = ego_root
                materialize_cases.setdefault(packages_root, []).append(
                    (dataset, split, seq)
                )
        for packages_root, root_cases in materialize_cases.items():
            materialize_cmd = [
                args.python,
                "script/materialize_reconstruction_samples.py",
                "--ckpt-path",
                str(ckpt_path),
                "--packages-root",
                str(packages_root),
                "--run-name",
                run_tag,
            ]
            if packages_root == egodex_root:
                materialize_cmd.extend(["--egodex-raw-root", str(egodex_video_root)])
            for dataset, split, seq in root_cases:
                materialize_cmd.extend(["--case", f"{dataset}:{split}:{seq}"])
            run_command(materialize_cmd, dry_run=args.dry_run)

        direct_cmd = [
            args.python,
            "script/eval_direct_regression.py",
            "--device",
            args.device,
        ]
        for dataset, split, seqs in cases:
            for seq in seqs:
                direct_cmd.extend(
                    ["--data-dir", str(data_dir(dataset, split, run_tag, seq))]
                )
        run_command(direct_cmd, dry_run=args.dry_run)

    row_args: list[str] = []
    for dataset, split, _ in cases:
        ours_json = report_path(report_prefix, dataset, split, "ours")
        hamer_json = report_path(report_prefix, dataset, split, "hamer")
        eval_root = ROOT_DIR / "eval_out" / dataset / split / run_tag
        timing_args = ["--dataset", dataset]
        if args.fps is not None:
            timing_args.extend(["--fps", str(args.fps)])
        if args.eval_world:
            timing_args.append("--eval-world")

        if not reuse_core_reports:
            run_command(
                [
                    args.python,
                    "script/aggregate_eval_metrics.py",
                    "--eval-root",
                    str(eval_root),
                    "--kind",
                    "model",
                    "--prediction-name",
                    "regression_direct",
                    "--device",
                    args.device,
                    "--out-json",
                    str(ours_json),
                    *timing_args,
                ],
                dry_run=args.dry_run,
            )

        if not args.skip_hamer:
            hamer_cmd = [
                args.python,
                "script/aggregate_eval_metrics.py",
                "--eval-root",
                str(eval_root),
                "--kind",
                "hamer-tokenout",
                "--sample-name",
                "reconstruction",
                "--hamer-output-name",
                "hamer_tokenout_w",
                "--device",
                args.device,
                "--out-json",
                str(hamer_json),
                *timing_args,
            ]
            if dataset == "arctic":
                hamer_cmd.extend(["--rescale-factor", "2.0"])
                hamer_cmd[hamer_cmd.index("hamer_tokenout_w")] = "hamer_tokenout_w_rs2"
            if not reuse_core_reports:
                run_command(hamer_cmd, dry_run=args.dry_run)
            row_args.extend(["--row", f"{dataset}:{split}:{ours_json}:{hamer_json}"])

    if args.all_methods:
        image_h5_root = args.image_h5_root.expanduser().resolve()
        conda_envs_root = args.conda_envs_root.expanduser().resolve()
        manotorch_site_packages = args.manotorch_site_packages.expanduser().resolve()
        for dataset, split, _ in cases:
            eval_root = ROOT_DIR / "eval_out" / dataset / split / run_tag
            baseline_h5_root = egodex_root if dataset == "egodex" else image_h5_root
            baseline_image_root = (
                egodex_video_root if dataset == "egodex" else Path("/")
            )
            for baseline in ("hawor", "wilor"):
                out_json = reports_dir / (
                    f"{baseline_prefix}_{dataset}_{split}_{baseline}_image_baseline.json"
                )
                run_command(
                    image_baseline_command(
                        baseline=baseline,
                        dataset=dataset,
                        split=split,
                        eval_root=eval_root,
                        out_json=out_json,
                        device=args.device,
                        h5_root=baseline_h5_root,
                        image_root=baseline_image_root,
                        bbox_h5_root=baseline_bbox_h5_root,
                        conda_envs_root=conda_envs_root,
                        manotorch_site_packages=manotorch_site_packages,
                        wilor_batch_size=args.wilor_batch_size,
                        fps=args.fps,
                        eval_world=args.eval_world,
                        reuse_existing=not args.force_image_baselines,
                    ),
                    dry_run=args.dry_run,
                )

    unified_table_outputs: tuple[str, Path, Path] | None = None
    if not args.skip_baseline_table:
        if args.dry_run and args.all_methods:
            ready, reason = True, None
        else:
            ready, reason = baseline_table_ready(
                reports_dir=reports_dir,
                report_prefix=report_prefix,
                baseline_prefix=baseline_prefix,
                cases=cases,
                require_ours_json=not args.dry_run,
                include_hamer=not args.skip_hamer,
                hot3d_bbox_h5_root=baseline_bbox_h5_root,
            )
        if ready:
            methods_slug = (
                "ours_hamer_hawor_wilor" if not args.skip_hamer else "ours_hawor_wilor"
            )
            methods_label = (
                "ours/hamer/hawor/wilor" if not args.skip_hamer else "ours/hawor/wilor"
            )
            out_md = reports_dir / f"{report_prefix}_{methods_slug}_paper_table.md"
            out_html = reports_dir / f"{report_prefix}_{methods_slug}_paper_table.html"
            dataset_args = []
            for dataset, split, _ in cases:
                dataset_args.extend(["--dataset", f"{dataset}:{split}"])
            hamer_table_args = (
                ["--hamer-prefix", report_prefix] if not args.skip_hamer else []
            )
            run_command(
                [
                    args.python,
                    "script/make_ours_hawor_wilor_table.py",
                    "--ours-prefix",
                    report_prefix,
                    "--baseline-prefix",
                    baseline_prefix,
                    "--run",
                    run_tag,
                    "--title",
                    (
                        "Ours vs HaMeR vs HaWoR vs WiLoR"
                        if not args.skip_hamer
                        else "Ours vs HaWoR vs WiLoR"
                    ),
                    "--out-md",
                    str(out_md),
                    "--out-html",
                    str(out_html),
                    *hamer_table_args,
                    *dataset_args,
                ],
                dry_run=args.dry_run,
            )
            print(f"[eval] {methods_label} table: {out_md}", flush=True)
            print(f"[eval] {methods_label} html: {out_html}", flush=True)
            unified_table_outputs = (methods_label, out_md, out_html)
        else:
            print(f"[eval] skip unified baseline table: {reason}", flush=True)

    if not args.skip_hamer:
        out_md = ROOT_DIR / "reports" / f"{report_prefix}_vs_hamer.md"
        out_json = ROOT_DIR / "reports" / f"{report_prefix}_vs_hamer.json"
        run_command(
            [
                args.python,
                "script/compare_eval_reports.py",
                "--title",
                f"{run_tag} direct regression vs HaMeR tokenout",
                "--run",
                run_tag,
                "--ckpt",
                str(ckpt_path),
                "--sampling",
                (
                    f"ego_root={ego_root},hot3d_root={hot3d_root},egodex_root={egodex_root},"
                    f"egodex_video_root={egodex_video_root},seed={args.seed},"
                    f"N={args.num_seqs},hot3d_filter={hot3d_filter}"
                ),
                *row_args,
                "--out-md",
                str(out_md),
                "--out-json",
                str(out_json),
            ],
            dry_run=args.dry_run,
        )
        print(f"[eval] report: {out_md}", flush=True)

    if unified_table_outputs is not None:
        methods_label, table_md, table_html = unified_table_outputs
        print(f"[eval] {methods_label} final table (Markdown): {table_md}", flush=True)
        print(f"[eval] {methods_label} final table (HTML): {table_html}", flush=True)


if __name__ == "__main__":
    main()
