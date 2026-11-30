"""Build a deduplicated HaMeR kp2d job manifest from a saved training config."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.hand_dataset import (  # noqa: E402
    MATERIALIZED_WINDOW_FILENAME_PATTERN,
    _decode_h5_text_value,
    _dataset_imgseq_aliases,
    build_external_imgseq_index,
    external_imgseq_key_candidates,
    external_sidecar_window_bounds,
    infer_package_split,
    package_join_key,
)


def package_metadata(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        wanted = {"join_key", "cache_key", "length", "window_start", "window_end", "source_length"}
        sample = {key: _decode_h5_text_value(value) for key, value in handle.attrs.items() if key in wanted}
        if "meta" in handle:
            sample["meta"] = {
                key: _decode_h5_text_value(value)
                for key, value in handle["meta"].attrs.items()
                if key in {"dataset_id", "seq_idx", "seq_id", "clip_id", "setup", "sequence_id"}
            }
        if "length" not in sample:
            sample["length"] = int(handle["bbx_xys"].shape[0])
        return sample


def visual_cache_metadata(path: Path) -> dict:
    try:
        with h5py.File(path, "r") as handle:
            if handle["f_imgseq"].shape[1:] != (2, 1024):
                raise ValueError("f_imgseq is not a two-hand token_out cache")
            if str(handle.attrs.get("status", "")) != "complete":
                raise ValueError("visual sidecar is incomplete")
            return {
                "length": int(handle["f_imgseq"].shape[0]),
                "cache_key": str(handle.attrs.get("cache_key", path.stem)),
                "rescale_factor": float(handle.attrs["hamer_rescale_factor"]),
                "source_checkpoint": str(handle.attrs.get("hamer_checkpoint", "")),
                "source_checkpoint_size": int(handle.attrs.get("hamer_checkpoint_size", 0)),
            }
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        return {"error": str(exc)}


def relative_visual_path(path: Path, root: Path, dataset_name: str, split: str) -> Path:
    """Recover a split-view filename even if its index resolved an H5 symlink."""
    try:
        return path.relative_to(root)
    except ValueError:
        directories = [root / path.parent.parent.name / split, root / split, root]
        directories.extend(root / alias / split for alias in _dataset_imgseq_aliases(dataset_name))
        for directory in dict.fromkeys(directories):
            candidate = directory / path.name
            if candidate.is_file() and candidate.resolve() == path.resolve():
                return candidate.relative_to(root)
        raise ValueError(f"No configured split-view link to {path} under {root}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--experiment-out", type=Path, required=True)
    parser.add_argument("--base-experiment", default="0917_xperience_holoassist_full_big_no_latentact")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.environ.setdefault("GENHAND_DATASET_INDEX_CACHE_DIR", str(
        ROOT.parent / "gen_hand_offline_data/gen_hand/full_image_dino/dataset_indices"
    ))
    cfg = OmegaConf.load(args.config)
    jobs: dict[str, dict] = {}
    indexes: dict[tuple, dict] = {}
    output_roots: dict[str, Path] = {}
    visual_metadata: dict[str, dict] = {}
    errors: list[dict] = []
    sources_summary = []
    rewritten = {}
    data_root = ROOT.parent / "gen_hand_offline_data/gen_hand"
    reuse = {
        str(data_root / "hamer_yolo_h5_hot3d_gt_bipartite_reassigned_v2"):
            data_root / "hamer_native_kp2d_hot3d_refit_v1/yolo",
        str(data_root / "hamer_gtaug_h5_hot3d_left_refit"):
            data_root / "hamer_native_kp2d_hot3d_refit_v1/gt_aug",
    }
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork"))
    for split in ("train", "val"):
        sources = OmegaConf.to_container(cfg.data.get(f"{split}_sources", []), resolve=True)
        rewritten[split] = sources
        for source in sources:
            if not source.get("force_no_text", False):
                continue
            name = source["name"]
            package_dir = Path(source["data_dir"])
            package_split = infer_package_split(package_dir)
            visual = source.get(f"{split}_visual_condition", source.get("visual_condition"))
            if visual is None:
                value = cfg.data.get(f"{split}_visual_condition", cfg.data.get("visual_condition"))
                visual = OmegaConf.to_container(value, resolve=True)
            source["visual_condition"] = visual
            paths = sorted(package_dir.glob("*.h5"))
            grouped: dict[str, list[Path]] = {}
            for path in paths:
                match = MATERIALIZED_WINDOW_FILENAME_PATTERN.match(path.stem)
                base = match.group("base") if match else path.stem
                grouped.setdefault(base, []).append(path)
            samples = dict(zip(grouped, pool.map(package_metadata, [windows[0] for windows in grouped.values()], chunksize=16)))
            count_before = len(jobs)
            for choice in visual["choices"]:
                if choice["type"] != "sidecar":
                    errors.append({"source": name, "reason": "visual choice is not a cached sidecar"})
                    continue
                visual_root = Path(choice["root"]).expanduser().resolve()
                root_key = str(visual_root)
                if root_key not in output_roots:
                    digest = hashlib.sha1(root_key.encode()).hexdigest()[:8]
                    output_roots[root_key] = reuse.get(root_key, args.output_root / f"{visual_root.name}_{digest}")
                kp2d_root = output_roots[root_key]
                choice["kp2d_root"] = str(kp2d_root)
                index_key = (name, root_key, package_split)
                if index_key not in indexes:
                    indexes[index_key] = build_external_imgseq_index(name, visual_root, package_split)
                index = indexes[index_key]
                matches = {}
                for base, windows in grouped.items():
                    sample = samples[base]
                    key = str(sample["join_key"] if "join_key" in sample else package_join_key(sample))
                    candidates = external_imgseq_key_candidates(sample, key)
                    matched = next((index[k] for k in candidates if k in index), None)
                    if matched is None:
                        errors.append({"source": name, "file": str(windows[0]), "keys": candidates})
                    else:
                        # Keep the path inside the configured split tree: its
                        # individual H5 files may symlink to a shared cache.
                        matches[base] = matched
                missing_metadata = list(dict.fromkeys(path.resolve() for path in matches.values()
                                                     if str(path.resolve()) not in visual_metadata))
                visual_metadata.update(zip(map(str, missing_metadata), pool.map(visual_cache_metadata, missing_metadata, chunksize=8)))
                for base, matched in matches.items():
                    windows = grouped[base]
                    representative = windows[0]
                    sample = samples[base]
                    key = str(sample["join_key"] if "join_key" in sample else package_join_key(sample))
                    job_key = str(matched.resolve())
                    try:
                        metadata = visual_metadata[job_key]
                        if "error" in metadata:
                            raise ValueError(metadata["error"])
                        external_sidecar_window_bounds(
                            sample, external_length=metadata["length"],
                            sample_length=int(sample["length"]), key=key, path=matched,
                        )
                        for window in windows:
                            match = MATERIALIZED_WINDOW_FILENAME_PATTERN.match(window.stem)
                            if match and int(match.group("end")) > metadata["length"]:
                                raise ValueError(f"window exceeds visual cache: {window}")
                        output = kp2d_root / relative_visual_path(matched, visual_root, name, package_split)
                        job = {
                            "visual_path": job_key, "output_path": str(output),
                            **metadata,
                        }
                        if job_key in jobs and jobs[job_key]["output_path"] != job["output_path"]:
                            raise ValueError(f"Same visual cache maps to different kp2d outputs: {matched}")
                        jobs[job_key] = job
                    except (KeyError, ValueError, RuntimeError, OSError) as exc:
                        errors.append({"source": name, "file": str(representative), "reason": str(exc)})
            summary = {"source": name, "split": split, "packages": len(paths),
                       "sequences": len(grouped), "new_jobs": len(jobs) - count_before}
            sources_summary.append(summary)
            print(json.dumps(summary), flush=True)
    pool.shutdown()
    args.output_root.mkdir(parents=True, exist_ok=True)
    report = {"config": str(args.config.resolve()), "scope": "reconstruction",
              "sources": sources_summary, "unique_jobs": len(jobs),
              "total_frames": sum(job["length"] for job in jobs.values()),
              "output_roots": {k: str(v) for k, v in output_roots.items()}, "errors": errors}
    (args.output_root / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        print(f"[plan] {len(errors)} unresolved inputs; see plan.json", flush=True)
        raise SystemExit(1)
    ordered_jobs = sorted(jobs.values(), key=lambda job: (-job["length"], job["visual_path"]))
    (args.output_root / "jobs.jsonl").write_text("".join(json.dumps(job) + "\n" for job in ordered_jobs))
    experiment = {
        "_base_experiment": args.base_experiment,
        "data": {"train_sources": rewritten["train"], "val_sources": rewritten["val"]},
        "model": {"model_cfg": {
            "disable_kp2d_in_reconstruction": False,
            "condition_mask": {"kp2d_input_scope": "reconstruction",
                "mask_2d_prob": {"regression": 0.5, "diffusion": 0.5},
                "kp2d_joint_mask_prob": 0.0, "kp2d_noise_scale": 0.0},
        }},
    }
    args.experiment_out.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(experiment), args.experiment_out)
    print(f"[plan] jobs={len(jobs)} frames={report['total_frames']} errors=0", flush=True)


if __name__ == "__main__":
    main()
