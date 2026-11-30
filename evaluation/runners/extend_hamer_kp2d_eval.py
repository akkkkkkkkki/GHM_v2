"""Add every available test/val visual cache to the existing kp2d manifest."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.prepare_hamer_kp2d_experiment import visual_cache_metadata


def branch_for(root):
    return "gt_aug" if "gtaug" in str(root) or root.name == "gt_aug" else "yolo"


def namespace_for(root, dataset):
    if dataset == "hot3d":
        return "hot3d_raw" if "/hot3d_raw/" in str(root) else "hot3d_refit"
    return dataset


def discover_splits(output_roots, data_root):
    """Prefer Full-big's selected ARCTIC/HOT3D versions over legacy caches."""
    selected = []
    for source, target in output_roots.items():
        visual_root, kp2d_root = Path(source), Path(target)
        for dataset_dir in sorted(visual_root.iterdir()):
            if not dataset_dir.is_dir():
                continue
            dataset = dataset_dir.name
            if visual_root in {data_root / "hamer_yolo_h5", data_root / "hamer_gtaug_h5"} and dataset in {"arctic", "hot3d"}:
                continue
            for split in ("test", "val"):
                visual_dir = dataset_dir / split
                if not visual_dir.is_dir():
                    continue
                paths = sorted(visual_dir.glob("*.h5"))
                if not paths:
                    continue
                selected.append({
                    "dataset": namespace_for(visual_root, dataset),
                    "branch": branch_for(visual_root), "split": split,
                    "visual_dir": str(visual_dir),
                    "kp2d_dir": str(kp2d_root / dataset / split),
                    "files": len(paths),
                })
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    plan_path = output_root / "plan.json"
    plan = json.loads(plan_path.read_text())
    jobs = {job["visual_path"]: job for job in map(json.loads, (output_root / "jobs.jsonl").read_text().splitlines())}
    splits = discover_splits(plan["output_roots"], output_root.parent)
    pending = {}
    eval_jobs = {}
    for group in splits:
        for path in sorted(Path(group["visual_dir"]).glob("*.h5")):
            key = str(path.resolve())
            target = str(Path(group["kp2d_dir"]) / path.name)
            if key in jobs:
                if jobs[key]["output_path"] != target:
                    raise ValueError(f"Conflicting output for {path}")
                eval_jobs[key] = jobs[key]
            else:
                pending[key] = {"visual_path": key, "output_path": target}
    errors = []
    new_jobs = list(pending.values())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        metadata = pool.map(visual_cache_metadata, [Path(job["visual_path"]) for job in new_jobs], chunksize=16)
        for index, (job, info) in enumerate(zip(new_jobs, metadata), 1):
            if "error" in info:
                errors.append({**job, **info})
            else:
                if info["source_checkpoint_size"] != 2689536166:
                    errors.append({**job, "error": "unexpected HaMeR checkpoint size"})
                    continue
                job.update(info)
                eval_jobs[job["visual_path"]] = job
            if index % 2000 == 0 or index == len(new_jobs):
                print(f"[eval-plan] {index}/{len(new_jobs)} errors={len(errors)}", flush=True)
    evaluation_dir = output_root / "eval_preprocess"
    evaluation_dir.mkdir(exist_ok=True)
    report = {"splits": splits, "files": len(eval_jobs), "new_jobs": len(new_jobs),
              "frames": sum(job["length"] for job in eval_jobs.values()), "errors": errors,
              "notes": {
                  "hoi4d": "Existing evaluation entry selects train caches; these kp2d files already exist.",
                  "xperience": "Local main and visual cache trees contain train only; no independent test/val cache was found.",
                  "arctic": "Uses the same staging version as Full-big training.",
                  "hot3d": "Uses the selected refit and raw versions; legacy shared-root HOT3D caches are excluded.",
              }}
    (evaluation_dir / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    if errors:
        raise SystemExit(1)
    for name in ("plan.json", "jobs.jsonl", "validation.json"):
        backup = output_root / f"train_val_{name}"
        original = output_root / name
        if original.exists() and not backup.exists():
            backup.write_bytes(original.read_bytes())
    jobs.update(eval_jobs)
    plan["eval_splits"] = splits
    plan["eval_notes"] = report["notes"]
    plan["scope"] = "reconstruction_train_and_all_available_eval_caches"
    plan["unique_jobs"] = len(jobs)
    plan["total_frames"] = sum(job["length"] for job in jobs.values())
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    order = lambda values: sorted(values, key=lambda job: (-job["length"], job["visual_path"]))
    (output_root / "jobs.jsonl").write_text("".join(json.dumps(job) + "\n" for job in order(jobs.values())))
    (evaluation_dir / "jobs.jsonl").write_text("".join(json.dumps(job) + "\n" for job in order(eval_jobs.values())))
    print(json.dumps({"eval_files": len(eval_jobs), "new_jobs": len(new_jobs), "total_files": len(jobs)}), flush=True)


if __name__ == "__main__":
    main()
