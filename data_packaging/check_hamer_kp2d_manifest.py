"""Validate every native HaMeR kp2d output listed in a preprocessing manifest."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np


def check_job(job):
    path = Path(job["output_path"])
    try:
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("status") != "complete":
                raise ValueError("incomplete output")
            if handle.attrs.get("kp2d_source") != "hamer_pred_keypoints_2d":
                raise ValueError("not native HaMeR kp2d")
            if Path(str(handle.attrs["source_visual_h5"])).resolve() != Path(job["visual_path"]).resolve():
                raise ValueError("visual branch/sequence mismatch")
            kp2d = handle["kp2d"][...]
            if kp2d.shape != (job["length"], 2, 21, 3):
                raise ValueError(f"wrong shape {kp2d.shape}")
            if int(handle.attrs["length"]) != job["length"]:
                raise ValueError("length attribute mismatch")
            if not np.isfinite(kp2d).all():
                raise ValueError("nonfinite output")
            valid = kp2d[..., 2]
            if not ((valid == 0) | (valid == 1)).all():
                raise ValueError("prediction validity is not binary")
            if np.any(kp2d[..., :2][valid == 0] != 0):
                raise ValueError("invalid predictions are not zero")
        return {"frames": job["length"], "valid_joints": int(valid.sum()),
                "total_joints": int(valid.size)}
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        return {"error": str(exc), "output_path": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    jobs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    report = {"manifest": str(args.manifest.resolve()), "files": len(jobs),
              "checked": 0, "frames": 0, "valid_joints": 0, "total_joints": 0, "errors": []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(check_job, jobs, chunksize=16), 1):
            if "error" in result:
                report["errors"].append(result)
            else:
                report["checked"] += 1
                for key in ("frames", "valid_joints", "total_joints"):
                    report[key] += result[key]
            if index % 5000 == 0 or index == len(jobs):
                print(f"[check] {index}/{len(jobs)} errors={len(report['errors'])}", flush=True)
    (args.manifest.parent / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not jobs or report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
