"""Evaluate checkpoint candidates against frozen, existing H2O detector inputs."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FIELDS = ("mpjpe_abs_mm", "mpjpe_root_relative_mm", "pa_mpjpe_mm",
          "cam_rte_percent", "cam_accel_error_mps2")


def summarize(manifest):
    root = Path(manifest["output_root"])
    reference = json.loads(Path(manifest["reference_report"]).read_text())
    rows = [{"id": "paper_warmup_300k", "aggregate": reference["aggregate"],
             "report": manifest["reference_report"]}]
    for candidate in manifest["candidates"]:
        report = root / candidate["id"] / "report.json"
        if report.is_file():
            data = json.loads(report.read_text())
            rows.append({"id": candidate["id"], "aggregate": data["aggregate"],
                         "per_hand": data["per_hand"], "report": str(report),
                         "checkpoint": candidate["checkpoint"]})
    rows.sort(key=lambda row: row["aggregate"][FIELDS[0]])
    (root / "ranking.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = ["# H2O checkpoint sweep", "", manifest["selection_note"], "",
             "All rows use the frozen 122-sequence detector inputs and 23,179 valid hand frames.",
             "Errors are in mm; RTE is percent; acceleration is m/s².", "",
             "| Candidate | MPJPE | Root MPJPE | PA-MPJPE | RTE | Accel |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| " + row["id"] + " | " + " | ".join(
            f"{row['aggregate'][key]:.4f}" for key in FIELDS) + " |")
    lines += ["", f"Completed new candidates: {len(rows)-1}/{len(manifest['candidates'])}.", ""]
    (root / "summary.md").write_text("\n".join(lines))


def worker(manifest, candidate_id):
    import torch
    from script.eval_metrics.eval_ckpt_shared_detector import ours_worker
    from script.eval_metrics.direct_regression import prediction_current
    from script.eval_metrics.rgb_overlay import configure_rgb_overlay
    from script.eval_metrics.shared_detector_protocol import evaluate_prediction, write_report, weighted_average, METRIC_KEYS

    device = manifest.get("device", "cuda")
    torch.set_num_threads(int(manifest.get("cpu_threads", 2)))
    torch.manual_seed(manifest["seed"])
    candidate = next(c for c in manifest["candidates"] if c["id"] == candidate_id)
    ckpt = Path(candidate["checkpoint"])
    assert ckpt.stat().st_size == candidate["checkpoint_size"]
    assert ckpt.stat().st_mtime_ns == candidate["checkpoint_mtime_ns"]
    assert hashlib.sha256(Path(candidate["config"]).read_bytes()).hexdigest() == candidate["config_sha256"]
    reference_path = Path(manifest["reference_report"])
    assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == manifest["reference_sha256"]
    reference = json.loads(reference_path.read_text())
    expected = {str(row["seq"]): row for row in reference["per_seq"]}
    root = Path(manifest["output_root"]) / candidate_id
    root.mkdir(parents=True, exist_ok=True)
    configure_rgb_overlay(REPO.parent / "gen_hand_offline_data/rgb_repairs")
    jobs = queue.Queue()
    for seq in manifest["seqs"]:
        inp = Path(manifest["input_root"]) / f"seq_{seq}" / "inputs/detector"
        out = root / "predictions" / f"seq_{seq}"
        if not prediction_current(inp, out, ckpt):
            jobs.put((inp, out))
    jobs.put(None)
    args = argparse.Namespace(device=device, ckpt=ckpt, ours_disable_kp2d=False,
                              ours_inference_mode="regression", seed=manifest["seed"],
                              output_root=Path(manifest["shared_output_root"]))
    ours_worker(jobs, args)
    rows = []
    for seq in manifest["seqs"]:
        metrics = evaluate_prediction(root / "predictions" / f"seq_{seq}",
                                      root / "metrics" / f"seq_{seq}.json",
                                      "h2o", device, str(REPO / "assets/mano_v1_2"), "detected")
        metrics["seq"] = seq
        for field in ("valid_hand_frames", "protocol_valid_hand_frames", "gt_valid_hand_frames"):
            assert metrics[field] == expected[str(seq)][field], (seq, field, metrics[field], expected[str(seq)][field])
        for hand in ("left", "right"):
            assert metrics["per_hand"][hand]["valid_hand_frames"] == expected[str(seq)]["per_hand"][hand]["valid_hand_frames"]
        assert metrics["gt_geometry_schema"] == manifest["gt_geometry_schema"]
        rows.append(metrics)
        print(f"[sweep] {candidate_id}: scored {len(rows)}/{len(manifest['seqs'])}", flush=True)
    report_path = root / "report.partial.json"
    write_report("Ours-Detector", "h2o", "test", rows, manifest["seqs"], report_path,
                 "detected", Path(manifest["gt_reference_root"]))
    report = json.loads(report_path.read_text())
    report["per_hand"] = {hand: weighted_average([r["per_hand"][hand] for r in rows], METRIC_KEYS)
                          for hand in ("left", "right")}
    report["checkpoint_provenance"] = candidate
    report["selection_note"] = manifest["selection_note"]
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    report_path.replace(root / "report.json")
    print(json.dumps({"candidate": candidate_id, "aggregate": report["aggregate"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--worker")
    parser.add_argument("--gpus", default="1,2,3,4,5,6,7")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--candidates", help="Comma-separated candidate IDs; default: all")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    root = Path(manifest["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(manifest, args.worker)
        return
    if args.summarize:
        summarize(manifest)
        return
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    gpu_queue = queue.Queue()
    for gpu in args.gpus.split(","):
        gpu_queue.put(gpu)

    def launch(candidate):
        gpu = gpu_queue.get()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
            log = root / (candidate["id"] + ".log")
            with log.open("a") as stream:
                print(f"[launch] {candidate['id']} GPU={gpu} log={log}", flush=True)
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                         "--manifest", str(args.manifest.resolve()),
                                         "--worker", candidate["id"]], cwd=REPO, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
            return {"candidate": candidate["id"], "returncode": result.returncode, "gpu": gpu}
        finally:
            gpu_queue.put(gpu)

    selected = manifest["candidates"]
    if args.candidates:
        ids = set(args.candidates.split(","))
        assert ids <= {c["id"] for c in selected}, "Unknown candidate ID"
        selected = [c for c in selected if c["id"] in ids]
    status_path = root / "status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else []
    statuses = [s for s in statuses if s["candidate"] not in {c["id"] for c in selected}]
    with concurrent.futures.ThreadPoolExecutor(max_workers=gpu_queue.qsize()) as pool:
        futures = [pool.submit(launch, candidate) for candidate in selected]
        for future in concurrent.futures.as_completed(futures):
            statuses.append(future.result())
            (root / "status.json").write_text(json.dumps(statuses, indent=2) + "\n")
            summarize(manifest)
            print(statuses[-1], flush=True)
    selected_ids = {candidate["id"] for candidate in selected}
    if any(row["returncode"] for row in statuses if row["candidate"] in selected_ids):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
