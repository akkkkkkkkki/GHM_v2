#!/usr/bin/env python3
"""Evaluate both native HaMeR 2D and disabled 2D before completing a step."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from script.auto_eval_checkpoints import atomic_write_json, checkpoint_step, load_complete_report

MODES = {"hamer_native": "ours_kp2d_hamer_native", "disabled": "disable_kp2d"}


def mode_tag(base: str, mode: str) -> str:
    return f"{base}__{MODES[mode]}"


def mode_command(args, extra, mode):
    condition = (["--ours-kp2d-source", "hamer_native"] if mode == "hamer_native"
                 else ["--ours-disable-kp2d"])
    return [sys.executable, str(ROOT / "script/eval_metrics/eval_hot3d_common70.py"),
            "--ckpt", str(args.ckpt), "--run-tag", mode_tag(args.run_tag, mode),
            "--output-root", str(args.output_root), "--ours-inference-mode", "regression",
            *condition, *extra]


def combined_report(args, reports):
    native, disabled = reports["hamer_native"], reports["disabled"]
    if native["selection"] != disabled["selection"]:
        raise ValueError("2D ablation reports do not use the same common70 selection")
    if native.get("checkpoint") != disabled.get("checkpoint"):
        raise ValueError("2D ablation reports do not use the same checkpoint")
    payload = dict(native)
    payload["kp2d_ablation"] = {
        mode: {"report": str(args.output_root / "reports" /
                             f"{mode_tag(args.run_tag, mode)}_ours_vs_handflow.json"),
               "metrics": report["metrics"], "comparison": report["comparison"],
               "official_v7": report.get("pair_official_v7")}
        for mode, report in reports.items()
    }
    payload["kp2d_ablation_complete"] = True
    return payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--ours-inference-mode", choices=["regression"], default="regression")
    parser.add_argument("--official-v7-rescore", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args, extra = parser.parse_known_args(argv)
    forbidden = ("--ours-kp2d-source", "--ours-disable-kp2d", "--summarize-only")
    if any(arg.split("=", 1)[0] in forbidden for arg in extra):
        parser.error("The pair evaluator owns the 2D condition settings")
    return args, extra


def main(argv=None):
    args, extra = parse_args(argv)
    step = checkpoint_step(args.ckpt)
    if step is None:
        raise ValueError("Use a stepNNNNNNNN.ckpt checkpoint for paired auto-evaluation")
    reports = {}
    for mode in MODES:
        command = mode_command(args, extra, mode)
        print(f"[kp2d-pair] {shlex.join(command)}", flush=True)
        if args.dry_run:
            continue
        subprocess.run(command, cwd=ROOT, check=True)
        report_path = args.output_root / "reports" / f"{mode_tag(args.run_tag, mode)}_ours_vs_handflow.json"
        report = load_complete_report(report_path)
        if report is None:
            raise RuntimeError(f"Incomplete {mode} common70 report: {report_path}")
        reports[mode] = report
        if args.official_v7_rescore:
            # Separate directories keep both metric histories without step collisions.
            state_dir = args.run_dir / "auto_eval/kp2d_ablation" / mode
            rescore = [sys.executable, str(ROOT / "script/auto_eval_official_v7.py"),
                       "--run-dir", str(state_dir), "--run-name", args.run_dir.name,
                       "--step", str(step), "--python", sys.executable,
                       "--source-report", str(report_path),
                       "--run-root", str(args.output_root / "eval_out/shared_detector_runs" /
                                         mode_tag(args.run_tag, mode) / "hot3d/test")]
            subprocess.run(rescore, cwd=ROOT, check=True)
            history = json.loads((state_dir / "auto_eval/official_v7/metrics.json").read_text())
            row = next((row for row in history["reports"] if row["step"] == step), None)
            if row is None or row.get("native_world_validated") is not True:
                raise RuntimeError(f"Missing official-v7/native-world metrics for {mode}, step={step}")
            report["pair_official_v7"] = row
    if args.dry_run:
        print("[kp2d-pair] dry-run only; no inference or rescore started")
        return 0
    output = args.output_root / "reports" / f"{args.run_tag}_ours_vs_handflow.json"
    atomic_write_json(output, combined_report(args, reports))
    print(f"[kp2d-pair] both modes complete: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
