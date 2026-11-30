"""Inventory saved run configs and checkpoints without selecting by test scores."""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_consistency_infill_common70 import (
    BASE, PAIRS, checkpoint_step, config_differences, require, sig, write,
)

TERMS = ("go_c0_to_ci_consistency", "transl_c0_to_ci_consistency")
LOSS_PATHS = {"model.pipeline.args.weights." + term for term in TERMS}


def inventory(run, cache):
    roots = [run / "checkpoints", run / "auto_eval/snapshots",
             run / "auto_eval/best_keeper/candidates", run / "auto_eval/best_keeper_official_v7/candidates"]
    rows = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.ckpt")):
            if not path.is_file():
                continue
            st = path.stat()
            key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
            try:
                if key not in cache:
                    cache[key] = checkpoint_step(path)
                rows.append(dict(path=str(path), resolved_path=str(path.resolve()),
                                 global_step=cache[key], size=st.st_size, mtime_ns=st.st_mtime_ns))
            except Exception as exc:
                rows.append(dict(path=str(path), error=f"{type(exc).__name__}: {exc}"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=BASE / "outputs/consistency_infill_config_search_20260923")
    args = parser.parse_args()
    require(not args.output_root.exists(), "Preserve existing audit; choose a new output directory")
    reference_path = PAIRS["without_consistency"].parent.parent / "resolved_config.yaml"
    reference = yaml.safe_load(reference_path.read_text())
    paths = sorted((BASE / "outputs/runs").glob("*/resolved_config.yaml"))
    rows, failures, cache = [], [], {}
    for path in paths:
        try:
            cfg = yaml.safe_load(path.read_text())
            weights = cfg.get("model", {}).get("pipeline", {}).get("args", {}).get("weights", {})
            enabled = all(float(weights.get(term, 0)) > 0 for term in TERMS)
            diffs = config_differences(cfg, reference)
            shared = [d for d in diffs if "missing_in" not in d and d["path"] not in LOSS_PATHS]
            row = dict(run=path.parent.name, config=sig(path), consistency_enabled=enabled,
                       consistency_weights={t: weights.get(t) for t in TERMS},
                       other_shared_field_difference_count=len(shared),
                       other_shared_field_differences=shared, all_config_differences=diffs)
            if enabled:
                row["checkpoints"] = inventory(path.parent, cache)
                row["available_steps"] = sorted({r["global_step"] for r in row["checkpoints"] if "global_step" in r})
                row["has_500k"] = 500000 in row["available_steps"]
                row["max_available_step"] = max(row["available_steps"], default=None)
            rows.append(row)
        except Exception as exc:
            failures.append(dict(path=str(path), error=f"{type(exc).__name__}: {exc}"))
    candidates = sorted([r for r in rows if r["consistency_enabled"]],
                        key=lambda r: (r["other_shared_field_difference_count"], len(r["all_config_differences"]), r["run"]))
    report = dict(reference=sig(reference_path), configs_found=len(paths), configs_read=len(rows),
                  failures=failures, comparison_direction="with_candidate versus without_reference",
                  selection_policy="Compare configs and actual checkpoint steps only; do not rank by HOT3D infill results",
                  caveat="Missing fields are reported separately, not assumed semantically equivalent; config similarity does not guarantee historical training-code equivalence. Checkpoint discovery is a point-in-time snapshot, not a backup.",
                  candidates=candidates, other_runs=[r for r in rows if not r["consistency_enabled"]],
                  script=sig(Path(__file__)))
    write(args.output_root / "report.json", report)
    lines = ["# Consistency infill candidate config audit", "",
             f"Scanned {len(paths)} resolved run configs; read {len(rows)}; errors {len(failures)}.",
             report["selection_policy"], report["caveat"], "",
             "| With-consistency run | Other shared-field differences | Highest saved actual step | Exact 500K available |",
             "|---|---:|---:|---|"]
    for row in candidates:
        lines.append(f"| {row['run']} | {row['other_shared_field_difference_count']} | {row['max_available_step']} | {row['has_500k']} |")
    lines += ["", "## Closest configurations", ""]
    selected = candidates[:4] + [r for r in candidates if r["has_500k"] and r not in candidates[:4]]
    for row in selected:
        lines += [f"### {row['run']}", "", f"Actual retained steps: {row['available_steps']}", ""]
        for d in row["other_shared_field_differences"]:
            # Full values (including long dataset lists) remain in report.json.
            before, after = json.dumps(d["with_value"]), json.dumps(d["without_value"])
            lines.append(f"- {d['path']}: {before[:250]} -> {after[:250]}")
        lines += ["", "Missing/additional fields and training-provenance caveats must also be checked; see full JSON.", ""]
    (args.output_root / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output_root}; {len(paths)} configs, {len(candidates)} with-consistency candidates", flush=True)
    for row in candidates[:4] + [r for r in candidates if r["has_500k"] and r not in candidates[:4]]:
        print(row["run"], "other_diffs=", row["other_shared_field_difference_count"], "steps=", row["available_steps"], flush=True)


if __name__ == "__main__":
    main()
