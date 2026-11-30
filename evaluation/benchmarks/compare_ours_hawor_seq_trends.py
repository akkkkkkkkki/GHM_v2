from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


METRICS = (
    ("MPVPE abs", "mpvpe_abs_mm", "mpvpe_abs_mm"),
    ("MPVPE root", "mpvpe_root_relative_mm", "mpvpe_root_relative_mm"),
    ("MPJPE abs", "mpjpe_abs_mm", "mpjpe_abs_mm"),
    ("MPJPE root", "mpjpe_root_relative_mm", "mpjpe_root_relative_mm"),
    ("PA-MPJPE", "pa_mpjpe_mm", "pa_mpjpe_mm"),
    ("Transl. L2", "pred_transl_l2_mm", "root_transl_l2_mm"),
)

SPLITS = ("overall", "left", "right")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    mx = mean(x)
    my = mean(y)
    vx = sum((value - mx) ** 2 for value in x)
    vy = sum((value - my) ** 2 for value in y)
    if vx <= 0 or vy <= 0:
        return None
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return cov / math.sqrt(vx * vy)


def ranks(values: list[float]) -> list[float]:
    # Average ranks for ties; rank 1 = smallest value.
    order = sorted(range(len(values)), key=lambda index: values[index])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        avg_rank = (cursor + 1 + end) / 2.0
        for index in order[cursor:end]:
            result[index] = avg_rank
        cursor = end
    return result


def spearman(x: list[float], y: list[float]) -> float | None:
    return pearson(ranks(x), ranks(y))


def value_from_row(row: dict[str, Any], split: str, key: str) -> float | None:
    source = row if split == "overall" else row.get("per_hand", {}).get(split, {})
    value = source.get(key)
    if value is None:
        return None
    return float(value)


def load_aligned_rows(ours_report: Path, hawor_dir: Path) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    ours_payload = load_json(ours_report)
    seqs = [str(seq).removeprefix("seq_") for seq in ours_payload["seqs"]]
    ours_by_seq = {str(row["seq"]).removeprefix("seq_"): row for row in ours_payload["per_seq"]}
    hawor_by_seq = {}
    for seq in seqs:
        path = hawor_dir / f"seq_{seq}_both.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        hawor_by_seq[seq] = load_json(path)
    return seqs, ours_by_seq, hawor_by_seq


def metric_rows(
    seqs: list[str],
    ours_by_seq: dict[str, dict[str, Any]],
    hawor_by_seq: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for split in SPLITS:
        for metric_name, ours_key, hawor_key in METRICS:
            for seq in seqs:
                ours_value = value_from_row(ours_by_seq[seq], split, ours_key)
                hawor_value = value_from_row(hawor_by_seq[seq], split, hawor_key)
                if ours_value is None or hawor_value is None:
                    continue
                rows.append(
                    {
                        "split": split,
                        "seq": seq,
                        "metric": metric_name,
                        "ours": ours_value,
                        "hawor": hawor_value,
                        "diff": ours_value - hawor_value,
                        "ratio": ours_value / hawor_value if hawor_value else None,
                    }
                )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for split in SPLITS:
        for metric_name, _ours_key, _hawor_key in METRICS:
            subset = [row for row in rows if row["split"] == split and row["metric"] == metric_name]
            ours_values = [float(row["ours"]) for row in subset]
            hawor_values = [float(row["hawor"]) for row in subset]
            if not subset:
                continue
            worse_count = sum(1 for row in subset if float(row["ours"]) > float(row["hawor"]))
            top_ours = sorted(subset, key=lambda row: float(row["ours"]), reverse=True)[:3]
            top_hawor = sorted(subset, key=lambda row: float(row["hawor"]), reverse=True)[:3]
            summaries.append(
                {
                    "split": split,
                    "metric": metric_name,
                    "n": len(subset),
                    "pearson": pearson(ours_values, hawor_values),
                    "spearman": spearman(ours_values, hawor_values),
                    "ours_mean": mean(ours_values),
                    "hawor_mean": mean(hawor_values),
                    "diff_mean": mean([float(row["diff"]) for row in subset]),
                    "ratio_mean": mean([float(row["ratio"]) for row in subset if row["ratio"] is not None]),
                    "ours_worse_count": worse_count,
                    "top3_ours": [row["seq"] for row in top_ours],
                    "top3_hawor": [row["seq"] for row in top_hawor],
                    "top3_overlap": len({row["seq"] for row in top_ours} & {row["seq"] for row in top_hawor}),
                }
            )
    return summaries


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_trends(out_dir: Path, rows: list[dict[str, Any]], seqs: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    key_metrics = ("MPJPE abs", "MPJPE root", "PA-MPJPE", "Transl. L2")
    for split in SPLITS:
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=160)
        axes_flat = axes.flatten()
        for ax, metric_name in zip(axes_flat, key_metrics):
            subset = [row for row in rows if row["split"] == split and row["metric"] == metric_name]
            by_seq = {row["seq"]: row for row in subset}
            ours = [by_seq[seq]["ours"] for seq in seqs]
            hawor = [by_seq[seq]["hawor"] for seq in seqs]
            ax.plot(seqs, ours, marker="o", color="#ff3250", label="Ours")
            ax.plot(seqs, hawor, marker="o", color="#2ac850", label="HaWoR")
            corr = pearson([float(v) for v in ours], [float(v) for v in hawor])
            ax.set_title(f"{split} {metric_name}  r={corr:.2f}" if corr is not None else f"{split} {metric_name}")
            ax.set_xlabel("seq")
            ax.set_ylabel("mm")
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis="x", rotation=45)
            if ax is axes_flat[0]:
                ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{split}_line_trends.png")
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(10, 9), dpi=160)
        axes_flat = axes.flatten()
        for ax, metric_name in zip(axes_flat, key_metrics):
            subset = [row for row in rows if row["split"] == split and row["metric"] == metric_name]
            x = [float(row["hawor"]) for row in subset]
            y = [float(row["ours"]) for row in subset]
            ax.scatter(x, y, color="#4169e1")
            for row in subset:
                ax.annotate(row["seq"], (float(row["hawor"]), float(row["ours"])), fontsize=8)
            lo = min(x + y)
            hi = max(x + y)
            ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1)
            corr = pearson(x, y)
            ax.set_title(f"{metric_name}  r={corr:.2f}" if corr is not None else metric_name)
            ax.set_xlabel("HaWoR mm")
            ax.set_ylabel("Ours mm")
            ax.grid(True, alpha=0.3)
        fig.suptitle(f"{split} Ours vs HaWoR per-seq scatter")
        fig.tight_layout()
        fig.savefig(out_dir / f"{split}_scatter_trends.png")
        plt.close(fig)


def write_markdown(path: Path, seqs: list[str], summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# HOT3D Ours vs HaWoR Seq Trends",
        "",
        f"- Seqs: {', '.join(seqs)}",
        "- Trend correlations are across seq-level averages, unweighted by frame count.",
        "- Positive Pearson/Spearman means Ours and HaWoR tend to find the same seqs hard/easy.",
        "",
        "## Summary",
        "",
    ]
    header = (
        "Split",
        "Metric",
        "Pearson",
        "Spearman",
        "Ours mean",
        "HaWoR mean",
        "Mean diff",
        "Mean ratio",
        "Ours worse",
        "Top3 Ours",
        "Top3 HaWoR",
        "Top3 overlap",
    )
    keys = (
        "split",
        "metric",
        "pearson",
        "spearman",
        "ours_mean",
        "hawor_mean",
        "diff_mean",
        "ratio_mean",
        "ours_worse_count",
        "top3_ours",
        "top3_hawor",
        "top3_overlap",
    )
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---", "---"] + ["---:"] * 7 + ["---", "---", "---:"]) + " |")
    for row in summaries:
        lines.append("| " + " | ".join(fmt(row[key]) for key in keys) + " |")
    lines.extend(
        [
            "",
            "## Plots",
            "",
            "![overall line trends](overall_line_trends.png)",
            "",
            "![right line trends](right_line_trends.png)",
            "",
            "![left line trends](left_line_trends.png)",
            "",
            "![overall scatter trends](overall_scatter_trends.png)",
            "",
            "![right scatter trends](right_scatter_trends.png)",
            "",
            "![left scatter trends](left_scatter_trends.png)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Ours and HaWoR HOT3D per-seq trend agreement.")
    parser.add_argument("--ours-report", type=Path, required=True)
    parser.add_argument("--hawor-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs, ours_by_seq, hawor_by_seq = load_aligned_rows(args.ours_report, args.hawor_dir)
    rows = metric_rows(seqs, ours_by_seq, hawor_by_seq)
    summaries = summarize(rows)

    write_csv(
        out_dir / "per_seq_metrics.csv",
        rows,
        ["split", "seq", "metric", "ours", "hawor", "diff", "ratio"],
    )
    write_csv(
        out_dir / "trend_summary.csv",
        summaries,
        [
            "split",
            "metric",
            "n",
            "pearson",
            "spearman",
            "ours_mean",
            "hawor_mean",
            "diff_mean",
            "ratio_mean",
            "ours_worse_count",
            "top3_ours",
            "top3_hawor",
            "top3_overlap",
        ],
    )
    payload = {
        "seqs": seqs,
        "ours_report": str(args.ours_report.resolve()),
        "hawor_dir": str(args.hawor_dir.resolve()),
        "summary": summaries,
        "per_seq_metrics": rows,
    }
    (out_dir / "trend_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    plot_trends(out_dir, rows, seqs)
    write_markdown(out_dir / "README.md", seqs, summaries)

    print(f"wrote {out_dir / 'README.md'}")
    print(f"wrote {out_dir / 'trend_summary.csv'}")
    print(f"wrote {out_dir / 'per_seq_metrics.csv'}")
    for row in summaries:
        if row["split"] in {"overall", "right"} and row["metric"] in {"MPJPE abs", "MPJPE root", "PA-MPJPE", "Transl. L2"}:
            print(
                row["split"],
                row["metric"],
                f"pearson={row['pearson']:.3f}" if row["pearson"] is not None else "pearson=",
                f"spearman={row['spearman']:.3f}" if row["spearman"] is not None else "spearman=",
                f"ratio={row['ratio_mean']:.2f}",
                f"top3_ours={row['top3_ours']}",
                f"top3_hawor={row['top3_hawor']}",
            )


if __name__ == "__main__":
    main()
