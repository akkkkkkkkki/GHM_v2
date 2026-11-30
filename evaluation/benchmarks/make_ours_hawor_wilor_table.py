from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from script.eval_metrics.model_metrics import PSEUDO_WORLD_ALIGNMENT_SCHEMA  # noqa: E402


DEFAULT_BASELINE_PREFIX = "image_baselines_full6_hot3dv4_rand12_seed20260626"
DEFAULT_HOT3D_HAWOR_JSON = "wilor_hot3d_existing_ours_all12_vs_hawor.json"
DEFAULT_HOT3D_WILOR_JSON = "wilor_hot3d_existing_ours_all12_both.json"

DATASETS = (
    ("hot3d", "test", "HOT3D/test"),
    ("hot3d", "train", "HOT3D/train"),
    ("h2o", "test", "H2O/test"),
    ("oakink2clip", "val", "OakInk2Clip/val"),
    ("taco", "test", "TACO/test"),
    ("arctic", "train", "ARCTIC/train"),
    ("egodex", "test", "EgoDex/test"),
)
DEFAULT_DATASET_SPLITS: dict[str, str] = {}
for _dataset, _split, _ in DATASETS:
    DEFAULT_DATASET_SPLITS.setdefault(_dataset, _split)
DEFAULT_DATASET_LABELS = {(dataset, split): label for dataset, split, label in DATASETS}
VALID_SPLITS = {"train", "val", "test"}

METRICS = (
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


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def parse_dataset_specs(raw_specs: list[str] | None) -> list[tuple[str, str, str]]:
    if not raw_specs:
        return list(DATASETS)

    selected: list[tuple[str, str, str]] = []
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
                raise ValueError(f"Expected dataset[:split] with split in {sorted(VALID_SPLITS)}, got {spec!r}")
            key = (dataset, split)
            if key not in seen:
                selected.append((dataset, split, DEFAULT_DATASET_LABELS.get(key, f"{dataset}/{split}")))
                seen.add(key)
    if not selected:
        raise ValueError("--datasets selected no datasets")
    return selected


def find_ours_json(reports_dir: Path, prefix: str, dataset: str, split: str) -> Path:
    candidates = (
        reports_dir / f"{prefix}_{dataset}_{split}_ours_with_mpvpe.json",
        reports_dir / f"{prefix}_{dataset}_{split}_ours.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing Ours report. Tried: {[str(path) for path in candidates]}")


def normalized_seqs(payload: dict[str, Any]) -> list[str]:
    seqs = payload.get("seqs")
    if not isinstance(seqs, list):
        return []
    return [str(seq).removeprefix("seq_") for seq in seqs]


def weighted_subset_aggregate(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    resolved_rows = []
    for row in rows:
        resolved = row.get(method) if method in row and isinstance(row[method], dict) else row
        resolved_rows.append(resolved)
    valid_total = sum(int(row.get("valid_hand_frames", 0) or 0) for row in resolved_rows)
    accel_total = sum(int(row.get("valid_accel_triplets", 0) or 0) for row in resolved_rows)
    rte_total = sum(int(row.get("valid_rte_frames", 0) or 0) for row in resolved_rows)
    w_total = sum(int(row.get("w_valid_hand_frames", 0) or 0) for row in resolved_rows)
    wa_total = sum(int(row.get("wa_valid_hand_frames", 0) or 0) for row in resolved_rows)
    keys = {key for _, key in METRICS}
    aggregate: dict[str, Any] = {
        "valid_hand_frames": valid_total,
        "valid_accel_triplets": accel_total,
        "valid_rte_frames": rte_total,
        "w_valid_hand_frames": w_total,
        "wa_valid_hand_frames": wa_total,
    }
    for key in keys:
        numerator = 0.0
        denominator = 0
        if key == "cam_accel_error_mps2":
            weight_key = "valid_accel_triplets"
        elif key == "cam_rte_percent":
            weight_key = "valid_rte_frames"
        elif key == "w_mpjpe_mm":
            weight_key = "w_valid_hand_frames"
        elif key == "wa_mpjpe_mm":
            weight_key = "wa_valid_hand_frames"
        else:
            weight_key = "valid_hand_frames"
        for row in resolved_rows:
            value = row.get(key)
            valid = int(row.get(weight_key, 0) or 0)
            if value is None or valid <= 0:
                continue
            numerator += float(value) * valid
            denominator += valid
        aggregate[key] = numerator / denominator if denominator else None
    return aggregate


def aggregate_from_report(
    path: Path,
    method: str,
    selected_seqs: list[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    payload = load_json(path)
    if payload.get("world_alignment_schema") != PSEUDO_WORLD_ALIGNMENT_SCHEMA:
        raise ValueError(f"{path} uses a stale or missing W/WA alignment schema")
    report_seqs = normalized_seqs(payload)
    aggregate = payload.get("aggregate")
    if not isinstance(aggregate, dict):
        raise KeyError(f"{path} has no aggregate object")
    if method in aggregate and isinstance(aggregate[method], dict):
        aggregate = aggregate[method]
    effective_seqs = report_seqs
    if selected_seqs is not None and report_seqs != selected_seqs:
        missing = [seq for seq in selected_seqs if seq not in set(report_seqs)]
        if missing:
            raise ValueError(f"{path} is missing requested seqs: {missing}")
        per_seq = payload.get("per_seq")
        if not isinstance(per_seq, list):
            raise ValueError(f"{path} is a seq superset but has no per_seq rows for subsetting")
        rows_by_seq = {
            str(row.get("seq", "")).removeprefix("seq_"): row
            for row in per_seq
            if isinstance(row, dict)
        }
        missing_rows = [seq for seq in selected_seqs if seq not in rows_by_seq]
        if missing_rows:
            raise ValueError(f"{path} has no per_seq metrics for requested seqs: {missing_rows}")
        aggregate = weighted_subset_aggregate([rows_by_seq[seq] for seq in selected_seqs], method)
        effective_seqs = list(selected_seqs)
    return aggregate, effective_seqs


def assert_same_seqs(dataset_label: str, seqs_by_method: dict[str, list[str]]) -> None:
    missing = [method for method, seqs in seqs_by_method.items() if not seqs]
    if missing:
        raise ValueError(
            f"Missing seq metadata for {dataset_label}: {missing}. "
            "Pass --allow-seq-mismatch only if you intentionally want to compare unverified sample sets."
        )
    seq_lists = list(seqs_by_method.values())
    if all(seqs == seq_lists[0] for seqs in seq_lists[1:]):
        return
    details = ", ".join(f"{method.lower()}={seqs}" for method, seqs in seqs_by_method.items())
    raise ValueError(
        f"Seq mismatch for {dataset_label}: {details}. "
        "Pass --allow-seq-mismatch only if you intentionally want to compare different sample sets."
    )


def method_row(method: str, aggregate: dict[str, Any], source: Path) -> dict[str, Any]:
    row = {
        "method": method,
        "valid": aggregate.get("valid_hand_frames"),
        "source": source,
    }
    for _, key in METRICS:
        row[key] = aggregate.get(key)
    return row


def baseline_paths_for_dataset(
    reports_dir: Path,
    baseline_prefix: str,
    dataset: str,
    split: str,
    hot3d_hawor_json: str | None,
    hot3d_wilor_json: str | None,
) -> tuple[Path, Path]:
    generic = (
        reports_dir / f"{baseline_prefix}_{dataset}_{split}_hawor_image_baseline.json",
        reports_dir / f"{baseline_prefix}_{dataset}_{split}_wilor_image_baseline.json",
    )
    if dataset != "hot3d" or split != "test" or all(path.is_file() for path in generic):
        return generic
    if hot3d_hawor_json is None and hot3d_wilor_json is None:
        return generic
    if hot3d_hawor_json is None or hot3d_wilor_json is None:
        raise ValueError(
            "Legacy HOT3D baseline fallback requires both --hot3d-hawor-json "
            "and --hot3d-wilor-json."
        )
    return reports_dir / hot3d_hawor_json, reports_dir / hot3d_wilor_json


def collect_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    reports_dir = args.reports_dir.resolve()
    rows_by_dataset: dict[str, list[dict[str, Any]]] = {}

    for dataset, split, label in parse_dataset_specs(args.dataset_specs):
        ours_path = find_ours_json(reports_dir, args.ours_prefix, dataset, split)
        ours_agg, ours_seqs = aggregate_from_report(ours_path, "aggregate")

        hawor_path, wilor_path = baseline_paths_for_dataset(
            reports_dir,
            args.baseline_prefix,
            dataset,
            split,
            args.hot3d_hawor_json,
            args.hot3d_wilor_json,
        )
        hawor_method = (
            "hawor"
            if args.hot3d_hawor_json is not None
            and hawor_path.name == args.hot3d_hawor_json
            else "aggregate"
        )
        hawor_agg, hawor_seqs = aggregate_from_report(hawor_path, hawor_method, selected_seqs=ours_seqs)
        wilor_agg, wilor_seqs = aggregate_from_report(wilor_path, "aggregate", selected_seqs=ours_seqs)

        report_rows = [method_row("Ours", ours_agg, ours_path)]
        seqs_by_method = {"Ours": ours_seqs}
        if args.hamer_prefix is not None:
            hamer_path = reports_dir / f"{args.hamer_prefix}_{dataset}_{split}_hamer.json"
            hamer_agg, hamer_seqs = aggregate_from_report(hamer_path, "aggregate")
            report_rows.append(method_row("HaMeR", hamer_agg, hamer_path))
            seqs_by_method["HaMeR"] = hamer_seqs
        report_rows.extend(
            [
                method_row("HaWoR", hawor_agg, hawor_path),
                method_row("WiLoR", wilor_agg, wilor_path),
            ]
        )
        seqs_by_method.update({"HaWoR": hawor_seqs, "WiLoR": wilor_seqs})

        if not args.allow_seq_mismatch:
            assert_same_seqs(label, seqs_by_method)

        rows_by_dataset[label] = report_rows

    return rows_by_dataset


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric_ranks(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    values = []
    for row in rows:
        value = as_float(row.get(key))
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


def fmt_value(value: Any, key: str | None = None) -> str:
    number = as_float(value)
    if number is None:
        return "n/a"
    precision = 3 if key in HIGHER_IS_BETTER else 2
    return f"{number:.{precision}f}"


def fmt_valid(value: Any) -> str:
    number = as_float(value)
    if number is None:
        return "n/a"
    return str(int(round(number)))


def ranked_md(value: Any, rank: int | None, key: str | None = None) -> str:
    text = fmt_value(value, key)
    if rank == 1:
        return f"<b>{text}</b>"
    if rank == 2:
        return f"<u>{text}</u>"
    return text


def table_html(rows_by_dataset: dict[str, list[dict[str, Any]]], title: str, run: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"Run: `{run}`",
        "",
        (
            "Abs/root/PA metrics use each moving camera frame Ct. W/WA (GT-ext C0) are "
            "evaluator-side diagnostics: both prediction and GT are transformed from every "
            "Ct into the fixed first raw-camera frame C0 using time-varying GT camera "
            "extrinsics (`T_w2c_raw`, with `T_w2c` only as a legacy fallback). They are "
            "not native-C0/world predictions. One independent sequence-wide Sim(3) is "
            "fitted per hand: W fits each hand's first two valid frames and WA fits all "
            "valid frames for that hand. "
            "Geometry is mm; Cam RTE is %; acceleration is m/s²; "
            "PA-AUC is unitless in [0,1]. Arrows show ranking direction. **Bold** = best, "
            "<u>underlined</u> = second best within each dataset."
        ),
        "",
        "<table>",
        "<thead><tr><th>Dataset</th><th>Method</th><th>Valid</th>",
    ]
    lines[-1] += "".join(f"<th>{html.escape(name)}</th>" for name, _ in METRICS) + "</tr></thead>"
    lines.append("<tbody>")

    for dataset_label, rows in rows_by_dataset.items():
        ranks_by_metric = {key: metric_ranks(rows, key) for _, key in METRICS}
        for index, row in enumerate(rows):
            cells = []
            if index == 0:
                cells.append(f'<td rowspan="{len(rows)}"><b>{html.escape(dataset_label)}</b></td>')
            cells.append(f"<td>{html.escape(row['method'])}</td>")
            cells.append(f'<td align="right">{fmt_valid(row.get("valid"))}</td>')
            for _, key in METRICS:
                rank = ranks_by_metric[key].get(row["method"])
                cells.append(f'<td align="right">{ranked_md(row.get(key), rank, key)}</td>')
            lines.append("<tr>" + "".join(cells) + "</tr>")

    lines.extend(["</tbody>", "</table>", "", "## Source Files", ""])
    for dataset_label, rows in rows_by_dataset.items():
        for row in rows:
            lines.append(f"- {dataset_label} {row['method']}: `{row['source']}`")
    lines.append("")
    return "\n".join(lines)


def inline_code_to_html(text: str) -> str:
    parts = text.split("`")
    rendered = []
    for index, part in enumerate(parts):
        escaped = html.escape(part)
        if index % 2:
            rendered.append(f"<code>{escaped}</code>")
        else:
            rendered.append(escaped)
    return "".join(rendered)


def standalone_html(md_html: str, title: str) -> str:
    lines = md_html.splitlines()
    heading = title
    intro: list[str] = []
    source_items: list[str] = []
    table_lines: list[str] = []
    in_table = False
    in_sources = False

    for line in lines:
        if line.startswith("# "):
            heading = line[2:]
            continue
        if line.startswith("<table>"):
            in_table = True
        if in_table:
            table_lines.append(line)
            if line.startswith("</table>"):
                in_table = False
            continue
        if line.startswith("## Source Files"):
            in_sources = True
            continue
        if in_sources:
            if line.startswith("- "):
                source_items.append(line[2:])
            continue
        if line.strip():
            intro.append(line)

    intro_html = "\n".join(f"<p>{inline_code_to_html(line)}</p>" for line in intro)
    table_html_text = "\n".join(table_lines)
    sources_html = "\n".join(f"<li>{inline_code_to_html(item)}</li>" for item in source_items)
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#111827;}}
h1{{font-size:22px;margin:0 0 10px;}}
table{{border-collapse:collapse;width:100%;font-size:13px;}}
th,td{{border:1px solid #d1d5db;padding:7px 9px;}}
th{{background:#f3f4f6;}}
tbody tr:nth-child(6n+1),tbody tr:nth-child(6n+2),tbody tr:nth-child(6n+3){{background:#fcfcfd;}}
code{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;}}
ul{{font-size:12px;line-height:1.45;}}
</style>
</head>
<body>
<h1>{html.escape(heading)}</h1>
{intro_html}
{table_html_text}
<h2>Source Files</h2>
<ul>
{sources_html}
</ul>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Ours/HaMeR/HaWoR/WiLoR paper-style metric tables from report JSON files."
    )
    parser.add_argument("--ours-prefix", required=True, help="Prefix for reports/<prefix>_<dataset>_<split>_ours*.json.")
    parser.add_argument("--baseline-prefix", default=DEFAULT_BASELINE_PREFIX)
    parser.add_argument(
        "--hamer-prefix",
        default=None,
        help="Optional prefix for reports/<prefix>_<dataset>_<split>_hamer.json. Omit for a three-method table.",
    )
    parser.add_argument("--reports-dir", type=Path, default=ROOT_DIR / "reports")
    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="dataset_specs",
        action="append",
        help="Dataset list for the table, e.g. --datasets hot3d,h2o or --dataset oakink2clip:val.",
    )
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-html", type=Path)
    parser.add_argument("--title", default=None)
    parser.add_argument("--run", default=None, help="Display run name. Defaults to --ours-prefix.")
    parser.add_argument(
        "--hot3d-hawor-json",
        default=None,
        help=(
            "Explicit legacy HOT3D/test HaWoR report fallback. Disabled by default "
            "so v4 tables cannot silently reuse an older GT protocol."
        ),
    )
    parser.add_argument(
        "--hot3d-wilor-json",
        default=None,
        help=(
            "Explicit legacy HOT3D/test WiLoR report fallback. Must be supplied "
            "together with --hot3d-hawor-json."
        ),
    )
    parser.add_argument("--allow-seq-mismatch", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports_dir = args.reports_dir.resolve()
    methods_slug = "ours_hamer_hawor_wilor" if args.hamer_prefix is not None else "ours_hawor_wilor"
    out_md = args.out_md or reports_dir / f"{args.ours_prefix}_{methods_slug}_paper_table.md"
    out_html = args.out_html or reports_dir / f"{args.ours_prefix}_{methods_slug}_paper_table.html"
    rows_by_dataset = collect_rows(args)
    run = args.run or args.ours_prefix
    title = args.title or (
        "Ours vs HaMeR vs HaWoR vs WiLoR" if args.hamer_prefix is not None else "Ours vs HaWoR vs WiLoR"
    )
    md_text = table_html(rows_by_dataset, title, run)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(standalone_html(md_text, title), encoding="utf-8")
    print(out_md)
    print(out_html)


if __name__ == "__main__":
    main()
