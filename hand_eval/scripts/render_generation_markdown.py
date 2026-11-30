#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hand_eval.generation.pipeline import write_summary_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render summary.md from an existing generation report.json."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to summary.md next to report.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = args.report.expanduser().resolve()
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else report_path.with_name("summary.md")
    )
    artifacts = report.setdefault("artifacts", {})
    if not isinstance(artifacts, dict):
        raise TypeError("report.artifacts must be an object")
    artifacts["summary_markdown"] = str(output_path)
    write_summary_markdown(output_path, report)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Markdown: {output_path}")


if __name__ == "__main__":
    main()
