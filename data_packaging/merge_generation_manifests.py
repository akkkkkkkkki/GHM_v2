#!/usr/bin/env python3
"""Merge compatible generation manifests while removing duplicate entries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--comparison-protocol", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.manifest]
    condition_sets = [
        {str(entry["condition_id"]) for entry in payload["entries"]}
        for payload in payloads
    ]
    if any(value != condition_sets[0] for value in condition_sets[1:]):
        raise ValueError("Input manifests do not contain identical condition sets")

    entries: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for payload in payloads:
        for entry in payload["entries"]:
            key = (
                str(entry["method"]),
                str(entry["condition_id"]),
                str(entry["rollout_id"]),
            )
            if key in seen:
                continue
            seen.add(key)
            entries.append(entry)

    output = {
        **payloads[0],
        "comparison_protocol": args.comparison_protocol,
        "entries": entries,
        "merge_audit": {
            "source_manifests": [str(path.resolve()) for path in args.manifest],
            "condition_count": len(condition_sets[0]),
            "entry_count": len(entries),
            "methods": sorted({str(entry["method"]) for entry in entries}),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output["merge_audit"], indent=2, ensure_ascii=False))
    print(f"Manifest: {args.output.resolve()}")


if __name__ == "__main__":
    main()
