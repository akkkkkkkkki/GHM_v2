#!/usr/bin/env python3
"""Run HaWoR's released HOT3D evaluator without its GT-validity track gate.

The released script intersects every input track with GT MANO validity.  That
is appropriate for its GT-frustum evaluation tracks, but leaks GT visibility
when the tracks come from a detector.  This wrapper applies a small,
version-checked in-memory patch and leaves the external HaWoR checkout intact.
"""

from __future__ import annotations

import sys
from pathlib import Path


PARSER_ANCHOR = 'parser.add_argument("--gen_hand_mask", action="store_true")'
PARSER_REPLACEMENT = (
    PARSER_ANCHOR
    + '\nparser.add_argument("--predicted_tracks", action="store_true")'
)
VALIDITY_ANCHOR = "        valid = valid & trk_mano_valid"
VALIDITY_REPLACEMENT = (
    "        if not args.predicted_tracks:\n"
    "            valid = valid & trk_mano_valid"
)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: run_hawor_hot3d_predicted_tracks.py OFFICIAL_SCRIPT [ARGS ...]"
        )
    official_script = Path(sys.argv.pop(1)).expanduser().resolve()
    source = official_script.read_text(encoding="utf-8")
    if source.count(PARSER_ANCHOR) != 1 or source.count(VALIDITY_ANCHOR) != 1:
        raise RuntimeError(
            "Released HaWoR evaluator changed; refusing to apply an unverified patch"
        )
    source = source.replace(PARSER_ANCHOR, PARSER_REPLACEMENT)
    source = source.replace(VALIDITY_ANCHOR, VALIDITY_REPLACEMENT)
    sys.argv[0] = str(official_script)
    namespace = {
        "__file__": str(official_script),
        "__name__": "__main__",
        "__package__": None,
        "__cached__": None,
    }
    exec(compile(source, str(official_script), "exec"), namespace)


if __name__ == "__main__":
    main()
