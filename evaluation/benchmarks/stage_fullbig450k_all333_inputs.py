"""Copy only the explicitly selected detector sample files across mount boundaries."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig450k_all333_world import (
    DETECTOR, SELECTION, SHARED, require, selected_seqs, signature, sha, write,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=SHARED / "fullbig450k_all333_inputs_snapshot")
    args = parser.parse_args()
    output = args.output_root.resolve()
    require(not output.exists(), "Snapshot exists; refusing to overwrite")
    seqs = selected_seqs(SELECTION)
    output.mkdir(parents=True)
    rows = []
    for index, seq in enumerate(seqs, 1):
        source = DETECTOR / f"seq_{seq}/inputs/detector/sample.pt"
        target = output / f"seq_{seq}/inputs/detector/sample.pt"
        source_signature = signature(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        require(sha(target) == source_signature["sha256"], "Copy checksum mismatch")
        rows.append(dict(seq=seq, source=source_signature, copy=signature(target)))
        if index % 25 == 0:
            print(f"Copied and verified {index}/{len(seqs)}", flush=True)
    write(output / "input_copy_manifest.json", dict(schema="byte_identical_detector_inputs_v1", seqs=seqs,
          original_detector_root=str(DETECTOR), selection=signature(SELECTION), files=rows))
    print(output, flush=True)


if __name__ == "__main__":
    main()
