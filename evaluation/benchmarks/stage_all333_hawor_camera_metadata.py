"""Snapshot small camera metadata (not images) for local all333 timestamp auditing."""
import pickle
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig450k_all333_world import DEFAULT_OUTPUT, read, require, signature, sha, write


def main():
    output = DEFAULT_OUTPUT / "camera_metadata_snapshot"
    require(not output.exists(), "Metadata snapshot already exists")
    manifest = read(DEFAULT_OUTPUT / "run_manifest.json")
    output.mkdir()
    rows = []
    for item in manifest["inputs"]:
        source = Path(item["path"])
        if source.name not in ("tt_list.pkl", "head_pose.pkl", "ego_extrinsics.pkl"):
            continue
        require(signature(source) == item, "Camera source changed since inference preflight")
        target = output / source.parent.name / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(source, target)
        require(sha(target) == item["sha256"], "Copy mismatch")
        rows.append(dict(source=item, copy=signature(target)))
        if source.name == "tt_list.pkl":
            images = sorted(p.name for p in (source.parent / "extracted_images").glob("*.jpg"))
            with source.open("rb") as f:
                timestamps = np.asarray(pickle.load(f))
            require(len(images) == len(timestamps), "Timestamp/image count mismatch")
            write(target.parent / "image_index.json", dict(source_directory=str(source.parent / "extracted_images"),
                  image_names=images, count=len(images)))
    write(output / "snapshot_manifest.json", dict(source_manifest=signature(DEFAULT_OUTPUT / "run_manifest.json"), files=rows))
    print(f"Camera metadata copied and verified: {len(rows)} files", flush=True)


if __name__ == "__main__":
    main()
