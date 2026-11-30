"""Read-only all333 timestamp feasibility audit; emits a new diagnostic JSON."""
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig450k_all333_world import (
    SELECTION, SHARED, VIDEO, HAWOR_PREDICTIONS, read, selected_seqs, write,
)
from script.eval_metrics.hawor_camera_timestamps import timestamp_join


def main():
    output = SHARED / "fullbig450k_all333_native_world_official_v7/timestamp_feasibility.json"
    if output.exists():
        raise FileExistsError(output)
    cache, problems, rows = {}, [], []
    for seq in selected_seqs(SELECTION):
        p = SHARED / f"fullbig450k_all333_inputs_snapshot/seq_{seq}/inputs/detector/sample.pt"
        data = torch.load(p, map_location="cpu", weights_only=False)
        meta = data["meta"]
        recording = meta["hot3d_sequence_id"]
        if recording not in cache:
            with (VIDEO / recording / "tt_list.pkl").open("rb") as f:
                cache[recording] = np.asarray(pickle.load(f), dtype=np.int64)
        full = cache[recording]
        clip = np.asarray(meta["raw_timestamp_ns"], dtype=np.int64)
        row = dict(seq=seq, recording=recording, clip_range=clip[[0, -1]].tolist(),
                   export_range=full[[0, -1]].tolist())
        try:
            join = timestamp_join(clip, full)
            row["interpolated_frames"] = sum(not x for x in join["exact"])
        except ValueError as e:
            outside = (clip < full[0]) | (clip > full[-1])
            prediction = torch.load(HAWOR_PREDICTIONS / f"seq_{seq}/predict_output.pt", map_location="cpu", weights_only=False)
            row.update(error=str(e), outside_clip_indices=np.where(outside)[0].tolist(),
                       outside_offset_ms=np.where(clip[outside] < full[0], clip[outside] - full[0], clip[outside] - full[-1]).tolist(),
                       affected_predicted_hand_frames=int(prediction["valid"][outside].sum()))
            row["outside_offset_ms"] = [v / 1e6 for v in row["outside_offset_ms"]]
            problems.append(row)
        rows.append(row)
    result = dict(total=len(rows), problems=problems, per_seq=rows)
    write(output, result)
    print(json.dumps(problems, indent=2), flush=True)


if __name__ == "__main__":
    main()
