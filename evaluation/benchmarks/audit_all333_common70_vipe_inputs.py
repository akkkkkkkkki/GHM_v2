"""Explain common70 reproduction differences without changing the all333 inputs."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from script.eval_metrics.run_fullbig450k_all333_world import (
    BASE, DEFAULT_OUTPUT, COMMON70, VIPE, read, require, signature, write,
)
from script.eval_metrics.score_fullbig450k_all333_world import (
    GT, GT_CACHE, SCOPES, load, load_eval_sample, camera_points_to_c0,
    native_c0, score, metric_deltas,
)
from script.eval_metrics.model_metrics import _get_mano_endecoder


def main():
    torch.set_num_threads(1)
    output = DEFAULT_OUTPUT / "common70_vipe_input_audit.json"
    require(not output.exists(), "Audit already exists")
    reference = read(COMMON70)
    rows = []
    for seq in reference["seqs"]:
        old = BASE / f"outputs/handflow_hot3d_common70_shared_ours_yolo/seq_{seq}/vipe.npz"
        new = VIPE / f"seq_{seq}/vipe.npz"
        with np.load(old) as f:
            a = f["c2w"].copy()
        with np.load(new) as f:
            b = f["c2w"].copy()
        ra, rb = np.linalg.inv(a[:1].astype(np.float64)) @ a, np.linalg.inv(b[:1].astype(np.float64)) @ b
        rows.append(dict(seq=seq, old_source=signature(old), new_source=signature(new),
                         c2w_exactly_equal=np.array_equal(a, b),
                         max_abs_c2w_difference=float(np.max(np.abs(a-b))),
                         max_relative_camera_translation_difference_mm=float(1000*np.linalg.norm(ra[:, :3, 3]-rb[:, :3, 3], axis=-1).max()),
                         max_relative_rotation_frobenius_difference=float(np.linalg.norm(ra[:, :3, :3]-rb[:, :3, :3], axis=(-2,-1)).max())))
    report = read(DEFAULT_OUTPUT / "ghm_only/report.json")
    failed = [x for x in report["common70_reproduction"]["per_seq_checks"] if not x["passed"]]
    replay = DEFAULT_OUTPUT / "reference_camera_replay/seq_313/predict_output.pt"
    replay_result = None
    if replay.is_file():
        s = load_eval_sample(GT / "seq_313.h5")
        g = load(GT_CACHE / "seq_313.pt")
        gt = camera_points_to_c0(g["joints"].float()[None], torch.as_tensor(s["T_w2c_raw"]).float()[None])[0]
        ref = next(r for r in reference["per_seq"] if r["seq"] == "313")
        with np.load(ref["mask_path"]) as f:
            mask = torch.from_numpy(f["common_valid"].copy()).bool()
        decoder = _get_mano_endecoder(ROOT / "assets/mano_v1_2", torch.device("cpu"))
        points, _ = native_c0(load(replay), decoder)
        metrics = score(points, gt, mask)
        replay_result = dict(seq="313", prediction=signature(replay),
                             explanation="Same new detector sample and checkpoint; only restored the historical common70 ViPE camera for this diagnostic",
                             scores=metrics,
                             checks={s: metric_deltas(metrics[s], ref["matched"]["ghm_vipe"][s], 0.001) for s in SCOPES})
    result = dict(sequences=len(rows), exactly_equal_camera_arrays=sum(r["c2w_exactly_equal"] for r in rows),
                  nonidentical_camera_arrays=sum(not r["c2w_exactly_equal"] for r in rows),
                  ghm_gt_reproduces_exactly=all(c["metrics"][k]["delta_mm"] == 0 for c in report["common70_reproduction"]["aggregate_checks"]["ghm_gt"].values() for k in ("w", "wa")),
                  failed_per_sequence_checks=len(failed), failed_sequences=len({r["seq"] for r in failed}),
                  all333_input_policy="Kept the requested all333 ViPE caches; did not replace them to force paper reproduction",
                  controlled_replay=replay_result, per_seq=rows)
    write(output, result)
    print({k: v for k, v in result.items() if k not in ("per_seq", "controlled_replay")})
    if replay_result:
        print("Controlled historical-camera replay:", replay_result["checks"])


if __name__ == "__main__":
    main()
