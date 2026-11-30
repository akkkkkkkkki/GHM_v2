# Full-big 450K all333 native-world evaluation

Run from `gen_hand` on a GPU notebook with the full HOT3D video export mounted.
This does not train, change checkpoints, or edit the paper.

```bash
bash script/0923_fullbig450k_all333_native_world.sh --dry-run
EVAL_GPU_IDS=0,1,2,3,5,6,7 bash script/0923_fullbig450k_all333_native_world.sh
# Resume only this exact manifest, config, checkpoint, and code:
EVAL_GPU_IDS=0,1,2,3,5,6,7 bash script/0923_fullbig450k_all333_native_world.sh --resume
```

The checkpoint is pinned to `official_v7_best3/step00450000.ckpt` of run
`0917_xperience_holoassist_full_big_no_latentact_20260917_171017`. There is no
`last.ckpt`, MLP8, train263, or sequence-finetuning fallback. The run's resolved
config is used; reconstruction kp2d input must be disabled. Both camera conditions
use direct regression, the same per-clip seed, and identical detector inputs.

On notebook `17e3ab62-e554-402d-8ca7-bcd6a94a8644`, the old detector run is a
symlink into an unmounted `robot-body` archive. Its 333 `sample.pt` files were
copied byte-for-byte (3.45 GiB) into a shared snapshot, without changing the old
symlink. Every copy is verified against the original SHA256 and recorded in
`input_copy_manifest.json`. For this notebook, append the following argument to
the commands above (including resume):

```bash
--detector-root /inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/fullbig450k_all333_inputs_snapshot
```

The one-time copy helper is `script/eval_metrics/stage_fullbig450k_all333_inputs.py`;
it runs on the machine that can read the original archive and refuses overwrite.

Exactly 333 sequence IDs come from `hot3d333_official_v7/ours_all333.json`.
Old-model predictions are never reused. Each GHM output is offset-aware direct
C0 MANO geometry, decoded with an empty GT-anchor dictionary. Only GT target
geometry is transformed using official-v7 extrinsics.

HaWoR reuses camera-space predictions and SLAM caches, with the timestamp-corrected
evaluator. Within-chunk interpolation is bounded to 100 ms; cross-chunk interpolation
and extrapolation fail. The released per-1000-frame-chunk fixed GT SE(3) alignment
is retained and disclosed. No GT-free stitching claim is made.

Output root:
`outputs/shared_detector_eval/fullbig450k_all333_native_world_official_v7/`
(relative to the workspace, not `gen_hand`).

- `run_manifest.json`: explicit sequences, checkpoint/config/content hashes, input
  hashes, effective config, inference fingerprint and evaluation-code hashes.
- `runtime/`: worker software/GPU details and checkpoint loading diagnostics.
- `predictions/{ghm_gt,ghm_vipe}/seq_*/`: separate newly generated predictions,
  direct inference metadata and paired-completion records.
- `hawor/report.json`, `hawor/world_geometry*/`: freshly scored timestamp-corrected
  native SLAM report and per-frame world geometry for refitting on any common mask.
- `masks/seq_*.npz`: official validity, detector protocol, each method's support,
  three-method intersection, and frozen common70 support where applicable.
- `per_seq/seq_*.json`, `report.json`, `summary.md`: Both/Left/Right W/WA,
  original-support and identical-mask metrics, counts and coverage.
- `common70_reproduction.json`: refits on the original frozen masks; compares
  per-sequence and aggregate values with the current timestamp-fixed paper report.

W fits one Sim(3) on each hand's first two valid frames; WA fits one on all its
valid frames. Aggregation weights each metric's valid hand frames. A one-frame
hand is not W-evaluable but may be WA-evaluable, so their counts remain separate.
Coverage denominators are explicitly both protocol-valid and all official-valid
hand frames. GHM GT/ViPE must both cover the complete same protocol mask; invalid
predictions cause failure rather than silently changing one branch's mask.

Common70 reproduction tolerance is 0.01 mm per sequence/hand/metric and aggregate.
A discrepancy is saved with actual/reference values and sets `paper_ready: false`;
no values or old inputs are silently substituted to force agreement. Even a passing
report retains the HaWoR per-chunk gauge caveat. Historical reports are preserved.

Tests:

```bash
/root/miniconda3/envs/genmo/bin/python -m unittest \
  script.eval_metrics.fullbig450k_all333_world_unittest \
  script.eval_metrics.hawor_camera_timestamps_unittest \
  script.eval_metrics.rescore_common70_world_matched_unittest
```
