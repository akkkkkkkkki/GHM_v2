# Read-only RGB repairs for shared-detector evaluation

The evaluation can use a sparse, writable RGB overlay without changing the
shared `mano-hand` dataset or copying all its images. Add this option to the
existing `script/eval_metrics/eval_ckpt_shared_detector.py` command:

```bash
--rgb-overlay-root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/rgb_repairs
```

Keep the other evaluation arguments unchanged. Do not add `--force-frontend`
or `--force-baselines` just to enable repairs, and do not delete existing caches.
For the first repaired run, use the full evaluation command, not `--metrics-only`
or `--baselines-only`: those modes bypass rebuilding the shared frontends.
The layout is `<root>/<dataset>/<split>/seq_N/000094.png`: a repaired frame takes
precedence; all other frames keep their normal source paths.

The top-level command propagates this setting to its detector and baseline
subprocesses, including those launched with an isolated environment. Standalone
evaluation scripts using `prepare_image_paths` can instead be launched with
`GEN_HAND_EVAL_RGB_OVERLAY_ROOT` set to the same directory. This is opt-in and does
not change the training data resolver or the default shared dataset root.

## Prepared HOT3D repair

`hot3d/test/seq_24/000094.png` through `000127.png` (34 frames) were zero bytes.
The local overlay contains only these 34 images and `repair_manifest.json`.
They were recovered from the existing `P0001_a68492d5` export by matching each
H5 `meta/raw_timestamp_ns` to `tt_list.pkl`, giving JPEG indices 515 through 548.
All 116 readable original frames passed an alignment check against their
timestamp-matched JPEGs (mean absolute pixel differences approximately 0.88–1.02
on the 0–255 scale).

These are **JPEG-derived repairs**, not a lossless recovery of the original PNGs.
The manifest records the source paths, timestamps, source/output SHA-256 hashes,
and alignment comparisons. Retain it with evaluation results. Original H5,
shared RGB, and export files are not modified.

Reproduce or verify the repair from the repository root:

```bash
python script/repair_hot3d_rgb_overlay.py \
  --source-h5 /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world/hot3d/test/seq_24.h5 \
  --readonly-rgb-root /inspire/dataset/mano-hand/rgb \
  --export-root /inspire/qb-ilm2/project/robot-dna/public/qiuyang/hot3d_testset_export \
  --overlay-root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/rgb_repairs
```

The repair utility validates the entire sequence before publishing. Identical
reruns preserve existing output files and their timestamps; an unrecognized or
modified overlay is rejected, not overwritten. Run it before evaluation, and
do not edit the overlay while evaluation is active.

## Cache behavior

- Detector cache checks include resolved image paths and file size/mtime.
- HaMeR caches and HaWoR/WiLoR per-sequence metric caches include the active
  sequence's overlay signature, for both detector and GTBox protocols.
- Old per-run metrics cannot be promoted for a repaired sequence.
- Aggregate reports including a repaired sequence are refreshed from current
  per-sequence results. HaMeR-derived Ours inputs follow the existing frontend
  timestamp invalidation chain.
- Sequences with no overlay files retain their old cache identities. Enabling
  this repair alone does not invalidate the other 332 sequences. Other existing
  reasons for a cache miss (such as the earlier v1-to-v2 frontend migration)
  remain applicable.

## Ours full-image PRoPE / DINO sidecars

The shared launcher now attaches full-image features before Ours regression or
diffusion inference. This is required for checkpoints trained with
`full_image_condition.feature_backend: sidecar`; the training prefetch loader
is not running inside the evaluation worker.

Ours `image_paths` uses the same RGB resolver and repair overlay as the hand
frontends. Existing compatible DINO sidecar entries are read without modifying
the training LMDB. Readable frames missing from that sidecar (including repaired
frames and previously unavailable records) are encoded with the model's frozen
DINO, with batches capped at 16 for an evaluation GPU. Only these missing-frame
features are stored under `<output-root>/eval_out/full_image_eval/v1`.
The supplemental feature cache is shared across Detector/GTBox and checkpoint
run tags when the DINO namespace and image signatures match. PRoPE is not
disabled and no dummy feature-complete flag is used.

Logs report `sidecar`, `eval-cache`, and `encoded` frame counts. With the current
training sidecar, repaired `seq_24` has 93 sidecar hits and 57 supplementary
frames. These comprise the missing tail and repaired frames; they are not 57
additional broken images. BF16 sidecar values are converted to the inference
conditioner's dtype before use.

The Ours inference-code fingerprint changes for this fix, so incompatible Ours
prediction caches are invalidated. It does not invalidate shared detector,
HaMeR, HaWoR, or WiLoR caches. Keep the same full evaluation command and the RGB
overlay option; no additional launcher or force option is needed.

Validation (in the `genmo` environment):

```bash
python -m unittest \
  script.eval_metrics.full_image_eval_unittest \
  script.eval_metrics.rgb_overlay_unittest \
  script.repair_hot3d_rgb_overlay_unittest \
  script.eval_metrics.baseline_sequence_cache_unittest \
  script.eval_metrics.shared_detector_protocol_unittest \
  script.eval_metrics.eval_ckpt_shared_detector_unittest
```
