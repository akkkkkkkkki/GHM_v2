# Hand Motion Evaluation

`hand_eval` contains an implemented geometric generation evaluator and a
separate planned learned dual-hand motion embedding evaluator.

The package will live inside `gen_hand` because it depends directly on the
repository's unified HDF5 schema, MANO representation, camera conventions, and
generation output format. IMoS remains a reference for the high-level idea of
using an action-recognition feature space, but its classifier and metric code
will not be reused directly.

> Status: the geometric generation metrics described immediately below are
> implemented. The learned 128D evaluator in the remainder of this document is
> still design-only; see [PLAN.md](PLAN.md).

## Geometric Generation Metrics (implemented)

The geometric pipeline compares GenHand, LatentAct, and Hand-MDM artifacts in a
single fixed first-camera coordinate system (`camera-0`, metres internally).
It supports these version-1 metrics:

- Smoothness: absolute MANO-joint acceleration
  `||x[t-1] - 2x[t] + x[t+1]|| * fps^2` in m/s². Reports scalar summaries,
  per-joint values, normalized-time curves, and the same plots for GT.
- Trajectory similarity: mean 3D wrist distance along a monotonic DTW alignment
  against GT. Absolute `trajectory_dtw_mm` preserves path order and camera-0
  position. `trajectory_relative_dtw_mm` subtracts each trajectory's own
  resampled frame-0 wrist before DTW, with no rotation or scale alignment.
  Pointwise ADE remains a JSON/CSV diagnostic; FDE is not a headline or
  selection metric.
- Object trajectory: wrist distance to the fixed 3D object point lifted from
  the first frame, including curve MAE, minimum-distance error, and closest-time
  error.
- Contact-aligned global orientation: after resampling, prediction and GT each
  locate their own minimum wrist-object-distance frame and take one contiguous
  20-frame window centered there (boundary-shifted when needed). Root
  orientations are compared at matched normalized progress within the windows
  using SO(3) geodesic error in degrees.
- Diversity: within-condition mean pairwise distance across rollouts for wrist
  trajectory, global joints, wrist-relative articulated pose, and global
  orientation.

Best-of-20 chooses one rollout once, using absolute
`trajectory_dtw_mm` as the only selection metric. Relative DTW, object, and
contact-aligned orientation are read from that same rollout; no metric gets a
separate winner. Reports include both best-of-K absolute DTW (coverage) and the
mean absolute DTW over all K rollouts (reliability). Relative DTW is likewise
reported for the absolute-DTW winner and as a mean over all rollouts.
Smoothness is averaged over all evaluated rollouts, not only the oracle winner.

Headline metrics and best-of selection default to the right hand because that
is the common scope of dual-hand GenHand/MDM and right-only LatentAct. Per-hand
diagnostics are always saved. Use `--aggregate-hands both` when comparing only
dual-hand methods.

### Conditioning-aware comparison

Do not put every method into one fairness table: the available future
conditions differ. Run two separate protocols over the exact same H5 condition
set:

| Protocol | Include | Exclude or label separately |
| --- | --- | --- |
| Contact / no future wrist | GenHand `generation`; LatentAct with its native 3D contact input | Hand-MDM has no contact-point condition. A `wrist_valid=false` ablation is allowed only when labelled "no-wrist/no-contact MDM". |
| Oracle future wrist | GenHand `generation_wrist`; Hand-MDM with `use_wrist=true` | LatentAct, because it cannot consume the future wrist condition. |

For the oracle-wrist protocol, both models must receive the same normalized 2D
wrist sequence from the same H5. Wrist ADE and wrist-to-object trajectory then
measure condition adherence, not unconstrained trajectory generation; use
smoothness, root-relative pose, and contact-frame global orientation as the
main generation-quality metrics.

For best-of-20 and diversity, keep the condition fixed and use 20 unique random
seeds. LatentAct checkpoints configured with `stochastic: False` produce the
same sample for every seed: pass `--stochastic` to `demo_headless.py` to enable
the model's supported stochastic Gumbel sampling, or evaluate it as one
deterministic rollout and report zero diversity.

### Artifact manifest

Each `(method, condition_id, rollout_id)` is one manifest entry. Use 20 unique
rollout IDs per method and condition for the target protocol. `gt_h5`,
`gt_fps`, `gt_start_frame`, and `gt_stop_frame` must describe the same GT clip
for every method. The evaluator requires identical condition sets and verifies
the decoded GT across methods by default.

Supported adapters are:

| Adapter | Artifact |
| --- | --- |
| `genhand_pt` | retained `.work/generation/predict_output.pt` |
| `latentact_npy` | `predicted_motion.npy` plus `metadata.json` |
| `mdm_pt` | `mano_prediction_and_gt.pt` |
| `canonical_npz` | `MotionSequence.save_npz(...)` output |

See [generation_manifest.example.json](configs/generation_manifest.example.json)
for the exact schema. The normal entry point builds the manifest from existing
rollout directories and evaluates it in one command:

```bash
conda run --no-capture-output -n genmo \
  python hand_eval/scripts/run_generation_metrics.py \
  --genhand-root /path/to/genhand/rollouts \
  --latentact-root /path/to/latentact/rollouts \
  --gt-fps 30 \
  --output-dir /path/to/contact_no_wrist_metrics \
  --best-of 20 \
  --closest-frames 20
```

Run a separate oracle-wrist command with the GenHand `generation_wrist` rollout
root and `--mdm-root`; do not add LatentAct to that command. The generated
manifest is saved as `OUTPUT_DIR/generation_manifest.json` by default.

Roots can be repeated for separately stored rollout runs. The builder reads
seeds from method metadata or exact `rollout_N` parent directories. It can also
read Hand-MDM's embedded `source_path` when `metadata.json` is absent. If an
artifact has no recorded seed, it uses the neutral ID `rollout_0`; a duplicate
then fails loudly instead of silently overwriting a rollout.

### Read-only best/median rollout visualization

This command never launches GenHand, LatentAct, or another inference process.
It reads the existing manifest/report, decodes only the selected artifacts, and
writes fixed-view GT / GenHand / LatentAct videos for both the absolute-DTW best
rollout and the actual rollout nearest the median absolute DTW:

```bash
conda run --no-capture-output -n genmo \
  python hand_eval/scripts/visualize_existing_generation_rollouts.py \
  --manifest /path/to/generation_metrics/generation_manifest.json \
  --report /path/to/generation_metrics/report.json \
  --output-dir /path/to/generation_metrics/comparison_visualizations
```

By default it renders every condition shared by both methods, with `seq_53`,
`seq_619`, `seq_1363`, and `seq_3804` first. Pass `--conditions ...` to render
only an explicit subset.

All three panels share the first-frame RGB background, camera intrinsics,
normalized progress, and X-Z plot scale. The median is selected using absolute
`trajectory_dtw_mm`; relative DTW never chooses a different rollout. A
`comparison_manifest.json` records every selected rollout and recomputed score.

### Separate build and evaluation commands

The original two-stage commands remain available for debugging. Model-related
decoding must run in `genmo`:

```bash
conda run --no-capture-output -n genmo \
  python hand_eval/scripts/build_generation_manifest.py \
  --genhand-root /path/to/genhand/rollouts \
  --latentact-root /path/to/latentact/rollouts \
  --output /path/to/generation_manifest.json

conda run --no-capture-output -n genmo \
  python hand_eval/scripts/evaluate_generation.py \
  --manifest /path/to/generation_manifest.json \
  --output-dir /path/to/generation_metrics \
  --best-of 20 \
  --closest-frames 20
```

The output directory contains `report.json`, human-readable `summary.md`,
`summary.csv`, `per_condition.csv`, acceleration plots, and best-rollout
object-distance curves. `--allow-unmatched-conditions` exists only for pipeline
smoke tests; the report marks those aggregates as uncontrolled.

LatentAct's saved per-frame `contact_alignment_offsets.npy` is intentionally
not applied: per-frame registration would remove the trajectory being measured.
A single fixed translation offset can be declared explicitly in a manifest.
Also check that the checkpoint is actually stochastic before interpreting
diversity; repeated identical outputs correctly produce zero diversity.

## Goals

The evaluator should provide:

- A reproducible 128-dimensional embedding for dual-hand motion sequences.
- Multi-label supervision derived from the existing natural-language captions.
- Motion-sensitive representation learning, not merely dataset or action-class
  recognition.
- Correct dataset-level FID.
- Overall diversity, inter-condition diversity, and condition-level
  multimodality.
- Explicit protocols for splits, masks, sample counts, random seeds, and
  confidence intervals.

The main intended use is to compare generated motions with real motions under
the same evaluation conditions.

## Non-goals

Version 1 will not:

- Modify the source HDF5 files.
- Modify or replace the existing GenHand training pipeline.
- Modify the IMoS repository.
- Use images, scene features, or text embeddings as encoder input.
- Use an online LLM to create training labels.
- Treat each caption as one mutually exclusive action class.
- Treat FID computed from a small handful of samples as reliable.
- Become a standalone repository before the in-repository implementation is
  stable.

## Why This Is Separate From IMoS

The IMoS action classifier is designed for a different problem:

- Full-body SMPL-X motion rather than MANO hand motion.
- Fifteen frames rather than the GenHand 120-frame protocol.
- Twenty-two body joints rather than two articulated hands.
- Twenty-nine GRAB intent classes rather than multi-label verbs.
- A batch-size-one LSTM implementation.
- Metrics that assume single-label classes.

This package keeps the useful design principle—evaluate in a learned motion
feature space—but defines a protocol appropriate for the current data.

## Data Scope

The initial corpus is the unified GenHand v6 HDF5 dataset:

```text
/inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6
```

The initial source set is:

- ARCTIC
- EgoDex
- H2O
- HOI4D
- HOT3D
- OakInk2Clip
- TACO

`oakink2clip_validall` is excluded from evaluator training because it duplicates
the OakInk2Clip sequence set under a different validity policy.

Official validation and test splits remain held out. Datasets that only expose a
training split will receive deterministic group-level validation and test
splits. A source sequence, video, subject group, or equivalent provenance group
must never cross splits.

## Motion Representation

The evaluator follows the semantics of the existing
`cam0_rel_c0_vel` representation in
[`model/mano_endecoder.py`](../model/mano_endecoder.py), while removing nuisance
features that are undesirable for evaluation.

For each hand and each frame:

| Feature | Dimension |
| --- | ---: |
| MANO pose in rotation-6D, 15 joints | 90 |
| Root orientation relative to its first-camera-frame orientation | 6 |
| Translation delta in the first camera frame | 3 |
| Total per hand | 99 |

The dual-hand frame token is:

```text
left motion 99
+ right motion 99
+ left/right validity 2
= 200 dimensions per frame
```

The sequence contract is:

```text
motion:     float32 [B, T <= 120, 200]
frame_mask: bool    [B, T]
hand_mask:  bool    [B, T, 2]
```

The following features are intentionally excluded:

- MANO shape/betas, to reduce subject and dataset identity shortcuts.
- Absolute translation, to reduce scene-position shortcuts.
- Moving-camera absolute orientation, to reduce camera-motion shortcuts.
- Image, scene, bounding-box, and text features.

Sequences longer than 120 frames are uniformly sampled over the full sequence.
Shorter sequences are padded only during collation. Missing-hand features and
padding are zeroed and accompanied by explicit masks.

## Verb Supervision

Captions describe compound actions, so labels are multi-label rather than
single-class. The planned label record contains:

```text
global_verbs
left_verbs
right_verbs
ordered_verbs
handside
label-validity flags
extraction confidence
```

The extractor will use a versioned ontology and deterministic longest-phrase
matching. Examples:

```text
pick up  -> grasp + lift
set down -> place + release
take out -> grasp + remove
turn     -> rotate
steady   -> hold + support
```

Coordinates such as `<0.4257,0.4850>` and appearance-only descriptions are
removed for extraction, while the original caption is preserved in the
manifest.

Labels are stored in a separate JSONL manifest. The public HDF5 files are never
patched with evaluator annotations.

## Encoder

The planned version-1 encoder is:

```text
Linear(200 -> 256)
+ learned temporal positions
-> 4 Transformer encoder layers
   - 8 attention heads
   - feed-forward dimension 1024
   - dropout 0.1
-> masked mean pooling
-> Linear(256 -> 128)
-> LayerNorm
-> motion embedding [B, 128]
```

The final embedding is not L2-normalized. This preserves covariance magnitude
for FID.

Training heads:

```text
128D embedding
├── global verb multi-label head
├── left verb multi-label head
├── right verb multi-label head
└── handside head

per-frame encoder state
└── masked-motion reconstruction head
```

Masked-motion reconstruction is included so that the representation retains
within-class motion details instead of collapsing every example with the same
verbs to one point.

## Training Objective

The planned joint loss is:

```text
1.0 * global verb BCE
+ 0.5 * left verb BCE
+ 0.5 * right verb BCE
+ 0.2 * handside cross-entropy
+ 0.5 * masked-motion SmoothL1
```

Label losses are calculated only when the corresponding label-validity flag is
true. Samples without reliable verb labels still participate in masked-motion
pretraining.

Version 1 uses source-balanced sampling so that EgoDex does not dominate the
training distribution. Per-verb positive weights are calculated from the
training split and capped to prevent rare labels from destabilizing training.

## Evaluation Metrics

### Multi-label recognition

The evaluator reports:

- Micro and macro F1.
- Micro and macro mean average precision.
- Per-verb precision and recall.
- Left- and right-hand verb metrics.
- Handside accuracy.
- Per-dataset breakdowns.

Argmax accuracy is not used for multi-label verbs.

### FID

FID is calculated once over two complete embedding sets:

```text
real embeddings      [N, 128]
generated embeddings [N, 128]
```

It is not calculated independently per sequence and then averaged.

For stochastic generation, one result per condition is selected for each seed.
FID is computed separately for every seed and reported as mean and standard
deviation across seeds.

The target protocol uses at least 1,000 conditions. FID below 512 samples is
marked as statistically unreliable for a 128-dimensional embedding.

### Diversity

Overall diversity is the mean Euclidean distance over a fixed set of random
pairs from the generated embedding collection. Inter-condition diversity is
reported separately so that a large value caused only by different conditions
is visible.

### Multimodality

Multimodality measures stochastic variation for the same condition:

- At least 100 conditions.
- At least 10 generated seeds per condition.
- Distances are computed only between different seeds of the same condition.
- Results are averaged within each condition and then across conditions.
- Grouping uses the true condition ID, never the classifier's predicted verb.

Multimodality is not reported when only one output exists per condition.

## Reproducibility

Every trained checkpoint and metric report must record:

- Ontology version and hash.
- Feature version and normalization-statistics hash.
- Split-manifest version and hash.
- Encoder and metric protocol versions.
- Git commit SHA.
- Random seeds.
- Number of real samples, generated samples, conditions, and generations per
  condition.
- Missing-prediction coverage.

## Planned Package Layout

```text
hand_eval/
├── README.md
├── PLAN.md
├── configs/       # ontology, training, and evaluation protocol
├── labels/        # caption normalization and deterministic verb extraction
├── data/          # indexing, splits, feature construction, datasets, sampling
├── models/        # encoder and task heads
├── adapters/      # real-HDF5 and GenHand-prediction feature adapters
├── metrics/       # classification, FID, diversity, multimodality, bootstrap
├── scripts/       # manifest, training, validation, and evaluation entry points
└── tests/         # unit and end-to-end protocol tests
```

Large generated artifacts will live outside the package:

```text
outputs/hand_eval/<experiment>/
├── manifests/
├── reports/
├── stats/
├── checkpoints/
└── embeddings/
```

## Implementation Status

Current status:

- [x] Architecture and metric protocol designed.
- [x] Repository location selected.
- [x] Initial motion representation selected.
- [ ] Package skeleton implemented.
- [ ] Verb ontology audited and frozen.
- [ ] Dataset split manifest generated.
- [ ] Motion feature builder implemented.
- [ ] Encoder trained and validated.
- [ ] Generation adapters implemented.
- [ ] FID, diversity, and multimodality reports generated.

The next implementation milestone is the label manifest and audit report. GPU
training should not begin until label coverage, precision, and split leakage
checks pass.
