# Hand Motion Evaluation Implementation Plan

This document is the implementation plan for `gen_hand/hand_eval`. It defines
the work order, file contracts, artifacts, tests, and acceptance gates for a
learned hand-motion evaluation space.

> Status: approved design, not yet implemented.

## 1. Fixed Decisions

The following decisions are fixed for version 1 unless data auditing reveals a
hard incompatibility:

1. The implementation lives in `gen_hand/hand_eval`.
2. IMoS is reference material only and will not be modified.
3. Source HDF5 files are read-only.
4. Labels are multi-label action verbs derived from captions.
5. The encoder sees motion only, not images or text.
6. Sequences contain at most 120 motion tokens.
7. Each motion token contains 200 values.
8. The exported embedding has 128 dimensions.
9. FID is calculated over complete datasets, not per sequence.
10. Multimodality is grouped by the true generation condition.

Features deferred until after version 1:

- Dataset-adversarial training.
- Text-motion contrastive learning.
- Online LLM annotation.
- Distributed training.
- LMDB or materialized feature shards.
- Extraction into a standalone repository.

## 2. Versioned Contracts

Every artifact must carry these identifiers:

```yaml
ontology_version: verb_v1
feature_version: cam0_rel_motion_v1
split_version: grouped_split_v1
encoder_version: hand_encoder_v1
metric_version: hand_metric_v1
```

The manifest, feature statistics, checkpoint, cached embeddings, and final
metric report must include both version strings and content hashes.

Changing any of the following requires a new version:

- Verb list or alias/composition rules.
- Source datasets or split grouping.
- Motion feature layout.
- Time sampling.
- Encoder embedding dimension.
- Metric sampling or grouping protocol.

## 3. Planned Source Tree

```text
hand_eval/
├── __init__.py
├── README.md
├── PLAN.md
├── configs/
│   ├── ontology_v1.yaml
│   ├── train_v1.yaml
│   └── eval_v1.yaml
├── labels/
│   ├── __init__.py
│   ├── normalize.py
│   ├── ontology.py
│   ├── extractor.py
│   └── schema.py
├── data/
│   ├── __init__.py
│   ├── index.py
│   ├── splits.py
│   ├── features.py
│   ├── dataset.py
│   ├── collate.py
│   └── sampler.py
├── models/
│   ├── __init__.py
│   ├── encoder.py
│   └── heads.py
├── adapters/
│   ├── __init__.py
│   ├── ground_truth.py
│   └── genhand_prediction.py
├── metrics/
│   ├── __init__.py
│   ├── classification.py
│   ├── frechet.py
│   ├── diversity.py
│   └── bootstrap.py
├── scripts/
│   ├── build_manifest.py
│   ├── audit_manifest.py
│   ├── compute_feature_stats.py
│   ├── train.py
│   ├── validate_embeddings.py
│   └── evaluate_generation.py
└── tests/
    ├── test_extractor.py
    ├── test_splits.py
    ├── test_features.py
    ├── test_dataset.py
    ├── test_encoder.py
    ├── test_metrics.py
    └── test_end_to_end.py
```

## 4. Phase 0: Protocol Skeleton

### Work

- Create the Python package skeleton.
- Add the three initial configuration files.
- Add artifact path conventions.
- Add version/hash helpers.
- Add package-level documentation linking README and this plan.
- Add ignore rules for generated manifests, feature statistics, checkpoints,
  embeddings, and reports.

### Configuration contracts

`train_v1.yaml` will contain:

```yaml
data:
  root: /inspire/qb-ilm2/project/robot-dna/public/qiuyang/gen_hand/mano_hand_transl_v6
  include:
    - arctic
    - egodex
    - h2o
    - hoi4d
    - hot3d
    - oakink2clip
    - taco
  exclude:
    - oakink2clip_validall
  max_frames: 120

features:
  version: cam0_rel_motion_v1
  include_pose_r6d: true
  include_relative_root_r6d: true
  include_translation_delta_c0: true
  include_shape: false
  include_absolute_translation: false
  include_moving_camera_orientation: false

model:
  input_dim: 200
  hidden_dim: 256
  embedding_dim: 128
  num_layers: 4
  num_heads: 8
  feedforward_dim: 1024
  dropout: 0.1
```

### Deliverables

- Importable empty package.
- Checked configuration schema.
- Artifact directory helper.

### Acceptance gate

- Configuration validation fails on unknown feature versions or incompatible
  dimensions.
- No source HDF5 or existing GenHand code is modified.

## 5. Phase 1: Caption and Verb Manifest

### 5.1 Caption normalization

`labels/normalize.py` will:

- Preserve `caption_raw`.
- Produce a lowercase `caption_clean`.
- Remove coordinate markers matching `<float,float>`.
- Normalize punctuation, hyphens, and whitespace.
- Normalize a controlled set of inflections through aliases rather than adding
  a heavyweight NLP dependency.
- Avoid altering nouns until after phrase matching when a verb phrase contains
  a noun, such as `push button`.

### 5.2 Ontology loading

`labels/ontology.py` will:

- Load and validate `ontology_v1.yaml`.
- Reject duplicate canonical verbs.
- Reject aliases assigned to conflicting verbs unless explicitly marked as a
  composition.
- Compile escaped, word-boundary-aware regular expressions.
- Order phrases by token count and character length.
- Compute the ontology content hash.

### 5.3 Extraction behavior

`labels/extractor.py` will:

1. Normalize the caption.
2. Split explicit left-hand, right-hand, and both-hand clauses.
3. Match compositions before aliases.
4. Preserve verb order and remove only duplicate adjacent results.
5. Produce global labels even when hand assignment is ambiguous.
6. Mark left/right labels invalid when the caption does not support reliable
   assignment.
7. Optionally use dataset metadata as an explicit lower-confidence fallback.

Suggested confidence levels:

```text
1.0  explicit phrase or alias in an explicit hand clause
0.9  explicit phrase with global-only hand assignment
0.8  deterministic phrase composition
0.6  metadata fallback
0.0  no label
```

No hidden probabilistic inference will be used.

### 5.4 Manifest schema

`labels/schema.py` defines one JSONL record:

```json
{
  "sample_id": "arctic/train/seq_0",
  "h5_relpath": "arctic/train/seq_0.h5",
  "dataset": "arctic",
  "source_split": "train",
  "source_group": "box_grab_01",
  "length": 562,
  "caption_raw": "The left hand and right hand ...",
  "caption_clean": "the left hand and right hand ...",
  "verbs_global": ["grasp", "lift", "adjust", "release"],
  "verbs_left": ["grasp", "lift"],
  "verbs_right": ["grasp", "lift"],
  "ordered_verbs": ["grasp", "lift", "adjust", "release"],
  "global_label_valid": true,
  "left_label_valid": true,
  "right_label_valid": true,
  "handside": "both",
  "confidence": 1.0,
  "ontology_version": "verb_v1",
  "ontology_hash": "...",
  "extractor_version": "deterministic_v1"
}
```

### 5.5 Audit outputs

`scripts/audit_manifest.py` produces:

```text
outputs/hand_eval/verb_v1/reports/
├── coverage.json
├── verb_frequency.json
├── verb_cooccurrence.json
├── per_dataset_coverage.json
├── unmatched_captions.jsonl
├── low_confidence_labels.jsonl
└── manual_audit_sample.jsonl
```

### Acceptance gate

- Overall non-empty label coverage is at least 90%.
- Every included source reaches at least 75% coverage or is explicitly
  designated self-supervised-only.
- Three hundred sampled labels receive a manual audit.
- High-confidence extraction precision reaches at least 95%.
- Every retained verb has enough support or is explicitly marked
  analysis-only.
- The ontology is frozen before supervised GPU training.

## 6. Phase 2: Provenance-Safe Splits

### 6.1 Source grouping

`data/index.py` resolves a provenance group for each dataset.

Initial grouping policy:

| Dataset | Preferred group |
| --- | --- |
| ARCTIC | `sequence_name`, with subject/view provenance retained |
| EgoDex | `sequence_id` |
| H2O | base `sequence_id`, not individual action clip |
| HOT3D | `sequence_id` |
| OakInk2Clip | `seq_token` |
| TACO | original `seq_id` provenance |
| HOI4D | source/join key derived from authoritative HDF5 provenance |

If a reliable group cannot be resolved, index construction fails rather than
falling back silently to file-level randomness.

### 6.2 Split rules

- Existing official test data always remains test.
- Existing official validation data remains validation.
- Train-only sources use deterministic 85/10/5 group splits.
- Sources with official test but no validation allocate 10% of training groups
  to validation.
- Hash assignment uses a documented fixed seed and stable text hash.
- `oakink2clip_validall` is excluded as a duplicate source.

### Deliverables

```text
outputs/hand_eval/verb_v1/manifests/
├── all_samples.jsonl
├── train.jsonl
├── val.jsonl
├── test.jsonl
├── split_summary.json
└── split_overlap_report.json
```

### Acceptance gate

- No provenance group overlaps between train, validation, and test.
- No duplicate source HDF5 appears in more than one split.
- Split generation is byte-for-byte deterministic.
- Per-source counts and verb frequencies are reported.

## 7. Phase 3: Motion Feature Builder

### 7.1 Lightweight HDF5 access

`data/dataset.py` will not load full GenHand samples. It reads only:

```text
mano_params_c/pose
mano_params_c/global_orient
mano_params_w/global_orient
mano_params_w/transl
T_w2c_raw
mask/hand_valid_mask
length
```

Caption and provenance metadata come from the manifest.

Each worker opens and closes its own HDF5 files. HDF5 handles are not shared
across DataLoader workers.

### 7.2 Time sampling

- Read the real source length.
- If the sequence is longer than 120 frames, select 120 uniformly distributed
  indices while retaining the first frame.
- Apply the same indices to MANO parameters, camera transforms, and masks.
- Build motion deltas after sampling.
- Preserve the unpadded sampled length.
- Pad only in the collate function.

### 7.3 Feature definition

For each valid hand:

```text
pose_r6d                   90
delta_global_orient_c0_r6d  6
transl_delta_c0             3
                           ---
                            99
```

Definitions:

```text
R_c0(t) = R_w2c_raw(0) * R_world(t)
delta_R_c0(t) = R_c0(0)^T * R_c0(t)
transl_c0(t) = R_w2c_raw(0) * transl_world(t) + t_w2c_raw(0)
transl_delta_c0(t) = transl_c0(t) - transl_c0(t-1)
```

The first translation delta is zero.

The two per-hand features are concatenated and followed by two raw validity
bits:

```text
[left 99, right 99, left_valid, right_valid] -> 200
```

### 7.4 Mask semantics

- Invalid hand features are zero.
- A valid frame has at least one valid hand.
- Padding frames are invalid for both hands and zero in all dimensions.
- Rotation and translation calculations do not propagate values through
  invalid frames.
- Feature normalization never changes invalid-hand or padding zeros.

### 7.5 Feature statistics

`scripts/compute_feature_stats.py` computes training-only statistics for the 198
continuous features:

- Per-feature sum, squared sum, and count over valid hands.
- Mean and standard deviation.
- Minimum standard deviation clamp of `1e-6`.
- No normalization for the two validity bits.

Output:

```text
outputs/hand_eval/verb_v1/stats/motion_stats.json
```

### Acceptance gate

- No NaN or Inf on a full dataset scan.
- Shapes are correct for every source.
- Invalid-hand and padding features are exactly zero.
- Continuous valid features normalize to approximately zero mean and unit
  variance on a training sample.
- Shared fields numerically match the established
  `cam0_rel_c0_vel` semantics.
- A real sample routed through the prediction adapter produces the same
  features as the ground-truth adapter.

## 8. Phase 4: Dataset, Collation, and Sampling

### Dataset output

```python
{
    "sample_id": str,
    "dataset": str,
    "motion": Tensor[T, 200],
    "frame_mask": BoolTensor[T],
    "hand_mask": BoolTensor[T, 2],
    "verbs_global": FloatTensor[V],
    "verbs_left": FloatTensor[V],
    "verbs_right": FloatTensor[V],
    "global_label_valid": bool,
    "left_label_valid": bool,
    "right_label_valid": bool,
    "handside": int,
}
```

### Collated output

```text
motion:        float [B, Tmax, 200]
frame_mask:    bool  [B, Tmax]
hand_mask:     bool  [B, Tmax, 2]
verb labels:   float [B, V]
label masks:   bool  [B]
handside:      long  [B]
```

### Sampling

The initial sampler assigns each sample:

```text
weight = 1 / source_sample_count
```

This gives sources approximately equal expected participation. Per-verb
`pos_weight` is calculated from the training manifest and capped at 10.

### Performance decision

Training begins with lightweight direct HDF5 reads. A materialized feature
cache is added only if profiling shows sustained GPU utilization below 70% due
to data loading.

### Acceptance gate

- Mixed-source batches collate correctly.
- Dataset-balanced sampling matches the expected source distribution within
  tolerance.
- Repeated iteration has no HDF5 handle or worker errors.
- A one-epoch loader benchmark is recorded before deciding on caching.

## 9. Phase 5: Encoder and Task Heads

### Encoder

```text
Input projection:       Linear(200, 256)
Position embedding:     learned [120, 256]
Transformer layers:     4
Attention heads:        8
Feed-forward dimension: 1024
Dropout:                0.1
Normalization:          pre-norm
Pooling:                masked mean
Embedding projection:   Linear(256, 128)
Embedding norm:         LayerNorm
```

The exported 128D embedding is not L2-normalized.

### Heads

```text
global verbs: Linear(128, V)
left verbs:   Linear(128, V)
right verbs:  Linear(128, V)
handside:     Linear(128, 3)
motion recon: Linear(256, 198) per frame
```

### Masked motion

- Mask 15% of valid motion positions.
- Prefer contiguous spans of 5 to 15 frames.
- Preserve validity bits.
- Predict only the 198 continuous dimensions.
- Calculate reconstruction loss only on masked, valid hand features.

### Forward contract

```python
outputs = model(
    motion=motion,
    frame_mask=frame_mask,
    hand_mask=hand_mask,
    masked_positions=masked_positions,
)
```

Returns:

```python
{
    "embedding": Tensor[B, 128],
    "global_logits": Tensor[B, V],
    "left_logits": Tensor[B, V],
    "right_logits": Tensor[B, V],
    "handside_logits": Tensor[B, 3],
    "reconstruction": Tensor[B, T, 198],
}
```

### Acceptance gate

- Forward and backward pass succeed for single-hand, dual-hand, variable-length,
  and padded batches.
- Fully padded samples are rejected before the model.
- Embeddings contain no NaN or Inf.
- Padding changes do not change a valid sequence's embedding beyond numerical
  tolerance.

## 10. Phase 6: Training

### Stage A: self-supervised pretraining

- Ten epochs.
- All training samples participate.
- Objective: masked-motion SmoothL1.

### Stage B: joint training

- Up to forty epochs.
- Early stopping on validation global macro mAP.
- Joint objective:

```text
L =
1.0 * BCE_global
+ 0.5 * BCE_left
+ 0.5 * BCE_right
+ 0.2 * CE_handside
+ 0.5 * SmoothL1_masked_motion
```

Each label loss is gated by its label-validity mask.

### Initial optimizer configuration

```yaml
optimizer: adamw
learning_rate: 3.0e-4
weight_decay: 1.0e-2
batch_size: 64
epochs_pretrain: 10
epochs_finetune: 40
warmup_ratio: 0.05
scheduler: cosine
gradient_clip: 1.0
precision: bf16-mixed
seed: 20260730
```

Version 1 targets one GPU. Multi-GPU support is considered only after the
single-GPU training and metrics are validated.

### Validation metrics

- Global micro/macro F1.
- Global micro/macro mAP.
- Left and right micro/macro F1 and mAP.
- Handside accuracy.
- Reconstruction loss.
- Per-verb precision and recall.
- Per-dataset global macro mAP.

Per-verb decision thresholds are selected on validation data and stored in the
checkpoint.

### Checkpoint contents

- Model and optimizer states.
- Configuration.
- Ontology and hash.
- Feature statistics and hash.
- Split-manifest hash.
- Selected thresholds.
- Epoch and validation metrics.
- Git commit SHA.

### Acceptance gate

- A 64-sample overfit run converges before a full run is started.
- Validation macro mAP is meaningfully above frequency and constant baselines.
- No single source completely dominates per-dataset performance.
- Training is reproducible within expected numerical tolerance.

## 11. Phase 7: Representation Validation

Good classification alone is insufficient. The embedding must respond to motion
quality and within-condition variation.

### Nearest-neighbor audit

For 100 validation motions, save:

- Query caption and verbs.
- Five nearest neighbors.
- Neighbor captions, verbs, sources, and handsides.
- Embedding distances.

The audit checks whether neighbors share motion semantics rather than merely
source identity.

### Dataset leakage probe

Freeze the encoder and train a linear dataset-ID classifier on the embedding.
This is a diagnostic only.

High source predictability triggers investigation of:

- Source balance.
- Frame rate and sequence length.
- Camera conventions.
- Hand-validity patterns.
- Label distributions.

### Perturbation suite

Compare each original motion with:

- An exact copy.
- Small continuous noise.
- Frozen finger pose.
- Removed translation deltas.
- Time-shuffled motion.
- All frames replaced with the first valid frame.

Expected qualitative ordering:

```text
identical
< small noise
< partial motion removal
< shuffled or collapsed motion
```

### Distribution sanity checks

- FID between two random real validation halves.
- FID between real validation and progressively corrupted validation.
- Diversity of real data.
- Diversity of collapsed real data.

### Acceptance gate

- Exact copies have near-zero distance.
- Collapsed and shuffled motions have clearly larger distance.
- Corruption severity increases FID monotonically in aggregate.
- Real nearest neighbors are semantically plausible.
- Source leakage is understood and documented before generation evaluation.

## 12. Phase 8: Ground-Truth and Prediction Adapters

### Ground-truth adapter

`adapters/ground_truth.py`:

- Loads the authoritative sample.
- Applies versioned 120-frame sampling.
- Builds version-1 features.
- Normalizes with training statistics.
- Returns the canonical motion and masks.

### GenHand prediction adapter

`adapters/genhand_prediction.py` prefers:

```text
decode_dict/hand_pose
decode_dict/delta_global_orient_c0
decode_dict/transl_vel_c0
valid or hand_valid_mask
```

Fallback from `pred_mano_params_c` is explicit and labeled in the output report.
Different feature sources are never silently mixed.

### Embedding record

```json
{
  "condition_id": "hot3d/test/...",
  "sample_id": "...",
  "seed": 0,
  "source": "generated",
  "feature_source": "decode_dict_cam0_rel_c0_vel",
  "feature_version": "cam0_rel_motion_v1",
  "encoder_version": "hand_encoder_v1",
  "embedding": [0.0]
}
```

### Matching rules

- Condition IDs are unique.
- Prediction and ground-truth lengths and masks are checked.
- Missing predictions fail by default.
- `allow_missing` mode reports exact coverage and missing IDs.
- Duplicate predictions for one `(condition_id, seed)` fail.

### Acceptance gate

- GT passed through both adapter paths yields matching features and embeddings.
- All missing, duplicate, length, and mask errors are surfaced.
- Cached embedding metadata is sufficient to reject incompatible versions.

## 13. Phase 9: Metrics

### 13.1 Classification metrics

`metrics/classification.py` reports:

- Micro/macro F1.
- Micro/macro average precision.
- Per-verb precision and recall.
- Handside accuracy.
- Per-source metrics.

Argmax accuracy is not used for verbs.

### 13.2 FID

`metrics/frechet.py` implements:

```text
FID =
||mu_real - mu_generated||^2
+ Tr(
    covariance_real
    + covariance_generated
    - 2 * sqrt(covariance_real * covariance_generated)
  )
```

Protocol:

- Use all matched conditions for one seed.
- Compute one FID per seed.
- Report mean and standard deviation across seeds.
- Target at least 1,000 conditions.
- Mark results below 512 conditions unreliable.
- Record covariance stabilization events.
- Never compute FID per sequence.

### 13.3 Diversity

`metrics/diversity.py`:

- Uses a fixed RNG seed.
- Samples 2,000 unique embedding pairs by default.
- Reports mean Euclidean distance.
- Reports a bootstrap 95% confidence interval.
- Reports overall and inter-condition diversity separately.

### 13.4 Multimodality

- Use at least 100 conditions.
- Require at least 10 generated seeds per condition.
- Compare different seeds only within the same condition.
- Average pairs within each condition.
- Average condition scores without weighting conditions by pair count.
- Use true condition IDs, not predicted verbs.

Multimodality is unavailable when each condition has only one generated output.

### 13.5 Report schema

The final report contains:

```text
protocol versions and hashes
checkpoint identity
source and split filters
number of matched conditions
number of seeds
coverage and missing IDs
real and generated recognition metrics
FID per seed and aggregate
overall diversity
inter-condition diversity
multimodality
bootstrap confidence intervals
warnings and reliability flags
```

### Acceptance gate

Toy cases must satisfy:

```text
FID(X, X) ~= 0
FID(X, X + offset) > 0
DIV(identical embeddings) = 0
MM(identical seeds per condition) = 0
MM increases when within-condition variation is added
```

## 14. Test Matrix

### Label tests

- Coordinate removal.
- Longest-phrase-first matching.
- `pick up`, `set down`, `take out`, and synonym normalization.
- Explicit left/right clause assignment.
- Ambiguous global-only labels.
- Ontology conflict validation.
- Stable ontology hashing.

### Split tests

- Stable grouping and hashing.
- No train/validation/test overlap.
- Duplicate OakInk2Clip source exclusion.
- Failure on missing authoritative provenance.

### Feature tests

- Axis-angle to rotation-6D.
- First-camera coordinate transformation.
- Relative root orientation.
- Translation delta.
- First-frame delta is zero.
- Invalid-hand behavior.
- Padding invariance.
- GT/prediction feature parity.

### Dataset tests

- Two samples from every included source.
- Mixed-source collation.
- Variable lengths.
- Single-hand and dual-hand samples.
- Repeated multi-worker iteration.
- Source-balanced sampler distribution.

### Model tests

- Output shapes.
- Masked pooling.
- Padding invariance.
- Fully invalid input rejection.
- Forward and backward without NaN.
- Checkpoint round trip.

### Metric tests

- Identical-set FID.
- Shifted Gaussian FID.
- Singular covariance stabilization.
- Deterministic pair sampling.
- Collapsed diversity.
- Condition-level multimodality.
- Missing/duplicate prediction validation.

### End-to-end tests

- Build a tiny manifest.
- Generate a grouped split.
- Compute feature statistics.
- Run a short training step.
- Export embeddings.
- Calculate all metrics.
- Verify report versions and hashes.

## 15. Commit and Review Strategy

Implementation should be split into four reviewable commits:

### Commit 1: labels and manifests

- Package skeleton.
- Ontology.
- Caption normalization and extraction.
- Manifest and audit scripts.
- Label tests.

### Commit 2: splits and motion features

- Provenance index and grouped splits.
- Lightweight HDF5 reader.
- Version-1 motion feature builder.
- Dataset, collate, and sampler.
- Feature and split tests.

### Commit 3: encoder and training

- Encoder and heads.
- Pretraining and joint training.
- Checkpointing.
- Representation-validation suite.
- Training and model tests.

### Commit 4: generation evaluation

- Ground-truth and prediction adapters.
- Embedding cache.
- FID, diversity, and multimodality.
- End-to-end evaluation report.
- Metric and integration tests.

Existing unrelated dirty-worktree changes must remain untouched.

## 16. Risks and Mitigations

### Caption labels are noisy

Mitigation:

- Deterministic rules.
- Confidence and hand-label-validity masks.
- Manual audit before training.
- Self-supervised participation for unlabeled samples.

### Dataset identity dominates the embedding

Mitigation:

- Source-balanced sampling.
- Exclude shape and absolute camera/scene features.
- Per-source validation metrics.
- Frozen dataset-ID leakage probe.

### Multi-label classification collapses within-class variation

Mitigation:

- Masked-motion reconstruction.
- Perturbation sensitivity tests.
- Real-data diversity and corruption sanity checks.

### FID is unstable with too few samples

Mitigation:

- 128D rather than a larger embedding.
- Minimum sample reliability warning.
- Per-seed evaluation over matched conditions.
- Report counts and covariance stabilization.

### Long sequences lose temporal detail

Mitigation:

- Uniform coverage of the full sequence.
- Preserve 120 tokens, matching the current GenHand protocol.
- Validate sensitivity to local pose and trajectory changes.
- Treat multi-scale features as a future version, not an untracked v1 change.

### Full HDF5 loading is slow

Mitigation:

- Specialized lightweight reader.
- Profile before adding caches.
- Add a versioned cache only when justified by measured utilization.

## 17. Completion Definition

Version 1 is complete only when all of the following are true:

- The ontology audit passes and is frozen.
- Split overlap is zero.
- All included sources pass feature scanning.
- The 64-sample overfit test passes.
- The full encoder checkpoint is reproducible.
- Multi-label validation metrics beat simple baselines.
- Embedding perturbation tests behave sensibly.
- GT/prediction adapter parity passes.
- FID, diversity, and multimodality toy tests pass.
- A full real-versus-generated report contains protocol hashes, counts,
  coverage, uncertainty, and reliability warnings.

GPU training must not begin before the label, split, and feature acceptance
gates have passed.
