# HOT3D and ARCTIC Gap Evaluation Protocols

This document records the construction rules, population statistics, evaluation
subsets, and source artifacts for the HOT3D and ARCTIC gap-infill evaluations.
It is intended as an internal provenance note. The shorter text in
“Recommended appendix text” is the version intended for the paper.

## 1. Recommended appendix text

### Evaluation Gap Construction

**HOT3D.** We construct the evaluation gaps independently for each hand. A
hand-frame is treated as a target when its raw MANO annotation is available,
fewer than two of the 21 projected hand joints lie inside the image, and its
completed ground truth is valid and finite. Consecutive target frames form a
gap. An observed frame must contain both a shared-YOLO detection and the
corresponding HaMeR feature, while all target-frame visual observations are
removed. The nearest observed frame of the same hand on either side of a gap
is used as its temporal anchor. After applying the same audited seven-frame
exclusion to every method, the benchmark contains **326 gaps and 9,155 target
hand-frames from 191 sequences**. Among them, **323 gaps (8,976 frames)** have
at least one anchor, and **147 gaps (3,538 frames)** have anchors on both sides.

**ARCTIC.** We divide each sequence into non-overlapping windows of at most 120
frames. A valid hand-frame is treated as a target when either the reference hand
observation is unavailable or the shared YOLO–HaMeR observation is missing.
Consecutive target frames of the same hand within each window form a gap, and
temporal anchors are determined from the nearest observed frames of that hand.
This produces **596 gaps and 9,540 target hand-frames from 37 sequences**. The
targets consist of **6,879 off-image frames and 2,661 detector-missing frames**.
Of all gaps, **373 gaps (4,677 frames)** have two-sided anchors.

**Evaluation subsets.** Ours and HaWoR are evaluated on all target gaps. Since
Dyn-HaMR performs two-sided inbetweening, it is evaluated on the common
two-sided subset: **147 gaps for HOT3D and 373 gaps for ARCTIC**. Unsupported
gaps remain in the all-gap coverage denominator.

Suggested sentence for the main paper or a table caption:

> We evaluate on 326 HOT3D gaps and 596 ARCTIC gaps; protocol details and gap
> statistics are provided in the appendix.

Optional compact length-distribution table:

| Dataset | 1–15 | 16–30 | 31–60 | 61+ |
|---|---:|---:|---:|---:|
| HOT3D | 148 | 66 | 70 | 42 |
| ARCTIC | 379 | 132 | 64 | 21 |

## 2. Population overview

A *hand-frame* denotes one hand in one video frame. It is not the number of
distinct video frames.

| Dataset | Data population | Gaps | Target hand-frames | Gap length: min / Q1 / median / Q3 / max | Mean length |
|---|---:|---:|---:|---:|---:|
| HOT3D | 333 clips; 191 contain targets | 326 | 9,155 | 1 / 7 / 18 / 39.75 / 143 | 28.08 |
| ARCTIC | 37 sequences; 166 retained windows | 596 | 9,540 | 1 / 3 / 11 / 21 / 117 | 16.01 |

### Per-hand population

| Dataset | Left hand | Right hand |
|---|---:|---:|
| HOT3D | 211 gaps / 6,954 frames | 115 gaps / 2,201 frames |
| ARCTIC | 277 gaps / 5,026 frames | 319 gaps / 4,514 frames |

### Gap-length distribution

| Gap length | HOT3D gaps / frames | ARCTIC gaps / frames |
|---|---:|---:|
| 1–15 | 148 / 1,090 | 379 / 2,211 |
| 16–30 | 66 / 1,477 | 132 / 2,857 |
| 31–60 | 70 / 2,949 | 64 / 2,752 |
| 61+ | 42 / 3,639 | 21 / 1,720 |

## 3. HOT3D protocol details

### 3.1 Target definition

Targets are constructed independently for the left and right hands. A
hand-frame is a target when all of the following hold:

1. Raw MANO ground truth exists.
2. Fewer than two of the 21 projected MANO joints lie inside the image.
3. The filled ground truth is valid and finite.

This target definition does not depend on the success or output of any evaluated
method.

### 3.2 Observation definition

A hand-frame is observed when it has both:

- a shared-YOLO bounding box (`has_bbx_mask`); and
- the corresponding shared-HaMeR crop feature (`has_f_imgseq_mask`).

Equivalently,

\[
o_{t,h}=\operatorname{YOLO}_{t,h}\land
\operatorname{HaMeRFeature}_{t,h}.
\]

Every target slot is forcibly removed from the observation mask. The frozen
manifest records 142 raw target/observation overlaps that were cleared in this
way. Target-local bounding boxes, crop features, 2D keypoints, wrist estimates,
and MANO states are unavailable to the model. GT MANO, including frame-0 MANO,
is not used as conditioning.

### 3.3 Gap and anchor construction

For each hand, every maximal temporally contiguous run in the target mask forms
one gap. The closest actual observation of the same hand before and after the
gap supplies its temporal anchors. Ground-truth states are never used as
anchors.

The context labels in the JSON are temporal labels, not anatomical hand labels:

- `left_only`: only an observation before the gap (past-only);
- `right_only`: only an observation after the gap (future-only);
- `two_sided`: observations exist on both sides; and
- `no_anchor`: neither side has an observation.

| HOT3D context | Gaps | Target hand-frames |
|---|---:|---:|
| Past-only (`left_only`) | 76 | 2,286 |
| Future-only (`right_only`) | 100 | 3,152 |
| Two-sided | 147 | 3,538 |
| No-anchor | 3 | 179 |

The stored detector-unobserved span can be longer than the target gap because
detector failures may occur immediately before or after an off-image target
run. Metrics are computed only on the target interval, not on the longer
unobserved span.

### 3.4 Frozen source population and common exclusion

The source frozen manifest contains **327 gaps and 9,162 target hand-frames** in
191 of the 333 test clips. The final comparison applies the same exclusion to
every method:

- sequence: `seq_306`;
- hand: right;
- scored target interval: `[126, 133)`;
- length: 7 target hand-frames;
- context: two-sided;
- preceding anchor: frame 123;
- following anchor: frame 139; and
- full detector-unobserved span: `[124, 139)`.

After this exclusion, the final population contains **326 gaps and 9,155 target
hand-frames**. The principal anchored population contains **323 gaps and 8,976
target hand-frames**, while the matched two-sided population contains **147 gaps
and 3,538 target hand-frames**.

### 3.5 Evaluation subsets

- Ours and HaWoR request the complete 326-gap population.
- The principal infill report for Ours uses the 323 gaps with at least one
  same-hand anchor.
- Dyn-HaMR Stage-I HMP and Dyn-HaMR full operate on the 147 two-sided gaps.
- Gaps outside a method's supported population remain in the all-gap coverage
  denominator and must not be silently removed.

## 4. ARCTIC protocol details

### 4.1 Window construction

The 37 test sequences are partitioned chronologically into non-overlapping
windows of at most 120 frames. No limit is applied to the number of eligible
windows retained from a sequence.

The final population contains 166 windows:

- 141 windows contain exactly 120 frames;
- 25 windows are shorter than 120 frames;
- the shortest retained window has 11 frames; and
- the retained windows contain 18,588 video frames in total.

A window is retained only if it contains at least one target and every hand
with a target has at least one visual observation somewhere in that window.
The builder skips 36 windows without an infill target and 9 target-containing
windows without an anchor for every required hand. All 37 source sequences are
represented in the retained population.

### 4.2 Target and observation definitions

Let:

- \(v\) be the source `hand_valid_mask`;
- \(r\) be reference visibility from the source `has_bbx_mask`; and
- \(c\) be conditioning visibility, defined by the conjunction of the YOLO
  sidecar `has_bbx_mask` and `has_f_imgseq_mask`.

The target and observation masks are

\[
\operatorname{target}=v\land(\neg r\lor\neg c),
\]

\[
\operatorname{observed}=v\land r\land c.
\]

Targets are further separated into

\[
\operatorname{offimage}=v\land\neg r,
\]

\[
\operatorname{detectorMissing}=v\land r\land\neg c.
\]

Thus, ARCTIC evaluates both reference/off-image absence and detector/feature
absence.

### 4.3 Gap and anchor construction

Within each retained window, every maximal contiguous target run is extracted
independently for each hand. If a source-level missing interval crosses a
120-frame window boundary, it is split into separate gaps. Anchor and context
classification are also window-local.

The nearest same-hand observations before and after a gap define its temporal
context. The window-level anchor requirement prevents no-anchor hands from
being retained, but an individual gap can still have only a past or future
anchor.

| ARCTIC context | Gaps | Target hand-frames |
|---|---:|---:|
| Past-only (`left_only`) | 94 | 1,908 |
| Future-only (`right_only`) | 129 | 2,955 |
| Two-sided | 373 | 4,677 |
| No-anchor | 0 | 0 |

### 4.4 Target-type composition

| Gap type | Gaps | Target hand-frames |
|---|---:|---:|
| Pure off-image | 322 | 6,212 |
| Pure detector-missing | 235 | 2,262 |
| Mixed | 39 | 1,066 |
| Total | 596 | 9,540 |

At the hand-frame level, the target population consists of:

- 6,879 off-image/reference-missing hand-frames (72.1%); and
- 2,661 detector-missing hand-frames (27.9%).

A mixed gap contains both types, so the pure/mixed gap table should not be used
to recover the frame-level type counts directly. The 39 mixed gaps contain 667
off-image and 399 detector-missing hand-frames.

### 4.5 Evaluation subsets

- Ours regression, Ours interpolation, and HaWoR request all 596 gaps and 9,540
  target hand-frames.
- Dyn-HaMR is evaluated on the matched two-sided population of 373 gaps and
  4,677 target hand-frames.
- Missing predictions remain in the requested denominator when coverage is
  reported.

## 5. Reporting and reproducibility note for the HOT3D exclusion

The current source manifest still contains the excluded seven-frame segment;
the exclusion is applied at the final comparison/metric-filtering stage.
Therefore, the most literal reproducible wording is:

> The final comparison protocol applies the same audited seven-frame exclusion
> to every method.

It is less precise to state that the source frozen manifest itself excludes the
segment unless a separate filtered manifest is materialized and archived.

The metric artifact records the reason as `user-requested exclusion of
catastrophic Dyn-HaMR full gap`. The original audit reports a finite, rather
than NaN or missing, Dyn-HaMR full prediction with a C0 MPJPE of 13,199.60 mm.
Consequently, this interval should not be described as invalid ground truth
without additional independent evidence. For the strongest reporting, retain
the exact exclusion disclosure and provide the unfiltered 327-gap result as a
sensitivity result.

The final report also retains the finite `seq_177` interval `[63,69)`, for which
Dyn-HaMR full has a C0 MPJPE of 94,109.04 mm. The exclusion should therefore be
presented as a single audited protocol decision rather than a general numerical
outlier-removal rule.

## 6. Machine-readable and report sources

### HOT3D

- Final summary:
  `/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/comparisons/dynhamr_ours_hawor_allhands_excluding_seq306_right_126_133/final_summary.md`
- Final comparison JSON:
  `/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/comparisons/dynhamr_ours_hawor_allhands_excluding_seq306_right_126_133/comparison.json`
- Frozen source manifest:
  `/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/protocols/hot3d_test_shared_yolo_offimage_v2.json`
- Filtered Ours metrics, including the explicit exclusion record:
  `/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/comparisons/dynhamr_ours_hawor_allhands_excluding_seq306_right_126_133/filtered_metrics/ours/metrics.json`
- Original Dyn-HaMR audit:
  `/inspire/hdd/global_user/ky26130/outputs/hot3d_fair_infill/dynhamr_full_shared_yolo_v1/metrics/final_summary.md`
- Uniform filtering script:
  `/inspire/hdd/global_user/ky26130/gen_hand/script/eval_metrics/filter_allhands_seq306_gap.py`

### ARCTIC

- Comparison report:
  `/inspire/hdd/global_user/ky26130/gen_hand/reports/arctic_regression_infill/staging_yolo_sidecar/epoch14-val_loss_total0.0336/regression/arctic_allgap_infill_comparison.md`
- Comparison JSON:
  `/inspire/hdd/global_user/ky26130/gen_hand/reports/arctic_regression_infill/staging_yolo_sidecar/epoch14-val_loss_total0.0336/regression/arctic_allgap_infill_comparison.json`
- Frozen window manifest:
  `/inspire/hdd/global_user/ky26130/gen_hand/outputs/arctic_diffusion_inpaint/staging_yolo_sidecar/epoch14-val_loss_total0.0336/ddim10_seed1234/inputs/test_manifest.json`
- Window construction implementation:
  `/inspire/hdd/global_user/ky26130/gen_hand/script/build_arctic_infill_windows.py`

## 7. Provenance of derived statistics

- HOT3D final distributions were recomputed directly from all segments in the
  frozen source manifest after removing exactly
  `seq_306/right/[126,133)`.
- ARCTIC gap, context, hand, and target-type distributions were recomputed from
  the source and sidecar masks referenced by every retained window in the
  frozen window manifest.
- The recomputed totals match the reported final populations: HOT3D has 326
  gaps / 9,155 target hand-frames, and ARCTIC has 596 gaps / 9,540 target
  hand-frames.
