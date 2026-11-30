# Reconstruction-inclusive training and generation: September 22 audit

## Existing completed experiment

The experiment `eval_out_generation_metrics/reconstruction_promotes_generation_wrist_full62_ddim2/`
contains completed predictions and scores for 62 HoloAssist validation actions
from 27 source videos. These are the older LatentAct tasks/train-matched actions,
not the current tasks/test-matched 59. The old selection requires no GenHand
training-video overlap. All methods used generation_wrist, CFG=1, DDIM=2,
seed=0, K=1. The published scores cover 30 native timestamps (`latentact_30step`),
not the current full-action 120-progress-frame protocol.

| Training run | Optimizer step | DTW mm | MPJPE mm | RA-MPJPE mm | Relative DTW mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diffusion-only 0913 | 420k | 47.963 | 57.172 | 20.094 | 26.522 |
| Mixed/base 0910 | 420k | 41.384 | 50.310 | 18.802 | 27.254 |
| Joint-infill 0913 | 420k | 34.727 | 45.235 | 17.418 | 27.006 |
| Full model 0917 | 230k | 28.735 | 38.088 | 17.287 | 23.624 |

Mixed/base reduces absolute DTW by 13.72% and MPJPE by 12.00%.
However, the **source-video-clustered** 95% intervals for improvements are
[-0.821, 11.546] mm and [-0.696, 12.393] mm respectively: they include zero.
The narrower action-bootstrap intervals in `reconstruction_generation_claim.md`
do not account for dependence between actions from one video. Prefer the cluster
intervals in `metrics_latentact30/summary.md` and `paired_bootstrap.csv`.

Joint-infill improves DTW by 27.60% and MPJPE by 20.88%, with cluster intervals
[7.165, 17.396] and [7.456, 14.963] mm. But it also changes masking, GO rollout
supervision and timestep weighting. Full 0917 changes architecture, training
split, schedule and step. Those stronger improvements cannot be assigned to
reconstruction alone. Mixed/base and diffusion-only have almost identical
resolved core configurations but different recorded training-code fingerprints.

The defensible existing statement is: “On the 62-action held-out HoloAssist
diagnostic, reconstruction-inclusive training was associated with lower absolute
trajectory and position error; the closest training-mode comparison improved
mean DTW by 13.7%, although its video-clustered confidence interval included zero.”

## Motion interpretation

The mixed/base median predicted/GT path-length ratio is 0.420 versus 0.641 for
diffusion-only; maximum-excursion ratios are 0.571 versus 0.676. Predicted
acceleration decreases from 1.908 to 1.243 m/s², and acceleration error decreases
from 5.574 to 5.171 m/s². This is consistent with smoother, more conservative
motion, not increased motion amplitude. Relative DTW slightly worsens. Do not
equate lower absolute trajectory error with better dynamic fidelity.

One seed cannot establish reduced stochasticity. Multi-seed pairwise joint,
wrist and root-relative distances can measure conditional sampling variability;
lower variability could also reflect collapse. Read it with mean-sample errors
and motion amplitude, not best-of-K alone.

## Why the current 59 are not a test set for the old ablation

Both old runs point to
`holoassist_lt120_clean_20260908/manifests/train.jsonl`, predating the tasks/test
exclusion. Matching the 59 actions' resolved source H5 paths against that manifest
gives 50 seen actions and 9 unseen actions. Of those 9, eight come from official
validation videos and one (`seq_13808`) from a training video. The current 0917
model's no-overlap audit must not be transferred to the old models.

The eight validation-video actions are seq_4904, seq_10977, seq_10984, seq_11788,
seq_14888, seq_15533, seq_16692 and seq_17927.

Use all 59 as a diagnostic with disclosed overlap. Use the 8-video-holdout-action
subset as the strictest existing test within this set, with its small-sample
uncertainty. For a clean causal experiment on all 59, train paired diffusion-only
and mixed models on the same exclusion manifest and code, varying only the
training mode, with matched compute and multiple training seeds. The old 62
already provide a larger held-out evaluation for the old checkpoints. TACO is
also a possible within-dataset ablation, but needs its own training-overlap audit;
switching datasets does not resolve the present training-run confounds.

## Prepared runner

`script/run_reconstruction_generation_test59.py` fixes the 59 actions and their
existing GT/camera alignment. It uses generation_wrist, CFG=1, DDIM=5, right hand,
full actions resampled to 120 normalized-progress frames. The primary score is
trajectory DTW averaged over seeds then actions, with paired source-video cluster
bootstrap. It reports all59 / seen50 / unseen9 / video_holdout8 separately.

The old diffusion-only 420k weights are no longer available in its run; its saved
62-action predictions remain. The default new comparison explicitly uses retained
diffusion-only 440k versus mixed 420k. This is a diagnostic with mismatched steps,
not a replacement for the old same-step result. Checkpoints are pinned by hard link
on the GPU run to protect against keeper deletion; those links are retained.

```bash
# Lightweight inspection; no writes or inference:
/root/miniconda3/envs/genmo/bin/python script/run_reconstruction_generation_test59.py --dry-run

# 118 predictions, then metrics and static/wrist-following motion diagnostics:
GPU_IDS=0,1,2,3 /root/miniconda3/envs/genmo/bin/python script/run_reconstruction_generation_test59.py

# 590 predictions; also measures conditional diversity using every seed pair:
GPU_IDS=0,1,2,3 /root/miniconda3/envs/genmo/bin/python script/run_reconstruction_generation_test59.py \
  --seeds 0 1 2 3 4 \
  --output-dir eval_out_generation_metrics/reconstruction_generation_test59_d440k_m420k_ddim5_k5
```

`--stage infer` and `--stage evaluate` can be run separately. The same arguments
resume completed predictions; changed settings require a new output directory.
Read the top-level `summary.md` for mean-sample ablation results; the general
evaluator's `metrics/summary.md` additionally contains oracle best-of-K results.
The motion diagnostic uses the first specified seed, fixed before seeing scores,
and includes static and wrist-following baselines. Its all-action results inherit
the overlap limitation. No seeds or actions are dropped for prediction quality.

Acceptance: exact coverage of 59 x 2 x K artifacts with matching seed/mode/CFG
metadata; exactly K(K-1)/2 pairs for diversity; zero missing model/H5 prerequisites;
separate leakage strata and video-clustered intervals. A main-metric improvement
is an outcome to test, not a success condition forced by metric or subset choice.

## September 23 completed 59-action run

The run at
`eval_out_generation_metrics/reconstruction_generation_test59_d440k_m420k_ddim5_k1/`
completed 118 predictions (59 per method), geometric scoring, video-clustered
paired analysis, and static/wrist-following motion diagnostics on the user's
8x4090 node. The fixed seed was 0. No prediction-quality filtering was applied.

| Subset | Actions / videos | Diffusion-only DTW mm | Mixed DTW mm | Mixed gain | 95% video-cluster CI of gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| All, diagnostic | 59 / 53 | 58.925 | 50.873 | 8.052 (13.7%) | [0.519, 14.810] |
| Training seen | 50 | 58.025 | 53.181 | 4.844 (8.3%) | [-3.824, 12.894] |
| Unseen action | 9 / 8 | 63.925 | 38.054 | 25.870 (40.5%) | [7.676, 51.036] |
| Validation video | 8 / 7 | 53.221 | 36.044 | 17.176 (32.3%) | [3.978, 32.710] |

On the validation-video subset, MPJPE improves from 67.523 to 54.300 mm
(19.6%; paired video-cluster gain CI [6.524, 22.301] mm). Relative DTW improves
from 46.301 to 23.505 mm. On all 59, MPJPE improves from 83.704 to 75.010 mm.
These are favorable results for mixed *versus this retained diffusion-only
checkpoint*. The 8-action subset is small, and the 440k/420k step mismatch and
different training-code fingerprints remain confounders. The 59-action aggregate
also includes 50 training-seen actions, so the 8 validation-video actions are
the relevant held-out statement.

The motion audit materially narrows the interpretation. Across 59 actions,
mean path-length/GT is 0.834 for diffusion-only and 0.584 for mixed; mixed is
more conservative. Raw mean acceleration is 2.192 versus 2.007 m/s², consistent
with smoother predictions, while acceleration error is essentially tied
(5.366 versus 5.344 m/s²). Moving velocity error improves from 162.1 to
145.2 mm/s, yet a simple frozen-pose baseline following the input 2D wrist at
fixed depth scores 129.8 mm/s. That baseline also has lower DTW (39.88 mm) and
MPJPE (56.13 mm) than either learned run on all 59; on the validation-video
eight, its DTW is 32.90 mm versus mixed 36.04 mm. Therefore the model-to-model
improvement alone does not establish realistic learned dynamics beyond the
future-wrist input.

For relative DTW on the eight validation-video actions, mixed is 23.51 mm and
the wrist-following baseline is 32.90 mm. This points toward learned relative
movement, but a paired bootstrap over the seven videos gives a baseline-minus-
mixed improvement interval of [-2.32, 30.93] mm, including zero. Absolute DTW
remains the prespecified primary metric.

K=1 cannot measure conditional sampling variability. Do not describe mixed as
“more deterministic” from this run. For a stronger paper-level claim, train a
same-code, same-step diffusion-only/mixed pair on the current exclusion manifest
and repeat with more than one training seed. The current data support the
narrower observation that reconstruction-inclusive training is associated with
lower generation error for the compared checkpoints, including the 8 unseen
validation-video actions.

## September 23 full-action rescore of the original 62

The saved 420k diffusion-only and mixed/base predictions for the 62 actions
were also rescored over their full actions (120 normalized-progress frames),
without new inference or action filtering. The source-video exclusion remains
valid. The reproducible rescore is
`script/rescore_reconstruction_generation_full62.py`; reports are under
`eval_out_generation_metrics/reconstruction_promotes_generation_wrist_full62_ddim2/full_action_120_diff_vs_mixed/`.

| Method | DTW mm ↓ | MPJPE mm ↓ | Global PA mm ↓ | Relative DTW mm ↓ |
| --- | ---: | ---: | ---: | ---: |
| Diffusion-only 420k | 60.488 | 79.263 | 34.044 | 43.330 |
| Mixed/base 420k | 56.584 | 72.082 | 32.263 | 44.403 |
| Static first GT pose | 51.848 | 61.289 | 33.676 | 51.848 |
| Frozen pose + provided future 2D wrist | 37.223 | 56.771 | 28.419 | 37.223 |

The mixed run improves absolute DTW by only 3.904 mm (6.5%) and MPJPE by
7.181 mm (9.1%) versus diffusion-only, while relative DTW is slightly worse.
Neither learned run beats the static-first-pose control on absolute DTW, much
less the wrist-following control. The latter uses the *GT initial 3D pose and
depth* and is an oracle-anchored diagnostic, not a fair input-matched competitor;
nevertheless, it exposes how much of this metric the provided future wrist and
initial pose can explain without generating changing hand articulation. Even
the high-wrist-motion third (21 actions, GT max wrist excursion >81.858 mm)
has relative DTW 72.394 mm for the wrist control versus 78.005/83.483 mm for
diffusion-only/mixed. The 59-action split likewise has only two high-motion
validation-video actions, so its favorable subset should not be a headline.

Consequently, neither the current 59 nor the original 62 under this
generation_wrist protocol is a strong *main* ablation for the claim that
reconstruction improves dynamic hand generation. This is a dataset-plus-
conditioning/evaluation limitation, not proof that the entire HoloAssist data
are unusable. A stronger test needs more held-out active manipulations and
input-matched controls, with primary scores on root-relative hand articulation,
object-relative/contact behavior, or motion beyond the supplied wrist path.
Correction: the four H5 files are only the legacy local mirror at
`mano_hand_transl_v5/taco/test`, not the complete TACO test split. The complete
source at `/inspire/dataset/mano-hand/v5/taco/test` has 1,942 H5 sequences
from 225 videos. A read-only audit found all 1,942 readable, at least 81 frames
long, with at least 60 valid right-hand frames, and zero `videoTime` overlap
with the 857 H5 files in the old models' TACO text-training source. Both old
training configs also include TACO reconstruction windows derived from train.
Only 205 of the 1,942 test sequences have existing YOLO visual sidecars; full
test inference must use the same H5-embedded visual features for both models
unless additional sidecars are produced. TACO full test is therefore a viable
larger within-dataset diagnostic, subject to the same checkpoint/code confounds
and the wrist-following baseline test.

`script/run_reconstruction_generation_taco_test.py` prepares the full-test
comparison with retained diffusion-only 440k and mixed 420k checkpoints,
DDIM5/CFG1/seed0, `generation_wrist`, and 120-frame full-action scores. It
supports `--dry-run`, `--audit-only`, `--stage infer`, and `--stage evaluate`.
The acceptance condition is 1,942 paired conditions per method per seed,
zero TACO train-video overlap, no missing/duplicate rollout, and reporting of
static/future-wrist controls alongside the learned-model comparison. This is
not a same-step or same-training-code causal ablation.

The 1,942 full test H5 files were copied without replacing the four-file
legacy mirror to
`gen_hand_offline_data/gen_hand/mano_hand_v5_full/taco/test` on the shared
`/inspire/hdd/global_user/ky26130` filesystem (76,174,810,272 bytes total).
Rsync completed successfully, a subsequent size/time dry-run found zero
pending transfers, and the GPU notebook can see the copied paths. The runner
defaults to that shared data root and also accepts `--data-root`. A one-action
GPU smoke test on the legacy mirror succeeded with mixed 420k/DDIM5. After the
existing eight-GPU job was stopped, the full TACO comparison was started as
qzcli detached job `qzcli_be0f1f82_1790136529_d608b544` on notebook
`17e3ab62-e554-402d-8ca7-bcd6a94a8644`. Its output root is
`eval_out_generation_metrics/reconstruction_generation_taco_test1942_d440k_m420k_ddim5_k1`.
The first diffusion-only batch generated predictions successfully; final
metrics were not yet available when this note was updated.

Both arms subsequently completed all 1,942 predictions. Initial geometric
scoring stopped because TACO H5 has no `object_coord_ratio`; the evaluator
requires the explicit `allow_missing_object_point` option for an object-free
protocol. The TACO runner now includes that option, and a single saved rollout
was decoded successfully with an absent object point. Re-score with
`--stage evaluate` to reuse all saved predictions; object-dependent metrics
will be unavailable, while DTW, MPJPE and PA remain defined.

## September 23 completed full TACO test

Both 1,942-prediction arms and the object-free rescore completed. The fixed
population spans 225 `videoTime` groups with zero overlap against the 857
TACO train-source videos. The paired **video-cluster** intervals below come
from `paired_mean_sample_summary.json`; the general evaluator's separate
bootstrap treated each action as its own group because TACO H5 lacks its
HoloAssist-specific video attribute, so do not use that report's intervals.

| Metric (lower better) | Diffusion-only 440k | Mixed 420k | Mixed minus diffusion-only |
| --- | ---: | ---: | ---: |
| Absolute wrist DTW, primary | 884.554 mm | 948.008 mm | +63.454 mm (worse) |
| Frame-0-relative wrist DTW | 114.402 mm | 96.118 mm | -18.283 mm (better) |
| MPJPE | 901.589 mm | 938.474 mm | +36.886 mm (worse) |
| RA-MPJPE | 59.116 mm | 79.709 mm | +20.593 mm (worse) |
| Frame PA | 10.765 mm | 12.438 mm | +1.673 mm (worse) |
| Global PA | 64.459 mm | 67.415 mm | +2.957 mm (worse) |
| Acceleration error | 3.043 m/s² | 2.721 m/s² | -0.322 m/s² (better) |

The primary DTW difference has video-cluster CI for diffusion-only minus
mixed [-67.304, -59.537] mm: mixed is clearly worse on this metric. The
relative-DTW gain is 18.283 mm, CI [14.142, 22.588] mm, but this metric
subtracts each method's own first wrist position and still measures wrist
motion, not finger articulation. Mixed's predicted/GT wrist path ratio is
0.576 versus diffusion-only's 0.802, consistent with more conservative,
smoother motion. The oracle-anchored frozen-pose/future-wrist control has
relative DTW 59.821 mm, lower than either learned method, and absolute DTW
59.821 mm; it uses GT first-frame 3D pose/depth and is diagnostic rather than
an equal-input model baseline. A spot check on `seq_1` found GT first-wrist
depth 2.102 m versus predictions 0.976/0.815 m, explaining one large
absolute error but not establishing the full-set cause. Object-dependent
metrics are unavailable because TACO H5 has no annotated object point.

This full test does **not** support a claim that reconstruction improves the
prespecified primary generation metric. It supports only a narrower
association with lower relative-wrist DTW and acceleration error for these
unequal-step, different-code checkpoints; other pose metrics worsen.
