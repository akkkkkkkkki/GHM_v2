# 0917 step350k generation comparison: protocol and reporting notes

## Why 274 exclusions do not imply 274 evaluation actions

The training exclusion and evaluation eligibility checks serve different purposes.
The HoloAssist training view contained 17,744 clips; 274 clips matching LatentAct
tasks/test identities were excluded, leaving 17,470 clips. Exclusion does not
guarantee that a clip supports the current matched full-action evaluation.

The evaluation eligibility audit is:

| Stage | Actions |
| --- | ---: |
| LatentAct tasks/test IDs | 1,959 |
| Native theta sequence at least 30 frames | 1,226 |
| Exact match to our available train/val data | 329 |
| Pass LatentAct camera filter | 137 |
| Pass remaining contact, H5-length, right-hand-validity and depth checks | 60 |
| Released contacts available for every inference chunk | 59 |

The H5 length requirement is 30–120 frames. Rejection reasons in the audit can
overlap, so their counts must not be added directly. seq_1190 is the final
exclusion because a later chunk lacks a released contact.

The 60 candidates consist of 52 actions from official training videos and 8
from official validation videos. This is not simply a subset of the 274
training removals: one training-source candidate, seq_13808, was already absent
from the pre-exclusion cleaned training view. The final comparison contains 59
actions from 53 videos: 51 training-video actions and 8 validation-video actions.
All evaluated source H5s are absent from the audited checkpoint training
manifest. This is action-level holdout, not a video-disjoint test for all 59.
Report the 8 official-validation-video actions separately. Eligibility filters
do not use prediction quality.

Audit sources (relative to the parent of this repository):

- `gen_hand_offline_data/gen_hand/staging/holoassist_lt120_clean_no_latentact_tasks_test_20260915/selection.json`
- `gen_hand_eval_data/holoassist_latentact_tasks_test_expanded_v1/audit_official_cam_filter.json`

## Model inputs and temporal protocol

Checkpoint: `0917_xperience_holoassist_full_big_no_latentact_20260917_171017/checkpoints/eval_keep/official_v7_best3/step00350000.ckpt`.
Ours uses generation_wrist, CFG=1, DDIM=5, seed=0, with one full-action prediction
and the future GT 2D wrist trajectory as conditioning. LatentAct uses
deterministic 30-native-frame chunks, each conditioned on its starting RGB and
released 3D contact. Chunks are transformed to the whole action's first-camera
frame C0 and concatenated without blending or GT-hand registration.

This is a differently conditioned comparison, not an identical-input or
unconditional generation benchmark. It is also not a reproduction of the
original paper's complete test-set protocol.

Metrics use right-hand trajectories in C0, independently resampled to 120
normalized-action-progress samples. Velocity differences use time intervals
derived from the GT action duration; they are not native-frame timing metrics.
Velocity error includes chunk-boundary discontinuities, so it measures the
concatenated system, not only within-chunk prediction quality. Rendered videos
are 120 frames at 20 fps; their six-second display duration is not native time.

## Metrics and runnable scripts

Retain DTW and relative DTW for trajectory comparison, framewise MPJPE for
progress-aligned position error, root-relative MPJPE for hand pose, and PA-MPJPE
as a supplementary shape/pose diagnostic. Per-frame PA removes rigid alignment
and scale and therefore cannot validate global motion. Also report GT-motion
strata and motion amplitude; amplitude agreement alone does not establish
correct movement direction or timing.

Both Static (first GT pose repeated) and a frozen-pose baseline following the
input 2D wrist at fixed camera depth must remain visible. They expose benefits
attributable to the input wrist or small GT motion rather than learned dynamics.
The latter baseline uses camera transforms, the initial GT pose/depth, and future
2D wrist, but no future 3D hand pose.

Run existing baseline/position/motion diagnostics:

```bash
bash script/run_0917_step350k_wrist_ddim5_dynamic_eval.sh
```

Run the new joint-velocity and temporal-sensitivity diagnostics:

```bash
bash script/run_0917_step350k_wrist_ddim5_joint_dynamics.sh
```

Both operate on saved predictions on CPU; no generation rerun is needed.
Override `PYTHON` for another environment and `WORKERS` for available CPU cores.
The data and MANO assets referenced by the manifest must be accessible.

The new script evaluates global MPJVE, wrist velocity error, and root-relative
MPJVE (subtract each frame's own wrist, exclude the zero wrist joint). The last
metric removes translation, but retains hand rotation and finger articulation;
it is not a finger-only metric. GT local-speed >=20 mm/s selects active
intervals. It checks nominal finite-difference intervals of 33.3/100/200 ms,
with no smoothing and with a 100-ms centered box filter applied identically to
GT and predictions. Actual frame-rounded intervals and active support counts
are saved in the CSV. Pseudo-GT estimator noise remains a limitation.

New outputs are under:
`eval_out_generation_metrics/0917_step350k_latentact_tasks_test_expanded_wrist_cfg1_ddim5_fullseq/joint_dynamics_temporal_sensitivity_v1/`.

The 59-action run completed. Raw nominal-33.3-ms results, in mm/s:

| Method | Global MPJVE | Root-relative MPJVE |
| --- | ---: | ---: |
| Static | 141.37 | 77.40 |
| Frozen pose + input wrist | 135.29 | 77.40 |
| Ours | 162.73 | 93.19 |
| LatentAct | 346.14 | 223.75 |

Across all six temporal settings, aggregate velocity error is lower for Ours
than LatentAct but higher than the two simple baselines. These results do not
establish superior dynamics over static predictions. A low DTW score alone
does not establish realistic motion; adding velocity error alone also does not
solve the static-baseline issue. Report the complementary diagnostics and the
limitation instead of selecting only favorable metrics.

## Suggested appendix text

For the HoloAssist component of training, we used 17,470 clips from the official
training split after excluding 274 clips matched to LatentAct's tasks/test
partition. We evaluated on 59 matched actions from that partition satisfying
the data-validity requirements of our full-action comparison, including released
contact availability for every LatentAct chunk. All evaluated clips were absent
from our training manifest; 51 originated from official training videos and 8
from official validation videos. We therefore distinguish action-level holdout
from the latter video-level holdout subset and report both. Our model was
conditioned on the full GT 2D wrist trajectory, whereas LatentAct received RGB
and released contact information at each chunk start. We report trajectory and
pose errors alongside motion-stratified and joint-velocity diagnostics, with
static and wrist-following baselines to contextualize low-motion solutions.

## Qualitative figures

Suggested existing solid-shaded mesh videos: seq_18904 and seq_3923 for moving
successes, seq_16536 for small motion, and seq_3561 for a moving failure.
seq_11788 is an additional moving example from the 8-action validation-video
subset. These are selected illustrations, not an unbiased sample of performance.
Retain identical frame indices/cameras across methods and disclose wrist
conditioning. Include a motion magnitude or wrist trajectory in the figure
caption; still frames alone cannot establish temporal fidelity.

Videos live under the experiment's
`visualizations_full_action_120_right_shaded/seq_*/` directories. The full
59-action quantitative table, not the selected figures, determines aggregate
claims.
