# HoloAssist GenHand vs LatentAct action-start evaluation

## Frozen data protocol

This comparison uses one condition at the start of each HoloAssist fine action.
It does not enumerate overlapping stride-1 windows.

- Development validation: LatentAct `setting=tasks, split=val`, 10 actions from
  7 source videos.
- Final test: LatentAct `setting=tasks, split=test`, 16 actions from 14 source
  videos. It contains the original 12 pilot actions plus 4 additional eligible
  actions.
- Both methods receive the same action-start RGB image, action text, and
  first-frame contact pixel. Neither method receives a GT wrist trajectory.
- GenHand trajectories and HoloAssist pseudo-GT are sampled at the timestamps
  of LatentAct's 30 native steps, using each video's real source FPS.
- Every source video is absent from the GenHand training-video set.

The selection is prediction-independent. It requires an exact
video/action/start-frame match, 60--120 GenHand frames, a valid right hand for
the full clip, at least 30 LatentAct native frames, a finite first-frame
contact, a valid in-image projection, and at most 20 cm contact/scene depth
disagreement.

This is a shared action-start protocol, not LatentAct's official benchmark.
The official loader enumerates overlapping stride-1 windows and applies an
internal MANO camera-translation outlier filter. Each record retains
`latentact_official_cam_filter_pass` for audit, but this flag is not used to
select the action-start set because the original 12-sample pilot did not use
that filter either.

For the strict paper-compatible matched comparison, rebuild with
`--require-latentact-official-camera-filter`. This keeps 2 validation actions
and 8 test actions from the current frozen intersection. It still is not the
official full benchmark: it uses one matched action-start window per action so
that GenHand and LatentAct are evaluated on exactly the same conditions.

Frozen artifacts:

- Development selection:
  `/inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_val.json`
- Final selection:
  `/inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_test.json`
- Rejection and leakage audit:
  `/inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/audit.json`

Rebuild them with:

```bash
/root/miniconda3/envs/genmo/bin/python \
  script/build_holoassist_latentact_action_start.py

# Strict common-subset selections are written as
# tasks_{val,test}_official_cam_filter.json, leaving the legacy files intact.
/root/miniconda3/envs/genmo/bin/python \
  script/build_holoassist_latentact_action_start.py \
  --require-latentact-official-camera-filter

CUDA_VISIBLE_DEVICES=0 /root/miniconda3/envs/genmo/bin/python \
  script/recompute_h5_text_embeds.py \
  --input /inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/staging/holoassist/val \
  --write --no-target-filter --stale-only --device cuda:0 --batch-size 8
```

## Evaluation order

Use `tasks_val.json` to choose the checkpoint and inference policy (including
stochastic noise versus zero noise). Freeze those choices before running
`tasks_test.json`. The old 12-sample test pilot must not be used again to tune
the choice.

For the current epoch-09 checkpoint, deterministic zero-noise validation is:

```bash
bash run_holoassist_zeroshot_generation_metrics.sh \
  --checkpoint /inspire/hdd/global_user/ky26130/outputs/runs/0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0_20260910_221702/checkpoints/epoch09-val_loss_total0.0337.ckpt \
  --selection /inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_val.json \
  --num-seeds 1 --force-zero-noise --allow-holoassist-trained
```

If validation confirms that policy, replace `tasks_val.json` with
`tasks_test.json` and use a new `--output-root` for the one-time final run. For
stochastic best-of-20, omit `--force-zero-noise` and set `--num-seeds 20`.

The primary fair-comparison table must instead use K=1 and the strict
selection. Both methods receive one stochastic sample at the same nominal
seed; the strict runner rejects GenHand-only `--force-zero-noise`. The runner
validates all invariants before inference:

```bash
bash run_holoassist_zeroshot_generation_metrics.sh \
  --checkpoint /path/to/genhand.ckpt \
  --selection /inspire/hdd/global_user/ky26130/gen_hand_eval_data/holoassist_latentact_action_start_v1/tasks_test_official_cam_filter.json \
  --num-seeds 1 --fair-latentact --skip-visualize
```

This mode adds `latentact_table1_pose` to `report.json` and a dedicated table
to `summary.md`: paper M-PE is `mpjpe_mm / 10`, and paper M-PA is the single
whole-trajectory Procrustes value `pa_mpjpe_global_mm / 10`. The units are cm.
The table is explicitly labeled as a matched common subset, not as a
reproduction of LatentAct's full test number.

## Reported metrics

LatentAct-compatible pose metrics:

- MPJPE in the fixed first-camera frame
- RA-MPJPE (per-frame wrist/root alignment)
- per-frame PA-MPJPE (`mpjpe_pa`)
- global trajectory PA-MPJPE (`mpjpe_pa_g`)
- first-frame-transform PA-MPJPE (`mpjpe_pa_f`)

GenHand generation metrics are reported from the same selected rollout:

- absolute and frame-0-relative wrist trajectory DTW
- trajectory ADE/FDE
- wrist-to-object distance curve, minimum-distance error, and closest-contact
  timing error
- contact-aligned global-orientation error
- acceleration magnitude and acceleration error against GT
- within-condition rollout diversity for stochastic K > 1

The report also includes paired 95% bootstrap confidence intervals clustered
by source video. Differences are `method_a - method_b`; negative values favor
method A for these lower-is-better metrics.

LatentAct's 778-vertex contact-map precision/recall/F1 is not reported as a
cross-method metric: GenHand does not emit an equivalent per-vertex contact
classification output. Reporting it for LatentAct alone would not be a paired
comparison.
