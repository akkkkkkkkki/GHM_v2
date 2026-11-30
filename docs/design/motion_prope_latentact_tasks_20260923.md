# Motion PRoPE / LatentAct tasks experiment

Experiment: `0923_motion_prope_latentact_tasks_bs256`, inherited from
`0917_xperience_holoassist_full_big_no_latentact`. Training starts from scratch;
the new camera transform has no separately pretrained parameters. Existing
cached image/text features and the baseline's pretrained encoders are reused.

Run from the repository root:

```bash
bash train_sh/0923_motion_prope_latentact_tasks_bs256.sh
```

Defaults: 8 GPUs, batch 32/GPU, accumulation 1, global batch 256. Learning-rate
and loss schedules are inherited without linear LR scaling. If batch 32 does
not fit, the same effective batch can use:

```bash
BATCH_SIZE=16 ACCUMULATE_GRAD_BATCHES=2 bash train_sh/0923_motion_prope_latentact_tasks_bs256.sh
```

Switch the camera encoding off with `MOTION_CAMERA_PROPE=0`; its default in
this experiment is on. The resolved field is
`model.pipeline.model_cfg.denoiser.motion_camera_prope`. All older recipes
default to false and retain their original full-head temporal RoPE. Run names
include the switch value. Switching an already trained model changes its
attention layout; use separate training runs for the ablation.

`DRY_RUN=1` checks the resolved experiment, split routing, effective batch and
checkpoint policy without preparing data or starting training.
`PREFLIGHT_ONLY=1` prepares/verifies the split and runs CPU tests, then exits.
`SMOKE_TEST=1` runs two training batches after preparation. No full-data
preparation or GPU training was run while implementing this change.

## Attention contract

Each motion self-attention head reserves half its channels for camera
projective encoding and half for temporal RoPE. Camera channels are grouped
in fours. Given physical Ci-to-C0 conditions (including the existing camera
noise draw), construct `E = inverse(T_C0_from_Ci)` and
`P = lift(normalized_K) @ E`. Q uses `P.T`, K/V use `inverse(P)`, and the
camera part of the attention output uses `P`. Camera matrix construction,
transforms and attention arithmetic use FP32 before returning to the model's
projection dtype. The head dimension must be divisible by eight.

Projection matrices are built BEFORE the MLP condition vectors are
standardized/clipped. They follow the existing camera availability, task,
dropout and CFG masks. Missing/invalid camera geometry uses identity matrices.
This is motion-token projective conditioning, with no image-patch coordinates
and no new full-video RGB encoder. Original camera MLPs remain enabled.

Image dimensions are preserved before scene skipping/resizing. Use explicit
RGB metadata or the cached full-image shape; legacy EgoDex windows can also
recover the calibrated resize from `K_fullimg`, `K_depth`, and the original
depth-map shape when the rows are proportional. Do not infer width/height
from twice the principal point. Unknown dimensions disable camera geometry.

## HoloAssist split contract

First launch runs `script.prepare_holoassist_latentact_tasks` and builds an
immutable symlink view, leaving existing packages and experiments untouched.
This first pass reads approximately 11 GB of released contact pickles to map
the official `settings.json` tasks global IDs to fine-action identities.
Later launches verify the saved manifests without loading those pickles.

An action identity is `(video, start source frame, end source frame, verb,
noun)`. Its official tasks membership determines train/val/test. An action
assigned to multiple official splits is an error. Unreleased actions are
excluded. The available pool uses the baseline's cleaned original-train
packages plus canonical scene-filtered original-val packages of at most
120 frames. Filenames and original package splits remain intact for the
HaMeR and coordinate sidecar indices.

The new recipe uses 17 train sources (the original 15 non-HoloAssist sources,
plus two HoloAssist tasks/train groups by original package split) and 4
validation sources (the original two HOT3D sources plus two HoloAssist
tasks/val groups). Tasks/test is materialized only for later evaluation.
The original coordinate-text missing-policy remains `disable_coord`; an
original-val package without that sidecar does not invent coordinates.

This aligns action membership on the available GenHand subset. It does NOT
reproduce LatentAct's contact-window enumeration or guarantee coverage of
every released action. The view writes exact package counts, unavailable
contacts, excluded packages, input hashes and frozen manifest hashes:

```text
$HOLOASSIST_TASKS_ROOT/selection.json
$HOLOASSIST_TASKS_ROOT/reports/unavailable_contacts.jsonl
$HOLOASSIST_TASKS_ROOT/reports/excluded_packages.jsonl
$HOLOASSIST_TASKS_ROOT/manifests/{train,val,test}_from_{train,val}.jsonl
```

Default view: `gen_hand_offline_data/gen_hand/staging/holoassist_latentact_tasks_20260923`
under the workspace parent. First-run coverage/counts remain to be established
by that preparation; synthetic split tests do not establish real coverage.

## Checkpoint contract

Every 50,000 optimizer updates save a full-state checkpoint, retaining ALL
periodic saves; no keeper process is needed:

```text
checkpoints/recovery/step00050000.ckpt
checkpoints/recovery/step00100000.ckpt
checkpoints/recovery/last.ckpt -> latest checkpoint
```

Gradient accumulation does not change the meaning of this interval. These
contain optimizer state and can be resumed via the existing training entry
point's `--ckpt-path`; the experiment launcher deliberately starts from
scratch and rejects inherited checkpoint environment variables. Existing
validation-best checkpointing is retained. Old experiments keep the default
rolling retention of one recovery checkpoint.

## Verification

CPU tests cover disabled-path equivalence, projective inverse/direction,
world-coordinate invariance, camera/intrinsics sensitivity, gradients,
chunked and masked attention, BF16 autocast, CFG masking, physical camera
noise before standardization, skipped-RGB image dimensions, split provenance
and disjointness, and full-state checkpoint retention across accumulated
optimizer steps. Launcher dry runs verify both switch settings. GPU memory
at batch 32/GPU and real split coverage are not established by these checks.
