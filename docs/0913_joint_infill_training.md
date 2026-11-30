# 0913 joint-infill training

Base experiment:
`0910_xperience_holoassist_no_show3d_sliding10_frame_scene_no_recon_wrist_mano0`.
This is configuration inheritance, **not** checkpoint initialization.

The user selected delta GO instead of the initially considered 0908 absolute-GO
base. 0910 inherits the 0906 adjacent delta-GO representation, adds HoloAssist,
and disables reconstruction wrist/MANO0 inputs. 0912 variants additionally alter
LR or capacity and are not used here. The new encoding is
`cam0_prev_go_abs_transl`: orientation is an adjacent-frame delta, but translation
remains absolute in C0. Its normalization statistics are inherited from 0910,
not reused from the absolute-GO experiment.

## Changes from the 0910 delta-GO base

- On both training branches, hide `f_cliffcam` and `wrist` at exactly the same
  hand/frames as the sampled `f_imgseq` gap. Bbox-derived CLIFF input is not the
  shared camera-pose condition. Other hands, shared camera, scene and any
  enabled full-image condition remain available.
- Retain the existing no-wrist/no-GT-MANO0 policy for explicit reconstruction
  training sources, matching reconstruction inference. Text-generation sources
  keep their existing task policy; no-text/text-stripped samples are still
  eligible for span augmentation, where wrist is also hidden locally.
- Enable the additional C0 **rollout** chordal GO loss for both regression and
  diffusion, at the inherited weight `0.0083333333`, through
  `go_c0_rollout_modes: [regression, diffusion]`. Absolute-GO chordal weight stays
  **zero**. Unlike 0908 abs-GO, rollout is the active objective in this encoding.
  The base already supervised GO through the latent objective; it did not lack
  all diffusion GO supervision.
- Disable high-noise attenuation of the decoded `transl_c0` auxiliary loss;
  retain its weight `0.25`. The normalized-latent simple objective is unchanged.

Only model inputs are hidden. Do not erase `bbx_xys`, data availability masks,
GT, or motion targets. Existing `reconstruction_available` image-supervision
policy is retained for explicit reconstruction sources. Native C0 root losses
still supervise valid GT in gaps, independently of the crop input mask.
The inherited training rollout loss uses a GT orientation anchor only when
constructing the supervised loss (`go_c0_rollout_anchor_source: gt`); this is
distinct from feeding a GT MANO0 token to the denoiser. Fair inference must still
use regression-derived anchors, never GT anchors. This training/evaluation
anchor mismatch is not changed by this recipe. Valid rollout supervision also
requires a continuous valid chain from its anchor; translation has no such
rotation-chain dependency because it remains absolute C0.

Data, 120-frame sliding10 windows, scene processing, network, optimizer/schedule,
global batch 128 (8 GPUs x 16), and random seed default 42 are inherited.
Gap augmentation is deliberately unchanged: no-text samples, probability 0.75,
1--3 independently sampled spans, each 1--60 frames, random hand. Spans can
overlap or touch boundaries. This version does not add long-gap/boundary
oversampling, nor regression-clamped diffusion training; those would be separate
changes. It therefore addresses specific input/loss mismatches, not every
training-vs-fair-infill difference, and does not guarantee DDIM beats regression.

Old recipes default both new span switches to false. A new
`condition_mask.has_cliffcam_input_mask` exposes the effective bbox input mask
for auditing without changing data-side bbox validity.

## Run

From the repository root, config and CPU checks only (no data materialization,
full model construction, GPU training or checkpoint writes):

```bash
DRY_RUN=1 bash train_sh/0913_xperience_holoassist_delta_go_joint_infill.sh
```

Full inherited data preflight without training (can materialize the existing
HoloAssist staging split as the 0910 launcher does):

```bash
PREFLIGHT_ONLY=1 bash train_sh/0913_xperience_holoassist_delta_go_joint_infill.sh
```

On an allocated 8-GPU node, a two-batch training smoke or full scratch run:

```bash
SMOKE_TEST=1 bash train_sh/0913_xperience_holoassist_delta_go_joint_infill.sh
bash train_sh/0913_xperience_holoassist_delta_go_joint_infill.sh
```

Do not run these two commands concurrently. The launcher rejects inherited
`CKPT_PATH`/`WEIGHTS_ONLY_CKPT_PATH` environment variables. A later resume should
explicitly name a checkpoint from the **new** experiment through
`script/train_minimal.py --exp 0913_xperience_holoassist_delta_go_joint_infill --ckpt-path ...`
with the same device/batch settings. Loading only old weights is a separate
fine-tuning experiment and should not be called scratch retraining.

## Verification and evaluation boundary

The CPU tests exercise actual condition construction/fusion with small synthetic
embedders: hidden bbox/crop/wrist perturbations cannot affect `f_cond`; visible
ones can. They check legacy behavior, per-hand and frame-level masks, source
eligibility, lengths, mode isolation, untouched supervision/camera/scene, exact
config differences from 0910, and nonzero GO/translation gradients at hidden
frames for both low/high-noise samples. They do not replace a real GPU smoke.

Use the existing frozen shared-detector, right-hand-only fair infill evaluator
on all test sequences for reporting; in-image missed detections and off-image
gaps remain separate evaluations. Do not tune masking, noise parameters or
choose checkpoints by the final test split. Use a held-out training-recording
validation split for selection, then run the frozen test protocol. This recipe
does not alter the current evaluator or retroactively rescore old results.
