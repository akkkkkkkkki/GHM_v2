# Add Hand-MDM 300k to the 380k K=5 comparison

Run from `gen_hand`:

```bash
GPU_IDS=0,1,2,3 bash script/run_380k_vs_mdm300k_diversity_k5.sh
```

The runner reuses all 885 existing GenHand 380k (+/- wrist) and stochastic
LatentAct predictions, and generates 295 Hand-MDM samples on the identical
59 actions, with seeds 0–4. The old MDM seed=1234 results are not included.
One sequential process queue runs per GPU; completed predictions are validated
and reused on restart. `--stage generate` and `--stage evaluate` split the work.
`--dry-run` prints the plan and missing prerequisites without inference or writes.

Checkpoint: `motion-diffusion-model/checkpoints/hand_mdm_ego_holoassist_bf16_8gpu/model000300000.pt`.
MDM uses CFG=1, native DDPM1000, GPU FP32 inference, MANO0, text, first-frame
RGB/XYZ and future GT 2D wrist. The former single-sample MDM evaluation used
CPU FP32; its seed and device differ from this run. MDM has its own conditioning
and sampler; this is not an identical-input/sampling-budget comparison.

The checkpoint's training normalization path is
`motion-diffusion-model/checkpoints/hand_mdm_ego_holoassist_8gpu/hand_mdm_stats.json`.
It is required for inference. The BF16 checkpoint contains a reference to this
file, not the normalization values themselves. If moved, pass
`--stats-path /path/to/the/original/hand_mdm_stats.json`. Do not substitute the
six-dataset stats from `checkpoints/hand_mdm_ego/`.

If the original stats have been deleted but the original training data and
allowlist remain unchanged, the repository's original preparation procedure
can rebuild the training manifest and normalization (CPU work; no training):

```bash
cd /inspire/hdd/global_user/ky26130/motion-diffusion-model
/root/miniconda3/envs/genmo/bin/python -m data_loaders.prepare_hand_holoassist \
  --config configs/hand_mdm_ego_holoassist_8gpu.yaml
```

Restoring the original file is preferred when available. Rebuilding depends
on unchanged input data and preprocessing code; it is not verified bit-for-bit
against the deleted file. The runner records the actual stats SHA256.

Outputs go under the existing 380k directory's `with_mdm300k_k5/`:
`summary.md`, `diversity_bestof.json`, `diversity_bestof_per_condition.csv`,
`metrics/report.json`, and `go_mean/go_per_rollout.csv`. The original three-method
reports are preserved. Complete output requires 1,180 manifest entries and 10
diversity pairs per method/action. Every MDM prediction is checked for seed,
checkpoint, condition path, full sequence length, wrist conditioning and finite
MANO parameters. All methods use the existing C0/right-hand/120-progress-frame
evaluation. GO mean is the mean over all five seeds per action, then an equal
mean over actions. Recomputed GO for DTW-selected samples must reproduce the
saved evaluator values before the mean report is accepted.
