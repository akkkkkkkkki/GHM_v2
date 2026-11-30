# Generation diversity: Ours +/- future wrist, LatentAct

This runner uses exactly the 59 matched actions in the step350k comparison.
Each action has seeds 0–4 for three methods: Ours `generation_wrist`, Ours
`generation`, and LatentAct with `--stochastic` (codebook sampling). Ours uses
the same 0917 step470k checkpoint, CFG=1 and DDIM=5 for both branches. No-wrist
means no future wrist trajectory; the other existing conditions remain.

Run from `gen_hand` on the machine with the model/data mounts:

```bash
GPU_IDS=0,1,2,3 bash script/run_0917_step350k_diversity_k5.sh
```

The launcher defaults to the genmo Python environment and the original
LatentAct path `/inspire/hdd/project/robot-dna/ky26130/latentact`.
`PYTHON`, `LATENTACT_ROOT`, `LATENTACT_CHECKPOINT_DIR`, and `LATENTACT_MANO_PATH`
can override those paths. `--checkpoint` explicitly selects another step from
the same training run. The runner uses that step in prediction paths, the
default output directory and report provenance. The old 350k manifest is used
only for the action set, GT and alignment; all Ours predictions are rerun.
The user selected 470k after the best-3 keeper discarded 350k on September 22.
The shell launcher retains its original filename for command compatibility.

Before GenHand inference, the selected checkpoint is hard-linked into
`checkpoints/diversity_pinned/` under the same training run. This does not copy
the 8 GB file, and it keeps the weights available if the keeper removes its
original link. The checkpoint occupies disk until all links are removed;
these pinned links are intentionally retained after evaluation. Existing
pinned weights are never overwritten. A restored checkpoint must stay under
the original run's layout with its `resolved_config.yaml`.

```bash
# Read-only plan, prints missing paths without starting inference:
bash script/run_0917_step350k_diversity_k5.sh --dry-run

# Optional separate stages, all using the same output/settings:
bash script/run_0917_step350k_diversity_k5.sh --stage genhand
bash script/run_0917_step350k_diversity_k5.sh --stage latentact
bash script/run_0917_step350k_diversity_k5.sh --stage evaluate
```

GenHand distributes actions over `GPU_IDS`; LatentAct uses the first GPU.
LatentAct starts a fresh process for each action/seed, keeping random sampling
independent of resume order; all chunks of that action are sampled together.
Completed GenHand predictions are checked by seed/mode/CFG metadata before
reuse; LatentAct uses the existing artifact-completeness checks. Re-running
the same command resumes generation. Changing seeds/model paths requires a
new `--output-dir`. No old deterministic LatentAct predictions are reused.
Logs are saved under `logs/`; a failed command reports its log path.

Outputs default to the original experiment's
`diversity_step00470000_k5_wrist_and_no_wrist/` directory:

- `summary.md`: diversity and mean/best errors, for all 59 and the 8 validation-video actions.
- `diversity_bestof_per_condition.csv`: all metrics, supported K and selected seed IDs per action.
- `diversity_bestof.json`: aggregate values and support counts.
- `metrics/report.json`, `metrics/summary.md`: complete existing geometric evaluator results and paired bootstrap comparisons.
- `comparison_manifest.json`, `matched_selection.json`, `run_config.json`: exact inputs and sampling settings.

Acceptance: 885 entries (59 x 3 x 5), exactly 5 distinct seed files per
method/action, and 10 unordered pairs per diversity calculation. Missing
actions/seeds or incomplete diversity pair support are errors. Identical
generated motions are kept, so collapsed sampling correctly has zero diversity.

Every sample contributes to diversity regardless of accuracy. Reported
distances are mean wrist/global-joint/root-relative Euclidean distance in mm,
and global orientation geodesic distance in degrees, after full-action
resampling to 120 progress frames. Root-relative diversity follows the existing
21-joint implementation including the zero wrist joint, retains hand rotation,
and is not a finger-only metric. Larger diversity does not imply better motion.

Mean K reports expected error across samples. At DTW best selects one sample
per action by absolute trajectory DTW and evaluates every other metric on that
same sample. Oracle min K minimizes each error metric independently; columns
can refer to different samples and require GT to select. The CSV preserves
those winner identities. A metric with any missing/nonfinite sample value is
excluded for that action, with explicit counts, rather than reducing K.

The wrist branch receives future GT 2D wrist and is expected to have constrained
wrist diversity. LatentAct receives RGB/contact updates at chunk starts.
These remain differently conditioned systems; report the three branches
separately. This run does not recompute the separate joint-velocity sensitivity
audit; it reports existing trajectory/pose/contact/acceleration-error metrics.
