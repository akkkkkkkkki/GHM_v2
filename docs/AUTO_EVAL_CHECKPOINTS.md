# Training-time checkpoint evaluation

`script/auto_eval_checkpoints.py` watches the rolling recovery checkpoint made by
`script/train_minimal.py`, captures it before Lightning rotates it away, and runs
the HOT3D common70 evaluator in a separate process. An evaluator crash does not
stop training, and completed/failed tasks are persisted across watcher restarts.

## 1. Enable step checkpoints

Set the recovery checkpoint cadence in `conf/config.yaml` or the selected
experiment YAML:

```yaml
logging:
  recovery_checkpoint_interval_minutes: 0
  recovery_checkpoint_every_n_train_steps: 10000
```

The training callback only keeps the latest recovery checkpoint. The watcher
hard-links each selected checkpoint into `RUN_DIR/auto_eval/snapshots/` as soon
as the file is complete, so the old bytes survive rotation without an immediate
multi-GB copy. A cross-filesystem checkpoint directory automatically falls back
to a copy.

The recovery save cadence must be no larger than the evaluation cadence. For
example, saving every 10k steps supports evaluating every 10k or 20k steps.

## 2. Start the watcher

Start it after the run directory exists. This launches a detached tmux session:

```bash
cd /inspire/hdd/global_user/ky26130/gen_hand

bash script/auto_eval_checkpoints.sh start /path/to/outputs/runs/RUN_NAME \
  --every-n-steps 10000 \
  --min-step 10000 \
  --gpu-ids auto \
  --min-free-gpu-mib 12000
```

To evaluate only explicit optimizer steps and stop afterward:

```bash
bash script/auto_eval_checkpoints.sh start /path/to/outputs/runs/RUN_NAME \
  --steps 120000,130000,140000,150000,160000,170000 \
  --exit-when-complete
```

`--gpu-ids auto` uses all GPUs visible on the node (for example, `0,1,2,3` on a
four-GPU node). `--min-free-gpu-mib` is checked on every requested GPU before evaluation starts.
Add `--max-gpu-utilization 20` if evaluation should wait until training is mostly
idle, or choose GPUs not used by training. Use `--min-free-gpu-mib 0` to disable
the memory gate.

## 3. Inspect or stop it

```bash
bash script/auto_eval_checkpoints.sh status /path/to/outputs/runs/RUN_NAME
bash script/auto_eval_checkpoints.sh stop /path/to/outputs/runs/RUN_NAME
```

The run-local outputs are:

- `auto_eval/state.json`: durable queue state and retry count.
- `auto_eval/watcher.log`: watcher process log.
- `auto_eval/logs/stepXXXXXXXX.log`: full evaluator log for each checkpoint.
- `auto_eval/metrics.csv`: all numeric metrics flattened across checkpoints.
- `auto_eval/metrics.json`: the complete nested metric blocks across checkpoints.

The evaluator's final reports remain under
`outputs/shared_detector_eval/reports/`. Captured snapshots are deleted only
after a valid final JSON report exists; pass `--keep-snapshots` to retain them.
The watcher never deletes the original training checkpoint.

## Optional native-C0 off-image diagnostic

The common70 evaluator can additionally score its existing native-C0 prediction
on a frozen raw-MANO visibility mask: fewer than two GT joints project inside
the image. It uses the `camera_from_world_invisible_filled` GT package for targets
only, including valid off-image slots missing from the original package.
The existing shared-YOLO and all-GT reports/metrics are unchanged.

This is **natural shared-YOLO-input native-C0 evaluation**, not the historical
`script/hot3d_infill` DDIM/bidirectional algorithm. It does not rerun inference,
clear conditioning, insert GT boxes, change the predicted GO anchor, or blend
trajectories. The report audits how many selected frames still have a detector
box or crop feature; it must not be described as a forced no-visual-input test.

Enable only the desired run by creating `RUN_DIR/auto_eval/offimage_eval.json`:

```json
{
  "schema": "hot3d_offimage_eval_config_v1",
  "enabled": true,
  "device": "cpu",
  "reference_manifest": "/inspire/hdd/global_user/ky26130/outputs/shared_detector_eval/protocols/hot3d_offimage_reference_v1.json",
  "filled_gt_root": "/inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/mano_hand_transl_v6_hot3d_left_refit_camera_from_world_invisible_filled/hot3d/test"
}
```

Each new evaluator process reads this opt-in file, so a running checkpoint
watcher does not need restarting. Existing completed results can be backfilled
without a retained checkpoint or model/GPU inference:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /root/miniconda3/envs/genmo/bin/python -m script.eval_metrics.offimage_native_c0 \
  backfill --run-dir /path/to/RUN_DIR
```

The default selects the latest completed checkpoint per `--run-dir`; repeat that
argument for multiple runs, or use `--all-completed` for retained prediction
caches from all completed checkpoints. `--report` selects an explicit common70
JSON. Backfill keeps the original JSON as `.json.pre_offimage_v1`, adds one marked
Markdown section, and leaves the old metric blocks intact. The running watcher
refreshes its latest-checkpoint CSV/JSON summary when it sees the changed report.

New columns are under `metrics.offimage_native_c0.{both,left,right}`. Detailed
`*_offimage_native_c0.json` reports preserve selected frame indices, mask hash,
source signatures, newly filled/unavailable GT counts, and prediction coverage.
MPJPE and PA use only selected finite hand frames. W fits each hand's first two
evaluable off-image frames in the sequence; WA fits all its off-image frames.
These subset alignments are distinct from common70 shared-YOLO/all-GT and from
the historical segment/visible-anchor infill metrics. Invalid predictions and
unavailable GT are counted explicitly; a missing GT bbox does not exclude a frame.

The frozen reference is prepared once from the complete released-rule manifest:

```bash
/root/miniconda3/envs/genmo/bin/python -m script.eval_metrics.offimage_native_c0 \
  prepare-reference --source /path/to/hot3d_hawor_missing_manifest.json \
  --out /path/to/hot3d_offimage_reference_v1.json
```

Preparation records all split sequences (including zero-missing sequences),
raw frame/timestamp mapping, and source SHA256. A different reference must use a
different output path; existing frozen references are not silently overwritten.

## Useful checks

Preview checkpoint selection and the exact evaluator commands without changing
state:

```bash
/root/miniconda3/envs/genmo/bin/python script/auto_eval_checkpoints.py \
  --run-dir /path/to/outputs/runs/RUN_NAME \
  --steps 120000,140000,160000 \
  --dry-run
```

Run in the foreground for troubleshooting:

```bash
bash script/auto_eval_checkpoints.sh run /path/to/outputs/runs/RUN_NAME \
  --every-n-steps 10000
```
