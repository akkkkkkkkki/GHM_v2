ROLLOUT_ROOT=/inspire/hdd/global_user/ky26130/gen_hand/eval_out_generation_metrics/epoch179_genhand_vs_latentact_bestof20

for rollout_seed in {0..19}; do
conda run --no-capture-output -n genmo \
    python script/compare_arctic_generation_methods.py \
    --run-name mix50_direct_mano0_show3d_hot3d_left_refit_8gpu_halfbatch_20260805_023539 \
    --checkpoint epoch179-val_loss_total502.7461.ckpt \
    --runs-root /inspire/hdd/global_user/ky26130/outputs/runs \
    --packages-root /inspire/hdd/global_user/ky26130/gen_hand_offline_data/gen_hand/ego \
    --samples-per-dataset 12 \
    --seed 20260729 \
    --genhand-task generation \
    --genhand-seed "$rollout_seed" \
    --latentact-root /inspire/hdd/project/robot-dna/ky26130/latentact \
    --latentact-checkpoint-dir /inspire/hdd/project/robot-dna/ky26130/latentact/demo/model \
    --latentact-python /root/miniconda3/envs/genmo/bin/python \
    --latentact-mano-path /inspire/hdd/project/robot-dna/ky26130/latentact/assets \
    --latentact-seed "$rollout_seed" \
    --latentact-stochastic \
    --visual-condition base \
    --parallel 8 \
    --gpus 0,1,2,3,4,5,6,7 \
    --metrics-only \
    --out-root "$ROLLOUT_ROOT/rollout_${rollout_seed}"
done

conda run --no-capture-output -n genmo \
    python hand_eval/scripts/run_generation_metrics.py \
    --genhand-root "$ROLLOUT_ROOT" \
    --latentact-root "$ROLLOUT_ROOT" \
    --output-dir "$ROLLOUT_ROOT/metrics" \
    --best-of 20 \
    --closest-frames 20