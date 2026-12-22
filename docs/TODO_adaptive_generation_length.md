# TODO: Adaptive & Unbounded Generation Length for Free-Text Inference

## Context & Problem Statement
Currently, `demo/run_demo.py` (`demo/common.py::prepare_demo_sample`) initializes the diffusion noise horizon `L` directly from `raw_sample["length"]` (the ground-truth clip length) along with the ground-truth `L`-frame camera pose trajectory `T_w2c`.

During free-text or counterfactual generation (where only the initial RGB-D scene `first_img + xyzmap`, optional initial hand state `mano0`, and an arbitrary user prompt `--text` are available):
1. **No ground-truth `length` exists at deployment time.**
2. **Action-horizon mismatch**: If the source sample was a short `55`-frame (~1.8s) reach clip (e.g., `H2O seq_310`), overriding `--text` with a multi-stage instruction (*"grasp the milk carton, move it over the mug, and tilt to pour"*) truncates generation mid-action. Conversely, forcing a short instruction (*"touch the cup"*) into `120` frames forces the model to hallucinate post-completion motion.
3. **Immediate inference workaround (implemented in `eval_fixed120_multidataset_notaco.py`)**: Decouple inference from GT `length` by padding/setting every rollout to the canonical sliding-window training horizon `L = 120` with static frame-0 camera extrinsics `T_w2c[t] = T_w2c[0]`.

---

## Item 1 (Single-Window Diffusion): End-of-Action / Adaptive Length Prediction

Two lightweight training-supported mechanisms for single-window (`L <= 120`) generation:

### Option 1A — Co-Denoised `stop / progress` Scalar Channel (Recommended)
- **Formulation**: Append 1 scalar dimension `e_t in [0, 1]` to the `230`-D dual-hand MANO latent (`230 -> 231` dims in `HandDenoiser`).
  - Ground-truth target `e_t`: smooth ramp `0 -> 1` over the final `k = 6` frames of valid completed actions (and `0` on mid-action sliding windows that truncate before action completion).
- **Inference**: Always sample a canonical `L_max = 120` window; trim the output sequence at the first frame `t*` where `e_t > 0.8` (with a minimum horizon guard `t* >= 20` and optional velocity-settle check).
- **Pros**:
  - Zero separate length-prediction error propagation; completion timing is generated *jointly* with the stochastic motion trajectory (a fast reach finishes early, a hesitant/curved reach finishes later).
  - Directly compatible with `strict=False` / zero-init warm-start of the extra input/output linear row & column in `HandDenoiser`.

### Option 1B — Multimodal `ScenePromptGroundingFusion` Length Predictor Head
- **Formulation**: Pool the fused `(scene_tokens, text_tokens)` output of `ScenePromptGroundingFusion` (plus `mano0` token when provided, since initial hand-to-object distance affects travel duration) into a 2-layer MLP predicting normalized duration `L_hat in [24, 120]`.
- **Loss**: Auxiliary `0.05 * SmoothL1Loss(L_hat / 120.0, L_gt / 120.0)` trained only on un-truncated full-action clips.
- **Inference**: Predict `L_hat = clamp(round(head(scene, text, mano0)), 24, 120)`, then allocate `(B, L_hat, 230)` noise for DDIM sampling.

---

## Item 2 (Long-Horizon / Multi-Stage Prompts > 4s): Chunked Autoregressive Rollout

For compound instructions exceeding `120` frames (4 seconds at 30 FPS), e.g., *"twist off the bottle cap, set the cap down, then pick up the bottle and pour into the bowl"*:

1. **Chunked Conditional Training (`L_chunk = 60` or `120`, overlap `K_hist = 4..8` frames)**:
   - Condition each chunk on:
     - Current (or initial static + updated object-state) `scene_tokens`,
     - Past `K_hist` frames of dual-hand MANO latents (`history_tokens` generalize `mano0_tokens` from 1 frame to `K_hist` frames so velocity & acceleration are continuous across chunk boundaries),
     - Global text prompt (or sub-goal segment text + chunk index embedding).
2. **Autoregressive Stopping Criterion**:
   - Combine with **Option 1A (`stop` channel)**: roll out chunk `c = 0, 1, ..., C_max` autoregressively, feeding the last `K_hist` decoded frames of chunk `c` as the prefix condition of chunk `c + 1`, and terminate as soon as `e_t > 0.8` fires inside the active chunk.
3. **Relevant Code Touchpoints in `gen_hand_v2`**:
   - `model/hand_denoiser.py`: `mano0_tokens` (`(B, 2, D)` -> `(B, 2 * K_hist, D)`) and `output_dim` (`230 -> 231` for `e_t`).
   - `demo/common.py` & `demo/run_demo.py`: `--gen-length` CLI flag + `--auto-trim-stop` / `--max-chunks`.
