# Reconstruction Runtime Benchmark Protocol

## Goal

Compare the reconstruction efficiency of **Ours, HandFlow, HaWoR, WiLoR, and HaMeR** under matched hardware and input clips. Report model-only reconstruction speed separately from raw-RGB end-to-end speed.

The primary unit is a fixed-length 150-frame clip. The final output boundary is the availability of MANO vertices and joints on the GPU.

## Methods and inference boundaries

### Ours

- Core: precomputed HaMeR visual features and bounding boxes → Ours → MANO vertices/joints.
- End-to-end: RGB frames → detector/crop → HaMeR feature extraction → Ours → MANO vertices/joints.

### HandFlow

- Core: precomputed frozen-HaMeR conditions → HandFlow → MANO vertices/joints.
- End-to-end: RGB frames → detector/crop → frozen HaMeR frontend → HandFlow → MANO vertices/joints.
- Do not compare HandFlow's published reconstruction-only FPS with another method's end-to-end FPS.

### HaWoR

- Camera-space: RGB video → detection/tracking → HaWoR reconstruction → MANO vertices/joints.
- World-space: include camera estimation/SLAM and temporal infilling in addition to the camera-space path.
- State explicitly which path is timed.

### WiLoR

- Core: detected/cropped hand image → WiLoR reconstruction → MANO vertices/joints.
- End-to-end: RGB frames → WiLoR detector → WiLoR reconstruction → MANO vertices/joints.
- WiLoR uses its own official detector and reconstruction pipeline; do not add HaMeR.

### HaMeR

- End-to-end baseline: RGB frames → official detector/crop → HaMeR → MANO vertices/joints.
- This baseline isolates the gain and overhead added by temporal reconstruction methods that use HaMeR conditions.

## Measurements

Report both measurements when implementation permits:

1. **Core reconstruction throughput**
   - Conditions/crops are already resident in memory.
   - Start immediately before the reconstruction model forward pass.
   - Stop after MANO vertices and joints are produced.
   - Exclude detector, visual frontend, file I/O, checkpoint loading, rendering, and result serialization.

2. **End-to-end throughput**
   - RGB tensors are already decoded and resident in CPU memory.
   - Start before detection/cropping.
   - Stop after final MANO vertices and joints are produced.
   - Include every detector, visual frontend, temporal model, MANO layer, SLAM, or infilling component required by the reported output space.
   - Exclude video decoding, checkpoint loading, rendering, and result serialization.

For a non-causal method that consumes the full temporal window, label the result **offline clip throughput**, not online or real-time FPS.

## Controlled setup

- Same physical GPU and CUDA power/performance configuration.
- Batch size 1 at the clip level unless a method cannot support it.
- Identical 150-frame RGB clips, resolution, and frame sampling rate.
- Same output requirement: both hands where visible, with MANO vertices and joints materialized.
- Use official released checkpoints and inference settings; record any fast/half-precision option separately.
- Keep numerical precision matched when possible. If a method requires a different precision, report it.
- Test at least 10 clips, preferably 20, covering comparable one-hand/two-hand visibility and motion.

## Timing procedure

1. Load models, checkpoints, and test tensors before timing.
2. Run at least three untimed warm-up passes.
3. Call `torch.cuda.synchronize()` immediately before starting and immediately after completing the timed GPU work.
4. Repeat each clip at least five times and retain the median elapsed time.
5. Report the median across clips and the interquartile range.

For a clip of length `L` and measured elapsed time `T` seconds:

```text
throughput_fps = L / T
clip_latency_ms = 1000 * T
```

Also report peak allocated GPU memory when practical.

## Required result fields

```text
Method
Checkpoint/version
GPU
Precision
Clip length
Input resolution
Output space (camera/world)
Core latency (ms/clip)
Core throughput (frames/s)
End-to-end latency (ms/clip)
End-to-end throughput (frames/s)
Peak GPU memory (GB)
Notes
```

## Teaser visualization

Use verified raw values around the radar-chart vertices. Suggested axes:

- 3D accuracy: MPJPE or the paper's primary reconstruction error, direction inverted after normalization.
- Temporal stability: acceleration or jitter error, direction inverted after normalization.
- Core throughput: frames/s.
- End-to-end throughput: frames/s.

Normalize each axis against one declared reference, with larger radial distance always meaning better. The plot must retain the raw value and unit beside each vertex; the full unnormalized table belongs in the experiments section.

## Acceptance criteria

- Every method reaches the same MANO output boundary.
- Core and end-to-end numbers are never mixed in one comparison.
- Camera-space and world-space HaWoR timings are distinguished.
- Timing excludes startup, disk I/O, rendering, and serialization.
- GPU synchronization, warm-up, repeats, clip count, precision, and hardware are recorded.
- Any quoted published speed is labeled as published and is not mixed with locally measured speed.

## Reference implementations

- HandFlow project: https://mxxu00.github.io/HandFlow/
- HaWoR official repository: https://github.com/ThunderVVV/HaWoR
- WiLoR official repository: https://github.com/rolpotamias/WiLoR
- HaMeR official repository: https://github.com/geopavlakos/hamer
