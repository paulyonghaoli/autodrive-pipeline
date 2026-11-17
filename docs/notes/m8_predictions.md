# M8 predictions: multi-GPU training (written 2026-11-17, before any GPU run)

Written before measuring, as in [m2_predictions.md](m2_predictions.md) and
[m5_predictions.md](m5_predictions.md), so the results can be scored against them, misses
included. The only things measured before writing were the CPU tests (tests/test_ddp.py,
correctness only, no timing), the model's size (5.93M parameters for the split-head model,
so 23.7 MB of fp32 gradients) and the M5 numbers already in the repo.

## What I'm reasoning from

- **One RTX 5090 Laptop, M5:** the split-head model trained at 44–52 samples/s (batch 4,
  12 workers, 1% data wait, about 3 h for 20 epochs,
  [m5_split_heads.md](../results/m5_split_heads.md)); stride 4 at ~80 samples/s. So the
  laptop GPU, not the loader, set the pace.
- **Per-sample input:** 10 lidar sweeps, read as 10 files (~0.7 MB each), ~6.8 MB per
  keyframe. Each sweep belongs to about one keyframe (2 Hz keyframes × 10 sweeps = 20 Hz),
  so one epoch over the 28,130 train keyframes reads ~190 GB.
- **Per-sample CPU work:** M5 measured ~15 ms per sample on one core for reading and
  transforming; targets (a Gaussian per box, in Python) add more. Guess 30–60 ms per
  sample per worker, so 15–30 samples/s per worker core.
- **A datacenter GPU vs the laptop GPU at batch 4:** the model is small (convolutions on a
  512 × 512 BEV grid, scatter ops in the pillar encoder) and partly launch- and
  memory-bound, so an H100 is not the 9× the TFLOPs ratio suggests. Guess 2–3× the laptop
  per GPU (A100: 1.5–2×).

## Q1: scaling, 1 → 2 → 4 → 8 GPUs on one node (per-GPU batch 4)

1. **One H100:** 110–160 samples/s for the split-head model (2–3× the laptop's ~50).
2. **Scaling efficiency** (throughput at N GPUs ÷ N × one GPU's): 2 GPUs 90–97%, 4 GPUs
   85–95%, **8 GPUs 70–90%**, with the input data on local NVMe and enough loader workers
   (≥ 10 per GPU).
3. **Where it breaks:** not communication (Q2). The two things that cost efficiency are
   (a) stragglers: point counts vary between samples, so every step waits for the slowest
   of 8 ranks, worth 5–10% at 8 GPUs; and (b) the input pipeline, if the data is raw
   per-sweep files rather than shards (Q2.6).
4. **2 nodes** (16 GPUs), if affordable: efficiency below 8 GPUs by 5–15 points on
   InfiniBand; worse (20–40 points below) on ordinary cloud Ethernet without RDMA.

## Q2: where the time goes

5. **Gradient all-reduce** (23.7 MB per step): on one node with NVLink/NVSwitch, 0.1–0.5 ms
   alone, against a step of ~25–35 ms. Overlapped with backward by DDP, its exposed cost
   (backward with sync minus without) is **under 3% of the step at 8 GPUs**. On 2 nodes over
   ~100–400 Gb/s, 1–5 ms alone, still mostly hidden.
6. **Data wait comes back at 8 GPUs if the input is raw files.** 8 H100s at ~130 samples/s
   each need ~1,000 samples/s: ~7 GB/s of lidar reads and 35–70 CPU cores of loading. Cold
   reads from a network volume: data wait 30–70% at 8 GPUs. From local NVMe with the files
   cached in RAM (the train set fits in a 1–2 TB node's page cache after one epoch), and
   with preprocessed shards (one read per sample, ~½ the bytes): **data wait under 5%** at 8
   GPUs, given 12–16 workers per GPU. The M2 lesson, in this regime: the bottleneck is bytes
   and CPU per sample, and it scales with GPUs × per-GPU speed.
7. **Compute split on one GPU:** forward ~35%, backward ~55%, optimizer ~5%, data and
   copies the rest (h2d of ~1.2M points × 6 floats per batch is ~30 MB: ~1–2 ms pinned).
8. **The global-count all-reduce** (the loss normalizer, a few bytes) costs almost nothing
   itself but is where a rank waits for the slowest one's data: it absorbs the straggler
   time when data is the problem.

## Q3: fault tolerance

9. **Resume is exact on CPU** (already shown by tests/test_ddp.py, so not a prediction). On
   GPUs, kill one rank of 8 mid-epoch, torchrun restarts all 8 from the last checkpoint:
   final mAP within the seed-to-seed spread of the uninterrupted run (bit-identical isn't
   expected: scatter_reduce and atomics on the GPU aren't deterministic).
10. **Checkpoint cost:** ~71 MB (weights + AdamW's two moments, fp32). Under 1 s to write to
    local NVMe; every ~10 min that's < 0.2% of the run.
11. **Time lost to a failure:** detection (a dead process is seen by torchrun within
    seconds) + restart (process group, dataset index, 8 × 12 loader workers): 30–90 s, plus
    the steps since the last checkpoint (on average half the checkpoint interval).

## Q4: does it still train the same model?

12. **Seed spread at 700 scenes:** unknown (no 700-scene run has two seeds). M5's paired
    150-scene runs differed by 0.4–1.4 mAP points and up to 2.7 NDS points between seeds;
    guess ±0.5–1 mAP at 700 scenes.
13. **8 GPUs, global batch 32, sqrt-scaled LR (2.83e-3), 20 epochs** (8× fewer optimizer
    steps: 17,580 instead of 140,640): mAP 0 to 2 points **below** the single-GPU run with
    the same code. Large-batch, same-epoch runs usually lose a little with Adam at this
    ratio; BatchNorm statistics are unchanged (still 4 samples per GPU).
14. **Linear LR scaling (8e-3)** would be worse than sqrt (unstable early, or 1–3 points
    lower); only run if the budget allows.
15. **The augmentation fix** (fresh flip/rotation/scale every epoch, which M5 never had):
    on one GPU, same settings, mAP +0 to +1.5 over M5's 0.431, most on the rare classes,
    which see the most repeated samples relative to their count.

## Q5 (optional): camera branch

16. Not attempted unless Q1–Q4 are done and the budget is left. If it is: a ResNet-18
    camera branch on 6 images per sample brings back M2's decode bottleneck at 8 GPUs (CPU
    JPEG decode at ~1,000 samples/s × 6 images is far beyond one node's cores), so nvJPEG on
    the GPU is required, and the gradient all-reduce grows ~3× (ResNet-18 is 11.7M
    parameters) but stays hidden.

## Scorecard

Filled in as the runs land.

| # | Prediction | Result | Verdict |
|---|---|---|---|
