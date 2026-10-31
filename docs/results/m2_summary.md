# M2 summary: what starves the GPU, and what fixes it

RTX 5090 Laptop, 32 GB / 16-CPU WSL2 VM, NVMe. nuScenes-mini sweeps replicated ×16
(62,960 samples, 67–112 GB per format: over 2× VM memory, so reads really hit the disk).
One sample = lidar + 6 full-resolution JPEG cameras; batch 8; simulated 50 ms model step;
cold cache; median of 3 runs. Every number links to a report in this folder, and each report
names its `bench/results/*.jsonl`.

![GPU utilization vs model step time](m2_gpu_util_vs_step.png)

## Ranked fix list (from the baseline: 4 workers, PIL decode, 56 samples/s, GPU idle 42%)

| # | Change | samples/s | GPU idle | Verdict | Source |
|---|---|---|---|---|---|
| 1 | **Decode JPEGs on the GPU (nvJPEG), overlapped with the step** | **142–150** | **1–3%** | 2.7×, within ~5% of the step's ceiling, on 3–4 CPU cores instead of 5.5 | [overlap](m2_overlap-cold-x16-rtx5090.md) |
| 2 | nvJPEG, not overlapped | 89–91 | 0–1% | the stall is gone but the decode takes 42% of GPU time | [decoder](m2_decoder-cold-x16-rtx5090.md) |
| 3 | libjpeg-turbo instead of PIL, still in the workers | 70–72 | 25–27% | +27%: decode is faster, moving decoded pixels isn't | [decoder](m2_decoder-cold-x16-rtx5090.md), [profile](m2_profile-rtx5090.md) |
| 4 | 8 workers instead of 4 | 62–64 | ~35% | +10% for +45% CPU and +50% memory | [workers](m2_workers-cold-x16-rtx5090.md) |
| 5 | Prefetch 4 or 8, forkserver or spawn | 57–61 | ~40% | no effect: none of them adds decode capacity | [prefetch](m2_prefetch-cold-x16-rtx5090.md), [mp_context](m2_mp_context-cold-x16-rtx5090.md) |
| 6 | Pick a different format (streaming Parquet, WebDataset, Lance) | 55–59 | ~40% | no effect: they're tied at every setting | [baseline](m2_baseline-cold-x16-rtx5090.md) |
| — | Use random-access Parquet (global shuffle on row groups) | 8–10 | ~89% | **don't**: 84× read amplification, out of memory at 4+ workers | [shuffle](m2_shuffle-cold-x16-rtx5090.md) |

Not a fix but a measurement of the cause: one camera instead of six reaches the step's ceiling
(~151 samples/s, 1% idle) with any streaming reader ([cameras](m2_cameras-cold-x16-rtx5090.md)).

## Why (the profile)

PIL workers spend 48% of their CPU decoding and ~40% moving the decoded pixels: collate,
shared memory and numpy copies of ~207 MB per batch. The main process then pins the same
~207 MB again before the H2D copy, and that pinning thread is what made the simulated step
overrun by ~10 ms in every PIL run ([profile](m2_profile-rtx5090.md)). nvJPEG wins twice: the
GPU decodes ~12× faster than PIL per image, and the workers only ship ~1 MB of encoded bytes
per sample.

## Storage (×1: local disk vs local S3 on the same NVMe)

At the 50 ms step storage changes nothing: fetch-only runs sit at the step's ceiling on both,
and the full nvJPEG pipeline loses 0–7%. At the loader's own limit (fetch only, no step) S3
costs streaming Parquet 6%, WebDataset 31% and Lance 63%: many small random GETs hurt most.
Localhost has no network round trip, so real S3 would be worse
([storage](m2_storage-cold-rtx5090.md)).

## Quotable

"At a 50 ms step with six full-resolution cameras, random-access Parquet starved the GPU 89%
of the time (84× read amplification). Streaming Parquet, WebDataset and Lance all reached
~56 samples/s with the GPU still idle 42%, because the bottleneck was JPEG decode and moving
decoded pixels, not storage. Decoding on the GPU with nvJPEG, overlapped with the step, took
throughput to ~150 samples/s (2.7×) and GPU idle to 1–3%. Local S3 added nothing at that
step; at the loader's own limit it cost Lance 63%."

## Caveats

- The model step is simulated (a GPU spin). **M2b measured it with a real model**
  ([real_model](m2_real_model-cold-x16-rtx5090.md)): with a ResNet-18 BEVDet-style camera
  encoder (54 ms per step, like the 50 ms spin), overlapped nvJPEG takes 55 → 129 samples/s
  (2.3×) and GPU idle 43% → 1%, at 88% of the model's own ceiling; sharing the GPU stretches
  its step by ~9%. With ResNet-50 (164 ms) the model is the bottleneck and even PIL keeps up.
- One machine for everything above. The first laptop (8 GB VM, RTX 3060) ran only the baseline
  and fetch-vs-prep suites; they told the same story (decode-bound, formats tied, random-access
  Parquet far behind) at lower throughput: the `*-rtx3060.md` reports.
- "S3" is SeaweedFS on localhost, and the storage axis ran at ×1 (the ×16 sets don't fit twice).
- Full predictions vs results, misses included: `docs/notes/m2_predictions.md`.
