# M2 predictions (written before any real suite ran)

Date written: 2026-10-27 · Base commit: e5ceebf
**Reviewed by Paul:** [ ] (mark any line you'd bet differently on with `PAUL:`)

Committed before the first `bench.run` that isn't `smoke`. The misses are the useful
material: "the model said X because Y; it was Z because W."

**Disclosure:** one real data point was already seen. A shuffled `parquet_map` smoke run
(6 cams, 2 workers) didn't finish 6 batches in 300 s. The `parquet_map` predictions are
informed by that. The smoke throughputs (3-batch runs) were noise and were ignored.

## What you know going in
- 3,935 samples; one sample = lidar (~0.69 MB) + 6 JPEGs (~152 KB each).
- On disk: Parquet-zstd 4.17 GB (80 rows/row group), WebDataset 7.01 GB (14 shards), Lance 5.79 GB.
- Machine: WSL2 VM 8 GB (7.8 GiB), /dev/shm 3.9 GB, 20 CPUs, RTX 3060 Laptop.
- Budget: batch 8 at a 50 ms step needs **160 samples/s**.
- Measured primitives (2026-10-27):
  - JPEG decode (PIL, one core, 1600×900): **14.9 ms** per image.
  - Disk: **two regimes**. Cached by Windows: 1.5–2.1 GB/s. Real SSD through WSL: ~150–250 MB/s
    (8.3 GB flush in 55 s), sometimes ~600 MB/s, noisy. Cold runs flush both caches first and aim
    for the second regime; each result's `disk MB/s` tells you which regime it actually hit.
- "Warm" isn't trustworthy on this machine (the data is cached in the VM *and* by Windows, and
  Windows pages the VM out), so predict the **cold** numbers.
- Readers: `parquet_map` (global shuffle, row-group reads), `parquet_stream` (row-group
  shuffle), `wds` (shard + 256-sample buffer shuffle), `lance` (global shuffle, batched take).

## The model
Per sample, per worker:
- **Decode (prep):** 6 × 14.9 ms = 89 ms of JPEG decode, plus ~10 ms for lidar, collation and
  copying ~26 MB of decoded images into shared memory. About **100 ms → ~10 samples/s per worker.**
- **Stored bytes per sample:** Parquet 1.06 MB, WebDataset 1.78 MB, Lance 1.47 MB (size ÷ 3,935).
- **Disk ceiling** at ~200 MB/s, shared by all workers: Parquet ~190 samples/s, WebDataset ~110,
  Lance ~100. Lance gets a discount, because its reads are random rather than sequential.
- **Throughput** ≈ min(W × 10, disk ceiling). Expect sub-linear above ~8 workers: 20 logical
  CPUs, but they're a mix of hyperthreads and slower efficiency cores.
- **GPU idle** ≈ max(0, (t_batch − 50 ms) / t_batch), where t_batch = 8 / throughput.
- **parquet_map:** a shuffled sample reads its whole row group's requested columns. That's
  80 rows × 1.06 MB ≈ 85 MB for one sample (~80× amplification), plus zstd decompression of all
  of it. At 200 MB/s that's ~0.4 s per sample per worker, so **~2–3 samples/s** with 4 workers
  sharing the disk. The smoke timeout says it may be even worse.

## 1. Baseline (6 cams, 4 workers, prefetch 2, 50 ms step, shuffled), cold cache
| Reader | samples/s | GPU idle % | read amplification | why |
|---|---|---|---|---|
| parquet_map | ~2 | ~98% | ~80× | each shuffled sample reads and decompresses its 80-row group; disk-bound |
| parquet_stream | ~40 | ~75% | ~1× | decode-bound: 4 workers × 10/s; disk at ~42 MB/s is nowhere near its limit |
| wds | ~40 | ~75% | ~1× | decode-bound, same as above; reads ~71 MB/s, still under the disk ceiling |
| lance | ~35 | ~78% | ~1–1.5× | decode-bound, plus random-read latency; forkserver start-up adds to first-batch time only |

Ranking, fastest to slowest: **parquet_stream ≈ wds > lance ≫ parquet_map.**
**The headline bet:** at the baseline, the format barely matters for the three sane readers,
because full-resolution JPEG decode on 4 workers is the bottleneck. Only Parquet random access
is a disaster.

## 2. Workers (0, 1, 2, 4, 8)
- Scaling is roughly linear in workers (~10 samples/s each) while decode-bound.
  - 0 workers: ~9 samples/s, since decode happens on the main thread and the GPU step can't overlap it.
  - 1: ~10. 2: ~20. 4: ~40.
- The **disk becomes the limit** at about 11 workers for WebDataset (~110/s) and about 10 for Lance.
  Parquet's disk limit is ~190/s, so it hits the CPU limit first (~12 effective cores ≈ 120/s).
  **None of them reaches the 160/s budget** with PIL decoding all 6 full-resolution cameras.
- **Shared memory:** 8 workers × prefetch 2 × ~213 MB per batch ≈ **3.4 GB in flight**. That's
  under 3.9 GB, but over the harness's 80% guard (3.1 GB). So **8 workers at 6 cameras will be
  skipped by the guard, not measured.** The same goes for prefetch 4 and 8 at 4 workers. That's
  a finding: decoded batches are big enough that shared memory caps parallelism.

## 3. Fetch vs prep (`decode` off vs on)
- With decode off, the readers become disk-bound: WebDataset ~110, parquet_stream ~190,
  Lance ~100, parquet_map still ~2–3 samples/s.
- **Decode share** for the fastest sane reader: decode ~100 ms vs fetch ~6–9 ms per sample →
  **~90% prep.**
- **Prep-bound:** parquet_stream, wds, lance. **Fetch-bound:** parquet_map, the only one.

## 4. One camera vs six
- Decode drops to ~15 ms, so the CPU limit becomes ~4 workers / 25 ms ≈ 160/s.
- Parquet and Lance read only the lidar and CAM_FRONT columns, about 0.85 MB raw per sample
  (less for Parquet, since its lidar is compressed).
- **parquet_stream: ~4× (~160/s).** Both the CPU and disk limits are now near the budget.
- **lance: ~3.5× (~120/s).** Random reads become the limit.
- **wds: ~2.5× (~100–110/s).** It still reads all six JPEGs, so it hits the disk ceiling.
  Row-oriented storage pays here.
- **parquet_map: ~5×, still bad (~10/s).** The whole row group is still read, but for 2 columns
  instead of 7.

## 5. Shuffle on vs off
- **parquet_map loses the most: ~15–20×.** Unshuffled, 79 of 80 samples hit its one-group cache,
  so it behaves like a sequential reader (~40/s, decode-bound). Shuffled, it's ~2/s.
- The others lose under 20%. Their shuffle happens within row groups, shards or buffers, or
  (for Lance) with random access by design.

## 6. The two caches (no run needed: reason it out)
- `drop_caches` empties only Linux's page cache *inside* the VM. WSL's disk is a single
  virtual-disk file on C:, and Windows caches that file in its own memory, beyond the reach of
  any Linux command. The flush streams ~8 GB of unrelated data through, more than Windows has
  room to cache next to an 8 GB VM, which pushes the target's blocks out. A drop then removes
  the flush data from Linux's cache. The per-run `disk MB/s` is the check: if it reads in GB/s,
  the flush didn't work.

## 7. Local S3 vs local disk (later)
- **WebDataset degrades least:** a few large sequential GETs per shard, and request latency is
  amortised over hundreds of MB. parquet_stream is next (one large range read per row group).
- **Lance degrades most of the sane readers:** many small random range GETs, each paying
  request latency. **parquet_map is the worst:** an 85 MB range read per sample.

## One-sentence bet
"For this workload I'd ship **WebDataset or parquet_stream**: they're tied at the bottleneck.
The real fix isn't the format, though, but **decoding cost**: decode JPEGs on the GPU (nvJPEG via
`torchvision.io.decode_jpeg(device='cuda')`) or store pre-resized images. At 6 full-resolution
cameras every format is CPU-bound at ~10 samples/s per worker, so the GPU starves whatever the
format is."

## Scorecard (added 2026-10-28, after the runs; nothing above was edited)
Sources: `bench/results/baseline-cold-20261027-215950.jsonl` and
`fetch_vs_prep-cold-20261027-223633.jsonl` (harness at 8a15a68; reports in `docs/results/`).
Cold, 3 repeats, medians (min–max).

**Baseline (section 1)**
| Reader | Predicted samples/s · read amp | Measured | Verdict |
|---|---|---|---|
| parquet_stream | ~40 · ~1× | 43 (34–43) · 0.8× | ✅ hit |
| lance | ~35 · 1–1.5× | 43 (39–45) · 1.15× | ✅ hit, a bit faster |
| wds | ~40 · ~1× | 33 (30–36) · 1.7× | ⚠️ throughput low, amplification missed |
| parquet_map | ~2 · ~80× | 1.6 (1.4–1.7) · 65× | ✅ hit |

- **Headline bet: held.** At 6 full-resolution cameras the three sane readers sit within
  ~30% of each other because JPEG decode is the bottleneck. The per-worker model held:
  43 / 4 ≈ 11 samples/s per worker (predicted 10).
- **Ranking: partly missed.** It came out lance ≈ parquet_stream > wds ≫ parquet_map,
  so "ship WebDataset or parquet_stream" should now read "Lance or parquet_stream".
  wds being slowest wasn't predicted. Untested hypothesis: each worker's 256-sample shuffle
  buffer (~450 MB of raw bytes) adds memory pressure. Peak PSS was 5.5 GB for wds and
  4.2 GB for Lance on a 7.8 GB VM.
- **GPU idle: overpredicted.** Measured 59–69%, against 75–78% predicted. Throughput was
  higher than modelled, and H2D (10–13% of wall time) wasn't in the model.
- **wds amplification of 1.7×, not ~1×:** filling the shuffle buffer reads samples that the
  100 measured batches never consume. The model ignored buffer fill.
- **parquet_map 65×, not 80×:** the 4.17 GB file partly stays in Linux's page cache, so
  80× is the ceiling, reached only with no cache hits (see fetch vs prep).

**Fetch vs prep (section 3)**
| Reader | Predicted fetch-only | Measured fetch-only | Measured with decode |
|---|---|---|---|
| parquet_stream | ~190 (disk) | 144 (144–145) | 47 (44–48) |
| wds | ~110 (disk) | 156 (83–157) | 31 (29–37) |
| lance | ~100 (disk) | 156 (156–156) | 46 (44–46) |
| parquet_map | 2–3 | 5 (4–6) | 3 (2–3) |

- **Prep-bound vs fetch-bound: hit.** Decode cuts the sane readers by 3–5×.
  parquet_map is the only fetch-bound reader.
- **Disk ceilings: missed.** Fetch-only wds and Lance hit 156 samples/s. That's the
  simulated step's ceiling (8 samples per ~51 ms), not the disk: wds streamed its tar shards
  at ~470 MB/s, against the ~200 MB/s I assumed for a cold disk. With step 50 ms, fetch is
  never the limit for these three, so the "~90% prep" share can't be measured at this step
  time. A step-0 run would measure it.
- **parquet_map amplification depends on spare memory:** 19× with decode off (4.7 GB peak)
  vs 60× with decode on (6.2 GB peak). With decode off, more of the file stays cached, so
  "80× from row groups" is really "up to 80×, minus whatever the page cache absorbs".

**Sections 2 and 4–7:** not run yet.

**What the first baseline taught (`baseline-cold-20261027-191437.jsonl`, kept as is)**
- That run showed parquet_stream at 12 samples/s and two parquet_map timeouts. The rerun
  didn't reproduce either, and two suites agree on parquet_stream (34–43 and 44–48).
- Three harness bugs were found and fixed (8a15a68):
  - library re-reads were counted as data;
  - a timeout orphaned the DataLoader workers;
  - pipes kept open by leaked workers made finished runs look like timeouts.
- The orphans explain the slow runs that followed a timeout. They don't explain the first
  parquet_map timeout, which had nothing before it, or a slow parquet_stream run after a
  parquet_map run that finished normally. So part of that run is unexplained. The likeliest
  cause is other activity on the laptop that evening (unproven).
- Lesson: when a number disagrees with the model, rerun it before believing either.

## Rerun on the second laptop (added 2026-10-29)
Ryzen 9 9955HX, 32 GB / 16-CPU VM, RTX 5090 Laptop, NVMe at ~8 GB/s. Same dataset
(`d6d8195201f5`, Parquet byte-identical). Sources: `baseline-cold-20261029-190527.jsonl`,
`fetch_vs_prep-cold-20261029-191329.jsonl`; reports `docs/results/m2_*-rtx5090.md` (the
first laptop's are now `*-rtx3060.md`). Cold = drop caches + 48 GB filler flush.

| Reader | samples/s 3060 → 5090 | read amp 3060 → 5090 | fetch-only 5090 |
|---|---|---|---|
| parquet_map | 1.6 → **27** | 65× → **0.8×** | 49 |
| parquet_stream | 43 → 57 | 0.8× → 0.8× | 156 (step ceiling) |
| wds | 33 → 56 | 1.7× → 1.7× | 156 (step ceiling) |
| lance | 43 → 52 | 1.15× → 1.2× | 156 (step ceiling) |

- **Headline bet holds on both machines.** The three sane readers are tied (52–57), all
  decode-bound: fetch-only every one hits the 50 ms step's ceiling. ~14 samples/s per worker.
- **The wds gap closed** (33 → 56, now level with the others). Consistent with the
  memory-pressure hypothesis from the 8 GB VM, though not a direct test of it.
- **parquet_map's 65× read amplification was a memory artifact, not a format property.**
  Here its start-up read is 3.4 GB of the 4.17 GB file: the first few batches touch nearly
  every one of the ~49 row groups. With a 32 GB VM the whole file then stays in the page
  cache, so later row-group re-reads cost CPU (7.2 cores, the most of any reader:
  re-decompressing a row group per sample) but no disk. On the 8 GB VM the file plus ~6 GB of
  worker memory didn't fit, so every re-read went to disk. "Cold" only describes its first
  ~3 s here. This is reality check #1 in PLAN.md coming true: the dataset fits in RAM, so a
  random-access reader is benchmarking the page cache. The streaming readers are unaffected
  (each sample is read once per epoch).
- **Simulated step overruns** 5–10 ms (52–60 ms actual for 50 ms) in decode runs, flagged in
  the reports. Not investigated yet; likely H2D on the default stream serializing behind the
  spin. It lowers the throughput ceiling slightly; it doesn't change the ranking.

### At 2× VM memory (×16 replicas, added 2026-10-29)
Each format replicated ×16 (62,960 samples; Parquet 67 GB, Lance 93 GB, WebDataset 112 GB:
all over 2 × 31.3 GB), as PLAN.md reality check #1 asks. Sources:
`baseline-cold-20261029-194224.jsonl`, `fetch_vs_prep-cold-20261029-195334.jsonl`; reports
`docs/results/m2_*-x16-rtx5090.md`.

| Reader | samples/s ×1 → ×16 | read amp ×1 → ×16 | fetch-only ×16 |
|---|---|---|---|
| parquet_map | 27 → **10** | 0.8× → **84×** | 19 |
| parquet_stream | 57 → 56 | 0.8× → 1.1× | 156 (step ceiling) |
| wds | 56 → 56 | 1.7× → 1.5× | 156 (step ceiling) |
| lance | 52 → 57 | 1.2× → 1.0× | 156 (step ceiling) |

- **The ×1 parquet_map number was the page cache.** Once the data can't stay in memory, its
  read amplification returns to 84×, right at the ~80× "one row group per sample" ceiling
  predicted in section 1, and the 3060's 65× sat below it only because its small VM still
  cached a little. It reads 66 GB to deliver 800 samples (~0.8 GB of data); GPU idle 89%.
- **The streaming readers don't care about dataset size**: within run-to-run noise of ×1.
  They read each sample once, so whether the file fits in RAM doesn't matter to them.
- **parquet_map is decompress-bound even fetch-only**: 19 samples/s while the disk ran at
  1.3–1.7 GB/s, far under the NVMe's ~8 GB/s. Every sample decompresses an ~85 MB zstd row
  group, so the fix is smaller row groups or a format with per-row random access (Lance),
  not faster storage.
- **parquet_map peak PSS is ~27 GB** (vs ~5 GB for the others). Not investigated; probably
  Arrow's buffers for whole decoded row groups across 4 workers plus prefetch.
- **Quotable (this machine):** "At a 50 ms step with 6 full-res cameras, random-access
  Parquet starved the GPU 89% of the time with 84× read amplification; streaming Parquet,
  WebDataset and Lance all reached ~56 samples/s (≈50% idle), limited by JPEG decode, not
  storage: with decode off they hit the step's ceiling (1% idle)."

### The remaining suites at ×16 (added 2026-10-30)
Same machine and dataset as above, cold, 3 repeats, medians. Sources:
`step-cold-20261029-220152.jsonl`, `workers-cold-20261030-102747.jsonl`,
`cameras-cold-20261030-112540.jsonl`, `shuffle-cold-20261030-114139.jsonl`,
`prefetch-cold-20261030-115946.jsonl`, `mp_context-cold-20261030-121511.jsonl`; reports
`docs/results/m2_<suite>-cold-x16-rtx5090.md`. No run errored.

**Suites cut to fit memory.** The first `workers` attempt was killed under memory pressure
during parquet_map at 4 workers (partial file `workers-cold-20261030-091111.jsonl`, not
used). parquet_map holds whole decoded row groups per worker: 10.5 GB PSS at 0–1 workers,
19 GB at 2, ~27 GB at 4, on a 31 GB VM. So `workers` stops parquet_map at 2 and `prefetch`
leaves it out (`bench/suites.py`). The shared-memory guard can't catch this: the memory is
Arrow's, inside the workers, not batches in flight.

**Workers (section 2)**
| Workers | Predicted (any sane reader) | parquet_stream | wds | lance | parquet_map |
|---|---|---|---|---|---|
| 0 | ~9 | 21 | 20 | 20 | 8 |
| 1 | ~10 | 23 | 22 | 22 | 10 |
| 2 | ~20 | 40 | 41 | 39 | 16 |
| 4 | ~40 | 58 | 57 | 56 | (out of memory) |
| 8 | disk-bound ~100–110 | 64 | 64 | 62 | (not run) |

- **0 workers: missed, ~2× faster than modelled.** The main process used ~1.8 cores, so decode
  isn't single-threaded there (PIL or torch threads; not checked).
- **1 worker ≈ 0 workers.** Overlapping load with the step buys almost nothing when one
  process' decode is the limit either way.
- **Scaling: sub-linear, as predicted, but earlier.** 4 → 8 workers gives +10% throughput for
  +45% CPU (5.8 → 8.4 cores) and +50% PSS. Not disk: streaming readers read ≤155 MB/s
  against an ~8 GB/s NVMe. 16 vCPUs shared with the main process and the simulated GPU spin
  is the likelier ceiling. GPU idle is still ~35% at 8 workers.
- **The shared-memory skip didn't happen** (predicted for the 8 GB VM): /dev/shm is 15.7 GB here.

**Cameras (section 4)**
| Reader | Predicted 1-cam | Measured 6 → 1 cam |
|---|---|---|
| parquet_stream | ~4×, ~160/s | 59 → **151** (2.6×) |
| wds | ~2.5×, ~100–110/s (disk) | 58 → **152** (2.6×) |
| lance | ~3.5×, ~120/s | 59 → **150** (2.5×) |
| parquet_map | ~5×, ~10/s | 8 → 43 (5.4×) |

- All three streaming readers hit the 50 ms step's ceiling (1% GPU idle). The ratios are
  capped by that ceiling, so "2.6×" is a floor, not the decode speed-up.
- **wds: missed.** Reading all six JPEGs to use one cost nothing: it read 388 MB/s against
  82–91 for the column-projecting formats, still far under the disk's ceiling. Row-oriented
  storage would pay on S3 or a slower disk, not here.
- **parquet_map: hit** (5.4× vs ~5×).

**Shuffle (section 5)**
- **parquet_map: direction hit, size missed.** 57 → 8 samples/s (7×, predicted 15–20×), read
  amplification 0.9× → 84×. Unshuffled it ties the streaming readers, so all of its cost is
  random access.
- **Others: hit** (predicted <20% loss). parquet_stream and Lance lose nothing; wds ~3%,
  from shuffle-buffer fill (read amplification 1.0× → 1.4×). Lance gets true global shuffle
  for free.

**Step time (not predicted)**
- Streaming readers deliver 56–59 samples/s at every step from 0 to 50 ms, so at a 0 ms
  step the GPU is idle 73–81%. Only the 200 ms step hides the loader (38/s, 0% idle).
- parquet_map is 8–9 samples/s at every step and still leaves the GPU 76% idle at 200 ms.
- **H2D is 19–27% of wall time at step 0**, and ~20% at every worker count: a fixed cost
  workers don't hide. Pinned memory and a separate copy stream are the obvious next test.

**Prefetch and start method (not predicted)**
- Prefetch 2/4/8: 58–61 samples/s for every streaming reader. Prefetch smooths jitter; it
  can't add decode capacity.
- fork / forkserver / spawn: 57–59 samples/s; forkserver and spawn cost ~1 GB more PSS.
  Lance's need for forkserver/spawn costs nothing measurable in steady state.

**Unexplained**
- Identical baseline configs read ~49–53% GPU idle in the `baseline` suite (2026-10-29) but
  ~37–44% in today's suites, at the same ~56–60 samples/s. Same commit, same data. Not
  investigated; rerun one baseline before quoting either.
- The simulated step still overruns by >10% in most decode runs (flagged in every report).

**What this changes in the bet.** The format question is settled for this machine: the three
streaming readers are interchangeable at every setting except shuffle, where Lance is the
only one with real global shuffle at no cost. Nothing in the loader's knobs (workers past 4,
prefetch, start method) closes the gap; only less decode does (1 camera: 1% idle). The next
experiment is the fix itself: GPU JPEG decode or pre-resized images, measured against this
baseline.

### The fix: decoding JPEGs differently (added 2026-10-30)
`bench.run decoder` (new): the three streaming readers × `decoder` ∈ {pil, turbo, nvjpeg}
× step {50, 0} ms, ×16, cold, 3 repeats. Source: `decoder-cold-20261030-172318.jsonl`; report
`docs/results/m2_decoder-cold-x16-rtx5090.md`.
- **pil**: PIL in the workers, as in every run above.
- **turbo**: torchvision's libjpeg-turbo in the workers (CHW, no PIL object or RGB pass).
- **nvjpeg**: workers ship the encoded JPEGs; the main process decodes them on the GPU
  (`torchvision.io.decode_jpeg(device="cuda")`). That GPU time is its own fraction
  (`gpu_decode_fraction`), not hidden in wait or step: it's time the model doesn't get.

| Decoder | samples/s at 50 ms step | GPU idle | H2D | GPU decode | model's share of GPU time | samples/s at step 0 | CPU cores |
|---|---|---|---|---|---|---|---|
| pil | 55–56 | 42% | 17–19% | 0% | ~40% | 56 | 5.4–5.7 |
| turbo | 70–72 | 25–27% | 15–18% | 0% | ~57% | 70–75 | 5.0–5.6 |
| nvjpeg | **89–91** | **0–1%** | 1% | 41–42% | ~57% | **177–191** | **2.1–2.8** |

(Ranges are the three readers' medians; the readers stay within a few % of each other.)
"Model's share" = 1 − idle − H2D − GPU decode. It flatters pil and turbo: their simulated
step overran (pil 57.5 ms, turbo 65.1 ms mean for 50, the old unexplained overrun) while nvjpeg's didn't (50.8 ms). It is largest when the workers are busy (5+ cores) and gone when they are nearly idle (nvjpeg, ~2 cores): a lead for that investigation, not yet tested.
Compare samples/s, not that column.
- **nvJPEG removes the data stall entirely at a 50 ms step** (GPU idle 42% → 1%) and lifts
  throughput 1.6× with less than half the CPU. Step 0 shows the loader's own ceiling went
  from 56 to ~185 samples/s: the workers now only read bytes and copy lidar.
- **It isn't free:** 48 nvJPEG decodes take ~28 ms per batch, 42% of GPU time at a 50 ms
  step. It's done serially before the step here; a real trainer would decode batch n+1 on a
  side stream while step n runs, which should take most of that 42% back (not measured yet).
- **H2D drops from ~18% to 1%:** encoded JPEGs are ~1 MB per sample, decoded ones ~26 MB.
  Shipping decoded images to the GPU was a fifth of wall time, not modelled anywhere above.
- **turbo is +27% while decoding ~2× faster per image** (3.4 vs 7.3 ms on this CPU), so
  decode isn't all the workers do: moving ~26 MB per sample of decoded images through
  /dev/shm and the H2D copy stay. Not profiled yet.
- **The one-sentence bet, revised:** the format doesn't matter on this machine; where the
  JPEG gets decoded does. GPU decode takes the loader from 40% to ~0% GPU idle.

### Overlapping the GPU decode with the step (added 2026-10-30)
`decode_jpeg(device="cuda")` blocks its caller for the whole decode (~32 ms for 48 images),
so a side CUDA stream alone doesn't overlap anything (decode then step: 86 ms). New
`overlap_decode`: a one-thread pool decodes batch n+1 on its own stream while step n runs;
`gpu_decode_fraction` is then only the exposed wait. Source: `overlap-cold-20261030-180708.jsonl`; report
`docs/results/m2_overlap-cold-x16-rtx5090.md`. ×16, cold, 3 repeats, 50 ms step.

| Reader | serial nvJPEG | overlapped nvJPEG | GPU idle | exposed decode |
|---|---|---|---|---|
| parquet_stream | 88 | **142** | 3% | 4% |
| wds | 89 | **150** | 1% | 2% |
| lance | 90 | **150** | 1% | 1% |

- **Within ~5% of the step's ceiling** (~156 samples/s), from 55–56 with PIL: **2.7×**, with
  the GPU idle 1–3% instead of 42%, on 3–4 CPU cores instead of 5.5.
- **No step overruns in this suite**, for the first time; consistent with the lead above that
  the overrun comes from busy workers competing with the main process.
- **Caveat:** the simulated step is a spin kernel that leaves most of the GPU free, so decode
  runs beside it at full speed. A real model would compete with nvJPEG for SMs and memory
  bandwidth, so the overlap would be less perfect. That would need a real model step to measure.

### Local disk vs local S3 (section 7, added 2026-10-30)
`bench.run storage` (new), at **×1** (×16 is 270 GB; it doesn't fit in SeaweedFS beside the
local copies). The three streaming readers, each from local disk and from the local S3 store
(SeaweedFS in Docker on the same NVMe, `formats.upload`): fetch only at the 50 ms step,
fetch only at step 0 (the storage path's own ceiling), and overlapped nvJPEG. Cold, 3
repeats. Source: `storage-cold-20261030-181951.jsonl`; report `docs/results/m2_storage-cold-rtx5090.md`.
S3 reads: pyarrow's S3 client for Parquet (ranged GETs per column chunk) and WebDataset
(one buffered stream per shard), Lance's own object-store reader.

| Reader | fetch only, step 0: local → S3 | full pipeline (nvJPEG overlapped, 50 ms): local → S3 | first batch: local → S3 |
|---|---|---|---|
| parquet_stream | 781 → 738 (**−6%**) | 145 → 142 | 0.5 → 2.0 s |
| wds | 673 → 467 (**−31%**) | 150 → 150 | 0.6 → 2.4 s |
| lance | 823 → 308 (**−63%**) | 152 → 142 (−7%) | 1.6 → 1.7 s |

- **At a 50 ms step, storage doesn't matter yet**: fetch-only runs all sit at the step's
  ceiling (156) on both stores, and only Lance's full pipeline loses anything (−7%). The S3
  cost only shows where the loader is pushed to its own limit (step 0).
- **Lance degrades most: hit.** Many small random range GETs, each paying request overhead.
- **WebDataset degrades least: missed.** Streaming Parquet lost 6%, WebDataset 31%. One
  buffered 16 MB-at-a-time stream per shard per worker has no read-ahead overlap, while
  pyarrow fetches a row group's column chunks with concurrent ranged GETs. Larger buffers or
  a prefetching reader would likely close it (not tried).
- **First batch pays ~1.5 s on S3** for Parquet and WebDataset (client set-up, forkserver
  workers, metadata reads).
- **First fix found on the way:** unbuffered, pyarrow's S3 stream turned every small tar read
  into its own ranged GET: WebDataset fell to 7 samples/s with a 37 s first batch.
- **Caveat:** "S3" here is localhost: no network round trip, no bandwidth limit. Real S3 adds
  10–100 ms per request, which would hurt Lance's random GETs far more than the streaming
  readers' large ones. Treat these as a lower bound on the S3 penalty.

### Profile, and the step overrun solved (added 2026-10-30)
`scripts/profile_loader.py` (py-spy over the harness and its workers); full tables in
`docs/results/m2_profile-rtx5090.md`.
- **PIL workers: 48% decoding, ~40% moving decoded pixels** (collate 16%, shared memory 16%,
  numpy copies 7%), then the main process pins the same ~207 MB per batch again (29% of it).
  That's why libjpeg-turbo, decoding ~2× faster, gained only ~27%, and why nvJPEG (workers
  ship ~1 MB of encoded bytes per sample) gained the most.
- **The step overrun, open since 2026-10-29, is the `pin_memory` thread**: 50.5 ms with
  pinning off vs 60–66 ms with it on, sampler on or off. Pinning still pays (unpinned H2D
  41–45 ms vs 13–22 ms per batch), but the overrun is a loader cost the harness booked as
  GPU time. PIL runs' "GPU idle" is therefore an underestimate by ~10 ms per batch.

### The fixed pipeline across step times, and the chart (added 2026-10-30)
`bench.run fixed_step`: overlapped nvJPEG at steps 0, 10 and 200 ms (50 ms is in `overlap`).
Source: `fixed_step-cold-20261030-184853.jsonl`; report `docs/results/m2_fixed_step-cold-x16-rtx5090.md`.
- **The fixed loader's own ceiling is ~185 samples/s** (183–189 at steps 0 and 10), against
  56 with PIL: below the ~285/s a 28 ms batch decode would allow, so the encoded-byte handoff
  from workers (profile: pickle and shared memory) is the next limit.
- At 200 ms every pipeline keeps the GPU busy (40 samples/s, 0% idle) except random-access
  Parquet.
- `bench.plots` draws the plan's one chart from `step`, `overlap` and `fixed_step`:
  `docs/results/m2_gpu_util_vs_step.png`. The ranked fix list and the quotable line are in
  `docs/results/m2_summary.md`. **M2 is done.**
