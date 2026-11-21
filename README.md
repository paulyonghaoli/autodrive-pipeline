# autodrive-pipeline

## In 30 seconds

- **What it is:** a data pipeline and data-engine experiment on real, public self-driving data ([nuScenes](https://www.nuscenes.org): 850 scenes of lidar, radar and six cameras), built and run by one person on one laptop.
- **Three results:**
  1. **Data loading:** the storage format didn't matter; JPEG decode did. Parquet, WebDataset and Lance all tied at 56 samples/s. Decoding on the GPU instead took six-camera training to 142–150 samples/s (2.5–2.7×), and the GPU's wait for data fell from 42% to 1–3% of the time.
  2. **Sensor sync:** nearest-timestamp matching agrees with nuScenes' own camera–lidar pairing only 75% of the time on the front cameras. The lidar triggers each camera at a fixed offset; matching at that offset gives 100%.
  3. **Fixing a model through its failures:** a failure gallery showed the lidar detector losing pedestrians in groups, a resolution limit that more data couldn't fix. Finer output cells raised pedestrian AP from 0.54 to 0.71; the best detector reaches 0.431 mAP / 0.542 NDS on nuScenes val.
- **What's real and what isn't:** real public driving data, not production data. No fleet, no cluster: one laptop GPU. The detector and the metric are my own (the metric is tested against the official devkit). The detector is a sane baseline below published models (CenterPoint with pillars reports about 0.50 mAP), and most comparisons rest on one or two training seeds. Every number below links to the file that produced it, and predictions were written down before each experiment, misses included.

A multi-sensor autonomous-driving data pipeline on full nuScenes (850 scenes, 2.6M sensor captures), built to answer data questions with numbers: what starves a training GPU, how to sync sensors that trigger each other, how to find rare scenarios in 205k camera frames, and whether choosing which scenes to label beats choosing at random, measured on a real 3D lidar detector trained through the pipeline.

Dagster orchestrates dlt → DuckDB → dbt for metadata, plain Python for the binary data, Parquet / WebDataset / Lance on local disk and S3 for training data, CLIP for search, and a CenterPoint-style pillar detector in plain PyTorch. One laptop: RTX 5090 Laptop GPU (24 GB), 32 GB WSL2 VM.

**Status:** M1–M6 and M9 (tracking) done. Best detector: 0.431 mAP / 0.542 NDS on nuScenes val; tracking on it: 0.488 AMOTA. Plan and history: [docs/PLAN.md](docs/PLAN.md).

## Headline results

Every number links to the report that produced it. Predictions were written down before each experiment ran, and the misses are kept: [m2](docs/notes/m2_predictions.md), [m3–m5](docs/notes/m5_predictions.md).

| Question | Answer | Source |
|---|---|---|
| What starves the GPU when training on six full-resolution cameras? | JPEG decode, not the storage format: Parquet, WebDataset and Lance tie at 56 samples/s with the GPU idle 42%. nvJPEG decode overlapped with the step: **142–150 samples/s, GPU idle 1–3% (2.5–2.7×)**, on fewer CPU cores | [m2_summary.md](docs/results/m2_summary.md) |
| How do you sync 6 cameras and 5 radars to a spinning lidar? | Not by nearest timestamp (75% agreement with nuScenes' own pairing on the front cameras, [m1_nearest_vs_offset.md](docs/results/m1_nearest_vs_offset.md)). The lidar triggers each camera at a fixed offset; matching at that offset gives **100% agreement, p95 2.2 ms over all 850 logs** | [m1_sync.md](docs/results/m1_sync.md), [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| Can you find "pedestrians crossing at night" (2.2% of keyframes)? | CLIP alone p@20 0.90, structured features 0.25, **hybrid 1.00 [0.84, 1.00]** | [m4_search_trainval.md](docs/results/m4_search_trainval.md) |
| With a budget of 150 labeled scenes, does choosing beat random? | CLIP-mined scenes: **motorcycle AP +3.2 [+0.7, +6.0]** at equal mAP. Model-uncertainty scenes: **mAP +1.4 [+0.5, +2.3]**, from traffic cones nobody asked for. Bicycles: no strategy helped | [m5_budget_experiment.md](docs/results/m5_budget_experiment.md) |
| Does tracking on top of the detector need a Kalman filter? | Not with a detector that predicts velocity: CenterPoint's greedy matcher **AMOTA 0.488 [0.463, 0.505]** beats an AB3DMOT-style Kalman tracker by 1.9 [1.2, 2.5] (paired), with half the ID switches. The detector's crowd failure carries into tracking: **pedestrian ID-switch rate 2.5× [2.0, 3.4] higher** with someone within 1 m | [tracking.md](docs/results/tracking.md) |
| Why was pedestrian AP low, and what fixed it? | A failure gallery showed pedestrians lost in groups: two people in the same or a neighbouring 0.8 m heatmap cell. 0.4 m cells: **pedestrian AP 0.539 → 0.709 (+16.9 [+14.2, +19.8])**. Then split heads, 0.4 m for small classes and 0.8 m for vehicles: **mAP 0.384 → 0.431, NDS 0.514 → 0.542**. No amount of mined crowd data would have fixed a resolution limit | [m5_failure_gallery.md](docs/results/m5_failure_gallery.md), [m5_stride2.md](docs/results/m5_stride2.md), [m5_split_heads.md](docs/results/m5_split_heads.md) |

Intervals are 95% scene bootstraps (val scenes resampled; keyframes within a scene are correlated), paired where two models are compared. That needs a metric cheap enough to run 1,000 times, so the nuScenes detection metric is reimplemented ([detect/metric.py](detect/metric.py)) and tested against the devkit to 1e-6.

![Per-class AP for each heatmap-head layout](docs/results/m5_ap_by_head.png)

## How it fits together

```
nuScenes JSON (mini: 10 scenes, trainval: 850)          .pcd.bin lidar, .jpg cameras
        │                                                         │
        ▼ dlt                                                     │
DuckDB raw.* ──dbt──▶ staging ─▶ intermediate ─▶ marts            │
   (66 data tests)          │                    │                │
                            ▼                    │                │
           time sync: per-camera trigger offsets │                │
                            │                    │                │
   ┌────────────────────────┼────────────────────┼────────────────┘
   ▼                        ▼                    ▼
M1 samples (ego frame,   M5 detection index   M4 structured features + CLIP
versioned by content)    (10 lidar sweeps,       embeddings (Lance) ─▶ scenario search
   │                      ego-frame boxes)                  │
   ▼                        │                               │ text queries
M2 Parquet / WebDataset /   ▼                               ▼
Lance, local disk + S3  ┌─▶ choose scenes: random | CLIP-mined | model-uncertain
   │                    │                    │
   ▼                    │                    ▼
loader benchmark        │     train the pillar detector (plain PyTorch)
(GPU data-wait %)       │                    │
                        │                    ▼
                        │     our nuScenes metric: per-slice AP, scene bootstrap
                        │                    │
                        └──── failure gallery: which boxes are missed, and why
```

Dagster runs the ingest assets (dlt, dbt, sync, samples, detection index); training, search and the benchmark are CLIs ([Reproduce](#reproduce)).

**Learning from this repo:** [docs/START_HERE.md](docs/START_HERE.md) is a staged path through the docs and code, in the order it was built. `make viewer` opens a local browser for all of it: the docs, the DuckDB tables, any keyframe's lidar and six cameras with boxes projected, time sync, every detector run's hits and misses, and CLIP search.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Setup (WSL2): [docs/SETUP.md](docs/SETUP.md)
- Reading guide: [docs/READING.md](docs/READING.md)
- Hands-on tutorial (labs against this repo's data): [docs/TUTORIAL.md](docs/TUTORIAL.md)


## M1 results: multi-sensor ingest

nuScenes-mini: 10 scenes, 1 lidar, 6 cameras, 5 radars, 31,206 sensor frames. Every number below links to the file that produced it.

```
nuScenes JSON ──dlt──▶ DuckDB raw.* ──dbt──▶ staging / intermediate (66 data tests)
                                                  │
              time sync (per-sensor trigger offsets) ──▶ sync.* + report
                                                  │
     ego-frame lidar + compensated camera extrinsics ──▶ samples/<version>/ + manifest.json
```

| Result | Number | Source |
|---|---|---|
| Camera ↔ lidar sync, after removing each camera's trigger offset | p50 0.55 ms, p95 ≤ 2.6 ms, max 7.1 ms (trainval: p95 2.2 ms, max 9.9 ms) | [m1_sync.md, mini run](https://github.com/paulyonghaoli/autodrive-pipeline/blob/6530e91/docs/results/m1_sync.md), [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| Camera trigger offsets (lidar fires each camera as it sweeps past) | −43.1 … −0.5 ms (trainval −43.5 … −0.9 ms), 7.6–9.9 ms apart | [m1_sync.md, mini run](https://github.com/paulyonghaoli/autodrive-pipeline/blob/6530e91/docs/results/m1_sync.md), [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| Lidar sweeps with their own camera exposure (12 Hz cameras, 20 Hz lidar) | 59% | [m1_sync.md, mini run](https://github.com/paulyonghaoli/autodrive-pipeline/blob/6530e91/docs/results/m1_sync.md) |
| Radars (free-running): matched within 40 ms | 97.8–99.6%, p50 18 ms (trainval 98.2–99.6%) | [m1_sync.md, mini run](https://github.com/paulyonghaoli/autodrive-pipeline/blob/6530e91/docs/results/m1_sync.md), [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| Lidar → camera projection vs nuscenes-devkit, 21 reference pairs | ≤ 0.06 px (the devkit's float32 rounding; emulated, it matches exactly) | [test_projection_devkit.py](tests/test_projection_devkit.py) |
| Cost of skipping ego-motion compensation, even on a correctly triggered frame | median 24 px (FRONT_LEFT, 43 ms) at ~5 m/s; 57 px above 8 m/s | [m1_projection.md](docs/results/m1_projection.md) |
| Published training set `d6d8195201f5` | 3,935 samples (404 keyframes), 136.6M points, 2.6 GB | `$DATA_OUT/samples/latest/manifest.json` |
| Re-run with unchanged inputs (including after committing) | same version, every scene reused | [samples_assets.py](ingest/samples_assets.py) |
| Tests | 125 pytest (incl. three devkit golden-test files) + 66 dbt tests | `make test`, `make ingest` |

### What was learned
- **Nearest-timestamp matching is the wrong rule for nuScenes cameras.** The lidar triggers each camera at a fixed latency, so nearest-in-time often grabs the next exposure, which belongs to a different sweep. Plain nearest matching agreed with nuScenes' own keyframe pairing only 75% of the time on the front cameras (17% in one scene). Matching at `t_lidar + offset` gets 100%.
- **Being in sync doesn't mean being at the same moment.** A correctly triggered FRONT_LEFT frame is still 43 ms off the lidar timestamp. At city speeds, projecting without per-timestamp ego poses misplaces points by tens of pixels.
- **Store points in the ego frame, not the global frame.** Global coordinates reach ~1.7 km in the devkit test pairs and over 3 km on trainval, where float32 resolves 0.1–0.25 mm. That's the whole of the devkit's 0.06 px disagreement.
- **Sample the sweeps by hash, not every Nth.** Every 10th sweep aliases with the cameras' 5-sweep trigger cycle and picks the same phase every time.
- **Dataset versions are content hashes,** of the source metadata, the code, the upstream sync contract and the config. The git SHA is provenance only, so a README commit doesn't mint a new dataset.

## M2 results: what starves the GPU, and what fixes it

nuScenes-mini sweeps replicated ×16 (62,960 samples, 67–112 GB per format, 2× VM memory), lidar + 6 full-resolution cameras per sample, batch 8, simulated 50 ms model step, cold cache, median of 3 runs. RTX 5090 Laptop, 32 GB WSL2 VM. Full write-up: [m2_summary.md](docs/results/m2_summary.md).

![GPU utilization vs model step time](docs/results/m2_gpu_util_vs_step.png)

| Result | Number | Source |
|---|---|---|
| Baseline: any streaming format (Parquet, WebDataset, Lance), 4 workers, PIL decode | 56 samples/s, GPU idle 42%; formats tied | [decoder](docs/results/m2_decoder-cold-x16-rtx5090.md) (PIL rows; the first baseline session measured 49–53% idle: [baseline](docs/results/m2_baseline-cold-x16-rtx5090.md)) |
| Random-access Parquet with global shuffle | 8–10 samples/s, GPU idle 89%, 84× read amplification | [shuffle](docs/results/m2_shuffle-cold-x16-rtx5090.md) |
| **nvJPEG decode on the GPU, overlapped with the step** | **142–150 samples/s, GPU idle 1–3% (2.5–2.7×)**, on fewer CPU cores | [overlap](docs/results/m2_overlap-cold-x16-rtx5090.md) |
| More workers / prefetch / start method | +10% at best (8 workers, +45% CPU); prefetch and start method: nothing | [workers](docs/results/m2_workers-cold-x16-rtx5090.md) |
| Where PIL workers spend CPU (py-spy) | 48% decoding, ~40% moving decoded pixels | [profile](docs/results/m2_profile-rtx5090.md) |
| Local S3 (SeaweedFS) vs local disk | 0% at the 50 ms step; at the loader's own limit −6% Parquet, −31% WebDataset, −63% Lance | [storage](docs/results/m2_storage-cold-rtx5090.md) |

### What was learned
- **The format didn't matter; decode did.** All three streaming formats tied at every setting, because the bottleneck was JPEG decode plus moving ~200 MB of decoded pixels per batch, not bytes on disk.
- **Adding workers is the expensive non-fix.** It buys decode capacity linearly in CPU and memory; moving decode to the GPU removes the work instead.
- **A blocking decode call needs a thread, not just a stream.** nvJPEG on its own CUDA stream still blocked the host; a one-thread decode pipeline is what overlapped it with the step.
- **The step overran in every PIL run** (55–67 ms for a 50 ms spin): the `pin_memory` thread re-copying 200 MB batches, found with py-spy across all processes.
- **With a real model (M2b):** a ResNet-18 BEVDet-style camera encoder trained on each batch: PIL 55 → overlapped nvJPEG 129 samples/s, GPU idle 43% → 1%, 88% of the model's own ceiling (sharing the GPU with decode costs ~9%). With ResNet-50 the model is the bottleneck and the loader stops mattering. [real_model](docs/results/m2_real_model-cold-x16-rtx5090.md)

## M3–M5 results: full nuScenes, a lidar detector, and what to label next

Full nuScenes trainval: 850 scenes, 2.6M sensor captures, 1.13M scored boxes. Pillar detector (CenterPoint-style, plain PyTorch) scored with our own nuScenes metric, which matches the devkit to 1e-6, so per-slice AP and scene-bootstrap intervals are cheap.

| Result | Number | Source |
|---|---|---|
| Ingest 850 scenes (dlt → DuckDB → dbt) | 11 min load, 66/66 dbt tests; camera trigger offsets p95 2.2 ms across all 850 logs | [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| Scenario search over 205k camera frames | "pedestrians crossing at night" (2.2% of keyframes): hybrid p@20 1.00 [0.84, 1.00] vs CLIP 0.90, structured 0.25 | [m4_search_trainval.md](docs/results/m4_search_trainval.md) |
| Detector, all 700 train scenes (ceiling) | mAP 0.384, NDS 0.514 on val; 1 h 57 min, 80 samples/s, 1% data wait | [m5_budget_experiment.md](docs/results/m5_budget_experiment.md) |
| 150-scene labeling budget: mined vs random | motorcycle AP +3.2 [+0.7, +6.0] (0.114 vs 0.082) at equal overall mAP | [m5_budget_experiment.md](docs/results/m5_budget_experiment.md) |
| 150-scene budget: model-uncertainty vs random | mAP +1.4 [+0.5, +2.3], almost all from traffic cones (+11.9 AP) | [m5_budget_experiment.md](docs/results/m5_budget_experiment.md) |
| Failure gallery: why pedestrian AP is low | pedestrians within 1 m of another found 37% of the time vs 78% beyond 2 m: two people share or neighbour one 0.8 m output cell | [m5_failure_gallery.md](docs/results/m5_failure_gallery.md) |
| The fix: 0.4 m heatmap cells (stride 2) | pedestrian AP 0.539 → 0.709 (+16.9 [+14.2, +19.8]), mAP 0.384 → 0.418, NDS 0.532; construction vehicle −3.2 | [m5_stride2.md](docs/results/m5_stride2.md) |
| Split heads: 0.4 m for small classes, 0.8 m for vehicles | **mAP 0.431, NDS 0.542** (+1.3 [+0.5, +2.1] over stride 2); pedestrian 0.719, motorcycle +6.8, far-car recall back to stride 4's; construction vehicles not recovered (0.061) | [m5_split_heads.md](docs/results/m5_split_heads.md) |

### What was learned
- **Text queries find what you ask for; uncertainty finds what you didn't.** CLIP mining bought 53% more motorcycles and 57% more construction vehicles than random from images alone. The round-0 model's uncertainty bought 2.8× the traffic cones nobody had asked about, and won overall.
- **Choosing scenes for one class takes them from another.** Each strategy cost 0.8–2.2 AP on cars or pedestrians.
- **Separate intervals overlapping isn't a test.** Both runs see the same hard val scenes; a paired scene bootstrap is what separates a 3-point difference from noise. The pre-registered rule used overlap and failed; both readings are reported.
- **Look at the failures before buying data.** The gallery showed the pedestrian deficit is a resolution limit (0.8 m heatmap cells), which no mined crowd scenes could fix; a 0.4 m head then raised pedestrian AP by 17 points and mAP by 3.4.
- **A hypothesis can fail while the change still wins.** Split heads were meant to bring construction vehicles back on 0.8 m cells; they didn't (0.061), but cars recovered their far range and motorcycles gained 6.8 AP, for the best mAP (0.431). Both are reported.
- **Some classes don't respond to selection at this budget.** Bicycles and construction vehicles stayed near AP 0 for every strategy (the 700-scene ceiling reaches only 0.07–0.08 without copy-paste augmentation).

## M9 results: 3D multi-object tracking

Two trackers on the split-head detector's val detections, scored with the official nuScenes tracking evaluation (nuscenes-devkit `TrackingEval`, not a reimplementation). Intervals: a scene bootstrap rebuilt from the devkit's own per-scene counts, which reproduces its metrics to 1e-9 at weight 1. Full write-up: [tracking.md](docs/results/tracking.md); predictions first: [tracker_predictions.md](docs/notes/tracker_predictions.md).

| Result | Number | Source |
|---|---|---|
| CenterPoint-style greedy tracker (velocity back-projection, per-class gates) | **AMOTA 0.488 [0.463, 0.505]**, AMOTP 0.82 m, MOTA 0.41, 606 ID switches; car 0.771, pedestrian 0.728, bicycle 0.166 | [tracking.md](docs/results/tracking.md) |
| AB3DMOT-style Kalman tracker (Hungarian, min_hits 3, max_age 2) | AMOTA 0.469, paired −0.019 [−0.025, −0.012]; 908 ID switches | [tracking.md](docs/results/tracking.md) |
| Why the filter loses (single-change ablations) | min_hits 3: pedestrians −3.9 AMOTA; Hungarian without scores: cars −3.7 and +212 switches; AB3DMOT's zero-velocity start: cars −8.6 at 2 Hz. Fixing both of the first two (post-hoc): 0.489, a tie with greedy (+0.001 [−0.005, +0.007]), still with more switches | [tracking.md](docs/results/tracking.md#ablations-why-the-kalman-tracker-loses) |
| Crowds → ID switches | pedestrian switch rate 1.91% within 1 m of another vs 0.76% beyond 2 m (2.5× [2.0, 3.4]) | [tracking.md](docs/results/tracking.md#crowds-the-detectors-pedestrian-problem-becomes-identity-switches) |
| Lost tracks → occlusion | 88% of car misses inside a track's span have ≤ 5 lidar points (27% of matched cars) | [tracking.md](docs/results/tracking.md#lost-tracks-occlusion) |
| Placement | CenterPoint's VoxelNet pipeline 0.637 val; SimpleTrack 0.687, Poly-MOT 0.731 on CenterPoint detections. The gap is mostly the detector | [tracking.md](docs/results/tracking.md#against-published-results) |

### What was learned
- **With a velocity head, matching is the easy part.** CenterPoint projects each detection back by its own predicted velocity and matches greedily; a Kalman filter on top didn't help without tuning, and AB3DMOT's own defaults hurt at nuScenes' 2 Hz.
- **Hungarian isn't automatically better than greedy.** Minimising total distance ignores detection confidence, so a track can move onto a closer low-score detection. Greedy in score order gave cars 3.7 AMOTA back and 212 fewer switches.
- **Failures carry across stages.** The 0.4 m head fixed most of the detector's crowd problem, but what's left is the main source of pedestrian ID switches, and most of those are tracks lost and re-born, not two people trading ids.
- **Read the metric's mechanics.** AMOTP scores every recall threshold a tracker never reaches at 2 m, so a tracker that hides new tracks looks worse at localization when it's really worse at recall.

## Reproduce
```bash
make setup s3-up check   # once; see docs/SETUP.md
make m1                  # dlt → dbt → sync → projection QA → samples → manifest
make devkit-fixtures devkit-detection-fixtures   # reference outputs for the golden tests
make test

# M2: write each format at x16 first, e.g. uv run python -m formats.write wds --replicas 16
make bench SUITE=baseline   # one suite, cold cache, 3 repeats, then its report
make bench-plot             # the GPU-utilization chart

# M3–M5 on full trainval: download and extract (docs/SETUP.md 6b), point .env at trainval
make ingest-trainval        # 850 scenes: dlt → dbt (+ tests) → sync → detection index, ~25 min
make mine                   # CLIP-embed 205k keyframe images (~10 min), the search table
make detect STRIDE=split RUN=tv-baseline-700-split   # 700 scenes, 20 epochs (~3 h); slices, gallery
make budget                 # the 150-scene labeling-budget experiment, ~1.5 h (8 training runs of ~11 min)
make detect-plot            # the per-class AP chart
make devkit-tracking-fixtures   # M9: devkit golden test fixture (mini_val)
make track TRACKER=greedy       # M9: track val detections, then the devkit eval (~20 min); also kalman, kalman-mh1, kalman-pos
make track-report               # M9: bootstrap intervals, paired differences, failure analysis, BEV gallery

make viewer                 # http://localhost:8765, for whichever dataset .env points at
```
Timings: on an RTX 3060 laptop under WSL2 (~7 GB VM), `make ingest` (mini) takes ≈ 80 s, most of it the dlt load; the first `make samples` ≈ 5 min, a re-run that reuses everything ≈ 30 s. M3–M5 timings are from the RTX 5090 Laptop.

## Layout
| Path | What |
|---|---|
| `autodrive/` | Frames and transforms, time sync, versioning (pure, tested) |
| `ingest/` | Dagster project: dlt load, dbt models (`ingest/dbt/`), sync, projection QA, samples |
| `formats/` | Writers and readers per storage format (M2) |
| `bench/` | Data-loader benchmark harness, configs, results (M2) |
| `mining/` | Scenario features, embeddings, search, sampling (M4) |
| `detect/` | Pillar detector, training, our nuScenes detection metric, scene selection, paired bootstrap, failure gallery (M5) |
| `track/` | 3D multi-object trackers (CenterPoint greedy, AB3DMOT-style Kalman), tracking scene bootstrap, failure analysis (M9) |
| `viewer/` | Local, read-only browser for docs, data, keyframes, runs and search (`make viewer`) |
| `scripts/` | Environment check, S3 init, devkit fixtures, trainval download/extract, the budget experiment |
| `labs/` | Tutorial lab code (e.g. the naive DataLoader baseline) |
| `docs/results/` | Generated reports, one per pipeline stage |

## Data
Uses [nuScenes](https://www.nuscenes.org) by Motional: mini for M1–M2 and tests, full trainval from M3. Neither is included. Register at nuscenes.org, accept the [Terms of Use](https://www.nuscenes.org/terms-of-use) (CC BY-NC-SA 4.0 plus Motional's dataset terms, non-commercial), download it yourself and set `NUSCENES_ROOT` in `.env`. Derived data (samples, QA images, fixtures) is written to `DATA_OUT`, outside the repo.

**Attribution.** This is an independent, non-commercial project, not affiliated with or endorsed by Motional. The camera images in `docs/results/gallery*/` are nuScenes images with boxes and plots drawn over them (modified); they are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not under the code's license. Result tables and charts derived from nuScenes are likewise subject to the nuScenes terms. If you use the dataset, cite:

```bibtex
@inproceedings{caesar2020nuscenes,
  title     = {nuScenes: A Multimodal Dataset for Autonomous Driving},
  author    = {Caesar, Holger and Bankiti, Varun and Lang, Alex H. and Vora, Sourabh and
               Liong, Venice Erin and Xu, Qiang and Krishnan, Anush and Pan, Yu and
               Baldan, Giancarlo and Beijbom, Oscar},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {11621--11631},
  year      = {2020}
}
```

Disk, as of 2026-10-31 (WSL disk):

| What | Size | Keep? |
|---|---|---|
| nuScenes mini (`~/data/nuscenes`) | 5 GB | yes: tests and M1–M2 |
| trainval subset: `samples/` + `sweeps/LIDAR_TOP` + metadata | 249 GB | yes: M3–M5 |
| M2 formats ×1 (Parquet, WebDataset, Lance) + WebDataset ×16 | 16 GB + 105 GB | yes: reruns of the M2 suites (other ×16 copies deleted; `formats.write ... --replicas 16` rebuilds them) |
| trainval DuckDB, detection index, CLIP embeddings, detector runs | 2.6 GB | yes |
| downloaded .tgz (314 GB on C:), Parquet/Lance ×16 (150 GB), cold-cache filler (53 GB, recreated by `make bench`) | — | deleted 2026-10-31 |
