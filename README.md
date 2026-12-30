# autodrive-pipeline

A data pipeline and data-engine experiment on real, public self-driving data ([nuScenes](https://www.nuscenes.org): 850 scenes, 2.6M sensor captures of lidar, radar and six cameras), built and run by one person on one laptop (RTX 5090 Laptop GPU, 24 GB).

## Three results

1. **Sensor sync:** nearest-timestamp matching agrees with nuScenes' own camera–lidar pairing only 75% of the time on the front cameras. The lidar triggers each camera at a fixed offset; matching at that offset gives 100% ([nearest vs offset](docs/results/m1_nearest_vs_offset.md)).
2. **Fixing a model through its failures:** a failure gallery showed the lidar detector losing pedestrians in groups, a resolution limit that more data couldn't fix. Halving the output cell raised pedestrian AP from 0.54 to 0.71 ([stride 2](docs/results/m5_stride2.md)).
3. **Data loading:** Parquet, WebDataset and Lance tied; JPEG decode was the bottleneck. Decoding on the GPU took six-camera loading from 56 to 142–150 samples/s (2.5–2.7×) against a simulated training step, and from 55 to 129 (2.3×) with a real ResNet-18 encoder ([summary](docs/results/m2_summary.md)).

**Limits:** public driving data, not production data; one laptop GPU, no cluster. The best detector (0.431 mAP / 0.542 NDS on nuScenes val) is below published models (CenterPoint with pillars reports about 0.50 mAP), and most comparisons rest on one or two training seeds. Predictions were written before the experiments and the misses are kept: [m2](docs/notes/m2_predictions.md), [m3–m5](docs/notes/m5_predictions.md), [tracking](docs/notes/tracker_predictions.md). The multi-GPU training code is tested on CPU only; its [GPU runs](docs/notes/m8_predictions.md) haven't been done.

A [technical report](docs/report/report.pdf) covers the whole study.

## Results

| Question | Answer | Source |
|---|---|---|
| How do you sync 6 cameras and 5 radars to a spinning lidar? | Match cameras at their trigger offsets, not by nearest timestamp: **100% agreement, p95 2.2 ms over all 850 scenes**. Radars run free and take the nearest frame | [m1_sync.md](docs/results/m1_sync.md), [m3_ingest_trainval.md](docs/results/m3_ingest_trainval.md) |
| What starves the GPU with six full-resolution cameras? | JPEG decode, not the storage format. GPU idle fell from 42% to 1–3% with nvJPEG overlapped with a simulated step, and from 43% to 1% with a real model | [m2_summary.md](docs/results/m2_summary.md) |
| Why was pedestrian AP low? | Two people in the same or a neighbouring 0.8 m heatmap cell. 0.4 m cells: **pedestrian AP 0.539 → 0.709 (+16.9 [+14.2, +19.8])**, mAP 0.384 → 0.418. Split heads on top: mAP 0.431 | [gallery](docs/results/m5_failure_gallery.md), [stride 2](docs/results/m5_stride2.md), [split heads](docs/results/m5_split_heads.md) |
| With a budget of 150 labeled scenes, does choosing beat random? | Model uncertainty: **mAP +1.4 [+0.5, +2.3]**, mostly from traffic cones. CLIP mining: motorcycle AP +3.2 [+0.7, +6.0], but that test was chosen after the results and the gain does not survive [multiple-comparison correction](docs/results/m5_budget_multiplicity.md). Bicycles: no strategy helped | [budget experiment](docs/results/m5_budget_experiment.md) |
| Can you find "pedestrians crossing at night" (2.2% of keyframes)? | CLIP alone p@20 0.90, annotation filter alone 0.25, hybrid 1.00 [0.84, 1.00]. The hybrid score is flattered: its filter guarantees half of the label, and it needs annotations | [search](docs/results/m4_search_trainval.md) |
| Does tracking need a Kalman filter? | Not for this detector, which predicts velocity: greedy matching reaches **AMOTA 0.488 [0.463, 0.505]**, ahead of an untuned AB3DMOT-style tracker by 1.9, with a third fewer ID switches. Two fixes found afterwards bring the Kalman tracker level | [tracking](docs/results/tracking.md) |

Intervals are 95% scene bootstraps, paired where two models are compared. That needs a metric cheap enough to run 1,000 times, so the nuScenes detection metric is reimplemented ([detect/metric.py](detect/metric.py)); it agrees with the official devkit to 1e-6 on nuScenes-mini with synthetic predictions.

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

`make viewer` opens a local browser for the repo: the docs, the DuckDB tables, any keyframe's lidar and six cameras with boxes projected, time sync, every detector run's hits and misses, and CLIP search.

Setup (WSL2): [docs/SETUP.md](docs/SETUP.md). `make test` runs 140 tests; those that need data skip without it. The raw files in `bench/results/` record commit IDs from before a history cleanup ([mapping](docs/commit_ids.md)).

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
| `docs/results/` | Generated reports, one per pipeline stage |

## License
The code is licensed under [Apache-2.0](LICENSE). The nuScenes dataset is not included; it and anything derived from it (gallery plots, result tables and charts) are under CC BY-NC-SA 4.0 and the nuScenes Terms of Use, and may only be used non-commercially.

## Data
Uses [nuScenes](https://www.nuscenes.org) by Motional: mini for M1–M2 and tests, full trainval from M3. Neither is included. Register at nuscenes.org, accept the [Terms of Use](https://www.nuscenes.org/terms-of-use) (CC BY-NC-SA 4.0 plus Motional's dataset terms, non-commercial), download it yourself and set `NUSCENES_ROOT` in `.env`. Derived data (samples, QA images, fixtures) is written to `DATA_OUT`, outside the repo.

**Attribution.** This is an independent, non-commercial project, not affiliated with or endorsed by Motional. The gallery images in `docs/results/*gallery*/` are bird's-eye-view plots of nuScenes lidar points and boxes, with no camera imagery; they are licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), not under the code's license. Result tables and charts derived from nuScenes are likewise subject to the nuScenes terms. If you use the dataset, cite:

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
