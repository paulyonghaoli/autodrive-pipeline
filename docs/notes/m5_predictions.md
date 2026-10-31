# M3 / M5 predictions (written 2026-10-30, before any trainval run)

Written before measuring, as in [m2_predictions.md](m2_predictions.md), so the results can
be scored against them, misses included. Each prediction gets a scorecard entry when its
run lands.

## M3: full nuScenes ingest

1. **dlt load of the trainval JSON** (sample_data.json is 1.35 GB, 2.6M rows): works with
   the mini code as-is, but slowly. Prediction: 10–25 min, peak memory 6–10 GB, because
   `json.loads` materializes the whole file and dlt normalizes row by row in Python. The
   M1 note already flagged a streaming parser as the fix; expect to need it only if memory
   is the problem, not time.
2. **dbt at 85× the rows:** all 67+ tests still pass. Staging models are views; the
   intermediate tables take seconds in DuckDB.
3. **Camera trigger offsets across 850 logs, both cities:** the six offsets hold to within
   ~1 ms of mini's values on the same vehicle setup; p95 residual stays under 3 ms. Risk: a
   few logs with a different offset (firmware or timing changes); if so, per-log offsets.
4. **Extraction:** lidar files ≈ 230 GB, keyframe cameras ≈ 37 GB, every expected file
   present.

## M5: the detector

5. **Throughput:** the mini overfit ran at ~64 samples/s with 6 workers, 28% data wait
   (reading 10 lidar files per sample). On trainval with a cold page cache and 12 workers:
   45–70 samples/s, data wait 15–35%. So one epoch over the 700 train scenes (~28k
   keyframes) takes 7–11 minutes, and a 20-epoch baseline 2.5–4 hours.
6. **Baseline accuracy (700 scenes, 20 epochs, no copy-paste augmentation):** mAP 0.35–0.45,
   NDS 0.45–0.55 on nuScenes val. Published CenterPoint-pillar models with copy-paste and
   longer schedules sit near 0.50 / 0.60; PointPillars near 0.30 / 0.45. Car AP 0.75–0.82,
   pedestrian 0.60–0.75, bicycle and construction vehicle lowest (< 0.15).
7. **Pedestrians lose to the 0.8 m output cell:** on the mini overfit, pedestrians reached
   only 0.74 AP while cars reached 0.99. Prediction: in crowded val scenes, pedestrian
   recall at 0.5 m is visibly worse than at 2 m, more than for cars.
8. **Night:** pedestrian AP at night is lower than by day, but lidar doesn't need light, so
   the gap is small (< 10 AP) — far smaller than a camera model's would be. If the gap is
   large, suspect the slice's composition (fewer, farther pedestrians) before the sensor.

## M5: the data-engine experiment (150-scene budget)

9. **Random selection is a strong baseline.** Mined selection beats it on the slice it
   targets by 3–10 AP, with a scene-bootstrap CI that may well include zero for small
   slices (rain, night have ~10–30 val scenes each).
10. **Overall mAP moves little:** within ±2 points across strategies at equal budget.
11. **Model-driven (uncertainty) selection** lands between random and mined on the target
    slice, and wins on rare classes nobody wrote a query for.
12. **What would mean mining didn't help:** mined and random within each other's CIs on
    the targeted slice in both seeds. That result gets reported as it is.

## Scorecard

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | dlt load 10–25 min, 6–10 GB peak | 11 min 13 s, 12.0 GB peak | time right; memory 20% over |
| 2 | dbt tests pass at 85× | 66 / 66 pass, models in 11 s | right |
| 3 | camera offsets within ~1 ms of mini, p95 < 3 ms | offsets within 0.4 ms of mini, p95 2.2 ms, 100% keyframe agreement over 850 logs | right; no per-log drift at all |
| 5 | trainval training 45–70 samples/s, data wait 15–35% | 77 samples/s, data wait 1% (pilot: 212 scenes on disk, 12 workers, cold lidar reads) | wrong, pessimistic: the mini overfit's 28% wait came from 10-step epochs restarting the loader's prefetch, not from loading cost (~15 ms per sample on one core) |
| 6 | baseline mAP 0.35–0.45, NDS 0.45–0.55; car 0.75–0.82, pedestrian 0.60–0.75, bicycle and construction vehicle < 0.15 | mAP 0.384, NDS 0.514; car 0.796, pedestrian 0.539, bicycle 0.073, construction vehicle 0.083 (20 epochs, 1 h 57 min at 80 samples/s, 1% data wait) | right, except pedestrian: 6 points under the range |

Details: [m3_ingest_trainval.md](../results/m3_ingest_trainval.md). Slice sizes, and why
"night pedestrian" can't carry a claim (111 val boxes): [m4_slices.md](m4_slices.md).

## Round 1, fixed before selection (2026-10-31 02:55)

Round-0 model (75 random scenes, seed 0): mAP 0.171. Its weakest slices are the rare classes:
bicycle AP 0.000 [0.000, 0.005], construction vehicle 0.001 [0.000, 0.010], motorcycle
0.034 [0.006, 0.100]. Night (0.187, 7 classes) and rain (0.166) sit at its overall level,
so they aren't round 0's weak spots and aren't the mining target.

- **Mined** (75 more scenes, CLIP on images only; queries written now, not tuned on pool labels):
  "a cyclist riding a bicycle on the road", "a construction site with an excavator or a
  construction vehicle", "a person riding a motorcycle or scooter in traffic". Round-robin,
  25 scenes each.
- **Uncertain** (75 more scenes): the round-0 seed-0 model's mean detection entropy per scene.
- **Random** (75 more scenes): already selected and running.
- All: seed set + 75 = 150 scenes, 12,000 steps, training seeds 0 and 1, evaluated on all val.
- **Prediction:** mined beats random on bicycle, construction vehicle and motorcycle AP by
  more than the intervals' overlap in both seeds; overall mAP within ±2 points of random;
  uncertain between the two on those classes.
