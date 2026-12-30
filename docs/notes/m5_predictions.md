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
3. **Camera trigger offsets across 850 scenes, both cities:** the six offsets hold to within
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
| 3 | camera offsets within ~1 ms of mini, p95 < 3 ms | offsets within 0.4 ms of mini, p95 2.2 ms, 100% keyframe agreement over 850 scenes | right; no per-log drift at all |
| 5 | trainval training 45–70 samples/s, data wait 15–35% | 77 samples/s, data wait 1% (pilot: 212 scenes on disk, 12 workers, cold lidar reads) | wrong, pessimistic: the mini overfit's 28% wait came from 10-step epochs restarting the loader's prefetch, not from loading cost (~15 ms per sample on one core) |
| 6 | baseline mAP 0.35–0.45, NDS 0.45–0.55; car 0.75–0.82, pedestrian 0.60–0.75, bicycle and construction vehicle < 0.15 | mAP 0.384, NDS 0.514; car 0.796, pedestrian 0.539, bicycle 0.073, construction vehicle 0.083 (20 epochs, 1 h 57 min at 80 samples/s, 1% data wait) | right, except pedestrian: 6 points under the range |
| 7 | pedestrians lose more than cars between the 2 m and 0.5 m match thresholds (the 0.8 m cell) | baseline AP at 0.5 / 1 / 2 / 4 m: pedestrian 0.509 / 0.524 / 0.544 / 0.580, car 0.680 / 0.799 / 0.841 / 0.862. Pedestrian drops 3.5 points from 2 m to 0.5 m; car drops 16 | wrong: pedestrian localization is fine. Their AP is low even at 4 m, so they're missed or scored low, not placed badly. Cars lose at 0.5 m because a 4.5 m box's center is harder to pin down |
| 8 | night pedestrian AP below day, but the gap < 10 AP | night 0.200 [0.000, 0.490] (15 scenes, 111 boxes) vs day 0.544 [0.501, 0.588] | no verdict: the point gap is 34 AP but the night interval covers almost everything, as m4_slices.md expected. Stays a failure-gallery question |
| 9 | mined beats random on its target by 3–10 AP, CI may include zero | motorcycle +3.2 AP [+0.7, +6.0] (paired); bicycle −0.2, construction vehicle +0.9, both near AP 0 for everyone | right for motorcycle, at the bottom of the range; wrong for bicycle and construction vehicle, which no strategy could learn at this budget |
| 10 | overall mAP within ±2 points across strategies | mined +0.3, uncertain +1.4 [+0.5, +2.3] vs random | right |
| 11 | uncertainty lands between random and mined on the target, wins on classes nobody queried | motorcycle: uncertain −0.9 vs random (below both); traffic cone +11.9 vs random, +8.1 vs mined | half right: wrong on the target, right that it wins where nobody looked (cones) |
| 12 | "mining didn't help" = mined and random within each other's CIs on the target in both seeds | separate CIs overlap on every slice in both seeds; the paired CI (chosen after seeing results) excludes zero for motorcycle | by the rule as written, mining didn't help; the paired reading says it did on motorcycle. Both reported |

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

**Round 1 verdict (2026-10-31):** failed as stated. Mined beat random on motorcycle in both
seeds (0.120 / 0.107 vs 0.087 / 0.077) but the separate intervals overlap, and bicycle and
construction vehicle stayed near 0 for every strategy. Overall mAP held within ±2 points.
Uncertain wasn't between the two: it was lowest on motorcycle and best overall, from cones.
Full write-up: [m5_budget_experiment.md](../results/m5_budget_experiment.md).

## Failure gallery, written before looking (2026-10-31)

On the 700-scene baseline, at a fixed score threshold, matching at 2 m:

13. **Range and point count explain most misses.** Recall falls with distance for every
    class, and boxes with ≤ 5 lidar+radar points are missed more often than not. Most of
    the "rare class" problem is that bicycles and motorcycles are small and often far.
14. **Crowds:** pedestrians standing within 1 m of another pedestrian are missed more
    often than isolated ones, because two of them fall into one 0.8 m output cell and the
    3 × 3 max-pool keeps one peak. (Prediction 7 already found localization fine, so this
    is about merging, not placement.)
15. **Night:** a night pedestrian miss looks like a day miss: far or few points. Lidar
    doesn't care about light; any extra night gap is the slice's composition.

Scored in [m5_failure_gallery.md](../results/m5_failure_gallery.md): 13 mostly right
(pedestrians are the exception), 14 right and the main pedestrian failure (recall 0.37
within 1 m of another pedestrian vs 0.78 beyond 2 m), 15 right in direction.

## Stride 2 (0.4 m output cells), written before the run (2026-10-31)

Same 700 scenes, 20 epochs, everything else unchanged; only the backbone's neck now
upsamples to 1/2 instead of 1/4. Mini overfit check: pedestrian AP 0.93 vs 0.74 at stride 4.

16. **Pedestrian AP 0.539 → 0.58–0.65.** Recall of pedestrians within 1 m of another
    0.37 → ≥ 0.50 (at the same 0.3 score threshold).
17. **Cars within ±2 AP;** maybe more duplicate detections at 0.4 m cells, which costs a
    little precision. Traffic cones (small, dense) +3–6 AP. mAP +1–3.
18. **Throughput 55–70 samples/s** (vs 80): the head and neck run on 4× the cells. Data
    wait stays ~1%, so the run takes 2.3–2.8 h.

Scored in [m5_stride2.md](../results/m5_stride2.md): 16 right in direction and too
pessimistic (pedestrian AP 0.709, +17; < 1 m neighbour recall 0.66); 17 right on cars, a
little pessimistic on cones (+7.3) and mAP (+3.4), and it missed the construction-vehicle
loss (−3.2); 18 right (55 samples/s, 2 h 42 min).


## Split heads (0.4 m for small classes, 0.8 m for vehicles), written before the run (2026-10-31)

`detect.train --stride split`: the shared backbone stages feed two necks, one to stride 2
(barrier, motorcycle, bicycle, pedestrian, traffic cone) and one to stride 4 (car, truck,
construction vehicle, bus, trailer), each with its own head. Same 700 scenes, 20 epochs,
seed and schedule. Mini overfit check: pedestrian 0.93, construction vehicle 1.00.

19. **The small classes keep stride 2's gains:** pedestrian 0.69–0.72 (stride 2: 0.709),
    cone, barrier and bicycle within ±3 AP of stride 2.
20. **Construction vehicles come back:** ≥ 0.075 (stride 4: 0.083, stride 2: 0.051). Car
    within ±1 of both. Truck and bus fall back toward their stride-4 values (−1 to −3 vs
    stride 2), since they had gained at 0.4 m. **What would mean the hypothesis is wrong:**
    construction vehicle ≤ 0.06, i.e. the 0.4 m cells weren't what cost it (seed noise on
    a class at AP 0.05–0.08, or something about the shared stages).
21. **mAP 0.413–0.428** (stride 2: 0.418): the vehicle gains and losses roughly cancel.
    Throughput 45–52 samples/s (two necks and heads), 2.9–3.3 h.

Scored in [m5_split_heads.md](../results/m5_split_heads.md): 19 right (pedestrian 0.719);
20 wrong (construction vehicle 0.061, just above the "hypothesis wrong" line; truck and bus
kept their stride-2 values; far cars did recover); 21 right on throughput and time, mAP
0.431 above the range, driven by an unpredicted +6.8 on motorcycle.
