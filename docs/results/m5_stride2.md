# M5: halving the output cell (the failure gallery's fix)

2026-10-31. The [failure gallery](m5_failure_gallery.md) found pedestrians lost in groups:
44% of val pedestrians share or neighbour a 0.8 m heatmap cell with another, and those were
found 30–40% of the time against 77% for the rest. One change: the backbone's neck now
upsamples to 1/2 of the BEV grid instead of 1/4, so heatmap cells are 0.4 m
(`detect.train --stride 2`). Same 700 scenes, 20 epochs, seed, schedule and augmentation.
Predictions were written before the run ([m5_predictions.md](../notes/m5_predictions.md), 16–18).

Training: 2 h 42 min at 55 samples/s (80 at stride 4), data wait 1%.

## Results (nuScenes val, 150 scenes)

| | stride 4 (0.8 m) | stride 2 (0.4 m) | paired difference [95% CI] |
|---|---|---|---|
| **mAP** | 0.384 | **0.418** | **+0.034 [+0.025, +0.043]** |
| **NDS** | 0.514 | **0.532** | |
| **pedestrian** | 0.539 | **0.709** | **+0.169 [+0.142, +0.198]** |
| pedestrian-dense keyframes | 0.430 [0.366, 0.510] | 0.681 [0.604, 0.746] | |
| traffic cone | 0.437 | 0.510 | +0.073 [+0.034, +0.105] |
| barrier | 0.487 | 0.539 | |
| bicycle | 0.073 | 0.105 | +0.032 [−0.008, +0.077] |
| motorcycle | 0.332 | 0.345 | +0.014 [−0.026, +0.046] |
| car | 0.796 | 0.792 | −0.004 [−0.008, +0.001] |
| truck / bus / trailer | 0.394 / 0.446 / 0.253 | 0.414 / 0.471 / 0.243 | |
| construction vehicle | 0.083 | 0.051 | −0.032 [−0.055, −0.006] |

Paired scene bootstrap (`detect.paired`, 1,000 replicates): both models scored on the
same resampled val scenes. Translation error 0.374 → 0.348 m; the other TP errors moved by
< 0.01. Per-slice intervals: `python -m detect.report tv-baseline-700 tv-baseline-700-s2`.

## Did it fix what the gallery found?

Pedestrian recall at score ≥ 0.3, by distance to the nearest other pedestrian
([stride 4 gallery](gallery/README.md), [stride 2 gallery](gallery-stride2/README.md)):

| nearest other pedestrian | < 1 m | 1–2 m | > 2 m |
|---|---|---|---|
| stride 4 | 0.37 (8,015) | 0.58 (4,643) | 0.78 (10,846) |
| stride 2 | **0.66** | **0.81** | 0.79 |

Isolated pedestrians didn't change (0.78 → 0.79), which works as a control: the gain is
where cells collided, and almost nowhere else. Pedestrian recall is now flat at 0.75–0.78
out to 30 m instead of being worst next to the car. Overall precision at the same threshold
rose (0.70 → 0.72), so the finer grid didn't buy recall with duplicate detections.

## What it cost

Big and far objects got slightly worse. Construction vehicles lost 3.2 AP (the paired
interval excludes zero), car recall at 40–50 m fell 0.67 → 0.62 and motorcycle recall at
30–40 m 0.28 → 0.18. A plausible cause, not yet tested: each 0.4 m output cell sees
the stride-8 features through one more upsampling with no extra context, and a large
object's Gaussian now spreads over 4× the cells. Upsampling only the small-object
classes' heads (CenterPoint's per-group heads) would keep both.

## Caveats

- One training seed per stride. In the budget experiment, two seeds differed by ≤ 1.3 mAP
  and ≤ 2.5 pedestrian AP, an order of magnitude below these differences. The paired
  interval covers val-scene sampling, not seed noise.
- Stride 2 costs 31% of training throughput (80 → 55 samples/s); inference cost wasn't
  measured.

## Scorecard

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 16 | pedestrian AP 0.539 → 0.58–0.65; < 1 m neighbour recall ≥ 0.50 | 0.709; 0.66 | right direction, too pessimistic: +17 AP, beyond the range |
| 17 | cars ±2; cones +3–6; mAP +1–3; maybe duplicates | car −0.4; cone +7.3; mAP +3.4; precision up | right on cars, slightly pessimistic on cones and mAP; no duplicates. Missed: construction vehicle −3.2 |
| 18 | 55–70 samples/s, 2.3–2.8 h | 55 samples/s, 2 h 42 min | right, at the slow end |
