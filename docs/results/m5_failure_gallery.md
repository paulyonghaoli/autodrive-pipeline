# M5 step 5: what the 700-scene baseline misses

Generated tables and images: [gallery/README.md](gallery/README.md)
(`python -m detect.gallery tv-baseline-700`, 2026-10-31). Val, 121,873 boxes as evaluated;
predictions with score ≥ 0.3 matched at 2 m: recall 0.70, precision 0.70. The predictions
were written down first ([m5_predictions.md](../notes/m5_predictions.md), 13–15).

## Findings

1. **Pedestrians are lost in groups, not at range.** Pedestrian recall barely changes with
   distance (0.56–0.62 from 0 to 40 m) or point count (0.54–0.66). It changes with
   **distance to the nearest other pedestrian**: 0.37 within 1 m, 0.58 at 1–2 m, 0.78
   beyond 2 m (0.83 within 20 m of the ego). A third of val pedestrians stand within 1 m of
   another. The mechanism is the 0.8 m output cell: 4.5% of pedestrians share a cell with
   another (one heatmap cell, one regression target, so one of the two can't exist) and
   39% sit in a neighbouring cell, where the 3 × 3 max-pool at decode keeps only the
   stronger peak. Recall for those: 0.30 and 0.40, against 0.77 for the rest. At 0.4 m
   cells, 0.3% share and 11% neighbour. The worst crowd scene (scene-0269, recall 0.18) is
   a row of people sitting at restaurant tables. This explains why pedestrian AP (0.539)
   landed under the predicted range, and why pedestrian recall is *lowest* closest to the
   car: crowds are close.
2. **Everything else is range and points.** Car recall falls from 0.97 (0–10 m) to 0.67
   (40–50 m) and is 0.64 for boxes with ≤ 5 points versus 0.97 above 20. Motorcycles fall
   from 0.69 to 0.28 with range, construction vehicles from 0.58 (> 100 points) to 0.08
   (≤ 5). The worst far-range scenes are parked cars seen through a fence from a stationary
   ego vehicle: few points, nothing to fix with selection.
3. **Night isn't the problem.** Night pedestrians: 86 boxes as evaluated, recall 0.72
   against 0.60 by day; per distance bin there are too few night boxes to compare. Night
   cars 0.88 vs 0.84. Lidar doesn't need light.
4. **Rare classes:** bicycles have the lowest recall at every distance (0.17–0.27); three
   val scenes have rare-class recall 0, mostly parked bicycles and motorcycles next to cars.

## What a data engine does with this

The gallery points at a model change first, not more data: the crowd failure is a
resolution limit that no amount of mined crowd scenes can fix at 0.8 m cells. The next run
halves the output cell (`detect.train --stride 2`), with its predictions written down
before it starts. Data-side follow-ups: copy-paste augmentation for bicycles and
construction vehicles, and a mining query for "people sitting at tables" if crowds stay
weak after the resolution fix.

## Scorecard

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 13 | range and point count explain most misses | true for cars, motorcycles, construction vehicles, bicycles; **not for pedestrians** | mostly right; pedestrians are the exception and the story |
| 14 | pedestrians within 1 m of another are missed more often | 0.37 vs 0.78 recall | right, and much bigger than expected: it's the main pedestrian failure |
| 15 | night pedestrian misses look like day misses | night recall 0.72 vs day 0.60 (86 boxes) | right in direction; too few boxes for more |
