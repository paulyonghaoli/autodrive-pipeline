# M5: split heads (0.4 m cells for small classes, 0.8 m for vehicles)

2026-10-31. [Stride 2](m5_stride2.md) fixed the crowded-pedestrian failure but cost
construction vehicles 3.2 AP and far cars some recall. The hypothesis: large objects do
better on 0.8 m cells. So the shared backbone stages now feed two necks and two heads
(`detect.train --stride split`): stride 2 for barrier, motorcycle, bicycle, pedestrian and
traffic cone; stride 4 for car, truck, construction vehicle, bus and trailer. Decoded boxes
from both are merged and cut to the metric's 500 per keyframe. Same 700 scenes, 20 epochs,
seed, schedule and augmentation. Predictions were written before the run
([m5_predictions.md](../notes/m5_predictions.md), 19–21).

Training: about 3 h at 44–52 samples/s (stride 2: 55, stride 4: 80), data wait 1%.

## Results (nuScenes val, 150 scenes)

| | stride 4 | stride 2 | **split** | split − stride 2 [95% paired CI] | split − stride 4 |
|---|---|---|---|---|---|
| **mAP** | 0.384 | 0.418 | **0.431** | **+0.013 [+0.005, +0.021]** | +0.047 [+0.038, +0.055] |
| **NDS** | 0.514 | 0.532 | **0.542** | | |
| pedestrian | 0.539 | 0.709 | **0.719** | +0.010 [+0.003, +0.019] | +0.180 [+0.153, +0.205] |
| motorcycle | 0.331 | 0.345 | **0.413** | **+0.068 [+0.028, +0.100]** | +0.082 [+0.033, +0.119] |
| bicycle | 0.073 | 0.105 | **0.135** | +0.029 [−0.020, +0.072] | +0.061 [+0.030, +0.092] |
| barrier | 0.487 | 0.539 | **0.563** | | |
| traffic cone | 0.437 | 0.510 | 0.492 | −0.018 [−0.036, +0.000] | +0.055 [+0.019, +0.086] |
| car | 0.796 | 0.792 | **0.803** | +0.011 [+0.006, +0.016] | +0.007 [+0.003, +0.012] |
| truck / bus / trailer | 0.394 / 0.446 / 0.253 | 0.414 / 0.471 / 0.243 | 0.417 / 0.470 / 0.235 | | |
| construction vehicle | 0.083 | 0.051 | 0.061 | +0.010 [−0.007, +0.028] | −0.022 [−0.045, +0.004] |
| pedestrian-dense keyframes | 0.430 | 0.681 | 0.697 [0.626, 0.756] | | |

Paired scene bootstrap (`detect.paired`, 1,000 replicates). Per-slice intervals:
`python -m detect.report tv-baseline-700 tv-baseline-700-s2 tv-baseline-700-split`.

## What the gallery says

Recall at score ≥ 0.3, matching at 2 m ([split gallery](gallery-split/README.md); the
[stride 4](gallery/README.md) and [stride 2](gallery-stride2/README.md) ones for comparison):

| recall | stride 4 | stride 2 | split |
|---|---|---|---|
| pedestrians within 1 m of another | 0.37 | 0.66 | 0.67 |
| car, 40–50 m | 0.67 | 0.62 | **0.67** |
| car, 30–40 m | 0.78 | 0.76 | **0.79** |
| motorcycle, 30–40 m | 0.28 | 0.18 | 0.24 |
| construction vehicle, 40–50 m | 0.18 | 0.06 | **0.06** |
| construction vehicle, 30–40 m | 0.22 | 0.14 | 0.18 |
| all classes: recall / precision | 0.70 / 0.70 | 0.73 / 0.72 | 0.75 / 0.71 |

## What it means

- **Best of both, mostly.** The small classes kept stride 2's gains (pedestrian 0.719,
  crowded recall 0.67) and cars got back their far-range recall on the 0.8 m head (0.67 at
  40–50 m, the stride-4 value). mAP 0.431 and NDS 0.542 are the best so far, +1.3 mAP over
  stride 2 with a paired interval clear of zero.
- **The construction-vehicle hypothesis wasn't supported.** On a 0.8 m head again, they
  stayed near stride 2 (0.061 vs 0.051, stride 4 0.083), and far construction-vehicle
  recall stayed at stride 2's 0.06. So the 0.4 m cells weren't what cost them, or not
  alone. Candidates, untested: the shared stages now also train for a stride-2 neck; or
  noise on a class with ~1,500 val boxes, an AP near 0.05–0.08 and an interval of ±5 AP.
  Neither paired interval (vs stride 2 or stride 4) excludes zero.
- **The surprise was motorcycles:** +6.8 AP over stride 2 (paired interval clear of zero),
  which nobody predicted. A plausible reading, not tested: motorcycles now share a heatmap
  branch with pedestrians and bicycles instead of competing with cars and trucks for one
  shared 64-channel head. One seed; the budget experiment's two seeds differed by ~1 AP on
  motorcycle, so this is unlikely to be seed noise alone, but a second seed would settle it.

## Caveats

- One training seed per layout. The paired intervals cover val-scene sampling, not
  training noise.
- Two necks and heads cost throughput: 44–52 samples/s vs 55 for stride 2, about 3 h for
  20 epochs. Inference cost wasn't measured.

## Scorecard

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 19 | small classes keep stride 2's gains: pedestrian 0.69–0.72, cone / barrier / bicycle within ±3 of stride 2 | pedestrian 0.719; cone −1.8, barrier +2.4, bicycle +3.0 | right (bicycle at the edge) |
| 20 | construction vehicle ≥ 0.075; car ±1; truck and bus −1 to −3 vs stride 2. Wrong if construction vehicle ≤ 0.06 | construction vehicle 0.061; car +1.1 vs stride 2; truck +0.3, bus −0.1 | wrong: construction vehicles didn't come back (0.061 sits just above the "hypothesis wrong" line), and truck and bus kept their stride-2 values. Far cars did recover |
| 21 | mAP 0.413–0.428; 45–52 samples/s, 2.9–3.3 h | mAP 0.431; 44–52 samples/s, ~3 h | throughput and time right; mAP above the range (pessimistic), driven by motorcycle (+6.8), which wasn't predicted |
