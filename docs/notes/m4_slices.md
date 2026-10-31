# Evaluation slices: sizes and the decision (written 2026-10-30, before any trainval model)

M4 step 4 says: count each slice in train and val, and fix the cut-off for keeping a slice
before seeing any result. Counted on full trainval from `mart.fct_keyframe_features` and
`intermediate.int_keyframe_boxes` (boxes with ≥ 1 lidar or radar point, as scored).

| | train | val |
|---|---|---|
| scenes / keyframes | 700 / 28,130 | 150 / 6,019 |
| night scenes | 84 | 15 |
| rain scenes | 137 | 27 |
| pedestrian-dense keyframes (≥ 10 pedestrians within 20 m) | 1,210 in 81 scenes | 278 in 20 scenes |
| pedestrian boxes | 161,928 | 30,238 |
| pedestrian boxes at night | 15,663 | **111** |
| pedestrian boxes in rain | 17,036 | 1,480 |
| bicycle / motorcycle / construction vehicle boxes | 8,185 / 8,846 / 11,050 | 2,071 / 2,227 / 2,387 |
| construction vehicles at night | 72 | 0 |

## What this changes

- **"Night pedestrian AP" can't be the headline.** The plan's quotable assumed it. Val has
  111 scored night pedestrians, so a scene-bootstrap interval over 15 night scenes would be
  far too wide to show a difference between selection strategies. Train has 141× as many,
  which is why it looked plausible from the mining side. Night pedestrians stay in the
  failure gallery, not in the experiment's claims.
- **Slices the experiment reports:** rain (27 val scenes, 1,480 pedestrians, and the
  description flag is the mining query), night as a whole (all classes, 15 scenes),
  pedestrian-dense keyframes (20 scenes), and the rare classes bicycle, motorcycle and
  construction vehicle (each > 2,000 val boxes, and the classes a pillar model is worst at).
- **Cut-off, fixed now:** a slice is reported with a claim only if the baseline model's
  95% scene-bootstrap interval for its AP is narrower than ±10 AP points. Wider slices are
  reported with their intervals and no claim. This is measured on the 700-scene baseline,
  which isn't one of the strategies being compared.
- **Rain is the natural first target for mining:** 164 rain scenes in trainval (27 in val),
  a flag M4's CLIP search can be scored against, and enough val boxes to measure.

## After the baseline (2026-10-31): slice mAP must skip absent classes

The devkit's mAP gives a class with no ground truth an AP of 0. Over the whole val set every
class is present, but val's night scenes have no construction vehicles, buses or trailers,
so the baseline's night mAP read **0.231** — against 0.384 overall — partly because three
of ten classes scored 0 by definition. Averaging only the classes present in the slice
("mAP_present", 7 classes at night) gives **0.330 [0.245, 0.415]**. A third of the apparent
night gap was this artifact. Scene slices are reported with mAP_present from now on; the
per-class slices were never affected.

Baseline, 95% scene-bootstrap intervals (1,000 replicates), and the cut-off (±10 AP):

| slice | val scenes | AP | half-width | claim allowed |
|---|---|---|---|---|
| all (mAP) | 150 | 0.384 [0.363, 0.409] | 2.3 | yes |
| night (mAP over 7 classes present) | 15 | 0.330 [0.245, 0.415] | 8.5 | yes |
| rain (mAP, all 10 present) | 27 | 0.413 [0.341, 0.456] | 5.8 | yes |
| pedestrian-dense keyframes (pedestrian AP) | 20 | 0.430 [0.366, 0.510] | 7.2 | yes |
| pedestrian, all | 150 | 0.539 [0.498, 0.586] | 4.4 | yes |
| pedestrian, rain | 27 | 0.536 [0.413, 0.634] | 11.1 | **no** |
| bicycle | 150 | 0.073 [0.030, 0.127] | 4.9 | yes |
| motorcycle | 150 | 0.331 [0.238, 0.430] | 9.6 | yes (barely) |
| construction vehicle | 150 | 0.083 [0.040, 0.136] | 4.8 | yes |
| car | 150 | 0.796 [0.779, 0.810] | 1.6 | yes |
