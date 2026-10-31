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
