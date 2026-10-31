# M4: scenario search on full nuScenes trainval

204,894 keyframe camera images (34,149 keyframes × 6 cameras, 850 scenes) embedded with CLIP
ViT-B/32 (`mining.embed`: nvJPEG decode on the GPU, each 1600 × 900 frame as two 224 crops
averaged) in 9 min 43 s (351 images/s, sharing the GPU with a training run). Stored in Lance,
`$DATA_OUT/mining/trainval/clip.lance`. Searched with `mining.search`, 2026-10-31.

A keyframe's CLIP score is the max over its 6 cameras. Weak ground truth: night / rain from
the scene descriptions (`mart.dim_scene`), counts from the annotated boxes
(`mart.fct_keyframe_features`). Precision@k with Wilson 95% intervals; "distinct scenes" is
how many scenes the top k come from (neighbouring keyframes of one scene are near-duplicates).

| query | method | k | precision@k [95% CI] | distinct scenes | base rate |
|---|---|---|---|---|---|
| night | clip | 20 | 1.00 [0.84, 1.00] | 10 | 0.117 |
| night | clip | 100 | 1.00 [0.96, 1.00] | 22 | 0.117 |
| rain | clip | 20 | 0.90 [0.70, 0.97] | 13 | 0.194 |
| rain | clip | 100 | 0.98 [0.93, 0.99] | 37 | 0.194 |
| pedestrians crossing at night | clip | 20 | 0.90 [0.70, 0.97] | 8 | 0.022 |
| pedestrians crossing at night | clip | 100 | 0.84 [0.76, 0.90] | 21 | 0.022 |
| pedestrians crossing at night | structured | 20 | 0.25 [0.11, 0.47] | 4 | 0.022 |
| pedestrians crossing at night | structured | 100 | 0.16 [0.10, 0.24] | 17 | 0.022 |
| pedestrians crossing at night | hybrid | 20 | 1.00 [0.84, 1.00] | 8 | 0.022 |
| pedestrians crossing at night | hybrid | 100 | 0.99 [0.95, 1.00] | 16 | 0.022 |
| pedestrians in the rain | clip | 20 | 0.65 [0.43, 0.82] | 10 | 0.018 |
| pedestrians in the rain | clip | 100 | 0.53 [0.43, 0.62] | 37 | 0.018 |
| pedestrians in the rain | structured | 20 | 0.00 [0.00, 0.16] | 4 | 0.018 |
| pedestrians in the rain | structured | 100 | 0.00 [0.00, 0.04] | 17 | 0.018 |
| pedestrians in the rain | hybrid | 20 | 0.95 [0.76, 0.99] | 7 | 0.018 |
| pedestrians in the rain | hybrid | 100 | 0.82 [0.73, 0.88] | 27 | 0.018 |
| cyclist next to the car | clip | 20 | 0.80 [0.58, 0.92] | 12 | 0.248 |
| cyclist next to the car | clip | 100 | 0.71 [0.61, 0.79] | 58 | 0.248 |
| cyclist next to the car | structured | 20 | 0.95 [0.76, 0.99] | 2 | 0.248 |
| cyclist next to the car | structured | 100 | 0.86 [0.78, 0.91] | 16 | 0.248 |
| cyclist next to the car | hybrid | 20 | 1.00 [0.84, 1.00] | 11 | 0.248 |
| cyclist next to the car | hybrid | 100 | 0.96 [0.90, 0.98] | 56 | 0.248 |

## Reading it
- **Hybrid wins every compound query.** "Pedestrians crossing at night" (2.2% of keyframes):
  hybrid precision@20 = 1.00 [0.84, 1.00] and @100 = 0.99, vs CLIP alone 0.90 / 0.84 and the
  structured filter alone 0.25 / 0.16. "Pedestrians in the rain" (1.8%): hybrid 0.95 / 0.82,
  CLIP 0.65 / 0.53, structured 0.00 (annotations know about pedestrians, not weather).
- **Each half covers the other's blind spot.** Annotations count objects exactly but know
  nothing about light or weather; CLIP sees night and rain (precision@100 of 1.00 and 0.98
  alone) but can't count. The filter makes the candidates right; CLIP orders them.
- **Precision isn't diversity.** The structured filter's top 20 cyclists come from 2 scenes;
  hybrid's from 11. For a training set, 20 near-identical frames from one scene are worth
  far less than 20 from 11 scenes.
- **Caveats.** The labels are weak: they judge the whole scene, so a hit means the
  keyframe's scene is described as night or rain, not that this frame shows it. The
  "cyclist next to the car" label is a proxy (a cyclist within 40 m and some object within
  10 m). Queries were written once and not tuned against these labels. In M5's experiment,
  mining uses CLIP alone: the pool's boxes count as unlabeled there.

Quotable: "Hybrid structured + CLIP search hit precision@20 = 1.00 [0.84, 1.00] (precision@100
= 0.99) on 'pedestrians crossing at night' over 205k camera frames from 850 scenes, vs 0.90
for CLIP alone and 0.25 for the annotation filter alone; the base rate is 2.2%."
