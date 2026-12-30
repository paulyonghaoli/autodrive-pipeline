# M5: the baseline and the data-engine experiment (nuScenes trainval)

2026-10-31. The pillar detector (`detect/`, CenterPoint-style, plain PyTorch) scored with
our nuScenes metric (`detect.metric`, agrees with the devkit to 1e-6 on nuScenes-mini with synthetic predictions) on all 150 val scenes
(6,019 keyframes). Intervals are 95% scene-bootstrap (1,000 replicates): val **scenes** are
resampled, because keyframes within a scene are correlated. Predictions were written down
before each run: [m5_predictions.md](../notes/m5_predictions.md).

## The ceiling: all 700 train scenes

20 epochs (140,640 steps, batch 4), 1 h 57 min on the RTX 5090 Laptop at 80 samples/s with
1% data wait: loading 10 lidar sweeps per sample from disk never starved the GPU.

| | AP [95% CI] |
|---|---|
| **mAP / NDS** | **0.384** [0.363, 0.409] / **0.514** |
| car | 0.796 [0.779, 0.810] |
| pedestrian | 0.539 [0.498, 0.586] |
| motorcycle | 0.331 [0.238, 0.430] |
| bicycle | 0.073 [0.030, 0.127] |
| construction vehicle | 0.083 [0.040, 0.136] |
| night scenes (mAP over the 7 classes present) | 0.330 [0.245, 0.415] |
| rain scenes (mAP, all 10 present) | 0.413 [0.341, 0.456] |

For scale: the published CenterPoint-pillar model, with copy-paste augmentation on the same
20-epoch schedule, reaches about 0.50 mAP / 0.60 NDS on val, and the 2019 PointPillars baseline
about 0.29 / 0.45 (re-trained PointPillars in later papers reaches ~0.52 / 0.61). This model has
no copy-paste augmentation, and it shows on the rare classes.

**Where pedestrians lose:** AP at the 0.5 / 1 / 2 / 4 m match thresholds is 0.509 / 0.524 /
0.544 / 0.580 for pedestrians and 0.680 / 0.799 / 0.841 / 0.862 for cars. The 0.8 m output
cell doesn't hurt pedestrian localization: their AP is low even at 4 m, so they're missed
or scored low rather than misplaced (prediction 7 was wrong).

## The experiment: 150 labeled scenes, three ways to choose them

Labels are treated as the expensive resource: a budget of 150 of the 700 train scenes.

- **Round 0:** 75 random scenes. Trained (12,000 steps, seeds 0 and 1) and sliced. Its
  weakest slices were the rare classes: bicycle 0.000, construction vehicle 0.001,
  motorcycle 0.034. Night and rain sat at its overall level, so they weren't the target.
- **Round 1:** the other 75 scenes chosen three ways from the 625-scene pool:
  - **random**;
  - **mined:** M4's CLIP search over the pool's camera images, with three text queries
    written before selection ("a cyclist riding a bicycle on the road", "a construction
    site with an excavator or a construction vehicle", "a person riding a motorcycle or
    scooter in traffic"), 25 scenes each, round-robin. Pool labels were never read.
  - **uncertain:** scenes where the round-0 model is least sure, by the mean binary
    entropy of its top 50 detections per keyframe.
- Each 150-scene set trained from scratch, 12,000 steps (the same compute for all), seeds
  0 and 1, scored on all of val. Selection lives in `detect/select.py`, the scene lists in
  `detect_runs/<run>/config.json`.

### What each strategy actually bought

Labeled boxes (with ≥ 1 lidar or radar point) in each training set. All three 150-scene sets
have ~6,015 keyframes.

| set | bicycle | motorcycle | construction vehicle | traffic cone | pedestrian | night scenes | rain scenes |
|---|---|---|---|---|---|---|---|
| round 0 (75 scenes) | 896 | 996 | 1,725 | 6,074 | 16,590 | 6 | 17 |
| + random 75 | 1,685 | 1,974 | 2,524 | 10,121 | 33,326 | 16 | 29 |
| + mined 75 | 2,085 (+24%) | 3,012 (+53%) | 3,968 (+57%) | 15,505 (+53%) | 33,826 | 9 | 23 |
| + uncertain 75 | 1,561 (−7%) | 2,339 (+18%) | 3,528 (+40%) | 28,689 (+183%) | 36,686 (+10%) | 7 | 31 |

(Percentages vs random.) Mining found what it was asked for, from images alone. The
uncertainty picker went somewhere nobody asked: scenes full of traffic cones, small objects
the round-0 model scored near 0.5, which is exactly where binary entropy peaks.

### Results

| run | mAP | NDS | motorcycle | bicycle | construction vehicle | traffic cone | car |
|---|---|---|---|---|---|---|---|
| round 0, 75 scenes (s0 / s1) | 0.171 / 0.167 | 0.266 / 0.265 | 0.034 / 0.020 | 0.000 / 0.000 | 0.001 / 0.001 | 0.149 / 0.179 | 0.644 / 0.645 |
| random 150 | 0.220 / 0.207 | 0.316 / 0.289 | 0.087 / 0.077 | 0.004 / 0.002 | 0.002 / 0.002 | 0.206 / 0.203 | 0.708 / 0.702 |
| mined 150 | 0.220 / 0.214 | 0.310 / 0.295 | 0.120 / 0.107 | 0.001 / 0.001 | 0.009 / 0.014 | 0.250 / 0.235 | 0.691 / 0.695 |
| uncertain 150 | 0.233 / 0.223 | 0.313 / 0.308 | 0.072 / 0.073 | 0.000 / 0.000 | 0.012 / 0.010 | 0.318 / 0.329 | 0.715 / 0.715 |
| all 700 (ceiling) | 0.384 | 0.514 | 0.331 | 0.073 | 0.083 | — | 0.796 |

Each run's per-slice intervals: [m5_budget_slices.md](m5_budget_slices.md). They're wide (motorcycle
±7 AP for every run), and they overlap everywhere, which is what the pre-registered rule
asked about. But two runs scored on the same val scenes share most of that width (a hard
scene is hard for both), so overlap isn't a test of the difference. The **paired**
bootstrap (`detect.paired`, added after seeing the results) resamples scenes once per
replicate and scores every run on that replicate. The strategy's AP is averaged over its
two seeds:

| AP difference, 2-seed mean [95% paired CI] | mined − random | uncertain − random | mined − uncertain |
|---|---|---|---|
| mAP | +0.003 [−0.006, +0.012] | **+0.014 [+0.005, +0.023]** | −0.011 [−0.021, +0.001] |
| motorcycle | **+0.032 [+0.007, +0.060]** | −0.009 [−0.062, +0.052] | +0.041 [−0.004, +0.093] |
| bicycle | −0.002 [−0.014, +0.000] | −0.003 [−0.020, +0.000] | +0.001 [+0.000, +0.006] |
| construction vehicle | +0.009 [+0.000, +0.031] | +0.008 [+0.000, +0.028] | +0.001 [−0.010, +0.014] |
| traffic cone | **+0.038 [+0.011, +0.063]** | **+0.119 [+0.070, +0.156]** | −0.081 [−0.120, −0.038] |
| pedestrian | −0.008 [−0.015, −0.001] | −0.022 [−0.032, −0.011] | +0.013 [+0.002, +0.025] |
| car | −0.012 [−0.017, −0.006] | +0.010 [+0.006, +0.014] | −0.022 [−0.029, −0.015] |

(1,000 replicates; `python -m detect.paired`.)

Seed spread is small next to these differences: mined beats random on motorcycle in both
seeds (0.120 vs 0.087, 0.107 vs 0.077), and uncertain beats everything on cones in both.
The paired interval covers val-scene sampling, not training noise beyond two seeds.

Under [Holm correction over all 21 cells](m5_budget_multiplicity.md), the uncertain − random
mAP gain survives and the mined − random motorcycle gain does not.

## What it means

- **Mining did what it was aimed at, on one of its three targets.** Motorcycle AP rose
  3.2 points over random (0.114 vs 0.082, +38% relative) with a paired interval
  clear of zero, and in both seeds, at no overall cost (+0.3 mAP). Construction vehicles
  and bicycles stayed near zero for every strategy: 2,000–4,000 labeled boxes of a class
  this hard isn't enough for this model in 8 epochs, whoever picks the scenes. The ceiling
  model, with 4.7× the labels, only reaches 0.07–0.08 on them.
- **The uncertainty picker won overall, by finding a weakness nobody named.** It bought
  2.8× random's traffic cones and turned them into +11.9 cone AP and the best mAP (+1.4
  points over random). That is prediction 11's second half ("wins on rare classes nobody
  wrote a query for"), though cones aren't rare: they were under-learned.
- **Every strategy pays somewhere.** Mining's scenes cost 1.2 points of car AP and 0.8 of
  pedestrian; uncertainty's cost 2.2 points of pedestrian AP. At a fixed budget, choosing
  scenes for one class takes them from another.
- **The two strategies are complementary.** Mined vs uncertain splits by class
  (motorcycle +4.1 for mined, cones +8.1 for uncertain) rather than ranking. A real data
  engine would use both: queries for the failures you know about, model uncertainty to
  surface the ones you don't.
- **Against the pre-registered prediction, it failed.** Mined didn't beat random on all
  three target classes, the separate intervals overlap everywhere, and uncertain wasn't
  "between the two". Overall mAP did stay within ±2 points of random for every strategy.

## Caveats

- Two seeds per strategy. The paired intervals treat the two-seed average as fixed; a third
  seed would show whether training noise is as small as the two make it look.
- The paired analysis was chosen after the results. The pre-registered rule (separate
  intervals not overlapping) is reported as failed; the paired numbers are an additional
  reading, labeled as such.
- 12,000 steps of batch 4 on 150 scenes is about 8 epochs (the ceiling had 20 over 700
  scenes); the 75-scene round 0 saw each scene twice as often. Rare classes at this budget sit near AP 0, where small absolute gains (construction
  vehicle +0.009) are real but not useful.
- One round. A real data engine would mine again from round 1's failures.

## Reproduce

```bash
cd <dir with .env -> .env.trainval>   # see docs/SETUP.md 6b
uv run python -m detect.select seed --n 75 --seed 0 > seed.txt
uv run python -m detect.select random --exclude seed.txt --n 75 > add.txt     # or mined --query ..., uncertain --model tv-r0-seed75-s0
cat seed.txt add.txt > random150.txt
uv run python -m detect.train --train @random150.txt --val val --steps 12000 --seed 0 --name tv-r1-random150-s0
uv run python -m detect.report tv-r1-random150-s0 ... --n 1000
uv run python -m detect.paired --a tv-r1-mined150-s0,tv-r1-mined150-s1 --b tv-r1-random150-s0,tv-r1-random150-s1
```
