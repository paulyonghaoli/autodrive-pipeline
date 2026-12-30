# M9: 3D multi-object tracking on the pillar detector

2026-11-21. Two trackers on the split-head detector's val detections
([m5_split_heads.md](m5_split_heads.md): mAP 0.431, NDS 0.542), scored with the official
nuScenes tracking evaluation (nuscenes-devkit 1.2.0 `TrackingEval`, config
`tracking_nips_2019`), with scene-bootstrap intervals. Predictions were written and
committed before any tracker ran on val ([tracker_predictions.md](../notes/tracker_predictions.md)).
No retraining: the detections are the saved predictions of the existing checkpoint.

## Headline

| nuScenes val, 150 scenes | **greedy** (CenterPoint) | **kalman** (AB3DMOT-style) | kalman − greedy [95% paired CI] |
|---|---|---|---|
| **AMOTA** ↑ | **0.488 [0.463, 0.505]** | 0.469 [0.445, 0.485] | −0.019 [−0.025, −0.012] |
| AMOTP (m) ↓ | **0.817** [0.798, 0.837] | 0.951 [0.935, 0.969] | +0.134 [+0.113, +0.156] |
| MOTA ↑ | 0.407 [0.380, 0.443] | 0.396 [0.370, 0.435] | −0.011 [−0.022, +0.001] |
| recall | 0.539 | 0.506 | |
| IDS ↓ | **606** [487, 847] | 908 [770, 1121] | +302 [+124, +436] |
| FRAG ↓ | 502 [413, 666] | 602 [516, 713] | +100 [−12, +172] |
| FP / FN | 12,131 / 30,971 | 11,984 / 33,568 | |
| tracker time per keyframe (1 CPU core, Python) | 1.8 ms | 2.0 ms | |

- **CenterPoint's greedy tracker wins**, by 1.9 AMOTA with a paired interval clear of zero,
  and with a third fewer identity switches. A Kalman filter adds nothing when the detector already
  predicts each object's velocity; the CenterPoint paper makes the same argument.
- **Why the Kalman tracker loses, measured** (ablations below): AB3DMOT's min_hits 3 hides
  every track's first two keyframes, which costs pedestrians 4 AMOTA. The Hungarian
  assignment ignores detection scores, so a car's track can jump to a slightly closer
  low-score detection, which costs cars 3.7 AMOTA and 212 identity switches. And
  AB3DMOT as published, starting each track at zero velocity, can't follow anything fast at
  2 Hz (cars −8.6 AMOTA).
- **The detector's crowd problem shows up in tracking.** A pedestrian with another person
  within 1 m is in an identity switch 2.5× [2.0, 3.4] as often as one with nobody within
  2 m, and missed 30% of the time against 23%.
- **Lost tracks are occlusion, measured.** 88% of the car boxes missed inside a track's span
  have ≤ 5 lidar points or no annotation with points, against 27% of the matched ones
  (pedestrians: 70% vs 49%). Most pedestrian switches (198 of 314) are a lost track re-born
  under a new id, not two people swapping ids.

Intervals are 95% percentile intervals from resampling val scenes with replacement (1,000
replicates), paired where two trackers are compared: both are rescored on the same resampled
scenes. How that's done from the devkit, and what it doesn't cover, is under
[Method](#method).

## Per class

AMOTA (95% scene-bootstrap interval), ordered by the detector's AP on the class:

| class | detection AP | val boxes | greedy | kalman | kalman − greedy |
|---|---|---|---|---|---|
| car | 0.803 | 53,043 | **0.771** [0.764, 0.779] | 0.726 [0.719, 0.733] | −0.046 [−0.049, −0.042] |
| pedestrian | 0.719 | 23,500 | **0.728** [0.699, 0.746] | 0.686 [0.663, 0.701] | −0.042 [−0.046, −0.036] |
| bus | 0.470 | 2,062 | 0.551 [0.523, 0.575] | 0.552 [0.522, 0.577] | +0.001 [−0.013, +0.013] |
| truck | 0.417 | 9,260 | **0.492** [0.427, 0.545] | 0.465 [0.398, 0.516] | −0.028 [−0.037, −0.018] |
| motorcycle | 0.413 | 1,855 | 0.420 [0.370, 0.464] | 0.405 [0.358, 0.443] | −0.015 [−0.047, +0.024] |
| trailer | 0.235 | 2,331 | 0.285 [0.159, 0.361] | 0.306 [0.183, 0.382] | +0.022 [−0.001, +0.048] |
| bicycle | 0.135 | 1,824 | **0.166** [0.135, 0.199] | 0.142 [0.108, 0.169] | −0.024 [−0.041, −0.010] |

"val boxes" are the ground-truth boxes inside the class's evaluation range with at least one
point (the detection count; the tracking evaluation interpolates through the gaps). AMOTA
ranks the classes in exactly the detector's AP order: tracking can't recover recall the
detector doesn't have.

Other metrics, greedy / kalman (each at the class's best-MOTA threshold, as the devkit reports
them):

| class | AMOTP (m) | MOTA | recall | IDS | FRAG |
|---|---|---|---|---|---|
| car | 0.413 / 0.553 | 0.620 / 0.585 | 0.736 / 0.724 | 209 / 559 | 201 / 315 |
| pedestrian | 0.560 / 0.687 | 0.622 / 0.598 | 0.747 / 0.698 | 314 / 274 | 217 / 203 |
| bus | 0.795 / 0.923 | 0.473 / 0.460 | 0.535 / 0.518 | 11 / 14 | 16 / 14 |
| truck | 0.652 / 0.738 | 0.373 / 0.361 | 0.552 / 0.512 | 29 / 43 | 32 / 35 |
| motorcycle | 0.956 / 1.129 | 0.336 / 0.350 | 0.551 / 0.512 | 19 / 8 | 17 / 21 |
| trailer | 1.154 / 1.196 | 0.249 / 0.261 | 0.431 / 0.368 | 21 / 9 | 17 / 12 |
| bicycle | 1.191 / 1.433 | 0.177 / 0.157 | 0.225 / 0.208 | 3 / 1 | 2 / 2 |

Every run's full tables (all six trackers, each metric with intervals) are reproduced by
`make track-report` into `$DATA_OUT/track_runs/bootstrap-all.json`.

## The trackers

Both work in the global frame on the boxes the detection metric scores (the detector's
ego-frame boxes moved by `detect.train.to_global`), keyframe by keyframe (2 Hz), over every
detection above the detector's 0.05 cut: CenterPoint's tracker applies no score threshold
either, and AMOTA sweeps its own 40 thresholds over the track scores. Neither was tuned on
val; each ran once with constants fixed in the predictions file.

- **greedy** ([track/greedy.py](../../track/greedy.py)): Yin, Zhou and Krähenbühl,
  *Center-based 3D Object Detection and Tracking*, CVPR 2021
  ([arXiv:2006.11275](https://arxiv.org/abs/2006.11275)). Constants from the authors' code
  (`tools/nusc_tracking/pub_tracker.py`, `pub_test.py`): each detection is projected back by
  its own predicted velocity (c − v·Δt) and compared with each track's last centre; greedy
  assignment in descending detection score, within per-class limits (car 4 m, truck 4, bus
  5.5, trailer 3, pedestrian 1, motorcycle 13, bicycle 3); every unmatched detection starts
  a track; an unmatched track coasts at its velocity for up to 3 keyframes, not output.
- **kalman** ([track/kalman.py](../../track/kalman.py)): after Weng, Wang, Held and Kitani,
  *3D Multi-Object Tracking: A Baseline and New Evaluation Metrics*, IROS 2020
  ([arXiv:1907.03961](https://arxiv.org/abs/1907.03961)), AB3DMOT: a constant-velocity
  Kalman filter per track, predict → Hungarian assignment → update, output a track once it
  has 3 hits (or in a scene's first 3 keyframes) and only when matched, delete after 2
  missed keyframes. Changed for nuScenes: a bird's-eye state [x, y, vx, vy] with time in
  seconds; centre-distance cost gated by the same per-class limits instead of 3D IoU (at
  2 Hz a walking pedestrian moves about its own width between keyframes); tracks start at
  the detector's velocity and the update measures it. Noise from the detector's mean errors
  (σ 0.4 m position, 0.5 m/s velocity, 2 m/s² acceleration), not tuned.

## Ablations: why the Kalman tracker loses

Two single-change ablations were fixed in the predictions; two more were added **after**
seeing kalman lose, to test a hypothesis each, and a third combining the two fixes they
pointed to. Those three are labelled post-hoc. All paired against the run they change.

| run | the one change | AMOTA | vs | Δ AMOTA overall | Δ car | Δ pedestrian | Δ IDS |
|---|---|---|---|---|---|---|---|
| kalman-pos (pre-declared) | AB3DMOT as published: position-only measurement, zero-velocity start | 0.445 | kalman | −0.024 [−0.029, −0.019] | −0.086 [−0.090, −0.083] | −0.004 [−0.007, −0.003] | +576 [+281, +721] |
| kalman-mh1 (pre-declared) | min_hits 1 | 0.474 | kalman | +0.005 | −0.002 | **+0.039** | +133 |
| kalman-greedy (post-hoc) | greedy assignment in descending score instead of Hungarian | 0.479 | kalman | **+0.011 [+0.007, +0.015]** | **+0.037 [+0.035, +0.040]** | −0.003 [−0.004, −0.002] | −186 [−362, −83] |
| kalman-detbox (post-hoc) | output the matched detection's box, not the filtered state | 0.467 | kalman | −0.002 [−0.005, +0.002] | −0.018 [−0.019, −0.016] | +0.000 | +147 [+49, +362] |
| kalman-greedy-mh1 (post-hoc) | both fixes: greedy assignment and min_hits 1 | **0.489** | kalman | +0.020 [+0.013, +0.025] | +0.042 [+0.039, +0.045] | +0.039 [+0.033, +0.043] | −72 [−296, +13] |

(kalman-mh1's Δ vs kalman are differences of the point estimates; against greedy it is
−0.014 [−0.020, −0.008] overall, −0.002 [−0.004, −0.000] on pedestrians.)

Every variant against greedy, on the same resampled scenes (`track.bootstrap --paired <run>,greedy`):

| tracker | AMOTA | Δ AMOTA vs greedy | Δ car | Δ pedestrian | Δ IDS |
|---|---|---|---|---|---|
| kalman | 0.469 | −0.019 [−0.025, −0.012] | −0.046 [−0.049, −0.042] | −0.042 [−0.046, −0.036] | +302 [+124, +436] |
| kalman-pos (pre-declared) | 0.445 | −0.043 [−0.048, −0.037] | −0.132 [−0.136, −0.128] | −0.046 [−0.049, −0.042] | +878 [+545, +1042] |
| kalman-mh1 (pre-declared) | 0.474 | −0.014 [−0.020, −0.008] | −0.047 [−0.050, −0.044] | −0.002 [−0.004, −0.000] | +435 [+182, +490] |
| kalman-greedy (post-hoc) | 0.479 | −0.008 [−0.014, −0.001] | −0.008 [−0.011, −0.005] | −0.045 [−0.048, −0.040] | +116 [−82, +204] |
| kalman-detbox (post-hoc) | 0.467 | −0.021 [−0.027, −0.014] | −0.063 [−0.067, −0.060] | −0.041 [−0.045, −0.036] | +449 [+262, +714] |
| kalman-greedy-mh1 (post-hoc) | 0.489 | +0.001 [−0.005, +0.007] | −0.004 [−0.006, −0.001] | −0.003 [−0.005, −0.001] | +230 [+1, +265] |

What they show:

- **Velocity from the detector is the difference between working and not working on cars.**
  AB3DMOT's zero-velocity start predicts a 10 m/s car 5 m short after one keyframe, past the
  4 m gate, so a fast car gets a new id every keyframe until the filter catches up:
  car AMOTA 0.639 vs 0.726, and 1,130 car identity switches against 559. Motorcycles go the
  other way (−0.030 [−0.052, −0.008] for measuring velocity): their predicted velocity is
  poor (0.68 m/s mean error, [m5_split_heads](m5_split_heads.md)'s second worst after bus).
- **min_hits is a recall tax at 2 Hz.** Hiding a track's first two keyframes is a 1 s delay;
  on pedestrians it costs 3.9 AMOTA, and with min_hits 1 the Kalman tracker matches greedy on
  pedestrians (−0.002). AB3DMOT's default was set for KITTI at 10 Hz, where it is 0.2 s.
- **The Hungarian assignment ignores scores.** Minimising total distance, it will hand a
  track to a low-score detection that happens to be closer (a second peak on the same car,
  or a weak detection of the car next to it); greedy in score order gives the track to the
  confident detection first (tests/test_track.py reproduces it on two boxes). Duplicates
  are rare (3.0% of car detections scoring ≥ 0.4 have another car detection within 2 m),
  but over 53k confident car detections that's enough for a few hundred switches. 147 of kalman's 559
  car switches are swaps of an id between objects, against 26 for greedy. Greedy assignment
  inside the same filter: +3.7 car AMOTA, 212 fewer car switches. Chiu et al. found the same
  on nuScenes (greedy 56.1 vs Hungarian 49.8 val AMOTA).
- **AMOTP is mostly a recall effect, not localization.** The devkit scores every recall
  threshold a tracker never reaches at AMOTP's worst value (2 m). kalman leaves more of the 40
  unreached (bicycle 26 vs greedy's 21; car 6 vs 4), so its AMOTP is worse even though, over
  the thresholds it reaches, its mean MOTP is only 4.6 cm worse (0.437 vs 0.391 m). The
  filtered position is a little worse than the detection's (kalman-detbox improves AMOTP by
  0.024), but outputting the detection breaks more tracks (+272 fragmentations): the
  filtered state keeps a box near the track when the detection jitters.
- **With greedy assignment alone it still loses:** kalman-greedy is −0.008
  [−0.014, −0.001] against greedy, mostly pedestrians (−0.045, its min_hits 3), with cars
  −0.008 and trailers +0.020.
- **With both fixes it ties.** kalman-greedy-mh1 (greedy assignment, min_hits 1, run after
  everything above): AMOTA 0.489 [0.463, 0.507], against greedy +0.001 [−0.005, +0.007].
  The two fixes account for the whole gap: +0.020 [+0.013, +0.025] over kalman, cars +0.042,
  pedestrians +0.039. It is no better, though. Per class it trades bus +0.014 [+0.001, +0.027]
  and truck +0.009 against motorcycle −0.028 [−0.063, +0.003], and it still has more identity
  switches than greedy (836 vs 606, +230 [+1, +265], car 371 vs 209). Its AMOTP is 0.034
  worse (0.851 vs 0.817 m); MOTA is equal (0.408 vs 0.407). On this detector, an untuned
  constant-velocity filter buys nothing over projecting each detection back by its own
  velocity.

## Failure analysis

From the devkit's own match / switch / miss events at each class's reported (best-MOTA)
threshold, joined to the ground truth in DuckDB (`track.analysis`). Gallery:
[tracking_gallery/](tracking_gallery/README.md), bird's-eye only.

### Crowds: the detector's pedestrian problem becomes identity switches

M5 found the detector lost pedestrians standing within 1 m of another (two people in one
heatmap cell); the 0.4 m head fixed most of it ([m5_stride2.md](m5_stride2.md)). What's left
reaches tracking:

| nearest other pedestrian | GT pedestrian boxes | greedy: switch rate | greedy: missed | kalman: switch rate | kalman: missed |
|---|---|---|---|---|---|
| < 1 m | 9,102 | **1.91%** [1.55, 2.25] | 30.1% [24.3, 36.7] | 1.27% [1.05, 1.54] | 36.2% [30.5, 42.0] |
| 1–2 m | 4,996 | 1.06% [0.66, 1.45] | 21.2% [16.5, 26.6] | 1.22% [0.89, 1.57] | 25.4% [20.3, 30.9] |
| ≥ 2 m | 10,818 | 0.76% [0.56, 0.96] | 23.2% [19.5, 26.8] | 0.87% [0.66, 1.10] | 27.6% [23.9, 31.2] |
| **< 1 m ÷ ≥ 2 m** | | **2.5× [2.0, 3.4]** | | 1.5× [1.1, 2.1] | |

(Boxes include the devkit's interpolated ones; "nearest" is measured to every annotated
pedestrian at that keyframe.) Greedy's 1 m gate is exactly the spacing of people walking
together: a detection projected back by a slightly wrong velocity lands nearer the
neighbour's last centre, and greedy takes it
([gallery: scene-0276](tracking_gallery/greedy-pedestrian-swap-scene-0276.png), a column of
people under 1 m apart whose track colours hop between lines). The Kalman filter's
smoothed prediction swaps less in crowds (1.27% vs 1.91%) but loses more crowded people
outright (36% missed vs 30%), mostly its min_hits.

### Lost tracks: occlusion

Misses inside a track's span (between two matched keyframes of the same object) are what
fragment a track. Share of them on boxes with ≤ 5 lidar points or no annotation with points
(an interpolated box: the object was annotated but had no points, or wasn't annotated):

| class | greedy: gap misses | share few / no points | matched boxes' share | kalman: gap misses | share | matched |
|---|---|---|---|---|---|---|
| car | 507 | **88%** [83, 92] | 27% | 742 | 63% [57, 70] | 27% |
| pedestrian | 849 | **70%** [61, 78] | 49% | 958 | 64% [57, 70] | 48% |
| truck | 85 | 24% [8, 36] | 7% | 103 | 24% [4, 49] | 6% |
| motorcycle | 41 | 56% [30, 80] | 34% | 48 | 60% [31, 83] | 33% |

For greedy, a lost car is nearly always a car the lidar barely sees
([scene-0781](tracking_gallery/greedy-car-lost-scene-0781.png)). Kalman has 46% more
car gap misses (742 vs 507), and a smaller share of them is occlusion: its own misses
(min_hits, swaps) add to the ones the sensor causes.

### What a switch is

| class | greedy IDS: swap / lost and re-born / other | kalman IDS: swap / re-born / other |
|---|---|---|
| car | 209: 26 / 63 / 120 | 559: **147** / 209 / 203 |
| pedestrian | 314: 84 / **198** / 32 | 274: 75 / 173 / 26 |
| truck | 29: 2 / 3 / 24 | 43: 3 / 25 / 15 |

"Swap": the new id was on a different object earlier in the scene. "Re-born": the new id
starts at that keyframe (the old track was lost; a new one began). "Other": an older id
coming back to this object. Most pedestrian switches, for both trackers, are tracks lost
and restarted, not two people trading ids: longer coasting or re-identification would help
more than a better assignment.

## Method

**Evaluation.** `scripts/track_eval_devkit.py` runs the devkit's `TrackingEval.main()`
unchanged (official val split, `tracking_nips_2019`: 7 classes, 2 m centre distance, 40
recall thresholds from 0.1, ground-truth and predicted tracks interpolated, track score = the
mean of its boxes' scores). Environment: nuscenes-devkit 1.2.0 with motmetrics 1.4.0 (what
devkit 1.2.0's accumulator is written for; 1.1.3 fails inside it), in an isolated env
(`make track-eval`), about 17 min per run on one core.

**Bootstrap.** The devkit accumulates each scene separately and merges them. A wrapper
around its merge keeps the per-scene event tables, and from them each scene's counts at
each threshold (matches, switches, false positives, misses, summed match distance, frames,
fragmentations, mostly tracked / lost); the script asserts they sum to the devkit's totals
at every threshold of every class before writing them. AMOTA, AMOTP, MOTA, IDS... are all
functions of those sums, so `track.bootstrap` rescores any resampling of scenes without the
devkit, the same way M5 reweights samples for detection. At weight 1 it reproduces the
devkit's per-class and overall metrics to 1e-9 (tests/test_track_devkit.py, on noisy
mini_val ground-truth tracks).

**Where the bootstrap doesn't apply, or only partly:**
- The 40 score thresholds are set by the devkit from all val scenes' recall curve; a
  replicate keeps them rather than re-deriving its own. MOTAR divides by each threshold's
  measured recall, which absorbs most of that, but the intervals are conditional on the
  thresholds.
- MOTA, IDS, FRAG are reported at the threshold with the best MOTA, which a replicate
  re-picks. When it lands on a different threshold the counts jump, which is why count
  intervals are lopsided (car IDS 209 [174, 414]); read them as rough.
- TID and LGD (per-track averages) aren't bootstrapped.
- As in M5: one detector checkpoint and deterministic trackers, so the intervals cover which
  val scenes were drawn, not training noise.

**Detections.** The saved val predictions of `tv-baseline-700-split` (every heatmap peak
above 0.05, at most 500 per keyframe), also written in the nuScenes detection submission
format; re-scored from that file they give mAP 0.4308 / NDS 0.5418, the M5 numbers. Re-running
the checkpoint over val gives mAP 0.4309 / NDS 0.5418 (bf16 inference isn't bit-exact near
the score cut), so the saved predictions are what tracking uses.

## Against published results

nuScenes val AMOTA unless marked; as of 2026-11-21. Each paper's detector is a different
(stronger) one, so this places the whole pipeline, not the tracker alone.

| method | detector | AMOTA | source |
|---|---|---|---|
| AB3DMOT | MEGVII | 0.179 (official val; 0.151 test) | Chiu et al. 2020's comparison table; not checked against the leaderboard |
| Chiu et al. (Kalman, Mahalanobis, greedy) | MEGVII | 0.561 (0.550 test) | [arXiv:2001.05673](https://arxiv.org/abs/2001.05673) |
| **this repo, greedy** | **own pillar model, mAP 0.431** | **0.488** | this page |
| CenterPoint (greedy) | CenterPoint VoxelNet | 0.637 (0.638 test, flip test) | [arXiv:2006.11275](https://arxiv.org/abs/2006.11275); [configs/nusc/README](https://github.com/tianweiy/CenterPoint/blob/master/configs/nusc/README.md) |
| SimpleTrack | CenterPoint | 0.687 (0.658 test) | [arXiv:2111.09621](https://arxiv.org/abs/2111.09621) |
| ImmortalTracker | CenterPoint | 0.702 (0.661 test) | [arXiv:2111.13672](https://arxiv.org/abs/2111.13672) |
| Poly-MOT | CenterPoint | 0.731 | [arXiv:2307.16675](https://arxiv.org/abs/2307.16675), repo README |

CenterPoint's own pillar detector reports val mAP 0.503 / NDS 0.602 (its configs README;
no tracking number for it). Ours is 0.431 / 0.542, and 0.488 AMOTA sits where that gap
suggests: about 0.15 below CenterPoint's VoxelNet pipeline (its best VoxelNet detector reports
val mAP 0.596 / NDS 0.668; the 0.637 AMOTA is from an earlier VoxelNet model), and above the
2019 Kalman baselines on MEGVII detections. Detection quality,
more than the tracker, is what separates this from the published numbers; the published trackers
that beat CenterPoint's greedy do it with tuned filters, two-stage association and longer
track memory, on CenterPoint's detections.

## Scorecard

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | greedy AMOTA 0.42–0.50 | 0.488 | right |
| 2 | kalman within −0.03 to +0.02 of greedy | −0.019 [−0.025, −0.012] | right (and below zero) |
| 3 | kalman-mh1 0.00 to +0.03 over greedy | −0.014 [−0.020, −0.008] | wrong: the Hungarian swaps on cars cost more than min_hits 1 bought |
| 4 | kalman-pos below kalman by 0.05–0.15, nearly all fast classes; pedestrians ±0.02 | −0.024 overall; car −0.086, truck −0.054, bus −0.019, but motorcycle +0.030; pedestrian −0.004 | half right: the mechanism and the car loss as predicted, the total smaller, and motorcycles the other way |
| 5 | per class (greedy): car 0.68–0.78, ped 0.58–0.70, bus 0.40–0.65, truck 0.33–0.50, moto 0.30–0.50, trailer 0.05–0.25, bicycle 0.00–0.20; ranking follows AP | car 0.771, ped **0.728**, bus 0.551, truck 0.492, moto 0.420, trailer **0.285**, bicycle 0.166; ranking exactly AP's | 5 of 7 ranges; pedestrian and trailer above (pessimistic); ranking right |
| 6 | overall AMOTA interval about ±0.03; bicycle and motorcycle ±0.08 or more | [0.463, 0.505] (−0.025 / +0.017); bicycle ±0.03, motorcycle ±0.05; trailer the widest (±0.1) | overall right; the small classes narrower than predicted |
| 7 | greedy IDS 500–1,500 | 606 | right |
| 8 | pedestrians 50–75% of IDS, both trackers | greedy 52%, kalman 30% | half: kalman's extra car swaps changed the mix |
| 9 | kalman 10–40% fewer IDS than greedy | 50% more (908 vs 606) | wrong: the Hungarian swaps |
| 10 | greedy MOTA 0.33–0.45 | 0.407 | right |
| 11 | crowd switch rate (< 1 m vs ≥ 2 m) ≥ 2×, both trackers | greedy 2.5× [2.0, 3.4]; kalman 1.5× [1.1, 2.1] | greedy right, kalman wrong |
| 12 | ≥ 60% of car and pedestrian gap misses on ≤ 5-point boxes | greedy 88% / 70%; kalman 63% / 64% | right (kalman's pedestrian interval reaches 57%) |
| 13 | greedy FRAG 0.5–1.5× its IDS | 502 vs 606 (0.83×) | right |
| 14 | greedy < 1 ms per keyframe; kalman 1–10 ms | 1.8 ms; 2.0 ms | greedy wrong (still negligible), kalman right |

6 of 14 right, 6 half right, 2 wrong. Both outright misses (3, 9) have one cause I didn't
see coming: Hungarian assignment without scores, which turned the Kalman tracker's expected
identity-switch advantage on cars into a deficit.

## Caveats

- Val only, one detector checkpoint. nuScenes test needs a submission to the evaluation
  server, which wasn't done.
- The trackers weren't tuned, on val or anywhere else (no tracker-tuning split: the
  detector's train-scene predictions would be over-confident). Published trackers are tuned;
  some of the Kalman tracker's loss is untuned noise and gates.
- The three post-hoc diagnostics were chosen after seeing the result; they explain it, they
  don't count as predictions.
- 2 Hz keyframes only. The sweeps between keyframes (20 Hz lidar) aren't used; SimpleTrack
  reports +0.009 AMOTA from 10 Hz on val.
