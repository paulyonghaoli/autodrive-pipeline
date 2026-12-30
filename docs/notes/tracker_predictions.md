# M9 predictions: 3D multi-object tracking (written 2026-11-21, before any tracker ran on val)

Written before running either tracker on real detections, as in
[m5_predictions.md](m5_predictions.md) and [m8_predictions.md](m8_predictions.md), so the
results can be scored against them, misses included. Measured before writing: the
synthetic-scene unit tests (tests/test_track.py, correctness only), the devkit golden test
on noisy mini_val ground truth (tests/test_track_devkit.py), and the detections themselves
(below). No tracking metric on nuScenes val had been computed.

## What I'm reasoning from

- **The detections** (the split-head detector, [m5_split_heads.md](../results/m5_split_heads.md),
  saved val predictions: every heatmap peak above 0.05, up to 500 per keyframe). Written as
  a detection submission and re-scored: mAP 0.4308, NDS 0.5418, the M5 numbers. Re-running
  `model.pt` over val gives mAP 0.4309 (bf16 inference isn't bit-for-bit repeatable near the
  0.05 cut); tracking uses the saved predictions.

  | tracking class | val GT boxes in range | AP | velocity error (m/s) | detections ≥ 0.05 / ≥ 0.3 |
  |---|---|---|---|---|
  | car | 53,043 | 0.803 | 0.32 | 253,182 / 59,141 |
  | pedestrian | 23,500 | 0.719 | 0.24 | 88,555 / 23,405 |
  | bus | 2,062 | 0.470 | 0.77 | 13,685 / 1,854 |
  | truck | 9,260 | 0.417 | 0.30 | 100,757 / 10,838 |
  | motorcycle | 1,855 | 0.413 | 0.68 | 10,051 / 1,207 |
  | trailer | 2,331 | 0.235 | 0.37 | 30,337 / 2,349 |
  | bicycle | 1,824 | 0.135 | 0.38 | 16,589 / 920 |

  Mean AP over the seven tracking classes: 0.456.
- **Score threshold:** none beyond the detector's 0.05. CenterPoint's tracker applies none
  either (it tracks every detection and takes the detection score as the track score), and
  AMOTA sweeps its own 40 score thresholds over the track scores, so a low-score track only
  costs at the thresholds that include it.
- **Published reference points** (nuScenes val, AMOTA): CenterPoint 0.637 with its VoxelNet
  detector (detection mAP ~0.56–0.60), 0.665 for the best one with flip test; Chiu et al.
  (Kalman + Mahalanobis + greedy) 0.561 on MEGVII detections; AB3DMOT 0.179 (official val,
  MEGVII detections). Our detector is a pillar model about 0.07–0.17 mAP below those.
- **Ratio:** CenterPoint's AMOTA is close to its detector's mean AP on these classes. Tracking
  can't recover recall the detector doesn't have, and AMOTA's MOTAR is clipped at 0 for a
  class where false positives outnumber what's gained, so the weak classes (bicycle 0.135,
  trailer 0.235) should land near 0.

## The trackers, fixed before running

- **greedy:** CenterPoint's, constants from the authors' code: back-project each detection by
  its velocity, greedy closest centre in descending score, per-class limits (car 4 m, truck
  4, bus 5.5, trailer 3, pedestrian 1, motorcycle 13, bicycle 3), coast up to 3 keyframes.
- **kalman:** AB3DMOT-style: a [x, y, vx, vy] constant-velocity Kalman filter per track,
  Hungarian on centre distance gated by the same per-class limits, min_hits 3, max_age 2
  (AB3DMOT's defaults), tracks started at the detector's velocity and updated with it.
  Noise set from the detector's mean errors (σ position 0.4 m, σ velocity 0.5 m/s,
  acceleration 2 m/s²), not tuned.
- Two single-change ablations of kalman, fixed now: **kalman-pos** (AB3DMOT as published:
  position measured only, zero-velocity start) and **kalman-mh1** (min_hits 1).
- No tuning on val, for any tracker. Each runs once.

## Predictions

### P1: overall AMOTA

1. **greedy: AMOTA 0.42–0.50** (mean AP of the tracking classes 0.456; CenterPoint's AMOTA
   is about its detector's AP).
2. **kalman (min_hits 3): within −0.03 to +0.02 of greedy.** The Hungarian and the filter
   should switch fewer identities, but min_hits 3 drops each track's first two keyframes
   (1 s at 2 Hz), which is recall that AMOTA counts.
3. **kalman-mh1: 0.00 to +0.03 over greedy.** Published Kalman trackers on CenterPoint
   detections (SimpleTrack, ImmortalTracker) beat CenterPoint's greedy by 2–6 AMOTA, but
   with tuning; this one isn't tuned.
4. **kalman-pos: below kalman by 0.05–0.15**, nearly all of it on fast classes (car, bus,
   truck, motorcycle). A zero-velocity start is 5 m short for a 10 m/s car after one
   keyframe, past the 4 m gate. Pedestrians within ±0.02 of kalman.

### P2: per class (greedy)

5. car 0.68–0.78, pedestrian 0.58–0.70, bus 0.40–0.65, truck 0.33–0.50, motorcycle
   0.30–0.50, trailer 0.05–0.25, bicycle 0.00–0.20. Ranking by AMOTA follows the ranking
   by detection AP, except that bus may swap with truck or motorcycle (bus velocity error is
   the worst, 0.77 m/s, which hurts the back-projection).
6. The scene-bootstrap 95% interval on overall AMOTA is about ±0.03 wide (each side); on
   bicycle and motorcycle, ±0.08 or more (fewer than 2,000 boxes each).

### P3: identity switches and MOTA

7. **greedy IDS (summed over classes, at each class's best-MOTA threshold): 500–1,500.**
   SimpleTrack reports 519 on val with CenterPoint detections, and CenterPoint's own
   greedy, with more, on a better detector.
8. **Pedestrians make most of the IDS: 50–75% of the total**, for both trackers (most
   objects close together, a 1 m gate).
9. kalman (either min_hits) has 10–40% fewer IDS than greedy.
10. greedy MOTA 0.33–0.45 (mean over classes).

### P4: failure analysis

Measured at each class's reported (best-MOTA) threshold, from the devkit's own events.

11. **The detector's crowd problem shows up as identity switches.** For ground-truth
    pedestrians, the share of boxes involved in an ID switch is at least 2× higher when
    another pedestrian is within 1 m than when the nearest is beyond 2 m (the M5 gallery's
    bins), for both trackers.
12. **Lost through occlusion:** of the pedestrian and car misses inside a track's span
    (missed between two matched keyframes, what fragments a track), at least 60% are on
    boxes with ≤ 5 lidar points.
13. greedy fragmentations (FRAG) between 0.5× and 1.5× its IDS.

### P5: runtime

14. Both trackers run in a few ms per keyframe in Python on one CPU core: greedy < 1 ms,
    kalman 1–10 ms (a per-track Python loop for the update).

## What would change the conclusion

- If kalman-mh1 beats greedy by more than 0.03 with an interval clear of zero, the Kalman
  filter is the tracker to describe as the result. If not, CenterPoint's greedy matching is
  as good as a filter when the detector predicts velocity, which is the CenterPoint paper's
  own claim.
- If P11 fails (no crowd effect on switches), the stride-2 head's fix carried through to
  tracking and the remaining switches have another cause, which the gallery has to find.
