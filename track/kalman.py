"""An AB3DMOT-style tracker: a constant-velocity Kalman filter per track, Hungarian
assignment, and birth and death by hit and miss counts.

Weng, Wang, Held and Kitani, "3D Multi-Object Tracking: A Baseline and New Evaluation
Metrics", IROS 2020. What's kept from it: one Kalman filter per track with a
constant-velocity motion model, predict -> associate with the Hungarian algorithm -> update,
a track is output once it has min_hits matches (or in a scene's first min_hits keyframes)
and only in keyframes where it was matched, and it dies after max_age unmatched keyframes
(defaults 3 and 2, as theirs).

What's changed, and why:
- The state is bird's-eye only, [x, y, vx, vy], with time in seconds (nuScenes keyframes are
  0.5 s apart, not KITTI's fixed 0.1 s frames). Height, size and heading are the matched
  detection's: the nuScenes tracking metric matches on centre distance only.
- The cost is the centre distance between a track's predicted position and a detection,
  gated per class by CenterPoint's limits (track.greedy.MAX_DIST), not 3D IoU: at 2 Hz a
  walking pedestrian moves ~0.7 m between keyframes, about its own width, so IoU is often
  zero for the right pair.
- By default (measure_velocity=True) a track starts at the detector's velocity and the
  update also measures it (z = [x, y, vx, vy]). AB3DMOT measures position only and starts
  at zero velocity, which is measure_velocity=False here. At 2 Hz that start fails for
  anything fast: a car at 10 m/s is 5 m from where a zero-velocity track predicts it,
  beyond the 4 m gate, so it starts a new track every keyframe (tests/test_track.py).
  Velocity is something AB3DMOT's detectors didn't output and CenterPoint's does.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from track.frames import TRACKING_CLASSES, Dets
from track.greedy import MAX_DIST, greedy_assignment

# Noise, set before looking at any tracking result. Position: the detector's mean
# translation error on val is 0.36 m (m5_split_heads, NDS's mATE); velocity: mAVE 0.40 m/s.
SIGMA_POS = 0.4       # m, measurement noise per axis
SIGMA_VEL = 0.5       # m/s, measurement noise per axis
SIGMA_ACC = 2.0       # m/s^2, white-noise acceleration (process noise)
SIGMA_VEL_INIT = 10.0  # m/s, initial velocity uncertainty when velocity isn't measured


class KalmanTracker:
    def __init__(self, measure_velocity: bool = True, min_hits: int = 3, max_age: int = 2,
                 max_dist: dict[str, float] | None = None, assignment: str = "hungarian",
                 output: str = "filtered"):
        """assignment: "hungarian" (AB3DMOT) or "greedy" (track.greedy's, in descending
        detection score). output: "filtered" (the posterior position and velocity) or
        "detection" (the matched detection's own box). The non-defaults are the post-hoc
        diagnostics in docs/results/tracking.md."""
        if assignment not in ("hungarian", "greedy") or output not in ("filtered", "detection"):
            raise ValueError((assignment, output))
        self.assignment, self.output = assignment, output
        self.measure_velocity = measure_velocity
        self.min_hits, self.max_age = min_hits, max_age
        self.max_dist = max_dist or MAX_DIST
        self.H = np.eye(4) if measure_velocity else np.eye(2, 4)
        self.R = np.diag([SIGMA_POS ** 2] * 2 + ([SIGMA_VEL ** 2] * 2 if measure_velocity else []))
        self.next_id = 0
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros((0, 4))
        self.P = np.zeros((0, 4, 4))
        self.cls = np.zeros(0, dtype="<U20")
        self.ids = np.zeros(0, dtype=np.int64)
        self.hits = np.zeros(0, dtype=np.int64)
        self.misses = np.zeros(0, dtype=np.int64)   # keyframes since the last match
        self.frame = 0

    def _predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = SIGMA_ACC ** 2
        Q = np.zeros((4, 4))
        for a in (0, 1):  # per axis: [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] * q
            Q[a, a], Q[a, a + 2] = dt ** 4 / 4 * q, dt ** 3 / 2 * q
            Q[a + 2, a], Q[a + 2, a + 2] = dt ** 3 / 2 * q, dt ** 2 * q
        self.x = self.x @ F.T
        self.P = F @ self.P @ F.T + Q

    def _z(self, dets: Dets) -> np.ndarray:
        return np.concatenate([dets.xyz[:, :2]] + ([dets.vel] if self.measure_velocity else []), 1)

    def step(self, dets: Dets, dt: float) -> tuple[Dets, np.ndarray]:
        """One keyframe: predict, associate, update, birth, death. Returns the output boxes
        (matched detections at the filtered position and velocity) and their track ids."""
        dets = dets.take(np.isin(dets.name, TRACKING_CLASSES))
        self.frame += 1
        if self.frame > 1:
            self._predict(dt)
        limit = np.array([self.max_dist[n] for n in dets.name])
        cost = np.linalg.norm(dets.xyz[:, None, :2] - self.x[None, :, :2], axis=2)
        gated = (cost > limit[:, None]) | (dets.name[:, None] != self.cls[None, :])
        pairs = []
        if cost.size and self.assignment == "greedy":
            pairs = greedy_assignment(np.where(gated, np.inf, cost))
        elif cost.size:
            big = 1e6
            rows, cols = linear_sum_assignment(np.where(gated, big, cost))
            pairs = [(i, j) for i, j in zip(rows, cols) if not gated[i, j]]

        # Update the matched tracks
        z = self._z(dets)
        det_track = np.full(len(dets), -1)
        for i, j in pairs:
            det_track[i] = j
            P, x = self.P[j], self.x[j]
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            self.x[j] = x + K @ (z[i] - self.H @ x)
            self.P[j] = (np.eye(4) - K @ self.H) @ P
        matched = np.zeros(len(self.ids), dtype=bool)
        matched[det_track[det_track >= 0]] = True
        self.hits[matched] += 1
        self.misses[matched] = 0
        self.misses[~matched] += 1

        # Birth: every unmatched detection
        new = np.flatnonzero(det_track < 0)
        x0 = np.zeros((len(new), 4))
        x0[:, :2] = dets.xyz[new, :2]
        p0 = np.diag([SIGMA_POS ** 2] * 2 + [SIGMA_VEL_INIT ** 2] * 2)
        if self.measure_velocity:
            x0[:, 2:] = dets.vel[new]
            p0 = np.diag([SIGMA_POS ** 2] * 2 + [SIGMA_VEL ** 2] * 2)
        new_ids = np.arange(self.next_id, self.next_id + len(new))
        self.next_id += len(new)
        det_track[new] = len(self.ids) + np.arange(len(new))
        self.x = np.concatenate([self.x, x0])
        self.P = np.concatenate([self.P, np.repeat(p0[None], len(new), 0)])
        self.cls = np.concatenate([self.cls, dets.name[new]])
        self.ids = np.concatenate([self.ids, new_ids])
        self.hits = np.concatenate([self.hits, np.ones(len(new), dtype=np.int64)])
        self.misses = np.concatenate([self.misses, np.zeros(len(new), dtype=np.int64)])

        # Output: tracks matched (or born) this keyframe with enough hits
        t = det_track
        show = (self.hits[t] >= self.min_hits) | (self.frame <= self.min_hits)
        out = dets.take(show)
        if self.output == "filtered":
            out.xyz = out.xyz.copy()
            out.xyz[:, :2] = self.x[t[show], :2]
            out.vel = self.x[t[show], 2:].copy()
        out_ids = self.ids[t[show]]

        # Death
        alive = self.misses <= self.max_age
        self.x, self.P, self.cls = self.x[alive], self.P[alive], self.cls[alive]
        self.ids, self.hits, self.misses = self.ids[alive], self.hits[alive], self.misses[alive]
        return out, out_ids
