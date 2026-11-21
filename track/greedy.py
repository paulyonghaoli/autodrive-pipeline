"""CenterPoint's tracker: project each detection back by its own predicted velocity, then
match it greedily to the closest live track of its class.

Yin, Zhou and Krähenbühl, "Center-based 3D Object Detection and Tracking", CVPR 2021; the
rules and constants follow the authors' code (tianweiy/CenterPoint, tracker/pub_tracker.py
and tools/nusc_tracking/pub_test.py):

- A detection at c with velocity v, seen dt after the previous keyframe, was at c - v dt
  then; that's compared with each track's last centre.
- Greedy assignment in detection order (descending score): each detection takes the
  nearest still-free track of its class, if it's within the class's distance limit.
- Every unmatched detection starts a track. An unmatched track coasts at its last
  velocity for up to max_age keyframes, then dies; coasting tracks aren't output.
- A track's output box is its current detection, with the detection's score.
"""

import numpy as np

from track.frames import TRACKING_CLASSES, Dets

# Per-class distance limits in metres (pub_tracker.py NUSCENE_CLS_VELOCITY_ERROR)
MAX_DIST = {"car": 4.0, "truck": 4.0, "bus": 5.5, "trailer": 3.0, "pedestrian": 1.0,
            "motorcycle": 13.0, "bicycle": 3.0}
MAX_AGE = 3  # pub_test.py --max_age


def greedy_assignment(dist: np.ndarray) -> list[tuple[int, int]]:
    """Row by row, each row takes its nearest free column if finite (pub_tracker.py)."""
    dist = dist.copy()
    pairs = []
    for i in range(dist.shape[0]):
        if dist.shape[1] == 0:
            break
        j = int(np.argmin(dist[i]))
        if np.isfinite(dist[i, j]):
            dist[:, j] = np.inf
            pairs.append((i, j))
    return pairs


class GreedyTracker:
    def __init__(self, max_dist: dict[str, float] | None = None, max_age: int = MAX_AGE):
        self.max_dist = max_dist or MAX_DIST
        self.max_age = max_age
        self.next_id = 0
        self.reset()

    def reset(self) -> None:
        """A new scene: no tracks (ids keep counting, so they're unique across scenes)."""
        self.ct = np.zeros((0, 2))       # last centre (coasted forward when unmatched)
        self.vel = np.zeros((0, 2))
        self.cls = np.zeros(0, dtype="<U20")
        self.ids = np.zeros(0, dtype=np.int64)
        self.age = np.zeros(0, dtype=np.int64)  # keyframes since last matched, 1 = this one

    def step(self, dets: Dets, dt: float) -> tuple[Dets, np.ndarray]:
        """One keyframe. dets sorted by descending score. Returns the output boxes (the
        matched-or-new detections) and their track ids."""
        dets = dets.take(np.isin(dets.name, TRACKING_CLASSES))
        back = dets.xyz[:, :2] - dets.vel * dt
        limit = np.array([self.max_dist[n] for n in dets.name])
        dist = np.linalg.norm(back[:, None, :] - self.ct[None, :, :], axis=2)
        invalid = (dist > limit[:, None]) | (dets.name[:, None] != self.cls[None, :])
        dist[invalid] = np.inf
        pairs = greedy_assignment(dist)
        det_track = np.full(len(dets), -1)
        for i, j in pairs:
            det_track[i] = j
        new = det_track < 0
        ids = np.empty(len(dets), dtype=np.int64)
        ids[~new] = self.ids[det_track[~new]]
        ids[new] = np.arange(self.next_id, self.next_id + new.sum())
        self.next_id += int(new.sum())

        # Unmatched tracks younger than max_age coast one keyframe at their velocity
        matched = np.zeros(len(self.ids), dtype=bool)
        matched[det_track[~new]] = True
        keep = ~matched & (self.age < self.max_age)
        coast_ct = self.ct[keep] + self.vel[keep] * dt
        self.ct = np.concatenate([dets.xyz[:, :2], coast_ct])
        self.vel = np.concatenate([dets.vel, self.vel[keep]])
        self.cls = np.concatenate([dets.name, self.cls[keep]])
        self.ids = np.concatenate([ids, self.ids[keep]])
        self.age = np.concatenate([np.ones(len(dets), dtype=np.int64), self.age[keep] + 1])
        return dets, ids
