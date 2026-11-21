"""Detections as a tracker sees them: per scene, keyframes in time order, boxes in the global
frame.

The detector writes ego-frame boxes per keyframe (detect.train's predictions.npz: top 500
heatmap peaks above score 0.05, x y z w l h yaw vx vy). detect.train.to_global moves them to
the global frame, the same transform the detection metric uses, so the tracker and the
devkit see the boxes the detection numbers were computed on.
"""

from dataclasses import dataclass

import numpy as np

from detect.boxes import BoxSet

# The nuScenes tracking classes (devkit tracking_nips_2019): no barriers, cones or
# construction vehicles.
TRACKING_CLASSES = ("bicycle", "bus", "car", "motorcycle", "pedestrian", "trailer", "truck")


@dataclass
class Dets:
    """Boxes in one keyframe, aligned arrays, global frame."""
    xyz: np.ndarray      # (n, 3) centre
    wlh: np.ndarray      # (n, 3)
    yaw: np.ndarray      # (n,)
    vel: np.ndarray      # (n, 2) xy velocity, m/s
    score: np.ndarray    # (n,)
    name: np.ndarray     # (n,) class name

    def __len__(self) -> int:
        return len(self.score)

    def take(self, keep) -> "Dets":
        return Dets(self.xyz[keep], self.wlh[keep], self.yaw[keep], self.vel[keep],
                    self.score[keep], self.name[keep])

    @staticmethod
    def empty() -> "Dets":
        return Dets(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros((0, 2)),
                    np.zeros(0), np.zeros(0, dtype="<U20"))


@dataclass
class Frame:
    token: str
    timestamp_us: int
    ego_xy: np.ndarray   # (2,) global position of the ego vehicle (LIDAR_TOP keyframe pose)
    dets: Dets


def split_boxset(boxes: BoxSet, ego_xy: np.ndarray) -> list[Dets]:
    """One Dets per sample of a BoxSet, in sample_tokens order, each sorted by descending
    score (the order the greedy matcher walks)."""
    out = []
    for s in range(len(boxes.sample_tokens)):
        ix = np.flatnonzero(boxes.sample == s)
        ix = ix[np.argsort(-boxes.score[ix], kind="stable")]
        out.append(Dets(boxes.xyz[ix], boxes.wlh[ix], boxes.yaw[ix], boxes.vel[ix],
                        boxes.score[ix], boxes.name[ix]))
    return out


def scenes_of(tokens: list[str], scene_name: list[str], timestamp_us: list[int],
              ego_xy: np.ndarray, dets: list[Dets]) -> dict[str, list[Frame]]:
    """Group keyframes by scene, each scene's in time order."""
    out: dict[str, list[Frame]] = {}
    for i in np.argsort(np.asarray(timestamp_us), kind="stable"):
        out.setdefault(scene_name[i], []).append(
            Frame(tokens[i], int(timestamp_us[i]), ego_xy[i], dets[i]))
    return dict(sorted(out.items()))


def load_run(run: str) -> dict[str, list[Frame]]:
    """A detector run's val predictions, as scenes of frames ($DATA_OUT/detect_runs/<run>)."""
    import pyarrow.parquet as pq

    from detect.report import load_run as load_predictions
    from detect.train import to_global

    cfg, tokens, raw = load_predictions(run)
    rows_by_token = {r["sample_token"]: r for r in pq.read_table(
        cfg["index"], columns=["sample_token", "scene_name", "timestamp_us",
                               "T_global_ego"]).to_pylist()}
    rows = [rows_by_token[t] for t in tokens]
    boxes = to_global(raw, rows, tokens)
    ego_xy = np.array([np.asarray(r["T_global_ego"]).reshape(4, 4)[:2, 3] for r in rows])
    return scenes_of(tokens, [r["scene_name"] for r in rows], [r["timestamp_us"] for r in rows],
                     ego_xy, split_boxset(boxes, ego_xy))
