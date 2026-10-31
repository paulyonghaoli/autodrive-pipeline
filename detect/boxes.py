"""Box sets for evaluation: the nuScenes detection classes and how boxes are filtered.

A BoxSet holds every box of an evaluation (ground truth or predictions) as flat arrays,
in the **global** frame, like nuscenes-devkit, so detect.metric can mirror the devkit's rules
exactly and be checked against it. Training works in the keyframe's ego frame instead
(detect.data); predictions are moved to global with `to_global` before scoring.
"""

from dataclasses import dataclass, field

import numpy as np

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer",
           "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
# Evaluation range per class in metres from the ego vehicle (devkit detection_cvpr_2019)
CLASS_RANGE = {"car": 50, "truck": 50, "bus": 50, "trailer": 50, "construction_vehicle": 50,
               "pedestrian": 40, "motorcycle": 40, "bicycle": 40,
               "traffic_cone": 30, "barrier": 30}
VEHICLES = {"car", "truck", "bus", "trailer", "construction_vehicle"}


def default_attribute(name: str, speed: float) -> str:
    """The detector doesn't predict attributes; derive them from predicted speed, as
    CenterPoint does (moving above 0.2 m/s). Barriers and cones have none."""
    moving = speed > 0.2
    if name in VEHICLES:
        return "vehicle.moving" if moving else "vehicle.parked"
    if name == "pedestrian":
        return "pedestrian.moving" if moving else "pedestrian.standing"
    if name in ("bicycle", "motorcycle"):
        return "cycle.with_rider" if moving else "cycle.without_rider"
    return ""


def yaw_of(qw, qx, qy, qz):
    """Heading of a (w, x, y, z) rotation: the angle of its x axis in the xy plane
    (devkit quaternion_yaw)."""
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


@dataclass
class BoxSet:
    """Boxes over a set of samples. Arrays are aligned, one entry per box."""
    sample_tokens: list[str]                 # every sample in the evaluation, boxes or not
    sample: np.ndarray                       # (N,) int index into sample_tokens
    name: np.ndarray                         # (N,) detection class name
    xyz: np.ndarray                          # (N, 3) global centre
    wlh: np.ndarray                          # (N, 3) width, length, height
    yaw: np.ndarray                          # (N,) global heading
    vel: np.ndarray                          # (N, 2) global xy velocity, nan if unknown
    attr: np.ndarray                         # (N,) attribute name, '' if none
    score: np.ndarray                        # (N,) 1.0 for ground truth
    num_pts: np.ndarray                      # (N,) lidar + radar points; -1 for predictions
    ego_dist: np.ndarray                     # (N,) xy distance to the keyframe's ego pose
    racks: dict[int, np.ndarray] = field(default_factory=dict)  # sample -> (K, 7) bike racks

    def __len__(self) -> int:
        return len(self.name)

    def take(self, keep: np.ndarray) -> "BoxSet":
        return BoxSet(self.sample_tokens, self.sample[keep], self.name[keep], self.xyz[keep],
                      self.wlh[keep], self.yaw[keep], self.vel[keep], self.attr[keep],
                      self.score[keep], self.num_pts[keep], self.ego_dist[keep], self.racks)


def in_boxes(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(P,) bool: is each point inside any of the (K, 7) boxes (x, y, z, w, l, h, yaw)?
    Boundaries count as inside (devkit points_in_box)."""
    if len(boxes) == 0 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    d = points[:, None, :] - boxes[None, :, :3]                # (P, K, 3)
    c, s = np.cos(boxes[:, 6]), np.sin(boxes[:, 6])
    along = d[..., 0] * c + d[..., 1] * s                      # box x axis = its length
    across = -d[..., 0] * s + d[..., 1] * c
    inside = ((np.abs(along) <= boxes[:, 4] / 2) & (np.abs(across) <= boxes[:, 3] / 2)
              & (np.abs(d[..., 2]) <= boxes[:, 5] / 2))
    return inside.any(axis=1)


def filter_eval(boxes: BoxSet, racks: dict[int, np.ndarray], ground_truth: bool) -> BoxSet:
    """The devkit's filter_eval_boxes: class range, (ground truth only) boxes with no points,
    then bicycles and motorcycles whose centre lies in a bike rack. The racks come from the
    ground truth for predictions too (`gt.racks`)."""
    rng = np.array([CLASS_RANGE[n] for n in boxes.name], dtype=float)
    keep = boxes.ego_dist < rng
    if ground_truth:
        keep &= boxes.num_pts != 0
    cycles = np.flatnonzero(keep & np.isin(boxes.name, ["bicycle", "motorcycle"]))
    for s in np.unique(boxes.sample[cycles]):
        idx = cycles[boxes.sample[cycles] == s]
        keep[idx[in_boxes(boxes.xyz[idx], racks.get(int(s), np.zeros((0, 7))))]] = False
    return boxes.take(keep)


def _nan_filled(col) -> np.ndarray:
    """DuckDB returns nullable columns as masked arrays; nulls become nan."""
    return np.ma.filled(np.ma.asarray(col, dtype=float), np.nan)


def ground_truth(con, sample_tokens: list[str]) -> BoxSet:
    """Ground-truth boxes for these samples from the int_keyframe_boxes dbt model."""
    rows = con.execute("""
        select sample_token, detection_name, category_name, tx, ty, tz, width, length, height,
               qw, qx, qy, qz, vx, vy, attribute_name, num_lidar_pts + num_radar_pts as num_pts,
               sqrt((tx - ego_tx) ^ 2 + (ty - ego_ty) ^ 2) as ego_dist
        from intermediate.int_keyframe_boxes
        where sample_token in (select unnest(?))
          and (detection_name is not null or category_name = 'static_object.bicycle_rack')
        order by sample_token, sample_annotation_token
    """, [sample_tokens]).fetchnumpy()
    index = {t: i for i, t in enumerate(sample_tokens)}
    sample = np.array([index[t] for t in rows["sample_token"]], dtype=np.int64)
    yaw = yaw_of(rows["qw"], rows["qx"], rows["qy"], rows["qz"])
    xyz = np.stack([rows["tx"], rows["ty"], rows["tz"]], 1)
    wlh = np.stack([rows["width"], rows["length"], rows["height"]], 1)
    rack = rows["category_name"] == "static_object.bicycle_rack"
    racks = {int(s): np.concatenate([xyz, wlh, yaw[:, None]], 1)[rack & (sample == s)]
             for s in np.unique(sample[rack])}
    vel = np.stack([_nan_filled(rows["vx"]), _nan_filled(rows["vy"])], 1)
    det = ~rack
    return BoxSet(list(sample_tokens), sample[det], np.asarray(rows["detection_name"])[det],
                  xyz[det], wlh[det], yaw[det], vel[det],
                  np.asarray(rows["attribute_name"])[det], np.ones(det.sum()),
                  np.asarray(rows["num_pts"])[det], np.asarray(rows["ego_dist"])[det], racks)


def keyframe_ego_xy(con, sample_tokens: list[str]) -> np.ndarray:
    """(S, 2) global xy of each keyframe's LIDAR_TOP ego pose: what range is measured from."""
    rows = dict(con.execute("""
        select f.sample_token, [p.tx, p.ty]
        from intermediate.int_sensor_frames f join staging.stg_ego_pose p using (ego_pose_token)
        where f.channel = 'LIDAR_TOP' and f.is_key_frame and f.sample_token in (select unnest(?))
    """, [sample_tokens]).fetchall())
    return np.array([rows[t] for t in sample_tokens], dtype=float)


def from_submission(results: dict[str, list[dict]], sample_tokens: list[str],
                    ego_xy: np.ndarray) -> BoxSet:
    """Predictions in the nuScenes submission format ({"results": {token: [box, ...]}})."""
    index = {t: i for i, t in enumerate(sample_tokens)}
    boxes = [b for t in sample_tokens for b in results.get(t, [])]
    sample = np.array([index[b["sample_token"]] for b in boxes], dtype=np.int64)
    xyz = np.array([b["translation"] for b in boxes], dtype=float).reshape(-1, 3)
    q = np.array([b["rotation"] for b in boxes], dtype=float).reshape(-1, 4)
    return BoxSet(list(sample_tokens), sample, np.array([b["detection_name"] for b in boxes]),
                  xyz, np.array([b["size"] for b in boxes], dtype=float).reshape(-1, 3),
                  yaw_of(*q.T), np.array([b["velocity"] for b in boxes], dtype=float).reshape(-1, 2),
                  np.array([b["attribute_name"] for b in boxes]),
                  np.array([b["detection_score"] for b in boxes], dtype=float),
                  np.full(len(boxes), -1), np.linalg.norm(xyz[:, :2] - ego_xy[sample], axis=1))
