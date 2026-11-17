"""Training samples for the detector: multi-sweep points, augmentation, and CenterPoint targets.

Everything per-sample runs here, in DataLoader workers (M2's lesson: keep the main process
free to feed the GPU). The voxelization itself runs on the GPU, in detect.model.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from autodrive.nuscenes_io import load_lidar
from detect.boxes import CLASSES


@dataclass(frozen=True)
class Grid:
    """The BEV grid the model sees and predicts on."""
    x_range: tuple[float, float] = (-51.2, 51.2)
    y_range: tuple[float, float] = (-51.2, 51.2)
    z_range: tuple[float, float] = (-5.0, 3.0)
    pillar: float = 0.2      # metres per pillar: 512 x 512 input
    stride: int = 4          # output cell = 0.8 m: 128 x 128 heatmaps

    @property
    def size(self) -> int:
        return round((self.x_range[1] - self.x_range[0]) / self.pillar)

    @property
    def out_size(self) -> int:
        return self.size // self.stride

    @property
    def cell(self) -> float:
        return self.pillar * self.stride


# Small classes for the split layout's fine head: the 0.8 m cells merged neighbouring
# pedestrians (M5 failure gallery), while 0.4 m cells cost construction vehicles 3 AP.
SMALL = ("barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone")
LAYOUTS = ("4", "2", "split")


def heads(layout: str = "4", extent: float = 51.2) -> list[tuple[Grid, tuple[int, ...]]]:
    """What each heatmap head predicts: its grid (output stride) and its class indices.
    "4" and "2" are one head over every class; "split" puts SMALL on a stride-2 head and
    the vehicles on a stride-4 one (CenterPoint's per-group heads). extent: the grid's half
    width in metres (51.2 for every real run; the CPU tests use a smaller grid)."""
    every = tuple(range(len(CLASSES)))

    def grid(stride):
        return Grid(x_range=(-extent, extent), y_range=(-extent, extent), stride=stride)

    if layout == "split":
        small = tuple(CLASSES.index(c) for c in SMALL)
        return [(grid(2), small), (grid(4), tuple(i for i in every if i not in small))]
    if layout not in LAYOUTS:
        raise ValueError(f"head layout {layout!r}: one of {LAYOUTS}")
    return [(grid(int(layout)), every)]


MAX_OBJECTS = 500
N_REG = 10  # dx dy z log(w) log(l) log(h) sin cos vx vy
MIN_RADIUS = 2
CLOSE_RADIUS = 1.0  # points this close to the sensor hit the ego vehicle itself


def gaussian_radius(h: float, w: float, min_overlap: float = 0.1) -> float:
    """CenterNet's radius: how far a corner can move and still give IoU >= min_overlap."""
    b1 = h + w
    r1 = (b1 + np.sqrt(b1 ** 2 - 4 * w * h * (1 - min_overlap) / (1 + min_overlap))) / 2
    b2 = 2 * (h + w)
    r2 = (b2 + np.sqrt(b2 ** 2 - 16 * (1 - min_overlap) * w * h)) / 2
    b3 = -2 * min_overlap * (h + w)
    r3 = (b3 + np.sqrt(b3 ** 2 - 16 * min_overlap * (min_overlap - 1) * w * h)) / 2
    return min(r1, r2, r3)


def draw_gaussian(heatmap: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Max a 2D Gaussian (sigma = diameter / 6) into heatmap at (cx, cy), in place."""
    d = 2 * radius + 1
    sigma = d / 6
    ys, xs = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    g = np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))
    H, W = heatmap.shape
    left, right = min(cx, radius), min(W - cx, radius + 1)
    top, bottom = min(cy, radius), min(H - cy, radius + 1)
    region = heatmap[cy - top:cy + bottom, cx - left:cx + right]
    np.maximum(region, g[radius - top:radius + bottom, radius - left:radius + right], out=region)


def targets(boxes: np.ndarray, labels: np.ndarray, grid: Grid,
            classes: tuple[int, ...] | None = None) -> dict[str, np.ndarray]:
    """CenterPoint targets for (M, 9) ego-frame boxes: a Gaussian per object on its class's
    heatmap, and at its centre cell the regression it should predict. With `classes`, only
    those classes, heatmap channel i for classes[i]."""
    classes = tuple(range(len(CLASSES))) if classes is None else classes
    channel = {c: i for i, c in enumerate(classes)}
    S = grid.out_size
    heatmap = np.zeros((len(classes), S, S), dtype=np.float32)
    ind = np.zeros(MAX_OBJECTS, dtype=np.int64)
    mask = np.zeros(MAX_OBJECTS, dtype=np.float32)
    reg = np.zeros((MAX_OBJECTS, N_REG), dtype=np.float32)
    vel_ok = np.zeros(MAX_OBJECTS, dtype=np.float32)
    k = 0
    for box, label in zip(boxes, labels):
        x, y, z, w, l, h, yaw, vx, vy = box
        fx = (x - grid.x_range[0]) / grid.cell
        fy = (y - grid.y_range[0]) / grid.cell
        cx, cy = int(fx), int(fy)
        if label not in channel or not (0 <= cx < S and 0 <= cy < S) or k >= MAX_OBJECTS:
            continue
        r = max(MIN_RADIUS, int(gaussian_radius(l / grid.cell, w / grid.cell)))
        draw_gaussian(heatmap[channel[label]], cx, cy, r)
        ind[k], mask[k] = cy * S + cx, 1
        has_vel = np.isfinite(vx) and np.isfinite(vy)
        reg[k] = [fx - cx, fy - cy, z, np.log(w), np.log(l), np.log(h), np.sin(yaw), np.cos(yaw),
                  vx if has_vel else 0, vy if has_vel else 0]
        vel_ok[k] = has_vel
        k += 1
    return {"heatmap": heatmap, "ind": ind, "mask": mask, "reg": reg, "vel_ok": vel_ok}


def load_points(row: dict, root: Path, n_sweeps: int) -> np.ndarray:
    """(N, 5) x y z intensity time-lag in the keyframe's ego frame, from up to n_sweeps
    lidar files (the keyframe's and the earlier ones)."""
    parts = []
    for path, T, lag in list(zip(row["lidar_paths"], row["T_key_lidar"], row["time_lag_s"]))[:n_sweeps]:
        raw = load_lidar(root / path)
        raw = raw[np.hypot(raw[:, 0], raw[:, 1]) > CLOSE_RADIUS]
        T = np.asarray(T, dtype=np.float64).reshape(4, 4)
        xyz = raw[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        parts.append(np.column_stack([xyz, raw[:, 3] / 255.0, np.full(len(raw), lag)]))
    return np.concatenate(parts).astype(np.float32)


def augment(points: np.ndarray, boxes: np.ndarray, rng: np.random.Generator):
    """Global flip, rotation and scale, applied identically to points and boxes."""
    points, boxes = points.copy(), boxes.copy()
    if rng.random() < 0.5:  # mirror across the x axis
        points[:, 1] *= -1
        boxes[:, 1] *= -1
        boxes[:, 6] *= -1
        boxes[:, 8] *= -1
    if rng.random() < 0.5:  # mirror across the y axis
        points[:, 0] *= -1
        boxes[:, 0] *= -1
        boxes[:, 6] = np.pi - boxes[:, 6]
        boxes[:, 7] *= -1
    a = rng.uniform(-np.pi / 8, np.pi / 8)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    points[:, :2] = points[:, :2] @ R.T
    boxes[:, :2] = boxes[:, :2] @ R.T
    boxes[:, 7:9] = boxes[:, 7:9] @ R.T
    boxes[:, 6] += a
    f = rng.uniform(0.95, 1.05)
    points[:, :3] *= f
    boxes[:, :6] *= f
    boxes[:, 7:9] *= f
    return points, boxes


def crop(points: np.ndarray, grid: Grid) -> np.ndarray:
    keep = ((points[:, 0] >= grid.x_range[0]) & (points[:, 0] < grid.x_range[1])
            & (points[:, 1] >= grid.y_range[0]) & (points[:, 1] < grid.y_range[1])
            & (points[:, 2] >= grid.z_range[0]) & (points[:, 2] < grid.z_range[1]))
    return points[keep]


def available_scenes(index: Path, root: Path | None = None) -> set[str]:
    """Scenes whose every lidar file (keyframes and sweeps) is on disk. Trainval arrives a
    blob at a time (~85 scenes each), so training can start on what's extracted."""
    root = root or Path(os.environ["NUSCENES_ROOT"])
    rows = pq.read_table(index, columns=["scene_name", "lidar_paths"]).to_pylist()
    missing = {r["scene_name"] for r in rows if not all((root / p).is_file() for p in r["lidar_paths"])}
    return {r["scene_name"] for r in rows} - missing


class DetectionDataset(Dataset):
    """Keyframes of the given scenes from the detection index (detect.index)."""

    def __init__(self, index: Path, scenes: list[str] | None = None, train: bool = True,
                 n_sweeps: int = 10, layout: str = "4", seed: int = 0):
        table = pq.read_table(index)
        rows = table.to_pylist()
        wanted = None if scenes is None else set(scenes)
        self.rows = [r for r in rows if wanted is None or r["scene_name"] in wanted]
        self.root = Path(os.environ["NUSCENES_ROOT"])
        self.train, self.n_sweeps, self.seed = train, n_sweeps, seed
        self.heads = heads(layout)
        self.grid = self.heads[0][0]  # the input grid is the same for every head
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def boxes(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Training boxes: annotated with at least one lidar or radar point."""
        r = self.rows[i]
        boxes = np.asarray(r["boxes"], dtype=np.float32).reshape(-1, 9)
        labels = np.asarray(r["labels"], dtype=np.int64)
        keep = np.asarray(r["num_pts"]) > 0
        return boxes[keep], labels[keep]

    def points(self, i: int) -> np.ndarray:
        return load_points(self.rows[i], self.root, self.n_sweeps)

    def __getitem__(self, key: int | tuple[int, int]) -> dict:
        """key: an index, or (index, epoch) from detect.dist.ShardedBatchSampler, which seeds
        the augmentation by epoch (self.epoch, set in the main process, never reaches
        persistent DataLoader workers)."""
        i, epoch = key if isinstance(key, tuple) else (key, self.epoch)
        points = self.points(i)
        boxes, labels = self.boxes(i)
        if self.train:
            rng = np.random.default_rng((self.seed, epoch, i))
            points, boxes = augment(points, boxes, rng)
        return {"points": torch.from_numpy(crop(points, self.grid)), "index": i,
                "targets": [{k: torch.from_numpy(v) for k, v in targets(boxes, labels, g, c).items()}
                            for g, c in self.heads]}


def collate(batch: list[dict]) -> dict:
    """Points of all samples in one (P, 6) tensor, the first column the sample's batch slot;
    each head's targets stacked."""
    pts = [torch.cat([torch.full((len(b["points"]), 1), n, dtype=torch.float32), b["points"]], 1)
           for n, b in enumerate(batch)]
    return {"points": torch.cat(pts), "index": torch.tensor([b["index"] for b in batch]),
            "targets": [{k: torch.stack([b["targets"][h][k] for b in batch]) for k in t}
                        for h, t in enumerate(batch[0]["targets"])]}


class SyntheticDetection(DetectionDataset):
    """A tiny deterministic stand-in for nuScenes: a few boxes per sample, points on their
    surfaces plus ground clutter, all drawn from (seed, index). For the distributed and
    resume tests (tests/test_ddp.py) and `detect.train --fixture N`; no data on disk."""

    def __init__(self, n: int = 32, train: bool = True, layout: str = "4", seed: int = 0,
                 extent: float = 51.2, points_per_box: int = 64, clutter: int = 512):
        self.n, self.train, self.seed, self.extent = n, train, seed, extent
        self.points_per_box, self.clutter = points_per_box, clutter
        self.heads = heads(layout, extent)
        self.grid = self.heads[0][0]
        self.epoch = 0
        self.rows = [{"sample_token": f"synthetic-{i}"} for i in range(n)]

    def _scene(self, i: int):
        rng = np.random.default_rng((10_000 + self.seed, i))
        m = int(rng.integers(2, 6))
        labels = rng.integers(0, len(CLASSES), m)
        e = self.extent * 0.8
        boxes = np.column_stack([rng.uniform(-e, e, (m, 2)), rng.uniform(-1.5, 0, m),
                                 rng.uniform(0.6, 2.5, m), rng.uniform(0.6, 5, m),
                                 rng.uniform(1, 2, m), rng.uniform(-np.pi, np.pi, m),
                                 rng.normal(0, 2, (m, 2))]).astype(np.float32)
        return rng, boxes, labels

    def boxes(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        _, boxes, labels = self._scene(i)
        return boxes, labels

    def points(self, i: int) -> np.ndarray:
        rng, boxes, _ = self._scene(i)
        parts = []
        for x, y, z, w, l, h, yaw, *_ in boxes:
            local = rng.uniform(-0.5, 0.5, (self.points_per_box, 3)) * (l, w, h)
            c, s = np.cos(yaw), np.sin(yaw)
            parts.append(np.column_stack([local[:, 0] * c - local[:, 1] * s + x,
                                          local[:, 0] * s + local[:, 1] * c + y, local[:, 2] + z]))
        e = self.extent
        parts.append(np.column_stack([rng.uniform(-e, e, (self.clutter, 2)),
                                      rng.uniform(-2, -1.5, self.clutter)]))
        xyz = np.concatenate(parts)
        return np.column_stack([xyz, rng.uniform(0, 1, len(xyz)),
                                rng.integers(0, 10, len(xyz)) * 0.05]).astype(np.float32)
