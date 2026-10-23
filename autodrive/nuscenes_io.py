"""Readers for nuScenes sensor files. Kept apart from frames.py so the math stays I/O-free."""

from pathlib import Path

import numpy as np

# LIDAR_TOP .pcd.bin: flat float32, 5 per point
LIDAR_FIELDS = ("x", "y", "z", "intensity", "ring")


def load_lidar(path: str | Path) -> np.ndarray:
    """(N, 5) float32: x, y, z (lidar frame, metres), intensity, ring index."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, len(LIDAR_FIELDS))
