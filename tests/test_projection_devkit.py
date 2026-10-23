"""Golden test: our lidar→camera projection vs nuscenes-devkit's map_pointcloud_to_image.

Needs the dataset and the fixture (`make devkit-fixtures`); skips otherwise, so the unit
tests still run on a machine without nuScenes.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

from autodrive.frames import apply, lidar_to_camera, project, se3
from autodrive.nuscenes_io import load_lidar

load_dotenv()
FIXTURE = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "fixtures" / "devkit_projection.npz"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists() or not os.environ.get("NUSCENES_ROOT"),
    reason="needs nuScenes and `make devkit-fixtures`",
)


def _pairs():
    if not FIXTURE.exists():
        return []
    data = np.load(FIXTURE)
    meta = json.loads(str(data["meta"]))
    return [(m, data[f"uv_{i}"], data[f"depth_{i}"]) for i, m in enumerate(meta)]


def _ours(meta: dict, compensate: bool = True):
    lid, cam = meta["lidar"], meta["camera"]
    pose_lidar = se3(lid["pose_translation"], lid["pose_rotation"])
    pose_cam = se3(cam["pose_translation"], cam["pose_rotation"]) if compensate else pose_lidar
    T = lidar_to_camera(
        se3(lid["cs_translation"], lid["cs_rotation"]), pose_lidar, pose_cam,
        se3(cam["cs_translation"], cam["cs_rotation"]),
    )
    points = load_lidar(Path(os.environ["NUSCENES_ROOT"]) / lid["filename"])[:, :3]
    return project(apply(T, points.astype(np.float64)), np.array(cam["camera_intrinsic"]),
                   cam["width"], cam["height"])


@pytest.mark.parametrize("meta, uv, depth", _pairs(),
                         ids=lambda v: v["camera"]["channel"] if isinstance(v, dict) else "")
def test_matches_devkit(meta, uv, depth):
    # Tolerances aren't 0 because the devkit stores points as float32 between steps, and the
    # global frame has coordinates ~1.7 km where float32 resolves ~0.1 mm. Emulating that
    # rounding reproduces the devkit exactly; our float64 path differs by <= 0.06 px.
    p = _ours(meta)
    assert len(p.uv) == len(uv), "different points survived the depth/image filters"
    assert np.abs(p.uv - uv).max() < 0.1  # pixels
    assert np.abs(p.depth - depth).max() < 1e-3  # metres


def test_skipping_ego_motion_compensation_is_visibly_wrong():
    # On the ~83 ms "next exposure" pairs the car moves, so the shortcut must disagree
    shifts = []
    for meta, uv, _ in _pairs():
        if meta["kind"] != "next_exposure":
            continue
        p = _ours(meta, compensate=False)
        ours_ok = _ours(meta)
        common = p.mask & ours_ok.mask
        shift = np.linalg.norm(
            p.uv[common[p.mask]] - ours_ok.uv[common[ours_ok.mask]], axis=1)
        shifts.append(np.median(shift))
    assert max(shifts) > 1.0, f"median pixel shifts {shifts}: is the car standing still?"
