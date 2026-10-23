"""End-to-end golden test: the *published* training samples reproduce nuscenes-devkit.

This goes through everything M1 built (dlt → dbt → sync → ego-frame points and
compensated T_cam_ego on disk) and checks the result against the devkit's keyframe
projections. Skips unless `make samples` and `make devkit-fixtures` have run.
"""

import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from dotenv import load_dotenv

from autodrive.frames import apply, project

load_dotenv()
OUT = Path(os.environ.get("DATA_OUT", "/nonexistent"))
FIXTURE = OUT / "fixtures" / "devkit_projection.npz"
LATEST = OUT / "samples" / "latest"
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists() or not (LATEST / "manifest.json").exists(),
    reason="needs `make samples` and `make devkit-fixtures`",
)


def _keyframe_pairs():
    if not FIXTURE.exists():
        return []
    data = np.load(FIXTURE)
    meta = json.loads(str(data["meta"]))
    return [(m, data[f"uv_{i}"]) for i, m in enumerate(meta) if m["kind"] == "keyframe"]


def _sample(lidar_token: str) -> tuple[dict, Path]:
    for scene_dir in (LATEST / "scenes").iterdir():
        t = pq.read_table(scene_dir / "samples.parquet",
                          filters=[("sample_id", "=", lidar_token)])
        if t.num_rows:
            return t.to_pylist()[0], scene_dir
    raise LookupError(lidar_token)


@pytest.mark.parametrize("meta, uv", _keyframe_pairs(),
                         ids=lambda v: v["camera"]["channel"] if isinstance(v, dict) else "")
def test_stored_sample_projects_like_devkit(meta, uv):
    row, scene_dir = _sample(meta["lidar"]["token"])
    cam = next(c for c in row["cameras"] if c["channel"] == meta["camera"]["channel"])
    # sync picked the same exposure nuScenes paired with this keyframe
    assert cam["sample_data_token"] == meta["camera"]["token"]
    assert cam["own_exposure"]

    points = np.load(scene_dir / row["lidar_path"])[:, :3].astype(np.float64)
    p = project(apply(np.array(cam["T_cam_ego"]).reshape(4, 4), points),
                np.array(cam["K"]).reshape(3, 3), cam["width"], cam["height"])
    assert len(p.uv) == len(uv)
    assert np.abs(p.uv - uv).max() < 0.1  # float32 ego-frame storage costs ~nothing


def test_manifest_totals_match_files():
    manifest = json.loads((LATEST / "manifest.json").read_text())
    n_rows = sum(pq.read_metadata(d / "samples.parquet").num_rows
                 for d in (LATEST / "scenes").iterdir())
    assert manifest["totals"]["samples"] == n_rows
    assert manifest["dataset_version"] == LATEST.resolve().name
