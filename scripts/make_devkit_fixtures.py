"""Reference lidar→camera projections from nuscenes-devkit, for tests/test_projection_devkit.py.

Runs in an isolated env (`make devkit-fixtures`): the devkit pins numpy<2, so it can't be
imported by the project. Writes $DATA_OUT/fixtures/devkit_projection.npz, outside the repo
(it's derived from nuScenes data, which isn't redistributable).

For each pair it stores the devkit's output (pixels + depth) *and* the raw inputs it used
(file path, calibration, ego poses, intrinsics), so the test checks our math against the
devkit's without needing DuckDB or the devkit installed.

Pairs: per scene, one moving keyframe × 6 cameras, plus CAM_FRONT's *next* exposure (~83 ms
after the keyframe), where ego-motion compensation matters most.
"""

import json
import os
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes

CAMERAS = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
           "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT"]
N_SCENES = 3
KEYFRAME_INDEX = 20  # mid-scene, so the car is usually moving


def sensor_record(nusc: NuScenes, sd_token: str) -> dict:
    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    return {
        "token": sd_token,
        "channel": nusc.get("sensor", cs["sensor_token"])["channel"],
        "filename": sd["filename"],
        "timestamp_us": sd["timestamp"],
        "width": sd["width"],
        "height": sd["height"],
        "cs_translation": cs["translation"],
        "cs_rotation": cs["rotation"],
        "camera_intrinsic": cs["camera_intrinsic"],
        "pose_translation": pose["translation"],
        "pose_rotation": pose["rotation"],
    }


def main() -> None:
    root = os.environ["NUSCENES_ROOT"]
    out = Path(os.environ["DATA_OUT"]) / "fixtures" / "devkit_projection.npz"
    nusc = NuScenes(os.environ.get("NUSCENES_VERSION", "v1.0-mini"), dataroot=root,
                    verbose=False)

    pairs = []
    for scene in nusc.scene[:N_SCENES]:
        sample = nusc.get("sample", scene["first_sample_token"])
        for _ in range(KEYFRAME_INDEX):
            sample = nusc.get("sample", sample["next"])
        lidar = sample["data"]["LIDAR_TOP"]
        pairs += [(lidar, sample["data"][cam], "keyframe") for cam in CAMERAS]
        next_front = nusc.get("sample_data", sample["data"]["CAM_FRONT"])["next"]
        pairs.append((lidar, next_front, "next_exposure"))

    arrays, meta = {}, []
    for i, (lidar_token, cam_token, kind) in enumerate(pairs):
        points, depth, _ = nusc.explorer.map_pointcloud_to_image(lidar_token, cam_token)
        arrays[f"uv_{i}"] = points[:2].T.astype(np.float64)
        arrays[f"depth_{i}"] = np.asarray(depth, dtype=np.float64)
        meta.append({"kind": kind, "lidar": sensor_record(nusc, lidar_token),
                     "camera": sensor_record(nusc, cam_token)})

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    print(f"wrote {len(pairs)} pairs to {out}")


if __name__ == "__main__":
    main()
