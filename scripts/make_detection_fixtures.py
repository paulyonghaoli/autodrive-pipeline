"""Reference detection scores from nuscenes-devkit, for tests/test_detect_metric_devkit.py.

Runs in the isolated devkit env (`make devkit-detection-fixtures`; the devkit pins numpy<2).

1. Writes detect/splits.json: the official scene splits (train/val/mini_train/mini_val...)
   copied from the devkit's nuscenes/utils/splits.py, so the project doesn't import it.
2. Makes deterministic noisy predictions for the mini_val keyframes from the ground truth
   (jittered boxes, dropped boxes, wrong attributes, random false positives), scores them
   with the devkit's DetectionEval, and writes both to $DATA_OUT/fixtures/devkit_detection/
   (outside the repo: derived from nuScenes data, which isn't redistributable).
"""

import json
import os
from pathlib import Path

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.detection.evaluate import DetectionEval
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from pyquaternion import Quaternion

ATTRS = {"car": ["vehicle.moving", "vehicle.parked", "vehicle.stopped"],
         "pedestrian": ["pedestrian.moving", "pedestrian.standing", "pedestrian.sitting_lying_down"],
         "bicycle": ["cycle.with_rider", "cycle.without_rider"]}
for c in ["truck", "bus", "trailer", "construction_vehicle"]:
    ATTRS[c] = ATTRS["car"]
ATTRS["motorcycle"] = ATTRS["bicycle"]
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer",
           "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    splits = {k: sorted(v) for k, v in create_splits_scenes().items()}
    (repo / "detect" / "splits.json").write_text(json.dumps(
        {"source": "nuscenes-devkit nuscenes/utils/splits.py (Apache-2.0)", "splits": splits},
        indent=1) + "\n")

    nusc = NuScenes("v1.0-mini", dataroot=os.environ["NUSCENES_ROOT"], verbose=False)
    out = Path(os.environ["DATA_OUT"]) / "fixtures" / "devkit_detection"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    val = set(splits["mini_val"])
    results = {}
    for sample in nusc.sample:
        if nusc.get("scene", sample["scene_token"])["name"] not in val:
            continue
        pose = nusc.get("ego_pose", nusc.get("sample_data", sample["data"]["LIDAR_TOP"])["ego_pose_token"])
        boxes = []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            name = category_to_detection_name(ann["category_name"])
            if name is None or rng.random() < 0.2:
                continue
            vel = nusc.box_velocity(ann_token)[:2]
            vel = np.nan_to_num(vel) + rng.normal(0, 0.5, 2)
            attr = (rng.choice(ATTRS[name]) if name in ATTRS and rng.random() < 0.3 else
                    nusc.get("attribute", ann["attribute_tokens"][0])["name"]
                    if ann["attribute_tokens"] else "")
            yaw = Quaternion(ann["rotation"]).yaw_pitch_roll[0] + rng.normal(0, 0.2)
            boxes.append({
                "sample_token": sample["token"],
                "translation": (np.array(ann["translation"]) + [*rng.normal(0, 0.4, 2), 0]).tolist(),
                "size": (np.array(ann["size"]) * np.exp(rng.normal(0, 0.1, 3))).tolist(),
                "rotation": list(Quaternion(axis=[0, 0, 1], angle=yaw).elements),
                "velocity": vel.tolist(), "detection_name": name,
                "detection_score": float(rng.uniform(0.2, 1.0)), "attribute_name": attr})
        for _ in range(25):  # false positives around the ego vehicle
            name = CLASSES[rng.integers(len(CLASSES))]
            yaw = rng.uniform(-np.pi, np.pi)
            boxes.append({
                "sample_token": sample["token"],
                "translation": (np.array(pose["translation"]) + [*rng.uniform(-55, 55, 2), 0]).tolist(),
                "size": rng.uniform(0.5, 5, 3).tolist(),
                "rotation": list(Quaternion(axis=[0, 0, 1], angle=yaw).elements),
                "velocity": rng.normal(0, 2, 2).tolist(), "detection_name": name,
                "detection_score": float(rng.uniform(0.0, 0.7)),
                "attribute_name": rng.choice(ATTRS[name]) if name in ATTRS else ""})
        results[sample["token"]] = boxes
    submission = {"meta": {"use_lidar": True, "use_camera": False, "use_radar": False,
                           "use_map": False, "use_external": False}, "results": results}
    (out / "pred.json").write_text(json.dumps(submission))
    ev = DetectionEval(nusc, config_factory("detection_cvpr_2019"), str(out / "pred.json"),
                       eval_set="mini_val", output_dir=str(out / "devkit_out"), verbose=False)
    metrics, _ = ev.evaluate()
    (out / "metrics.json").write_text(json.dumps(metrics.serialize(), indent=1))
    print(f"mAP {metrics.mean_ap:.4f}  NDS {metrics.nd_score:.4f}  -> {out}")


if __name__ == "__main__":
    main()
