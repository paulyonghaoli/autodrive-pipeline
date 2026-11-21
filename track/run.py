"""Run a tracker over a detector run's val predictions; write a nuScenes tracking submission.

    uv run python -m track.run --detections tv-baseline-700-split --tracker greedy
    uv run python -m track.run --detections tv-baseline-700-split --tracker kalman --name kf
    uv run python -m track.run --detections tv-baseline-700-split --detection-submission

Writes $DATA_OUT/track_runs/<name>/results.json (the submission format the devkit's
TrackingEval reads) and config.json. --detection-submission instead writes the detections
themselves in the nuScenes detection submission format, to
$DATA_OUT/track_runs/detections-<run>.json.

Trackers (track.greedy, track.kalman):
  greedy      CenterPoint's: velocity back-projection, greedy closest-centre matching
  kalman      AB3DMOT-style: constant-velocity Kalman filter, Hungarian, min_hits 3, max_age 2,
              tracks started at and updated with the detector's velocity
  kalman-pos  kalman as AB3DMOT has it: position measured only, tracks start at zero velocity
  kalman-mh1  kalman with min_hits 1 (every matched track is output from its first keyframe)
Post-hoc diagnostics (added after seeing kalman's result, not predictions):
  kalman-greedy  kalman with greedy assignment in descending score instead of Hungarian
  kalman-detbox  kalman outputting the matched detection's box, not the filtered state
  kalman-greedy-mh1  both fixes the ablations pointed to: greedy assignment and min_hits 1
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from detect.boxes import default_attribute
from track.frames import Dets, Frame, load_run
from track.greedy import GreedyTracker
from track.kalman import KalmanTracker

TRACKERS = {
    "greedy": lambda: GreedyTracker(),
    "kalman": lambda: KalmanTracker(),
    "kalman-pos": lambda: KalmanTracker(measure_velocity=False),
    "kalman-mh1": lambda: KalmanTracker(min_hits=1),
    # post-hoc diagnostics, added after kalman's result (docs/results/tracking.md)
    "kalman-greedy": lambda: KalmanTracker(assignment="greedy"),
    "kalman-detbox": lambda: KalmanTracker(output="detection"),
    "kalman-greedy-mh1": lambda: KalmanTracker(assignment="greedy", min_hits=1),
}


def quaternion(yaw: float) -> list[float]:
    """(w, x, y, z) of a rotation by yaw about z."""
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def box_json(token: str, d: Dets, i: int) -> dict:
    return {"sample_token": token, "translation": [float(v) for v in d.xyz[i]],
            "size": [float(v) for v in d.wlh[i]], "rotation": quaternion(d.yaw[i]),
            "velocity": [float(v) for v in d.vel[i]]}


def track_scenes(scenes: dict[str, list[Frame]], make_tracker) -> dict[str, list[dict]]:
    """Every keyframe's tracked boxes, in the submission format. One tracker per run, reset
    per scene, so track ids are unique across scenes."""
    tracker = make_tracker()
    results = {}
    for frames in scenes.values():
        tracker.reset()
        prev = None
        for f in frames:
            dt = 0.0 if prev is None else (f.timestamp_us - prev) * 1e-6
            prev = f.timestamp_us
            out, ids = tracker.step(f.dets, dt)
            results[f.token] = [{**box_json(f.token, out, i), "tracking_id": str(ids[i]),
                                 "tracking_name": str(out.name[i]),
                                 "tracking_score": float(out.score[i])}
                                for i in range(len(out))]
    return results


def detection_results(scenes: dict[str, list[Frame]]) -> dict[str, list[dict]]:
    results = {}
    for frames in scenes.values():
        for f in frames:
            d = f.dets
            results[f.token] = [{**box_json(f.token, d, i), "detection_name": str(d.name[i]),
                                 "detection_score": float(d.score[i]),
                                 "attribute_name": default_attribute(
                                     str(d.name[i]), float(np.hypot(*d.vel[i])))}
                                for i in range(len(d))]
    return results


META = {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False,
        "use_external": False}


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detections", default="tv-baseline-700-split", help="detector run")
    ap.add_argument("--tracker", choices=sorted(TRACKERS), default="greedy")
    ap.add_argument("--name", help="run name (default: <tracker>)")
    ap.add_argument("--detection-submission", action="store_true")
    args = ap.parse_args(argv)
    out_root = Path(os.environ["DATA_OUT"]) / "track_runs"
    scenes = load_run(args.detections)
    n_frames = sum(len(f) for f in scenes.values())
    if args.detection_submission:
        p = out_root / f"detections-{args.detections}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"meta": META, "results": detection_results(scenes)}))
        print(f"{n_frames} keyframes, {len(scenes)} scenes -> {p}")
        return
    t0 = time.perf_counter()
    results = track_scenes(scenes, TRACKERS[args.tracker])
    secs = time.perf_counter() - t0
    out = out_root / (args.name or args.tracker)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": META, "results": results}))
    n_boxes = sum(len(v) for v in results.values())
    n_tracks = len({b["tracking_id"] for v in results.values() for b in v})
    (out / "config.json").write_text(json.dumps({
        "detections": args.detections, "tracker": args.tracker, "scenes": len(scenes),
        "keyframes": n_frames, "boxes": n_boxes, "tracks": n_tracks,
        "tracker_seconds": secs, "ms_per_keyframe": 1e3 * secs / n_frames}, indent=1))
    print(f"{args.tracker}: {n_frames} keyframes, {n_boxes} boxes, {n_tracks} tracks, "
          f"{1e3 * secs / n_frames:.2f} ms/keyframe -> {out}")


if __name__ == "__main__":
    main()
