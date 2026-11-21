"""The official nuScenes tracking evaluation (devkit TrackingEval), plus per-scene counts for
a scene bootstrap.

    make track-eval RUN=greedy          # $DATA_OUT/track_runs/greedy/results.json, trainval val
    make devkit-tracking-fixtures       # noisy ground-truth tracks on mini_val, for the tests

Runs in an isolated env with the devkit's tracking dependencies: nuscenes-devkit 1.2.0,
motmetrics 1.4.0 (what devkit 1.2.0's MOTAccumulatorCustom is written for; 1.1.3 fails in
it), pandas < 2.2, numpy < 2.

The metric numbers are the devkit's own: TrackingEval.main() unchanged, writing
metrics_summary.json and metrics_details.json. What this adds, without changing any of its
logic:

- The devkit scores each scene into its own MOTAccumulator and merges them. A wrapper around
  MOTAccumulatorCustom.merge_event_dataframes keeps the per-scene event tables, and from
  them each scene's counts at each recall threshold: matches, switches, false positives,
  misses, summed match distance, frames, fragmentations, mostly tracked / lost. Every count
  is checked to sum to the devkit's own total at every threshold before it's written
  (per_scene_counts.json). AMOTA, AMOTP, MOTA, IDS... are sums of these, so
  track.bootstrap can rescore any resampling of scenes without the devkit.
- At each class's best-MOTA threshold (the one the devkit reports MOTA, IDS, FRAG at), the
  scene-level events with their timestamps (events_best.json), for the failure analysis.
"""

import argparse
import json
import os
import typing
from pathlib import Path

import numpy as np
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.tracking import evaluate as devkit_evaluate
from nuscenes.eval.tracking.algo import TrackingEvaluation
from nuscenes.eval.tracking.mot import MOTAccumulatorCustom

COUNTS = ("matches", "switches", "fp", "misses", "objects", "dist_sum", "frames", "frag", "mt", "ml")

_per_scene_events: list = []
_merge = MOTAccumulatorCustom.merge_event_dataframes


def _recording_merge(dfs, *args, **kwargs):
    _per_scene_events.append([d.events if isinstance(d, MOTAccumulatorCustom) else d
                              for d in dfs])
    return _merge(dfs, *args, **kwargs)


MOTAccumulatorCustom.merge_event_dataframes = staticmethod(_recording_merge)


def scene_counts(df) -> dict:
    """One scene's events -> the counts the devkit's metrics are built from (motmetrics
    1.1.3 and nuscenes.eval.tracking.metrics definitions)."""
    noraw = df[~df.Type.isin(["RAW", "TRANSFER", "ASCEND", "MIGRATE"])]
    t = noraw.Type.astype(str).values
    out = {"matches": int((t == "MATCH").sum()), "switches": int((t == "SWITCH").sum()),
           "fp": int((t == "FP").sum()), "misses": int((t == "MISS").sum()),
           # MOTP's numerator: matches and switches. motmetrics 1.4.0 also logs TRANSFER /
           # ASCEND / MIGRATE events with distances; its noraw view (and so the devkit) drops them
           "dist_sum": float(np.nansum(noraw.D.values[np.isin(t, ["MATCH", "SWITCH"])])),
           "frames": int(df.index.get_level_values(0).unique().shape[0])}
    out["objects"] = out["matches"] + out["switches"] + out["misses"]
    frag = mt = ml = 0
    objs = noraw[noraw.OId.notna()]
    for _, dfo in objs.groupby("OId", sort=False):
        miss = (dfo.Type.astype(str).values == "MISS")
        ratio = (~miss).sum() / len(miss)  # as motmetrics divides (1 - mean rounds at 0.2)
        mt += ratio >= 0.8
        ml += ratio < 0.2
        hit = np.flatnonzero(~miss)
        if len(hit):
            span = miss[hit[0]:hit[-1] + 1].astype(int)
            frag += int((np.diff(span) == 1).sum())
    out.update(frag=int(frag), mt=int(mt), ml=int(ml))
    return out


class RecordingEvaluation(TrackingEvaluation):
    instances: typing.ClassVar[list] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.per_threshold: dict[float, list[dict]] = {}
        RecordingEvaluation.instances.append(self)

    def accumulate_threshold(self, threshold=None):
        acc, scores = super().accumulate_threshold(threshold)
        if threshold is not None:
            self.per_threshold[threshold] = [scene_counts(df) for df in _per_scene_events[-1]]
        _per_scene_events.clear()
        return acc, scores

    def frame_timestamps(self, scene_id, threshold: float) -> list[int]:
        """The devkit's frame ids within a scene: its timestamps with any box of the class
        (GT, or predictions at or above the threshold), in order (algo.accumulate_threshold)."""
        out = []
        for ts, gt in self.tracks_gt[scene_id].items():
            pred = self.tracks_pred[scene_id][ts]
            if any(b.tracking_name == self.class_name for b in gt) or any(
                    b.tracking_name == self.class_name and b.tracking_score >= threshold
                    for b in pred):
                out.append(ts)
        return out


devkit_evaluate.TrackingEvaluation = RecordingEvaluation


def check_totals(ev: RecordingEvaluation, md) -> None:
    """Per-scene counts must add up to the devkit's own numbers at every threshold."""
    conf = np.array(md.confidence, dtype=float)
    for k, thr in enumerate(conf):
        if np.isnan(thr):
            continue
        tot = {c: sum(s[c] for s in ev.per_threshold[thr]) for c in COUNTS}
        for ours, theirs in (("matches", "tp"), ("fp", "fp"), ("misses", "fn"),
                             ("switches", "ids"), ("frag", "frag"), ("mt", "mt"),
                             ("ml", "ml"), ("objects", "gt")):
            assert tot[ours] == md.get_metric(theirs)[k], (ev.class_name, thr, ours)
        motp = tot["dist_sum"] / max(tot["matches"] + tot["switches"], 1)
        assert np.isclose(motp, md.get_metric("motp")[k], equal_nan=True), (
            ev.class_name, thr, motp, md.get_metric("motp")[k], tot)
        faf = tot["fp"] / tot["frames"] * 100
        assert np.isclose(faf, md.get_metric("faf")[k]), (ev.class_name, thr)


def best_events(ev: RecordingEvaluation, threshold: float) -> dict:
    """Scene-level events at the class's reported threshold, frames as timestamps."""
    scene_ids = list(ev.tracks_gt.keys())
    out = {}
    TrackingEvaluation.accumulate_threshold(ev, threshold)  # the merge wrapper keeps the scenes
    for scene_id, df in zip(scene_ids, _per_scene_events[-1]):
        ts = ev.frame_timestamps(scene_id, threshold)
        noraw = df[~df.Type.isin(["RAW", "TRANSFER", "ASCEND", "MIGRATE"])]
        frame = noraw.index.get_level_values(0).values
        out[scene_id] = [{"t": int(ts[f]), "type": str(ty),
                          "oid": None if not isinstance(o, str) else o,
                          "hid": None if not isinstance(h, str) else h,
                          "d": None if np.isnan(d) else float(d)}
                         for f, ty, o, h, d in zip(frame, noraw.Type.astype(str), noraw.OId,
                                                   noraw.HId, noraw.D)]
    _per_scene_events.clear()
    return out


def evaluate(result_path: Path, out_dir: Path, version: str, dataroot: str, eval_set: str,
             events: bool = True) -> dict:
    cfg = config_factory("tracking_nips_2019")
    ev = devkit_evaluate.TrackingEval(config=cfg, result_path=str(result_path),
                                      eval_set=eval_set, output_dir=str(out_dir),
                                      nusc_version=version, nusc_dataroot=dataroot,
                                      verbose=False)
    summary = ev.main(render_curves=False)
    details = json.loads((out_dir / "metrics_details.json").read_text())
    scenes = list(ev.tracks_gt.keys())
    per_class, ev_best = {}, {}
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    for rec in RecordingEvaluation.instances:
        md = TrackingMetricData.deserialize(details[rec.class_name])
        if not rec.per_threshold:
            per_class[rec.class_name] = None
            continue
        check_totals(rec, md)
        conf = [None if np.isnan(c) else float(c) for c in md.confidence]
        per_class[rec.class_name] = {
            "thresholds": conf, "recall_hypo": list(map(float, md.recall_hypo)),
            "counts": [None if c is None else {k: [s[k] for s in rec.per_threshold[c]]
                                               for k in COUNTS} for c in conf]}
        mota = np.array(md.mota, dtype=float)
        if events and not np.all(np.isnan(mota)):
            best = conf[int(np.nanargmax(mota))]
            ev_best[rec.class_name] = {"threshold": best, "scenes": best_events(rec, best)}
    (out_dir / "per_scene_counts.json").write_text(json.dumps(
        {"scene_tokens": scenes, "classes": per_class}))
    if events:
        (out_dir / "events_best.json").write_text(json.dumps(ev_best))
    return summary


def fixture(version: str, dataroot: str, out_dir: Path) -> Path:
    """Noisy tracks from mini_val's ground truth: dropped boxes, jitter, identity swaps
    between neighbours, broken tracks, and false-positive tracks. Deterministic."""
    from nuscenes.eval.tracking.utils import category_to_tracking_name
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version, dataroot=dataroot, verbose=False)
    rng = np.random.default_rng(0)
    val = set(create_splits_scenes()["mini_val"])
    results = {}
    for scene in nusc.scene:
        if scene["name"] not in val:
            continue
        renamed = {}
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            boxes = []
            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                name = category_to_tracking_name(ann["category_name"])
                if name is None or rng.random() < 0.15:
                    continue
                inst = ann["instance_token"]
                if rng.random() < 0.02:  # break the track: a new id from here on
                    renamed[inst] = f"{inst}-{rng.integers(1e9)}"
                xyz = np.array(ann["translation"]) + np.r_[rng.normal(0, 0.3, 2), 0]
                boxes.append({"sample_token": token, "translation": xyz.tolist(),
                              "size": ann["size"], "rotation": ann["rotation"],
                              "velocity": [0.0, 0.0], "tracking_id": renamed.get(inst, inst),
                              "tracking_name": name,
                              "tracking_score": float(np.clip(rng.normal(0.6, 0.2), 0.01, 1))})
            # swap ids of two same-class boxes now and then: identity switches
            if len(boxes) > 1 and rng.random() < 0.3:
                i, j = rng.choice(len(boxes), 2, replace=False)
                if boxes[i]["tracking_name"] == boxes[j]["tracking_name"]:
                    boxes[i]["tracking_id"], boxes[j]["tracking_id"] = (
                        boxes[j]["tracking_id"], boxes[i]["tracking_id"])
            pose = nusc.get("ego_pose", nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
                            ["ego_pose_token"])
            for k in range(rng.integers(0, 4)):  # false positives, a short track each
                xyz = np.array(pose["translation"]) + np.r_[rng.uniform(-30, 30, 2), 0]
                boxes.append({"sample_token": token, "translation": xyz.tolist(),
                              "size": [2, 4.5, 1.6], "rotation": [1, 0, 0, 0],
                              "velocity": [0, 0], "tracking_id": f"fp-{rng.integers(1e9)}",
                              "tracking_name": str(rng.choice(["car", "pedestrian"])),
                              "tracking_score": float(rng.uniform(0.01, 0.5))})
            results[token] = boxes
            token = sample["next"]
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "results.json"
    p.write_text(json.dumps({"meta": {"use_camera": False, "use_lidar": True,
                                      "use_radar": False, "use_map": False,
                                      "use_external": False}, "results": results}))
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="?", help="results.json (default: --fixture)")
    ap.add_argument("--out", help="output dir (default: next to results.json)")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--dataroot", default=os.environ.get("NUSCENES_ROOT"))
    ap.add_argument("--eval-set", default="val")
    ap.add_argument("--fixture", action="store_true",
                    help="noisy mini_val ground truth -> $DATA_OUT/fixtures/devkit_tracking")
    args = ap.parse_args()
    if args.fixture:
        out = Path(os.environ["DATA_OUT"]) / "fixtures" / "devkit_tracking"
        result_path = fixture("v1.0-mini", args.dataroot, out)
        summary = evaluate(result_path, out, "v1.0-mini", args.dataroot, "mini_val")
    else:
        result_path = Path(args.results)
        out = Path(args.out) if args.out else result_path.parent / "devkit"
        out.mkdir(parents=True, exist_ok=True)
        summary = evaluate(result_path, out, args.version, args.dataroot, args.eval_set)
    print(json.dumps({k: summary[k] for k in ("amota", "amotp", "mota", "motp", "recall",
                                              "ids", "frag", "fp", "fn", "tp")}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
