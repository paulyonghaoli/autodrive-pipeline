"""Failure analysis for the trackers, from the devkit's own events.

    uv run python -m track.analysis greedy kalman [--gallery docs/results/tracking_gallery]

scripts/track_eval_devkit.py saves, per class, every scene's MOTA events at the threshold
the devkit reports MOTA / IDS / FRAG at: MATCH, SWITCH, MISS for each ground-truth box
(including the devkit's interpolated ones), FP for each unmatched track box. This joins
them to the ground truth in DuckDB (int_keyframe_boxes: lidar points, every annotated box
of the keyframe) and asks three questions, each answered with numbers and scene-bootstrap
intervals:

1. Crowds: is a pedestrian more likely to be in an identity switch when another one is
   close? Binned by distance to the nearest other annotated pedestrian, as the M5 failure
   gallery binned detector recall (< 1 m, 1-2 m, >= 2 m).
2. Occlusion: misses inside a track's span (missed between two matched keyframes, which
   fragment the track), and how many of those boxes have few lidar points, against the
   same share among matched boxes.
3. What a switch is: the new track id was matched to a different object earlier in the
   scene (a swap between objects), it's a track born at that keyframe (the old track was
   lost and a new one started), or neither.

The gallery is bird's-eye only (lidar points and boxes, no camera pixels).
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from dotenv import load_dotenv

CROWD_BINS = ((0.0, 1.0, "< 1 m"), (1.0, 2.0, "1-2 m"), (2.0, np.inf, ">= 2 m"))
FEW_POINTS = 5


def load_events(run_dir: Path) -> dict:
    return json.loads((run_dir / "devkit" / "events_best.json").read_text())


def load_gt(con, scene_tokens: list[str]) -> dict:
    """Every annotated box of the tracking classes in these scenes, by (scene, timestamp)."""
    rows = con.execute("""
        select scene_token, timestamp_us, sample_token, instance_token, detection_name,
               tx, ty, num_lidar_pts, num_radar_pts
        from intermediate.int_keyframe_boxes
        where scene_token in (select unnest(?)) and detection_name in
              ('bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'trailer', 'truck')
    """, [scene_tokens]).fetchall()
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[(r[0], int(r[1]))].append(r[2:])
    samples = {(s, int(t)): tok for s, t, tok in con.execute(
        "select scene_token, timestamp_us, sample_token from staging.stg_sample "
        "where scene_token in (select unnest(?))", [scene_tokens]).fetchall()}
    names = dict(con.execute("select scene_token, scene_name from staging.stg_scene").fetchall())
    return {"by_frame": by_frame, "samples": samples, "scene_names": names}


def object_rows(events: dict, gt: dict, cls: str) -> list[dict]:
    """One row per ground-truth occurrence (MATCH / SWITCH / MISS) of the class, with the
    nearest other same-class annotated box and the box's lidar points (None: no
    annotation at that keyframe, i.e. an interpolated box)."""
    out = []
    for scene, evs in events[cls]["scenes"].items():
        for e in evs:
            if e["oid"] is None:
                continue
            frame = gt["by_frame"].get((scene, e["t"]), [])
            same = [r for r in frame if r[2] == cls]
            me = [r for r in same if r[1] == e["oid"]]
            if me:
                xy = np.array(me[0][3:5])
                pts = me[0][5]
            else:
                xy, pts = None, None
            others = np.array([r[3:5] for r in same if r[1] != e["oid"]]).reshape(-1, 2)
            near = (float(np.min(np.linalg.norm(others - xy, axis=1)))
                    if xy is not None and len(others) else np.inf)
            out.append({"scene": scene, "t": e["t"], "oid": e["oid"], "hid": e["hid"],
                        "type": e["type"], "near": near, "lidar_pts": pts})
    return out


def switch_kinds(events: dict, cls: str) -> dict[tuple, str]:
    """(scene, t, oid) of each SWITCH -> 'swap' (the new id was on another object before),
    'rebirth' (the new id's first keyframe), or 'other' (an older id coming back)."""
    kinds = {}
    for scene, evs in events[cls]["scenes"].items():
        first_seen, hid_objects = {}, defaultdict(set)
        for e in sorted(evs, key=lambda e: e["t"]):
            h = e["hid"]
            if h is None:
                continue
            first_seen.setdefault(h, e["t"])
            if e["type"] == "SWITCH":
                prior = hid_objects[h] - {e["oid"]}
                kinds[(scene, e["t"], e["oid"])] = ("swap" if prior else
                                                    "rebirth" if first_seen[h] == e["t"] else
                                                    "other")
            if e["oid"] is not None and e["type"] in ("MATCH", "SWITCH"):
                hid_objects[h].add(e["oid"])
    return kinds


def gap_misses(rows: list[dict]) -> list[dict]:
    """Misses strictly between an object's first and last matched keyframe."""
    by_obj = defaultdict(list)
    for r in rows:
        by_obj[(r["scene"], r["oid"])].append(r)
    out = []
    for rs in by_obj.values():
        rs.sort(key=lambda r: r["t"])
        hit = [i for i, r in enumerate(rs) if r["type"] != "MISS"]
        if len(hit) >= 2:
            out += [r for r in rs[hit[0] + 1:hit[-1]] if r["type"] == "MISS"]
    return out


def bootstrap_share(groups: dict[str, list[tuple[float, float]]], n: int = 1000,
                    seed: int = 0) -> tuple[float, float]:
    """95% interval of sum(num)/sum(den) over scenes resampled with replacement.
    groups: scene -> [(num, den), ...]."""
    rng = np.random.default_rng(seed)
    scenes = sorted(groups)
    nd = np.array([np.sum(groups[s], axis=0) if groups[s] else (0.0, 0.0) for s in scenes])
    reps = []
    for _ in range(n):
        c = np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes))
        num, den = c @ nd
        reps.append(num / den if den else np.nan)
    return float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def ratio_interval(rows: list[dict], a, b, n: int = 1000, seed: int = 0):
    """Switch rate in bin a / switch rate in bin b, scene bootstrap."""
    scenes = sorted({r["scene"] for r in rows})
    ix = {s: i for i, s in enumerate(scenes)}
    cnt = np.zeros((len(scenes), 4))  # switches a, boxes a, switches b, boxes b
    for r in rows:
        for k, (lo, hi) in enumerate((a, b)):
            if lo <= r["near"] < hi:
                cnt[ix[r["scene"]], 2 * k + 1] += 1
                cnt[ix[r["scene"]], 2 * k] += r["type"] == "SWITCH"
    rng = np.random.default_rng(seed)

    def ratio(c):
        return (c[0] / c[1]) / (c[2] / c[3]) if c[1] and c[2] and c[3] else np.nan

    point = ratio(cnt.sum(0))
    reps = [ratio(np.bincount(rng.integers(0, len(scenes), len(scenes)),
                              minlength=len(scenes)) @ cnt) for _ in range(n)]
    return point, float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))


def crowd_table(rows: list[dict]) -> list[dict]:
    out = []
    for lo, hi, label in CROWD_BINS:
        rs = [r for r in rows if lo <= r["near"] < hi]
        g = defaultdict(list)
        for r in rs:
            g[r["scene"]].append((r["type"] == "SWITCH", 1.0))
        gm = defaultdict(list)
        for r in rs:
            gm[r["scene"]].append((r["type"] == "MISS", 1.0))
        out.append({"bin": label, "boxes": len(rs),
                    "switches": sum(r["type"] == "SWITCH" for r in rs),
                    "switch_rate": np.mean([r["type"] == "SWITCH" for r in rs]) if rs else np.nan,
                    "switch_ci": bootstrap_share(g) if rs else (np.nan, np.nan),
                    "miss_rate": np.mean([r["type"] == "MISS" for r in rs]) if rs else np.nan,
                    "miss_ci": bootstrap_share(gm) if rs else (np.nan, np.nan)})
    return out


def occlusion_table(rows: list[dict]) -> dict:
    gaps = gap_misses(rows)
    matched = [r for r in rows if r["type"] != "MISS"]

    def few(rs):
        known = [r for r in rs if r["lidar_pts"] is not None]
        g = defaultdict(list)
        for r in rs:
            g[r["scene"]].append((r["lidar_pts"] is None or r["lidar_pts"] <= FEW_POINTS, 1.0))
        return {"boxes": len(rs), "interpolated": len(rs) - len(known),
                "few_points": sum(r["lidar_pts"] <= FEW_POINTS for r in known),
                "share_few_or_interp": (np.mean([r["lidar_pts"] is None or
                                                 r["lidar_pts"] <= FEW_POINTS for r in rs])
                                        if rs else np.nan),
                "ci": bootstrap_share(g) if rs else (np.nan, np.nan)}
    return {"gap_misses": few(gaps), "matched": few(matched)}


def analyse(run: str, gt: dict, events: dict) -> dict:
    res = {"run": run, "classes": {}}
    for cls in events:
        rows = object_rows(events, gt, cls)
        kinds = switch_kinds(events, cls)
        k = defaultdict(int)
        for v in kinds.values():
            k[v] += 1
        res["classes"][cls] = {"threshold": events[cls]["threshold"],
                               "switches": sum(r["type"] == "SWITCH" for r in rows),
                               "switch_kinds": dict(k),
                               "occlusion": occlusion_table(rows)}
        if cls == "pedestrian":
            res["classes"][cls]["crowd"] = crowd_table(rows)
            res["classes"][cls]["crowd_ratio"] = ratio_interval(rows, (0, 1), (2, np.inf))
    return res


def markdown(results: list[dict]) -> str:
    L = []
    names = [r["run"] for r in results]
    L += ["**Identity switches by kind** (at each class's reported threshold)", "",
          "| class | " + " | ".join(f"{n}: IDS (swap / rebirth / other)" for n in names) + " |",
          "|---|" + "---|" * len(names)]
    for cls in results[0]["classes"]:
        cells = []
        for r in results:
            c = r["classes"].get(cls)
            k = c["switch_kinds"] if c else {}
            cells.append(f"{c['switches']} ({k.get('swap', 0)} / {k.get('rebirth', 0)} / "
                         f"{k.get('other', 0)})" if c else "")
        L.append(f"| {cls} | " + " | ".join(cells) + " |")
    L += ["", "**Pedestrians: switch and miss rate by distance to the nearest other pedestrian**",
          "", "| nearest | " + " | ".join(f"{n}: boxes, switch rate, miss rate" for n in names)
          + " |", "|---|" + "---|" * len(names)]
    for i, (_, _, label) in enumerate(CROWD_BINS):
        cells = []
        for r in results:
            b = r["classes"]["pedestrian"]["crowd"][i]
            cells.append(f"{b['boxes']}, {100 * b['switch_rate']:.2f}% "
                         f"[{100 * b['switch_ci'][0]:.2f}, {100 * b['switch_ci'][1]:.2f}], "
                         f"{100 * b['miss_rate']:.1f}% [{100 * b['miss_ci'][0]:.1f}, "
                         f"{100 * b['miss_ci'][1]:.1f}]")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("| switch rate < 1 m ÷ >= 2 m | " + " | ".join(
        "{:.1f}× [{:.1f}, {:.1f}]".format(*r["classes"]["pedestrian"]["crowd_ratio"])
        for r in results) + " |")
    L += ["", (f"**Misses inside a track's span: share with <= {FEW_POINTS} lidar points or "
               "interpolated (no annotation with points)**"), "",
          "| class | " + " | ".join(f"{n}: gap misses, share [CI] (matched boxes' share)"
                                   for n in names) + " |", "|---|" + "---|" * len(names)]
    for cls in results[0]["classes"]:
        cells = []
        for r in results:
            o = r["classes"][cls]["occlusion"]
            g, m = o["gap_misses"], o["matched"]
            cells.append(f"{g['boxes']}, {100 * g['share_few_or_interp']:.0f}% "
                         f"[{100 * g['ci'][0]:.0f}, {100 * g['ci'][1]:.0f}] "
                         f"({100 * m['share_few_or_interp']:.0f}%)")
        L.append(f"| {cls} | " + " | ".join(cells) + " |")
    return "\n".join(L)


# ---------------------------------------------------------------------------- gallery


def pick_examples(events: dict, gt: dict, run: str, k: int = 2) -> list[dict]:
    """Pedestrian swaps in crowds, and car / pedestrian switches after a gap (rebirths):
    the scenes with the most of each, one example per scene."""
    picks = []
    ped = object_rows(events, gt, "pedestrian")
    kinds = switch_kinds(events, "pedestrian")
    crowd = [r for r in ped if r["type"] == "SWITCH" and r["near"] < 1.0
             and kinds.get((r["scene"], r["t"], r["oid"])) == "swap"]
    for cls in ("car", "pedestrian"):
        rows = object_rows(events, gt, cls)
        kk = switch_kinds(events, cls)
        gaps = {(g["scene"], g["oid"]) for g in gap_misses(rows)}
        lost = [r for r in rows if r["type"] == "SWITCH"
                and kk.get((r["scene"], r["t"], r["oid"])) == "rebirth"
                and (r["scene"], r["oid"]) in gaps]
        picks += [dict(r, kind=f"{cls}: lost and re-born", cls=cls)
                  for r in _one_per_scene(lost, k)]
    picks = [dict(r, kind="pedestrian: swap in a crowd", cls="pedestrian")
             for r in _one_per_scene(crowd, k)] + picks
    return [dict(p, run=run, threshold=events[p["cls"]]["threshold"]) for p in picks]


def _one_per_scene(rows, k):
    by = defaultdict(list)
    for r in rows:
        by[r["scene"]].append(r)
    best = sorted(by.values(), key=len, reverse=True)[:k]
    return [rs[len(rs) // 2] for rs in best]


def draw(example: dict, tracks: dict, gt: dict, index: dict, root: Path, out: Path,
         window: float | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from detect.data import load_points

    scene, t0 = example["scene"], example["t"]
    window = window or (10.0 if example["cls"] == "pedestrian" else 25.0)
    times = sorted(t for (s, t) in gt["samples"] if s == scene)
    i0 = times.index(t0)
    span = times[max(0, i0 - 3):i0 + 4]
    me = [r for r in gt["by_frame"].get((scene, t0), []) if r[1] == example["oid"]]
    if not me:  # interpolated: centre on the nearest annotated keyframe of the object
        for t in sorted(span, key=lambda t: abs(t - t0)):
            me = [r for r in gt["by_frame"].get((scene, t), []) if r[1] == example["oid"]]
            if me:
                break
    cx, cy = me[0][3], me[0][4]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    row = index[gt["samples"][(scene, t0)]]
    pts = load_points(row, root, 1)
    T = np.asarray(row["T_global_ego"]).reshape(4, 4)
    g = pts[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
    # above the ground (ego frame z ~ 0 at the road) and below 3 m
    near = ((np.abs(g[:, 0] - cx) < window) & (np.abs(g[:, 1] - cy) < window)
            & (pts[:, 2] > 0.3) & (pts[:, 2] < 3.0))
    ax.scatter(g[near, 0] - cx, g[near, 1] - cy, s=1.0, c="0.7", lw=0, zorder=1)
    # ground truth tracks of the class (black), the example's object thick
    paths = defaultdict(list)
    for t in span:
        for r in gt["by_frame"].get((scene, t), []):
            if r[2] == example["cls"]:
                paths[r[1]].append((t, r[3] - cx, r[4] - cy))
    for oid, p in paths.items():
        p = np.array([q[1:] for q in p])
        if np.all(np.abs(p) > window, axis=1).all():
            continue
        me_ = oid == example["oid"]
        ax.plot(p[:, 0], p[:, 1], "-o", color="crimson" if me_ else "k", lw=2.4 if me_ else 0.8,
                ms=4 if me_ else 2.5, zorder=3 if me_ else 2)
    # predicted tracks (one colour each) over the same keyframes, only those the devkit
    # counts at the reported threshold (a track's score is its mean box score)
    scores = defaultdict(list)
    for t in times:
        for b in tracks.get(gt["samples"].get((scene, t)), []):
            if b["tracking_name"] == example["cls"]:
                scores[b["tracking_id"]].append(b["tracking_score"])
    counted = {h for h, v in scores.items() if np.mean(v) >= example["threshold"]}
    cmap = plt.get_cmap("tab10")
    colour = {}
    for t in span:
        tok = gt["samples"].get((scene, t))
        for b in tracks.get(tok, []):
            if b["tracking_name"] != example["cls"] or b["tracking_id"] not in counted:
                continue
            x, y = b["translation"][0] - cx, b["translation"][1] - cy
            if abs(x) > window or abs(y) > window:
                continue
            c = colour.setdefault(b["tracking_id"], cmap(len(colour) % 10))
            ax.scatter(x, y, s=60 if t == t0 else 22, color=c, marker="s",
                       edgecolor="k" if t == t0 else "none", zorder=4, alpha=0.9)
    ax.set_xlim(-window, window)
    ax.set_ylim(-window, window)
    ax.set_aspect("equal")
    ax.set_xlabel("m (global x, centred on the object)")
    ax.annotate("switch" if example["type"] == "SWITCH" else example["type"].lower(),
                (0, 0), (window * 0.35, -window * 0.6), fontsize=9, color="crimson",
                arrowprops={"arrowstyle": "->", "color": "crimson"})
    ax.set_title(f"{example['run']} · {example['kind']}\n{gt['scene_names'].get(scene, scene)}, "
                 f"keyframe {i0} of {len(times)}, {len(span)} keyframes shown. Red: the object; "
                 f"black: other ground truth;\nsquares: tracks at score >= "
                 f"{example['threshold']:.2f}, one colour per id, outlined at the switch keyframe",
                 fontsize=8)
    name = (f"{example['run']}-{example['kind'].split(':')[0]}-"
            f"{example['kind'].split(': ')[1].split()[0]}-{gt['scene_names'].get(scene, scene)}.png")
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=110)
    plt.close(fig)
    return out / name


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--gallery", help="write BEV examples here")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args(argv)
    root = Path(os.environ["DATA_OUT"]) / "track_runs"
    con = duckdb.connect(args.db, read_only=True)
    events = {r: load_events(root / r) for r in args.runs}
    scenes = sorted({s for ev in events.values() for c in ev.values() for s in c["scenes"]})
    gt = load_gt(con, scenes)
    results = [analyse(r, gt, events[r]) for r in args.runs]
    print(markdown(results))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, default=float))
    if args.gallery:
        import pyarrow.parquet as pq
        cfg = json.loads((root / args.runs[0] / "config.json").read_text())
        det_cfg = json.loads((Path(os.environ["DATA_OUT"]) / "detect_runs" / cfg["detections"]
                              / "config.json").read_text())
        index = {r["sample_token"]: r for r in pq.read_table(
            det_cfg["index"], columns=["sample_token", "lidar_paths", "T_key_lidar",
                                       "time_lag_s", "T_global_ego"]).to_pylist()}
        data_root = Path(os.environ["NUSCENES_ROOT"])
        for r in args.runs:
            tracks = json.loads((root / r / "results.json").read_text())["results"]
            for ex in pick_examples(events[r], gt, r):
                print(draw(ex, tracks, gt, index, data_root, Path(args.gallery)))


if __name__ == "__main__":
    main()
