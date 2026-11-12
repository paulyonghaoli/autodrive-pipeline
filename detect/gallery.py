"""Failure gallery: what a trained detector misses, where, and what it looks like.

    uv run python -m detect.gallery tv-baseline-700 [--out docs/results/gallery] [--score 0.3]

Matches each val keyframe's predictions (score >= --score) to its ground truth greedily by
score at 2 m, per class, in the keyframe's ego frame. Writes:
  - recall tables by class × distance, × lidar+radar points, × condition, and pedestrian
    recall by distance to the nearest other pedestrian (the crowd question);
  - for each slice (night pedestrians, crowds, far range, rare classes, rain), the val
    scenes with the lowest recall on it, and for each one image: the worst keyframe in
    bird's-eye view next to the camera that sees the most of its misses.
A real data engine turns these pages into the next round's mining queries.
"""

import argparse
import os
from itertools import pairwise
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pyarrow.parquet as pq
from dotenv import load_dotenv

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

from autodrive.frames import inv_se3, project, se3
from detect.boxes import CLASS_RANGE, CLASSES
from detect.data import load_points
from detect.report import load_run

MATCH_M = 2.0
IMAGE_NOTICE = (
    "> **Images:** each JPEG here is a nuScenes camera image and lidar bird's-eye view with "
    "boxes drawn over it (modified from [nuScenes](https://www.nuscenes.org), Caesar et al., "
    "CVPR 2020, © Motional). Licensed under "
    "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the "
    "[nuScenes Terms of Use](https://www.nuscenes.org/terms-of-use), not under the "
    "repository's code license. Non-commercial use only.")
DIST_BINS = [0, 10, 20, 30, 40, 50]
PTS_BINS = [1, 6, 21, 101, np.inf]  # 1–5, 6–20, 21–100, > 100
NEIGHBOUR_BINS = [0, 1, 2, np.inf]
CAMERAS = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT",
           "CAM_FRONT_LEFT"]
SHOWN = ["car", "pedestrian", "bicycle", "motorcycle", "construction_vehicle", "traffic_cone"]
RARE = {CLASSES.index(c) for c in ("bicycle", "motorcycle", "construction_vehicle")}
PED = CLASSES.index("pedestrian")


def match_frame(gt: np.ndarray, gt_l: np.ndarray, pr: np.ndarray, pr_l: np.ndarray,
                pr_s: np.ndarray, score: float) -> tuple[np.ndarray, np.ndarray]:
    """(matched ground truth, true-positive prediction) flags; predictions under score are
    never true positives."""
    found = np.zeros(len(gt), dtype=bool)
    tp = np.zeros(len(pr), dtype=bool)
    for k in np.argsort(-pr_s, kind="stable"):
        if pr_s[k] < score:
            break
        cand = np.flatnonzero((gt_l == pr_l[k]) & ~found)
        if len(cand) == 0:
            continue
        d = np.hypot(*(gt[cand, :2] - pr[k, :2]).T)
        j = int(np.argmin(d))
        if d[j] < MATCH_M:
            found[cand[j]] = tp[k] = True
    return found, tp


def nearest_same_class(gt: np.ndarray, gt_l: np.ndarray) -> np.ndarray:
    """Distance from each box to the nearest other box of its class (inf if none)."""
    out = np.full(len(gt), np.inf)
    for c in np.unique(gt_l):
        ix = np.flatnonzero(gt_l == c)
        if len(ix) < 2:
            continue
        d = np.hypot(*(gt[ix, None, :2] - gt[None, ix, :2]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        out[ix] = d.min(axis=1)
    return out


def corners(b: np.ndarray) -> np.ndarray:
    """(8, 3) corners of an (x, y, z, w, l, h, yaw) box; first 4 are the bottom face."""
    x, y, z, w, l, h, yaw = b[:7]
    dx = np.array([1, 1, -1, -1]) * l / 2
    dy = np.array([1, -1, -1, 1]) * w / 2
    c, s = np.cos(yaw), np.sin(yaw)
    xy = np.column_stack([x + dx * c - dy * s, y + dx * s + dy * c])
    bottom = np.column_stack([xy, np.full(4, z - h / 2)])
    return np.vstack([bottom, bottom + [0, 0, h]])


def binned(values: np.ndarray, bins: list) -> np.ndarray:
    return np.digitize(values, bins[1:-1])


def frames(run: str, con, score: float) -> list[dict]:
    """One dict per val keyframe: ground truth (as evaluated) with found flags, predictions
    above score with tp flags, and the keyframe's slice features."""
    cfg, tokens, dets = load_run(run)
    index = {r["sample_token"]: r for r in pq.read_table(cfg["index"]).to_pylist()}
    feats = {r[0]: r[1:] for r in con.execute(
        "select k.sample_token, k.scene_name, d.is_night, d.is_rain, k.n_ped_20m, d.description "
        "from mart.fct_keyframe_features k join mart.dim_scene d using (scene_token) "
        "where k.sample_token in (select unnest(?))", [tokens]).fetchall()}
    rng = np.array([CLASS_RANGE[c] for c in CLASSES])
    out = []
    for t, d in zip(tokens, dets):
        r = index[t]
        gt = np.array(r["boxes"], dtype=np.float64).reshape(-1, 9)
        gt_l = np.array(r["labels"], dtype=np.int64)
        pts = np.array(r["num_pts"])
        keep = (pts > 0) & (np.hypot(gt[:, 0], gt[:, 1]) < rng[gt_l])
        gt, gt_l, pts = gt[keep], gt_l[keep], pts[keep]
        pr, pr_l, pr_s = d["boxes"].astype(np.float64), d["labels"].astype(np.int64), d["scores"]
        pk = (pr_s >= score) & (np.hypot(pr[:, 0], pr[:, 1]) < rng[pr_l])
        pr, pr_l, pr_s = pr[pk], pr_l[pk], pr_s[pk]
        found, tp = match_frame(gt, gt_l, pr, pr_l, pr_s, score)
        scene, night, rain, n_ped, desc = feats[t]
        out.append({"token": t, "row": r, "scene": scene, "night": night, "rain": rain,
                    "crowd": n_ped >= 10, "description": desc,
                    "gt": gt, "gt_l": gt_l, "pts": pts, "found": found,
                    "dist": np.hypot(gt[:, 0], gt[:, 1]),
                    "neighbour": nearest_same_class(gt, gt_l),
                    "pr": pr, "pr_l": pr_l, "pr_s": pr_s, "tp": tp})
    return out


def recall_table(rows: list[tuple[str, np.ndarray, np.ndarray]], labels: list[str]) -> list[str]:
    """rows: (name, bin index per box, found per box) -> Markdown, recall (n) per bin."""
    lines = ["| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for name, b, f in rows:
        cells = []
        for i in range(len(labels)):
            m = b == i
            cells.append(f"{f[m].mean():.2f} ({m.sum():,})" if m.sum() >= 20 else
                         (f"– ({m.sum()})" if m.any() else ""))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def tables(fr: list[dict]) -> list[str]:
    cat = np.concatenate
    gt_l, found = cat([f["gt_l"] for f in fr]), cat([f["found"] for f in fr])
    dist, pts = cat([f["dist"] for f in fr]), cat([f["pts"] for f in fr])
    nb = cat([f["neighbour"] for f in fr])
    night = cat([np.full(len(f["gt_l"]), f["night"]) for f in fr])
    rain = cat([np.full(len(f["gt_l"]), f["rain"]) for f in fr])
    out = ["### Recall by distance from the ego vehicle (m)", ""]
    out += recall_table([(c, binned(dist[gt_l == k], DIST_BINS), found[gt_l == k])
                         for c in SHOWN for k in [CLASSES.index(c)]],
                        [f"{a}–{b}" for a, b in pairwise(DIST_BINS)])
    out += ["", "### Recall by lidar + radar points in the box", ""]
    out += recall_table([(c, binned(pts[gt_l == k], PTS_BINS), found[gt_l == k])
                         for c in SHOWN for k in [CLASSES.index(c)]],
                        ["1–5", "6–20", "21–100", "> 100"])
    out += ["", "### Recall by condition", ""]
    cond = np.where(night, 1, np.where(rain, 2, 0))
    out += recall_table([(c, cond[gt_l == k], found[gt_l == k])
                         for c in ("car", "pedestrian") for k in [CLASSES.index(c)]],
                        ["day, dry", "night", "rain"])
    m = gt_l == PED
    out += ["", "### Pedestrians: recall by distance to the nearest other pedestrian (m)", ""]
    out += recall_table([("all", binned(nb[m], NEIGHBOUR_BINS), found[m]),
                         ("within 20 m of ego", binned(nb[m & (dist < 20)], NEIGHBOUR_BINS),
                          found[m & (dist < 20)])],
                        ["< 1", "1–2", "> 2"])
    # Night pedestrians vs day, matched for distance
    out += ["", "### Pedestrians, night vs day, by distance (m)", ""]
    out += recall_table([(name, binned(dist[m & sel], DIST_BINS), found[m & sel])
                         for name, sel in (("day", ~night), ("night", night))],
                        [f"{a}–{b}" for a, b in pairwise(DIST_BINS)])
    return out


# name -> (frame filter, box filter)
SLICES = {
    "night pedestrians": (lambda f: f["night"], lambda f: f["gt_l"] == PED),
    "crowds (≥ 10 pedestrians within 20 m)": (lambda f: f["crowd"], lambda f: f["gt_l"] == PED),
    "far range (> 30 m, all classes)": (lambda f: True, lambda f: f["dist"] > 30),
    "rare classes (bicycle, motorcycle, construction vehicle)":
        (lambda f: True, lambda f: np.isin(f["gt_l"], list(RARE))),
    "rain (all classes)": (lambda f: f["rain"], lambda f: np.ones(len(f["gt_l"]), bool)),
}


def worst_scenes(fr: list[dict], frame_ok, box_ok, n: int, min_boxes: int = 20) -> list[dict]:
    by_scene: dict[str, list[dict]] = {}
    for f in fr:
        if frame_ok(f):
            by_scene.setdefault(f["scene"], []).append(f)
    rows = []
    for scene, fs in by_scene.items():
        sel = [box_ok(f) for f in fs]
        total = sum(int(s.sum()) for s in sel)
        if total < min_boxes:
            continue
        found = sum(int(f["found"][s].sum()) for f, s in zip(fs, sel))
        worst = max(zip(fs, sel), key=lambda fs_: int((~fs_[0]["found"] & fs_[1]).sum()))
        rows.append({"scene": scene, "recall": found / total, "boxes": total,
                     "description": fs[0]["description"], "frame": worst[0], "sel": worst[1]})
    return sorted(rows, key=lambda r: r["recall"])[:n]


def cameras(con, token: str) -> dict[str, dict]:
    rows = con.execute("""
        select f.channel, f.filename, f.width, f.height, c.camera_intrinsic,
               c.tx, c.ty, c.tz, c.qw, c.qx, c.qy, c.qz,
               p.tx, p.ty, p.tz, p.qw, p.qx, p.qy, p.qz
        from intermediate.int_sensor_frames f
        join staging.stg_calibrated_sensor c using (calibrated_sensor_token)
        join staging.stg_ego_pose p using (ego_pose_token)
        where f.sample_token = ? and f.is_key_frame and f.modality = 'camera'""",
                       [token]).fetchall()
    return {r[0]: {"file": r[1], "w": r[2], "h": r[3], "K": np.array(r[4]),
                   "T_ego_cam": se3(r[5:8], r[8:12]), "T_global_ego": se3(r[12:15], r[15:19])}
            for r in rows}


def to_cam(cam: dict, T_global_key: np.ndarray, pts: np.ndarray) -> np.ndarray:
    T = inv_se3(cam["T_ego_cam"]) @ inv_se3(cam["T_global_ego"]) @ T_global_key
    return pts @ T[:3, :3].T + T[:3, 3]


def render(f: dict, sel: np.ndarray, con, root: Path, path: Path, title: str) -> None:
    T_key = np.asarray(f["row"]["T_global_ego"], dtype=np.float64).reshape(4, 4)
    cams = cameras(con, f["token"])
    missed = ~f["found"] & sel

    def visible(cam, boxes):
        if len(boxes) == 0:
            return np.zeros(0, bool)
        c = to_cam(cam, T_key, boxes[:, :3])
        return project(c, cam["K"], cam["w"], cam["h"]).mask

    cam_name = max(CAMERAS, key=lambda ch: int(visible(cams[ch], f["gt"][missed]).sum())
                   if ch in cams else -1)
    cam = cams[cam_name]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(18, 7.2), width_ratios=[1, 1.6])
    pts = load_points(f["row"], root, 3)
    pts = pts[(np.abs(pts[:, 0]) < 52) & (np.abs(pts[:, 1]) < 52)]
    ax.scatter(pts[:, 0], pts[:, 1], s=0.05, c="0.55", rasterized=True)
    styles = [(f["gt"][f["found"]], "#1a9850", "-", "found"),
              (f["gt"][~f["found"] & ~sel], "#fdae61", "-", "missed (other)"),
              (f["gt"][missed], "#d73027", "-", "missed (this slice)"),
              (f["pr"][~f["tp"]], "#4575b4", "--", "false positive")]
    for boxes, color, ls, label in styles:
        for i, b in enumerate(boxes):
            ax.add_patch(Polygon(corners(b)[:4, :2], closed=True, fill=False, ec=color, ls=ls,
                                 lw=1.4 if color == "#d73027" else 0.9,
                                 label=label if i == 0 else None))
    ax.plot([0], [0], marker=">", color="k", ms=8)
    ax.set_xlim(-52, 52), ax.set_ylim(-52, 52), ax.set_aspect("equal")
    ax.set_xlabel("x (m, forward)"), ax.set_ylabel("y (m, left)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title("bird's-eye view, keyframe + 2 sweeps", fontsize=10)

    ax2.imshow(Image.open(root / cam["file"]))
    for boxes, color, ls, _ in styles:
        for b in boxes:
            c = to_cam(cam, T_key, corners(b))
            if (c[:, 2] < 1).any():
                continue
            uv = c @ cam["K"].T
            uv = uv[:, :2] / uv[:, 2:]
            if not ((uv[:, 0] > 0) & (uv[:, 0] < cam["w"]) & (uv[:, 1] > 0)
                    & (uv[:, 1] < cam["h"])).any():
                continue
            for a, b2 in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                          (0, 4), (1, 5), (2, 6), (3, 7)]:
                ax2.plot(uv[[a, b2], 0], uv[[a, b2], 1], color=color, ls=ls, lw=1.1)
    ax2.set_xlim(0, cam["w"]), ax2.set_ylim(cam["h"], 0), ax2.axis("off")
    ax2.set_title(cam_name, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--out", default="docs/results/gallery")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--per-slice", type=int, default=3)
    args = ap.parse_args(argv)
    con = duckdb.connect(args.db, read_only=True)
    root = Path(os.environ["NUSCENES_ROOT"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = frames(args.run, con, args.score)
    n_gt = sum(len(f["gt_l"]) for f in fr)
    n_found = sum(int(f["found"].sum()) for f in fr)
    n_pr = sum(len(f["pr_l"]) for f in fr)
    n_tp = sum(int(f["tp"].sum()) for f in fr)
    md = [f"# Failure gallery: {args.run}", "", IMAGE_NOTICE, "",
          (f"Generated by `python -m detect.gallery {args.run} --score {args.score}`. "
          f"Val: {len(fr):,} keyframes, {n_gt:,} ground-truth boxes as evaluated (≥ 1 point, "
          f"within each class's range). Predictions with score ≥ {args.score}, matched "
          f"greedily by score at {MATCH_M:g} m within a class: recall {n_found / n_gt:.2f}, "
          f"precision {n_tp / max(n_pr, 1):.2f}. Recall cells show recall (boxes); bins "
          "with < 20 boxes show only the count."), ""]
    md += tables(fr)
    md += ["", "## Worst val scenes per slice", "",
           ("Each image is the scene's keyframe with the most misses in the slice. Left: lidar "
           "from above (ego at the origin, facing right). Right: the camera that sees most "
           "of those misses. Green = found, red = missed in this slice, orange = missed "
           "otherwise, dashed blue = false positive."), ""]
    for name, (frame_ok, box_ok) in SLICES.items():
        md += [f"### {name}", "", "| scene | recall | boxes | description |", "|---|---|---|---|"]
        worst = worst_scenes(fr, frame_ok, lambda f, b=box_ok: b(f), args.per_slice)
        imgs = []
        for w in worst:
            md.append(f"| {w['scene']} | {w['recall']:.2f} | {w['boxes']} | {w['description']} |")
            slug = "".join(ch if ch.isalnum() else "_" for ch in name.split(" (")[0])
            img = out / f"{slug}_{w['scene']}.jpg"
            render(w["frame"], w["sel"], con, root, img,
                   f"{name}: {w['scene']} (scene recall {w['recall']:.2f}) — {w['description']}")
            imgs.append(f"![{w['scene']}]({img.name})")
        md += [""] + imgs + [""]
        print(f"{name}: {len(worst)} scenes", flush=True)
    (out / "README.md").write_text("\n".join(md) + "\n")
    print(out / "README.md")


if __name__ == "__main__":
    main()
