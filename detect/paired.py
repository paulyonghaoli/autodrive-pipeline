"""Paired scene-bootstrap differences between selection strategies.

    uv run python -m detect.paired --a tv-r1-mined150-s0,tv-r1-mined150-s1 \
        --b tv-r1-random150-s0,tv-r1-random150-s1 [--n 2000]

Two runs' separate intervals overlapping isn't a test of their difference: both are scored
on the same val scenes, so most of each interval's width is scene difficulty they share.
This resamples val scenes once per replicate and scores every run on that same replicate,
then reports a 95% interval for mean(AP over the --a seeds) - mean(AP over the --b seeds).
"""

import argparse
import os

import duckdb
import numpy as np
import pyarrow.parquet as pq
from dotenv import load_dotenv

from detect.boxes import CLASSES, filter_eval, ground_truth
from detect.metric import Evaluation
from detect.report import load_run
from detect.train import to_global

KEYS = ["mAP", "AP/motorcycle", "AP/bicycle", "AP/construction_vehicle", "AP/traffic_cone",
        "AP/pedestrian", "AP/car"]


def evaluation(run: str, con) -> tuple[Evaluation, list[str], np.ndarray]:
    cfg, tokens, dets = load_run(run)
    rows_by_token = {r["sample_token"]: r for r in
                     pq.read_table(cfg["index"], columns=["sample_token", "scene_name",
                                                          "T_global_ego"]).to_pylist()}
    rows = [rows_by_token[t] for t in tokens]
    gt = ground_truth(con, tokens)
    ev = Evaluation(filter_eval(gt, gt.racks, True),
                    filter_eval(to_global(dets, rows, tokens), gt.racks, False))
    return ev, tokens, np.array([r["scene_name"] for r in rows])


def value(ev: Evaluation, key: str, w: np.ndarray) -> float:
    if key == "mAP":
        return float(np.mean([ev.ap(c, w) for c in CLASSES]))
    return ev.ap(key[3:], w)


def paired(a: list[Evaluation], b: list[Evaluation], scene: np.ndarray, keys: list[str],
           n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    scenes = np.unique(scene)
    scene_ix = [np.flatnonzero(scene == s) for s in scenes]

    def diff(w):
        return {k: np.mean([value(e, k, w) for e in a]) - np.mean([value(e, k, w) for e in b])
                for k in keys}

    point = diff(np.ones(len(scene)))
    reps = {k: [] for k in keys}
    for _ in range(n):
        counts = np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes))
        w = np.zeros(len(scene))
        for ix, c in zip(scene_ix, counts):
            w[ix] = c
        for k, v in diff(w).items():
            reps[k].append(v)
    return {k: {"diff": float(point[k]), "lo": float(np.percentile(reps[k], 2.5)),
                "hi": float(np.percentile(reps[k], 97.5)),
                "p_le_0": float(np.mean(np.array(reps[k]) <= 0)),
                "sd": float(np.std(reps[k]))} for k in keys}


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="comma-separated runs (seeds of strategy A)")
    ap.add_argument("--b", required=True, help="comma-separated runs (seeds of strategy B)")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args(argv)
    con = duckdb.connect(args.db, read_only=True)
    loaded = {r: evaluation(r, con) for r in args.a.split(",") + args.b.split(",")}
    tokens = {tuple(t) for _, t, _ in loaded.values()}
    if len(tokens) != 1:
        raise SystemExit("runs were scored on different val keyframes")
    scene = next(iter(loaded.values()))[2]
    res = paired([loaded[r][0] for r in args.a.split(",")],
                 [loaded[r][0] for r in args.b.split(",")], scene, KEYS, n=args.n)
    print(f"A = {args.a}\nB = {args.b}\n")
    print("| metric | A - B | 95% paired interval | share of replicates <= 0 |")
    print("|---|---|---|---|")
    for k, r in res.items():
        print(f"| {k} | {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_le_0']:.3f} |")


if __name__ == "__main__":
    main()
