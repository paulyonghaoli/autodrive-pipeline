"""Per-slice detection results with scene-bootstrap intervals, for one or more runs.

    uv run python -m detect.report tv-baseline-700 [tv-r0-seed75-s0 ...] [--n 1000]

Reads each run's predictions.npz and config.json ($DATA_OUT/detect_runs/<run>/), scores
them with detect.metric against int_keyframe_boxes, and prints Markdown: overall mAP / NDS
and per-slice AP with 95% intervals from resampling val scenes. The slices are fixed in
docs/notes/m4_slices.md: night and rain scenes, pedestrian-dense keyframes, and the rare
classes (bicycle, motorcycle, construction vehicle), whose AP is a per-class number.
"""

import argparse
import json
import os
from pathlib import Path

import duckdb
import numpy as np
from dotenv import load_dotenv

from detect.boxes import filter_eval, ground_truth
from detect.metric import Evaluation, scene_bootstrap
from detect.train import to_global

# name -> (SQL over mart.fct_keyframe_features picking keyframes, metric key)
SLICES = {
    "all": ("true", "mAP"),
    "night (classes present)": ("is_night", "mAP_present"),
    "rain (classes present)": ("is_rain", "mAP_present"),
    "pedestrian-dense (>= 10 within 20 m)": ("n_ped_20m >= 10", "AP/pedestrian"),
    "pedestrian, all": ("true", "AP/pedestrian"),
    "pedestrian, rain": ("is_rain", "AP/pedestrian"),
    "bicycle": ("true", "AP/bicycle"),
    "motorcycle": ("true", "AP/motorcycle"),
    "construction vehicle": ("true", "AP/construction_vehicle"),
    "car": ("true", "AP/car"),
}


def load_run(run: str) -> tuple[dict, list[str], list[dict]]:
    d = Path(os.environ["DATA_OUT"]) / "detect_runs" / run
    cfg = json.loads((d / "config.json").read_text())
    pred = np.load(d / "predictions.npz")
    tokens = sorted({k.split("/")[0] for k in pred.files})
    dets = [{k: pred[f"{t}/{k}"] for k in ("boxes", "scores", "labels")} for t in tokens]
    return cfg, tokens, dets


def evaluate_run(run: str, con, n: int, seed: int = 0) -> dict:
    import pyarrow.parquet as pq
    cfg, tokens, dets = load_run(run)
    rows_by_token = {r["sample_token"]: r for r in
                     pq.read_table(cfg["index"], columns=["sample_token", "scene_name",
                                                          "T_global_ego"]).to_pylist()}
    rows = [rows_by_token[t] for t in tokens]
    gt = ground_truth(con, tokens)
    ev = Evaluation(filter_eval(gt, gt.racks, True),
                    filter_eval(to_global(dets, rows, tokens), gt.racks, False))
    scene = np.array([r["scene_name"] for r in rows])
    out = {"run": run, "train_scenes": len(cfg["train_scenes"]), "val_keyframes": len(tokens),
           "steps": cfg.get("steps"), "epochs": cfg.get("epochs"), "slices": {}}
    full = ev.score()
    out["mAP"], out["NDS"] = full["mAP"], full["NDS"]
    for name, (where, key) in SLICES.items():
        picked = {t for (t,) in con.execute(
            f"select sample_token from mart.fct_keyframe_features "
            f"where sample_token in (select unnest(?)) and ({where})", [tokens]).fetchall()}
        mask = np.array([t in picked for t in tokens])
        if not mask.any():
            continue
        ci = scene_bootstrap(ev, scene, [key], n=n, seed=seed, sample_mask=mask)[key]
        out["slices"][name] = {**ci, "scenes": len(set(scene[mask])),
                               "keyframes": int(mask.sum())}
    return out


def markdown(results: list[dict]) -> str:
    lines = ["| run | train scenes | mAP | NDS |", "|---|---|---|---|"]
    lines += [f"| {r['run']} | {r['train_scenes']} | {r['mAP']:.3f} | {r['NDS']:.3f} |"
              for r in results]
    lines += ["", "| slice (val scenes) | " + " | ".join(r["run"] for r in results) + " |",
              "|---|" + "---|" * len(results)]
    for name in SLICES:
        if name not in results[0]["slices"]:
            continue
        s0 = results[0]["slices"][name]
        cells = []
        for r in results:
            s = r["slices"].get(name)
            n_cls = f" ({len(s['classes'])} classes)" if s and "classes" in s else ""
            cells.append("" if s is None else
                         f"{s['value']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]{n_cls}")
        lines.append(f"| {name} ({s0['scenes']}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--db", default=os.environ.get("DUCKDB_PATH"))
    ap.add_argument("--n", type=int, default=1000, help="bootstrap replicates")
    ap.add_argument("--json", help="also write the results here")
    args = ap.parse_args(argv)
    con = duckdb.connect(args.db, read_only=True)
    results = [evaluate_run(r, con, args.n) for r in args.runs]
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    print(markdown(results))


if __name__ == "__main__":
    main()
