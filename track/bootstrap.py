"""Scene-bootstrap intervals for the nuScenes tracking metrics, from the devkit's per-scene
counts (scripts/track_eval_devkit.py's per_scene_counts.json).

    uv run python -m track.bootstrap greedy kalman [--paired kalman,greedy] [--n 1000]

Every devkit tracking metric is a function of counts summed over scenes, per class and
recall threshold: MOTAR (so AMOTA) and MOTA from matches, misses, switches and false
positives; MOTP (so AMOTP) from summed match distance over matches + switches; IDS, FRAG,
MT, ML are plain sums. A bootstrap replicate resamples val scenes with replacement and
rescores the class from the weighted sums, the same way M5's detection bootstrap reweights
samples. With every weight 1 it reproduces the devkit's numbers (tests/test_track_devkit.py).

What it does not resample: the 40 score thresholds. The devkit sets them from the recall
curve of all val scenes; a replicate keeps those thresholds rather than re-deriving them
from its own recall curve (that would mean rerunning the matching per replicate). MOTAR
divides by each threshold's measured recall, which absorbs most of that. TID and LGD
(averages per matched track) aren't bootstrapped. And like M5, the intervals cover which
val scenes were drawn, not detector or tracker training noise.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from track.frames import TRACKING_CLASSES

SUMMED = ("ids", "frag", "fp", "fn", "tp", "mt", "ml")
AMOTP_WORST = 2.0


def load(run_dir: Path) -> dict:
    d = run_dir / "devkit" if (run_dir / "devkit").is_dir() else run_dir
    counts = json.loads((d / "per_scene_counts.json").read_text())
    summary = json.loads((d / "metrics_summary.json").read_text())
    # The devkit's scene order comes from a set, so it differs between runs: sort by token,
    # so two runs' columns line up for a paired bootstrap.
    order = np.argsort(counts["scene_tokens"], kind="stable")
    for cc in counts["classes"].values():
        for c in (cc or {}).get("counts", []):
            for k, v in (c or {}).items():
                c[k] = [v[i] for i in order]
    scenes = [counts["scene_tokens"][i] for i in order]
    counts["scene_tokens"] = scenes
    return {"counts": counts, "summary": summary, "scenes": scenes}


def class_arrays(cls_counts: dict) -> dict[str, np.ndarray]:
    """(40, S) per count; rows of unachieved thresholds are nan."""
    n_scenes = next(len(c["matches"]) for c in cls_counts["counts"] if c is not None)
    keys = ("matches", "switches", "fp", "misses", "objects", "dist_sum", "frames", "frag",
            "mt", "ml")
    out = {k: np.full((len(cls_counts["counts"]), n_scenes), np.nan) for k in keys}
    for i, c in enumerate(cls_counts["counts"]):
        if c is not None:
            for k in keys:
                out[k][i] = c[k]
    return out


def score_class(a: dict[str, np.ndarray], w: np.ndarray) -> dict[str, np.ndarray]:
    """Devkit metrics of one class for each weight vector: w (B, S) -> each metric (B,)."""
    s = {k: v @ w.T for k, v in a.items()}  # (40, B); nan rows stay nan
    obj = s["objects"]
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = s["matches"] / obj  # MOTAR's recall counts matches only (devkit motar)
        num = s["misses"] + s["switches"] + s["fp"] - (1 - recall) * obj
        den = recall * obj
        motar = np.where(den == 0, np.nan, np.maximum(0, 1 - num / den))
        mota = np.maximum(0, 1 - (s["misses"] + s["switches"] + s["fp"]) / obj)
        det = s["matches"] + s["switches"]
        recall_det = det / obj  # motmetrics' recall: detections (matches + switches) / objects
        motp = np.where(det == 0, np.nan, s["dist_sum"] / det)
        faf = s["fp"] / s["frames"] * 100
    absent = np.all(obj == 0, axis=0) | np.all(np.isnan(obj), axis=0)
    amota = np.where(absent, np.nan, np.nan_to_num(motar, nan=0.0).mean(0))
    amotp = np.where(absent, np.nan, np.where(np.isnan(motp), AMOTP_WORST, motp).mean(0))
    out = {"amota": amota, "amotp": amotp}
    # MOTA etc. at the threshold with the best MOTA (first maximum, as np.nanargmax)
    m = np.where(np.isnan(mota), -np.inf, mota)
    best = np.argmax(m, axis=0)
    cols = np.arange(m.shape[1])
    none = np.all(np.isnan(mota), axis=0)

    def at(x):
        return np.where(none, np.nan, x[best, cols])

    out.update(mota=at(mota), motp=at(motp), recall=at(recall_det), faf=at(faf),
               ids=at(s["switches"]), frag=at(s["frag"]), fp=at(s["fp"]), fn=at(s["misses"]),
               tp=at(s["matches"]), mt=at(s["mt"]), ml=at(s["ml"]), gt=at(obj))
    return out


def score(run: dict, w: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Per class and overall ('all': mean over classes, or the sum for counts, as the
    devkit's TrackingMetrics) for each row of w (B, S)."""
    per = {}
    for c in TRACKING_CLASSES:
        cc = run["counts"]["classes"].get(c)
        if cc is not None:
            per[c] = score_class(class_arrays(cc), w)
    keys = next(iter(per.values())).keys()
    with np.errstate(invalid="ignore"), _quiet():
        per["all"] = {k: (np.nansum if k in SUMMED else np.nanmean)(
            np.stack([per[c][k] for c in per]), axis=0) for k in keys if k != "gt"}
    return per


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


def replicate_weights(n_scenes: int, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_scenes, n_scenes), minlength=n_scenes)
                     for _ in range(n)]).astype(float)


def intervals(run: dict, n: int = 1000, seed: int = 0) -> dict:
    S = len(run["scenes"])
    point = score(run, np.ones((1, S)))
    reps = score(run, replicate_weights(S, n, seed))
    return {c: {k: {"value": float(point[c][k][0]),
                    "lo": float(np.nanpercentile(reps[c][k], 2.5)),
                    "hi": float(np.nanpercentile(reps[c][k], 97.5))}
                for k in point[c]} for c in point}


def paired(a: dict, b: dict, n: int = 1000, seed: int = 0,
           keys=("amota", "amotp", "mota", "ids", "frag")) -> dict:
    """A - B on the same resampled scenes."""
    if a["scenes"] != b["scenes"]:
        raise ValueError("runs were scored on different scenes")
    S = len(a["scenes"])
    w = np.vstack([np.ones((1, S)), replicate_weights(S, n, seed)])
    sa, sb = score(a, w), score(b, w)
    out = {}
    for c in sa:
        out[c] = {}
        for k in keys:
            d = sa[c][k] - sb[c][k]
            out[c][k] = {"diff": float(d[0]), "lo": float(np.nanpercentile(d[1:], 2.5)),
                         "hi": float(np.nanpercentile(d[1:], 97.5)),
                         "p_le_0": float(np.nanmean(d[1:] <= 0))}
    return out


def fmt(v: dict, k: str) -> str:
    if k in SUMMED:
        return f"{v['value']:.0f} [{v['lo']:.0f}, {v['hi']:.0f}]"
    return f"{v['value']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"


def markdown(names: list[str], ivs: list[dict], keys=("amota", "amotp", "mota", "recall",
                                                      "ids", "frag")) -> str:
    lines = []
    for k in keys:
        lines += [f"**{k.upper()}**", "", "| class | " + " | ".join(names) + " |",
                  "|---|" + "---|" * len(names)]
        for c in ("all", *TRACKING_CLASSES):
            lines.append(f"| {c} | " + " | ".join(fmt(iv[c][k], k) if c in iv else ""
                                                  for iv in ivs) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> None:
    load_dotenv()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="track runs ($DATA_OUT/track_runs/<run>)")
    ap.add_argument("--paired", action="append", default=[], help="A,B: paired A - B")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--json", help="also write everything here")
    args = ap.parse_args(argv)
    root = Path(os.environ["DATA_OUT"]) / "track_runs"
    runs = {r: load(root / r) for r in args.runs}
    ivs = {r: intervals(v, args.n) for r, v in runs.items()}
    print(markdown(list(ivs), list(ivs.values())))
    pairs = {}
    for p in args.paired:
        a, b = p.split(",")
        runs.setdefault(a, load(root / a))
        runs.setdefault(b, load(root / b))
        pairs[p] = res = paired(runs[a], runs[b], args.n)
        print(f"\n**{a} - {b}** (paired scene bootstrap, {args.n} replicates)\n")
        print("| class | AMOTA | AMOTP | MOTA | IDS | FRAG |\n|---|---|---|---|---|---|")
        for c, r in res.items():
            cells = [f"{r[k]['diff']:+.3f} [{r[k]['lo']:+.3f}, {r[k]['hi']:+.3f}]"
                     if k not in SUMMED else
                     f"{r[k]['diff']:+.0f} [{r[k]['lo']:+.0f}, {r[k]['hi']:+.0f}]"
                     for k in ("amota", "amotp", "mota", "ids", "frag")]
            print(f"| {c} | " + " | ".join(cells) + " |")
    if args.json:
        Path(args.json).write_text(json.dumps({"intervals": ivs, "paired": pairs}, indent=1))


if __name__ == "__main__":
    main()
