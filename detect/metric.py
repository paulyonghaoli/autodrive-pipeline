"""The nuScenes detection metric (mAP, TP errors, NDS), reimplemented so slices and
bootstrap confidence intervals are cheap.

It mirrors nuscenes-devkit's DetectionEval (detection_cvpr_2019 config) rule for rule:
center-distance matching at 0.5 / 1 / 2 / 4 m, greedy in descending score, the 101-point
precision interpolation, AP over recall > 0.1 and precision > 0.1, the TP errors at 2 m,
and NDS. tests/test_detect_metric_devkit.py checks it against the devkit itself.

The trick that makes slices and bootstraps cheap: matching happens within a sample, so a
prediction's match doesn't depend on which *other* samples are evaluated. Match once, then
any subset of samples (a slice) or resample of scenes (a bootstrap replicate) is just a
weight per sample applied to the cumulative sums.
"""

from dataclasses import dataclass

import numpy as np

from detect.boxes import CLASSES, BoxSet

DIST_THS = (0.5, 1.0, 2.0, 4.0)
DIST_TH_TP = 2.0
TP_METRICS = ("trans_err", "scale_err", "orient_err", "vel_err", "attr_err")
MIN_RECALL = MIN_PRECISION = 0.1
N_INTERP = 101
MAX_BOXES_PER_SAMPLE = 500


@dataclass
class Matches:
    """One class at one distance threshold: every prediction in the devkit's global order,
    whether it matched, and the TP errors of the matches."""
    order_sample: np.ndarray        # (P,) sample of each prediction, in descending-score order
    score: np.ndarray               # (P,)
    tp: np.ndarray                  # (P,) bool
    errors: dict[str, np.ndarray]   # metric -> (P,) error where tp, nan otherwise
    gt_sample: np.ndarray           # (G,) sample of each ground-truth box of the class


def angle_diff(a, b, period):
    d = (a - b + period / 2) % period - period / 2
    d = np.where(d > np.pi, d - 2 * np.pi, d)
    return np.abs(d)


def match(gt: BoxSet, pred: BoxSet, cls: str, dist_th: float) -> Matches:
    g = np.flatnonzero(gt.name == cls)
    p = np.flatnonzero(pred.name == cls)
    # Devkit order: sorted((score, i))[::-1] -> score descending, then index descending
    p = p[np.lexsort((np.arange(len(p)), pred.score[p]))[::-1]]
    tp = np.zeros(len(p), dtype=bool)
    errors = {m: np.full(len(p), np.nan) for m in TP_METRICS}
    gt_by_sample: dict[int, np.ndarray] = {}
    for i in g:
        gt_by_sample.setdefault(int(gt.sample[i]), []).append(i)
    pos_in_order = {}
    for k, i in enumerate(p):
        pos_in_order.setdefault(int(pred.sample[i]), []).append(k)
    period = np.pi if cls == "barrier" else 2 * np.pi
    for s, ks in pos_in_order.items():
        gs = np.asarray(gt_by_sample.get(s, []), dtype=np.int64)
        if len(gs) == 0:
            continue
        ps = p[ks]
        dist = np.linalg.norm(pred.xyz[ps, None, :2] - gt.xyz[None, gs, :2], axis=2)  # (P, G)
        taken = np.zeros(len(gs), dtype=bool)
        for row in np.flatnonzero((dist < dist_th).any(axis=1)):  # others can't match
            d = np.where(taken, np.inf, dist[row])
            j = int(np.argmin(d))  # first minimum, like the devkit's strict "<" scan
            if d[j] < dist_th:
                taken[j] = True
                k, a, b = ks[row], ps[row], gs[j]
                tp[k] = True
                errors["trans_err"][k] = dist[row, j]
                errors["vel_err"][k] = np.linalg.norm(gt.vel[b] - pred.vel[a])
                inter = np.prod(np.minimum(gt.wlh[b], pred.wlh[a]))
                errors["scale_err"][k] = 1 - inter / (np.prod(gt.wlh[b]) + np.prod(pred.wlh[a])
                                                      - inter)
                errors["orient_err"][k] = angle_diff(gt.yaw[b], pred.yaw[a], period)
                errors["attr_err"][k] = (np.nan if gt.attr[b] == ""
                                         else float(gt.attr[b] != pred.attr[a]))
    return Matches(pred.sample[p], pred.score[p], tp, errors, gt.sample[g])


def _cummean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The devkit's NaN-skipping cumulative mean, with per-entry weights."""
    ok = ~np.isnan(x)
    if not (ok & (w > 0)).any():
        return np.ones(len(x))
    num = np.cumsum(np.where(ok, x, 0) * w)
    den = np.cumsum(ok * w)
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def curves(m: Matches, sample_weight: np.ndarray) -> dict | None:
    """Precision, confidence and TP-error curves on the 101 recall points, with each
    sample counted sample_weight times. None = no positives or no matches (devkit:
    no_predictions)."""
    npos = sample_weight[m.gt_sample].sum()
    w = sample_weight[m.order_sample]
    keep = w > 0
    if npos == 0 or not (m.tp & keep).any():
        return None
    w, tp_flag, score = w[keep], m.tp[keep], m.score[keep]
    tp = np.cumsum(w * tp_flag)
    fp = np.cumsum(w * ~tp_flag)
    prec, rec = tp / (tp + fp), tp / npos
    rec_interp = np.linspace(0, 1, N_INTERP)
    out = {"precision": np.interp(rec_interp, rec, prec, right=0),
           "confidence": np.interp(rec_interp, rec, score, right=0)}
    conf_tp = score[tp_flag]
    for metric in TP_METRICS:
        tmp = _cummean(m.errors[metric][keep][tp_flag], w[tp_flag])
        out[metric] = np.interp(out["confidence"][::-1], conf_tp[::-1], tmp[::-1])[::-1]
    return out


def calc_ap(c: dict | None) -> float:
    if c is None:
        return 0.0
    prec = c["precision"][round(100 * MIN_RECALL) + 1:] - MIN_PRECISION
    return float(np.mean(np.clip(prec, 0, None))) / (1 - MIN_PRECISION)


def calc_tp(c: dict | None, metric: str) -> float:
    if c is None:
        return 1.0
    first = round(100 * MIN_RECALL) + 1
    nz = np.flatnonzero(c["confidence"])
    last = nz[-1] if len(nz) else 0
    return 1.0 if last < first else float(np.mean(c[metric][first:last + 1]))


class Evaluation:
    """Match once; then score any weighting of the samples.

        ev = Evaluation(gt, pred)               # both already filter_eval-ed
        ev.score()                              # all samples, like the devkit
        ev.score(weights)                       # a slice (0/1) or a bootstrap replicate
    """

    def __init__(self, gt: BoxSet, pred: BoxSet):
        counts = np.bincount(pred.sample, minlength=len(pred.sample_tokens))
        if counts.max(initial=0) > MAX_BOXES_PER_SAMPLE:
            raise ValueError(f"more than {MAX_BOXES_PER_SAMPLE} predictions in a sample")
        self.n_samples = len(gt.sample_tokens)
        self.matches = {(c, d): match(gt, pred, c, d) for c in CLASSES for d in DIST_THS}

    def ap(self, cls: str, sample_weight: np.ndarray) -> float:
        """One class's AP (mean over the distance thresholds): all a bootstrap of a
        per-class slice needs, at a fraction of score()'s cost."""
        return float(np.mean([calc_ap(curves(self.matches[(cls, d)], sample_weight))
                              for d in DIST_THS]))

    def score(self, sample_weight: np.ndarray | None = None) -> dict:
        w = np.ones(self.n_samples) if sample_weight is None else np.asarray(sample_weight, float)
        ap = {c: float(np.mean([calc_ap(curves(self.matches[(c, d)], w)) for d in DIST_THS]))
              for c in CLASSES}
        tp = {}
        for c in CLASSES:
            cv = curves(self.matches[(c, DIST_TH_TP)], w)
            for metric in TP_METRICS:
                skip = (c == "traffic_cone" and metric in ("attr_err", "vel_err", "orient_err")
                        or c == "barrier" and metric in ("attr_err", "vel_err"))
                tp[(c, metric)] = np.nan if skip else calc_tp(cv, metric)
        mean_ap = float(np.mean(list(ap.values())))
        tp_err = {m: float(np.nanmean([tp[(c, m)] for c in CLASSES])) for m in TP_METRICS}
        nds = (5 * mean_ap + sum(1 - min(1.0, e) for e in tp_err.values())) / 10
        return {"mAP": mean_ap, "NDS": nds, "AP": ap, "tp_errors": tp_err,
                "class_tp_errors": {f"{c}/{m}": v for (c, m), v in tp.items()}}


def scene_bootstrap(ev: Evaluation, sample_scene: np.ndarray, keys: list[str],
                    n: int = 1000, seed: int = 0, sample_mask: np.ndarray | None = None) -> dict:
    """95% percentile intervals for the given metrics (e.g. ["mAP", "AP/pedestrian"]) by
    resampling **scenes** with replacement: frames within a scene are correlated, so
    resampling frames would overstate confidence. sample_mask restricts to a slice.

    "mAP_present" is the mean AP over only the classes with ground truth in the slice: the
    devkit's mAP scores an absent class 0, so a slice without (say) construction vehicles
    would look worse for a reason that has nothing to do with the slice."""
    rng = np.random.default_rng(seed)
    scenes = np.unique(sample_scene if sample_mask is None else sample_scene[sample_mask])
    base = np.ones(len(sample_scene)) if sample_mask is None else sample_mask.astype(float)

    def pick(res, key):
        top, _, sub = key.partition("/")
        return res[top][sub] if sub else res[top]

    present = [c for c in CLASSES
               if (base[ev.matches[(c, DIST_THS[0])].gt_sample] > 0).any()]

    def map_present(w):
        return float(np.mean([ev.ap(c, w) for c in present])) if present else 0.0

    point = ev.score(base)
    point["mAP_present"] = map_present(base)
    reps = {k: [] for k in keys}
    scene_ix = {s: np.flatnonzero(sample_scene == s) for s in scenes}
    for _ in range(n):
        counts = np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes))
        w = np.zeros(len(sample_scene))
        for s, c in zip(scenes, counts):
            w[scene_ix[s]] = c
        if all(k.startswith("AP/") for k in keys):  # cheap path: only those classes' AP
            for k in keys:
                reps[k].append(ev.ap(k[3:], w * base))
            continue
        if keys == ["mAP"]:
            reps["mAP"].append(float(np.mean([ev.ap(c, w * base) for c in CLASSES])))
            continue
        if keys == ["mAP_present"]:
            reps["mAP_present"].append(map_present(w * base))
            continue
        res = ev.score(w * base)
        for k in keys:
            reps[k].append(pick(res, k))
    return {k: {"value": pick(point, k), "lo": float(np.percentile(reps[k], 2.5)),
                "hi": float(np.percentile(reps[k], 97.5)),
                **({"classes": present} if k == "mAP_present" else {})} for k in keys}
