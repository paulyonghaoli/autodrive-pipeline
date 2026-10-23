"""Nearest-timestamp matching across sensor streams and sync-error stats.

Pure numpy, no I/O, so the same code syncs nuScenes now and the microduck's ROS logs later.

Conventions:
- Timestamps are integer microseconds.
- dt is signed: dt = t_candidate - t_reference. Positive means the candidate came later.
- Unmatched entries get index -1 and dt 0 (check `idx >= 0`, never dt, to filter).
"""

from dataclasses import dataclass

import numpy as np

UNMATCHED = -1


@dataclass(frozen=True)
class Matches:
    idx: np.ndarray  # (n_ref,) index into the candidate array, or UNMATCHED
    dt_us: np.ndarray  # (n_ref,) signed t_candidate - t_reference

    @property
    def matched(self) -> np.ndarray:
        return self.idx >= 0


def match_nearest(ref_us: np.ndarray, cand_us: np.ndarray, tolerance_us: int) -> Matches:
    """For each reference timestamp, the nearest candidate within +/- tolerance_us.

    Candidates may be unsorted and the result indexes the array as given. Ties go to the
    earlier candidate, so the result is deterministic. Many references can share one
    candidate (e.g. 20 Hz lidar onto a 12 Hz camera): that's expected and counted by
    `reuse_rate`, not prevented.
    """
    ref = np.asarray(ref_us, dtype=np.int64)
    cand = np.asarray(cand_us, dtype=np.int64)
    idx = np.full(ref.shape, UNMATCHED, dtype=np.int64)
    dt = np.zeros(ref.shape, dtype=np.int64)
    if cand.size == 0 or ref.size == 0:
        return Matches(idx, dt)

    order = np.argsort(cand, kind="stable")
    sorted_cand = cand[order]

    # Insertion point i: sorted_cand[i-1] < ref <= sorted_cand[i]. Nearest is i-1 or i.
    i = np.searchsorted(sorted_cand, ref, side="left")
    before = np.clip(i - 1, 0, sorted_cand.size - 1)
    after = np.clip(i, 0, sorted_cand.size - 1)
    gap_before = np.abs(ref - sorted_cand[before])
    gap_after = np.abs(sorted_cand[after] - ref)
    pick = np.where(gap_before <= gap_after, before, after)  # <= : ties go earlier

    best_dt = sorted_cand[pick] - ref
    ok = np.abs(best_dt) <= tolerance_us
    idx[ok] = order[pick[ok]]
    dt[ok] = best_dt[ok]
    return Matches(idx, dt)


def trigger_offset_us(dt_us: np.ndarray, max_spread_us: int = 5_000) -> int:
    """Fixed trigger latency of a sensor relative to the reference, or 0 if it free-runs.

    `dt_us` are signed offsets of frames known to belong to the same reference capture
    (e.g. nuScenes keyframe pairs). A hardware-triggered sensor shows a tight cluster
    (cameras fired by the spinning lidar: ~1 ms spread), so its median is the latency to
    match against. A free-running sensor (radar) is spread over its whole period, and
    nearest-in-time is the best available rule, i.e. offset 0.
    """
    dt = np.asarray(dt_us, dtype=np.int64)
    if dt.size == 0 or np.std(dt) > max_spread_us:
        return 0
    return round(float(np.median(dt)))


def abs_dt_percentiles(m: Matches, qs=(50, 95, 99)) -> dict[str, float]:
    """|dt| percentiles over matched references, in milliseconds."""
    a = np.abs(m.dt_us[m.matched]) / 1000.0
    if a.size == 0:
        return {f"p{q}_ms": float("nan") for q in qs} | {"max_ms": float("nan")}
    return {f"p{q}_ms": float(np.percentile(a, q)) for q in qs} | {"max_ms": float(a.max())}


def reuse_rate(m: Matches) -> float:
    """Fraction of matched references whose candidate is also matched by another reference."""
    used = m.idx[m.matched]
    if used.size == 0:
        return 0.0
    _, inverse, counts = np.unique(used, return_inverse=True, return_counts=True)
    return float((counts[inverse] > 1).mean())
