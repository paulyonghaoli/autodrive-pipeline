"""Trackers on synthetic scenes: identities kept through motion and short gaps, class
gating, birth and death rules, the Kalman velocity estimate, and the submission format."""

import numpy as np
import pytest

from detect.boxes import yaw_of
from track.frames import Dets, Frame, scenes_of
from track.greedy import GreedyTracker, greedy_assignment
from track.kalman import KalmanTracker
from track.run import quaternion, track_scenes

DT = 0.5


def dets(xy, vel, names, scores=None) -> Dets:
    n = len(xy)
    xy = np.asarray(xy, float).reshape(n, 2)
    return Dets(np.column_stack([xy, np.ones(n)]), np.tile([2.0, 4.5, 1.6], (n, 1)),
                np.zeros(n), np.asarray(vel, float).reshape(n, 2),
                np.linspace(0.9, 0.5, n) if scores is None else np.asarray(scores, float),
                np.asarray(names))


def two_cars(t):
    """Two cars 6 m apart driving in parallel at 10 m/s."""
    return dets([[5 * t, 0], [5 * t, 6]], [[10, 0], [10, 0]], ["car", "car"])


TRACKERS = [GreedyTracker, KalmanTracker]


@pytest.mark.parametrize("make", TRACKERS)
def test_ids_kept_under_constant_motion(make):
    tr = make()
    ids = []
    for t in range(10):
        out, i = tr.step(two_cars(t), DT if t else 0.0)
        assert len(out) == 2
        ids.append(tuple(i))
    assert len(set(ids)) == 1


@pytest.mark.parametrize("make", TRACKERS)
def test_one_missed_keyframe_keeps_the_id(make):
    tr = make()
    seen = []
    for t in range(8):
        d = dets([[5 * t, 0]], [[10, 0]], ["car"]) if t != 4 else Dets.empty()
        _, i = tr.step(d, DT if t else 0.0)
        seen += list(i)
    assert len(set(seen)) == 1


@pytest.mark.parametrize("make", TRACKERS)
def test_classes_never_match(make):
    tr = make()
    _, car = tr.step(dets([[0, 0]], [[0, 0]], ["car"]), 0.0)
    _, truck = tr.step(dets([[0.1, 0]], [[0, 0]], ["truck"]), DT)
    assert truck[0] != car[0]


def test_untracked_classes_are_dropped():
    out, _ = GreedyTracker().step(dets([[0, 0], [5, 5]], [[0, 0]] * 2, ["barrier", "car"]), 0.0)
    assert list(out.name) == ["car"]


def test_greedy_uses_velocity_back_projection():
    """A pedestrian walking at 1.6 m/s moves 0.8 m per keyframe, inside the 1 m limit only
    once projected back; a still one 1.2 m away starts a new track."""
    tr = GreedyTracker()
    _, a = tr.step(dets([[0, 0]], [[0, 0]], ["pedestrian"]), 0.0)
    _, b = tr.step(dets([[1.2, 0]], [[0, 0]], ["pedestrian"]), DT)
    assert a[0] != b[0]
    tr = GreedyTracker()
    _, a = tr.step(dets([[0, 0]], [[1.6, 0]], ["pedestrian"]), 0.0)
    _, b = tr.step(dets([[0.8, 0]], [[1.6, 0]], ["pedestrian"]), DT)
    assert a[0] == b[0]


def test_greedy_assignment_rows_in_order():
    dist = np.array([[1.0, 2.0], [0.5, np.inf]])
    assert greedy_assignment(dist) == [(0, 0)]  # row 0 takes column 0 first; row 1 has none left


def test_greedy_track_dies_after_max_age():
    tr = GreedyTracker(max_age=3)
    _, a = tr.step(dets([[0, 0]], [[0, 0]], ["car"]), 0.0)
    for _ in range(3):
        tr.step(Dets.empty(), DT)
    _, b = tr.step(dets([[0, 0]], [[0, 0]], ["car"]), DT)
    assert a[0] != b[0]


def test_kalman_min_hits_and_death():
    tr = KalmanTracker(min_hits=3, max_age=2)
    for t in range(4):  # warm-up: the first min_hits keyframes output everything
        tr.step(dets([[5 * t, 0]], [[10, 0]], ["car"]), DT if t else 0.0)
    shown = []
    for t in range(4, 7):  # a second car appears at keyframe 4: hidden until its third hit
        out, _ = tr.step(dets([[5 * t, 0], [0, 30]], [[10, 0], [0, 0]], ["car", "car"]), DT)
        shown.append(len(out))
    assert shown == [1, 1, 2]
    for _ in range(3):
        tr.step(Dets.empty(), DT)
    assert len(tr.ids) == 0


def test_position_only_kalman_learns_velocity_when_slow():
    """AB3DMOT's filter (zero-velocity start, positions only) on a car at 2 m/s: 1 m per
    keyframe, inside the gate, so one track whose velocity converges."""
    tr = KalmanTracker(measure_velocity=False, min_hits=1)
    ids = set()
    for t in range(8):
        out, i = tr.step(dets([[1.0 * t, 0]], [[0, 0]], ["car"]), DT if t else 0.0)
        ids |= set(i)
    assert len(ids) == 1
    assert out.vel[0] == pytest.approx([2, 0], abs=0.3)


def test_position_only_kalman_loses_fast_cars_at_2hz():
    """At 10 m/s the same filter's first prediction is 5 m short, beyond the 4 m car gate:
    a new track every keyframe. Measuring the detector's velocity keeps one."""
    for measure, n_ids in ((False, 6), (True, 1)):
        tr = KalmanTracker(measure_velocity=measure, min_hits=1)
        ids = set()
        for t in range(6):
            _, i = tr.step(dets([[5 * t, 0]], [[10, 0]], ["car"]), DT if t else 0.0)
            ids |= set(i)
        assert len(ids) == n_ids


def test_track_scenes_submission_format():
    frames = [Frame(f"tok{t}", 1_000_000 + 500_000 * t, np.zeros(2), two_cars(t)) for t in range(3)]
    scenes = scenes_of([f.token for f in frames][::-1], ["scene-a"] * 3,
                       [f.timestamp_us for f in frames][::-1], np.zeros((3, 2)),
                       [f.dets for f in frames][::-1])
    res = track_scenes(scenes, GreedyTracker)
    assert list(res) == ["tok0", "tok1", "tok2"]
    b = res["tok2"][0]
    assert set(b) == {"sample_token", "translation", "size", "rotation", "velocity",
                      "tracking_id", "tracking_name", "tracking_score"}
    assert {x["tracking_id"] for x in res["tok0"]} == {x["tracking_id"] for x in res["tok2"]}


@pytest.mark.parametrize("yaw", [-3.0, -0.4, 0.0, 1.2, 3.1])
def test_quaternion_round_trip(yaw):
    assert yaw_of(*quaternion(yaw)) == pytest.approx(yaw)


def test_switch_kinds_and_gap_misses():
    from track.analysis import gap_misses, switch_kinds
    ev = {"pedestrian": {"scenes": {"s": [
        {"t": 0, "type": "MATCH", "oid": "a", "hid": "1", "d": 0.1},
        {"t": 0, "type": "MATCH", "oid": "b", "hid": "2", "d": 0.1},
        {"t": 1, "type": "SWITCH", "oid": "a", "hid": "2", "d": 0.2},   # 2 was on b: swap
        {"t": 1, "type": "MISS", "oid": "b", "hid": None, "d": None},
        {"t": 2, "type": "SWITCH", "oid": "b", "hid": "3", "d": 0.2},   # 3 is new: rebirth
    ]}}}
    kinds = switch_kinds(ev, "pedestrian")
    assert kinds == {("s", 1, "a"): "swap", ("s", 2, "b"): "rebirth"}
    rows = [dict(e, scene="s") for e in ev["pedestrian"]["scenes"]["s"] if e["oid"]]
    assert [(r["oid"], r["t"]) for r in gap_misses(rows)] == [("b", 1)]


def test_kalman_greedy_assignment_prefers_the_high_score_detection():
    """Hungarian minimises total distance, so a track can move onto a low-score duplicate
    that's slightly closer; greedy in score order gives it to the confident detection."""
    out_ids = {}
    for assignment in ("hungarian", "greedy"):
        tr = KalmanTracker(assignment=assignment, min_hits=1)
        _, first = tr.step(dets([[0, 0]], [[0, 0]], ["car"]), 0.0)
        out, ids = tr.step(dets([[1.0, 0], [0.1, 0]], [[0, 0]] * 2, ["car", "car"],
                                scores=[0.9, 0.1]), DT)
        out_ids[assignment] = ids[np.argmax(out.score)] == first[0]
    assert out_ids == {"hungarian": False, "greedy": True}
