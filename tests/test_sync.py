import numpy as np
import pytest

from autodrive.sync import (
    UNMATCHED,
    abs_dt_percentiles,
    match_nearest,
    reuse_rate,
    trigger_offset_us,
)


def test_trigger_offset_of_triggered_sensor_is_its_median_latency():
    rng = np.random.default_rng(1)
    dt = -35_000 + rng.normal(0, 1_200, 400).astype(int)  # CAM_FRONT-like
    assert trigger_offset_us(dt) == pytest.approx(-35_000, abs=300)


def test_trigger_offset_of_free_running_sensor_is_zero():
    rng = np.random.default_rng(2)
    dt = rng.uniform(-37_000, 37_000, 400).astype(int)  # radar-like
    assert trigger_offset_us(dt) == 0
    assert trigger_offset_us([]) == 0


def test_exact_match():
    m = match_nearest([100, 200], [200, 100], tolerance_us=0)
    assert m.idx.tolist() == [1, 0]  # indexes the candidate array as given, not sorted
    assert m.dt_us.tolist() == [0, 0]


def test_picks_closer_neighbour_and_signs_dt():
    m = match_nearest([100], [80, 130], tolerance_us=50)
    assert m.idx.tolist() == [0]
    assert m.dt_us.tolist() == [-20]  # candidate is 20 us earlier
    m = match_nearest([100], [70, 110], tolerance_us=50)
    assert m.dt_us.tolist() == [10]


def test_tie_goes_to_earlier_candidate():
    m = match_nearest([100], [110, 90], tolerance_us=50)
    assert m.idx.tolist() == [1]
    assert m.dt_us.tolist() == [-10]


def test_tolerance_is_inclusive_and_drops_beyond():
    m = match_nearest([100, 100], [150], tolerance_us=50)
    assert m.matched.all()
    m = match_nearest([100], [151], tolerance_us=50)
    assert m.idx.tolist() == [UNMATCHED]
    assert m.dt_us.tolist() == [0]


def test_references_outside_candidate_range():
    m = match_nearest([0, 1000], [400, 600], tolerance_us=500)
    assert m.idx.tolist() == [0, 1]
    assert m.dt_us.tolist() == [400, -400]


@pytest.mark.parametrize("ref, cand", [([], [1, 2]), ([1, 2], [])])
def test_empty_inputs(ref, cand):
    m = match_nearest(ref, cand, tolerance_us=10)
    assert m.idx.shape == (len(ref),)
    assert not m.matched.any()


def test_matches_brute_force_on_random_streams():
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 1_000_000, 500)
    cand = rng.integers(0, 1_000_000, 300)
    m = match_nearest(ref, cand, tolerance_us=2_000)
    gaps = np.abs(cand[None, :] - ref[:, None])
    expected_gap = gaps.min(axis=1)
    assert (m.matched == (expected_gap <= 2_000)).all()
    assert (np.abs(m.dt_us[m.matched]) == expected_gap[m.matched]).all()


def test_reuse_rate_20hz_onto_12hz():
    # 1 s of lidar at 20 Hz matched onto a 12 Hz camera: some camera frames serve two sweeps
    lidar = np.arange(0, 1_000_000, 50_000)
    cam = np.arange(0, 1_000_000, 83_333)
    m = match_nearest(lidar, cam, tolerance_us=45_000)
    assert m.matched.all()
    assert 0 < reuse_rate(m) < 1


def test_percentiles_ignore_unmatched():
    m = match_nearest([0, 10_000, 500_000], [1_000, 12_000], tolerance_us=5_000)
    stats = abs_dt_percentiles(m)
    assert stats["max_ms"] == pytest.approx(2.0)
