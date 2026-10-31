"""Detector pieces that can be wrong silently: targets vs decoding, augmentation geometry,
the ego -> global conversion, and the metric's edge cases."""

import os

import numpy as np
import pytest
import torch
from dotenv import load_dotenv

from detect.boxes import BoxSet, filter_eval, in_boxes
from detect.data import Grid, augment, heads, targets
from detect.loss import decode, decode_heads
from detect.metric import Evaluation

load_dotenv()
GRID = Grid()
BOXES = np.array([  # x y z w l h yaw vx vy
    [10.3, -4.1, -0.8, 1.9, 4.6, 1.7, 0.4, 3.0, -1.0],
    [-22.7, 15.2, -1.0, 0.7, 0.8, 1.8, -2.0, 0.5, 0.2],
    [35.0, 30.0, 0.2, 2.9, 11.0, 3.5, 3.0, np.nan, np.nan],
], dtype=np.float32)
LABELS = np.array([0, 8, 3])


def _logits(t):
    """Heatmap logits that reproduce a target exactly (peaks where the target is 1)."""
    hm = torch.from_numpy(t["heatmap"])[None]
    return torch.logit(hm.clamp(1e-4, 1 - 1e-4))


@pytest.mark.parametrize("stride", [4, 2])
def test_targets_decode_back_to_the_boxes(stride):
    grid = Grid(stride=stride)
    t = targets(BOXES, LABELS, grid)
    S = grid.out_size
    reg = torch.zeros(1, 10, S * S)
    for k in range(int(t["mask"].sum())):
        reg[0, :, t["ind"][k]] = torch.from_numpy(t["reg"][k])
    det = decode(_logits(t), reg.view(1, 10, S, S), grid, threshold=0.5)[0]
    order = np.argsort(det["labels"])
    got, want = det["boxes"][order], BOXES[np.argsort(LABELS)]
    assert sorted(det["labels"]) == sorted(LABELS)
    np.testing.assert_allclose(got[:, :7], want[:, :7], atol=1e-4)
    known = np.isfinite(want[:, 7])
    np.testing.assert_allclose(got[known, 7:], want[known, 7:], atol=1e-4)


def test_split_heads_targets_decode_back_to_the_boxes():
    """Each box lands on exactly one head, and the merged decode gives every box back
    with its class."""
    layout = heads("split")
    assert sorted(c for _, cs in layout for c in cs) == list(range(10))
    outputs = []
    for grid, classes in layout:
        t = targets(BOXES, LABELS, grid, classes)
        S = grid.out_size
        assert t["heatmap"].shape[0] == len(classes) and t["mask"].sum() == np.isin(LABELS, classes).sum()
        reg = torch.zeros(1, 10, S * S)
        for k in range(int(t["mask"].sum())):
            reg[0, :, t["ind"][k]] = torch.from_numpy(t["reg"][k])
        outputs.append((_logits(t), reg.view(1, 10, S, S)))
    det = decode_heads(outputs, layout, threshold=0.5)[0]
    order = np.argsort(det["labels"])
    assert list(det["labels"][order]) == sorted(LABELS)
    np.testing.assert_allclose(det["boxes"][order][:, :7], BOXES[np.argsort(LABELS)][:, :7], atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the pillar encoder runs on the GPU")
@pytest.mark.parametrize("layout", ["4", "2", "split"])
def test_model_outputs_at_each_heads_stride(layout):
    from detect.model import PillarDetector
    pts = torch.zeros(200, 6, device="cuda")
    pts[:, 1:3] = torch.rand(200, 2, device="cuda") * 100 - 50
    pts[100:, 0] = 1
    outputs = PillarDetector(layout).cuda()(pts, 2)
    for (hm, reg), (grid, classes) in zip(outputs, heads(layout), strict=True):
        S = grid.out_size
        assert hm.shape == (2, len(classes), S, S) and reg.shape == (2, 10, S, S)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the pillar encoder runs on the GPU")
def test_model_loads_single_head_checkpoints_from_before_the_head_list():
    from detect.model import PillarDetector
    new = PillarDetector("4").state_dict()
    old = {}
    for k, v in new.items():  # the M5 runs' key names
        for i in range(3):
            k = k.replace(f"backbone.necks.0.{i}.", f"backbone.u{i + 1}.")
        old[k.replace("head.0.", "head.")] = v
    assert any(k.startswith("backbone.u1.") for k in old)
    PillarDetector("4").load_state_dict(old)  # strict


def test_augmentation_keeps_points_inside_their_boxes():
    rng = np.random.default_rng(0)
    pts = []
    for b in BOXES:  # points sampled inside each box
        u = rng.uniform(-0.45, 0.45, (200, 3)) * b[[4, 3, 5]]
        c, s = np.cos(b[6]), np.sin(b[6])
        xy = u[:, :2] @ np.array([[c, s], [-s, c]])
        pts.append(np.column_stack([xy + b[:2], u[:, 2] + b[2], np.zeros((200, 2))]))
    points = np.concatenate(pts).astype(np.float32)
    for seed in range(20):
        p2, b2 = augment(points, BOXES, np.random.default_rng(seed))
        for i in range(len(BOXES)):
            sl = slice(200 * i, 200 * (i + 1))
            assert in_boxes(p2[sl, :3].astype(float), b2[i:i + 1, :7].astype(float)).all(), \
                (seed, i)


def test_augmentation_rotates_velocity_with_the_box():
    for seed in range(10):
        _, b2 = augment(np.zeros((1, 5), np.float32), BOXES[:1], np.random.default_rng(seed))
        # Velocity keeps its angle relative to the heading (up to the mirror's sign flip)
        rel0 = np.arctan2(BOXES[0, 8], BOXES[0, 7]) - BOXES[0, 6]
        rel = np.arctan2(b2[0, 8], b2[0, 7]) - b2[0, 6]
        d = np.angle(np.exp(1j * (rel - rel0))), np.angle(np.exp(1j * (rel + rel0)))
        assert min(abs(d[0]), abs(d[1])) < 1e-5


def _boxset(n_samples, rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 4)  # sample, x, y, score
    n = len(rows)
    return BoxSet([f"s{i}" for i in range(n_samples)], rows[:, 0].astype(int),
                  np.array(["car"] * n), np.column_stack([rows[:, 1:3], np.zeros(n)]),
                  np.tile([2.0, 4.5, 1.6], (n, 1)), np.zeros(n), np.zeros((n, 2)),
                  np.array(["vehicle.parked"] * n), rows[:, 3], np.full(n, 10),
                  np.hypot(rows[:, 1], rows[:, 2]))


def test_metric_perfect_and_empty_predictions():
    gt = _boxset(3, [[0, 5, 5, 1], [1, -10, 3, 1], [2, 20, -7, 1]])
    perfect = Evaluation(gt, gt).score()
    assert perfect["AP"]["car"] == pytest.approx(1.0)
    assert perfect["class_tp_errors"]["car/trans_err"] == pytest.approx(0.0)
    none = Evaluation(gt, _boxset(3, [])).score()
    assert none["AP"]["car"] == 0.0 and none["class_tp_errors"]["car/trans_err"] == 1.0


def test_metric_slices_are_sample_weights():
    gt = _boxset(2, [[0, 5, 5, 1], [1, -10, 3, 1]])
    pred = _boxset(2, [[0, 5, 5, 0.9], [1, 30, 30, 0.8]])  # sample 1's prediction misses
    ev = Evaluation(gt, pred)
    assert ev.score([1, 0])["AP"]["car"] == pytest.approx(1.0)
    assert ev.score([0, 1])["AP"]["car"] == 0.0
    assert 0 < ev.score()["AP"]["car"] < 1


def test_paired_difference_cancels_shared_scene_difficulty():
    from detect.paired import paired
    # Four scenes of one sample each. A finds every car; B misses the car in scene 3 only.
    gt = _boxset(4, [[0, 5, 5, 1], [1, -10, 3, 1], [2, 20, -7, 1], [3, 8, 8, 1]])
    a = Evaluation(gt, gt)
    b = Evaluation(gt, _boxset(4, [[0, 5, 5, 1], [1, -10, 3, 1], [2, 20, -7, 1], [3, 40, 40, 1]]))
    scene = np.array(["s0", "s1", "s2", "s3"])
    res = paired([a], [b], scene, ["AP/car"], n=200)["AP/car"]
    # B is never better; replicates that drop scene 3 tie at 0 ((3/4)^4 ≈ 32% of them)
    assert res["diff"] > 0 and res["lo"] >= 0 and 0.2 < res["p_le_0"] < 0.45
    same = paired([a], [a], scene, ["AP/car"], n=50)["AP/car"]
    assert same["diff"] == same["lo"] == same["hi"] == 0.0


def test_gallery_matching_and_box_corners():
    from detect.gallery import corners, match_frame, nearest_same_class
    gt = np.array([[10, 0, 0, 2, 4, 1.5, 0], [10, 5, 0, 2, 4, 1.5, 0], [20, 0, 0, 1, 1, 2, 0.]])
    gt_l = np.array([0, 0, 8])
    pr = np.array([[10.5, 0, 0, 2, 4, 1.5, 0], [10.2, 0.1, 0, 2, 4, 1.5, 0], [20, 0, 0, 1, 1, 2, 0]])
    pr_l = np.array([0, 0, 0])  # the third is the wrong class
    found, tp = match_frame(gt, gt_l, pr, pr_l, np.array([0.5, 0.9, 0.8]), score=0.3)
    # Higher score claims the box first; the duplicate is a false positive
    assert list(found) == [True, False, False] and list(tp) == [False, True, False]
    found, _ = match_frame(gt, gt_l, pr, pr_l, np.array([0.5, 0.2, 0.8]), score=0.3)
    assert list(found) == [True, False, False]  # the 0.2 prediction doesn't count
    assert nearest_same_class(gt, gt_l)[0] == pytest.approx(5) and np.isinf(
        nearest_same_class(gt, gt_l)[2])
    c = corners(np.array([0, 0, 1, 2, 4, 2, np.pi / 2]))  # length 4 along y after the turn
    assert np.ptp(c[:, 1]) == pytest.approx(4) and np.ptp(c[:, 0]) == pytest.approx(2)
    assert c[:4, 2].max() == pytest.approx(0) and c[4:, 2].min() == pytest.approx(2)


def test_filter_drops_cycles_in_racks_and_out_of_range():
    b = _boxset(1, [[0, 5, 5, 1], [0, 49, 0, 1], [0, 51, 0, 1]])
    b.name = np.array(["bicycle", "car", "car"])
    racks = {0: np.array([[5, 5, 0, 2, 2, 2, 0]], dtype=float)}
    kept = filter_eval(b, racks, ground_truth=True)
    assert list(kept.name) == ["car"] and kept.xyz[0, 0] == 49


@pytest.mark.skipif(not os.environ.get("DUCKDB_PATH"), reason="needs the M1 DuckDB")
def test_index_boxes_round_trip_to_the_ground_truth():
    """Index boxes (keyframe ego frame) taken back to global, as predictions, must score as
    perfect detections against the devkit-style ground truth: this catches frame, yaw and
    size-order bugs in detect.index and detect.train.to_global."""
    import duckdb

    from detect.boxes import ground_truth
    from detect.data import DetectionDataset
    from detect.index import index_path
    from detect.train import to_global

    if not index_path().exists():
        pytest.skip("run `python -m detect.index` first")
    ds = DetectionDataset(index_path(), ["scene-0103"], train=False)
    dets = []
    for i in range(len(ds)):  # boxes with points: the ones evaluation keeps
        b, labels = ds.boxes(i)
        dets.append({"boxes": np.nan_to_num(b), "scores": np.ones(len(b), np.float32),
                     "labels": labels})
    tokens = [r["sample_token"] for r in ds.rows]
    con = duckdb.connect(os.environ["DUCKDB_PATH"], read_only=True)
    gt = ground_truth(con, tokens)
    pred = to_global(dets, ds.rows, tokens)
    res = Evaluation(filter_eval(gt, gt.racks, True), filter_eval(pred, gt.racks, False)).score()
    present = [c for c, ap in res["AP"].items() if (gt.name == c).any()]
    for c in present:
        assert res["AP"][c] > 0.99, c
    for c in present:
        for m in ("trans_err", "orient_err", "scale_err"):
            err = res["class_tp_errors"][f"{c}/{m}"]
            assert np.isnan(err) or err < 1e-3, (c, m, err)


def test_selection_never_touches_val_and_respects_the_pool():
    from detect.select import pool, random_scenes
    from detect.splits import scenes

    first = random_scenes(pool("train", []), 75, seed=0)
    second = random_scenes(pool("train", first), 75, seed=1)
    assert len(set(first)) == 75 and not set(first) & set(second)
    assert not (set(first) | set(second)) & set(scenes("val"))
    assert random_scenes(pool("train", []), 75, seed=0) == first  # reproducible
    with pytest.raises(ValueError):
        pool("train", scenes("val")[:1])


@pytest.mark.skipif(not os.environ.get("DUCKDB_PATH"), reason="needs the M1 DuckDB")
def test_mined_selection_finds_the_night_scenes_from_images_alone():
    from detect.select import mined_scenes, pool
    from mining.embed import out_path

    clip = out_path(os.environ["DUCKDB_PATH"])
    if not clip.exists():
        pytest.skip("run `python -m mining.embed` first")
    picked = mined_scenes(pool("mini_train", []), 3, ["a dark street at night"], clip)
    assert picked == ["scene-1077", "scene-1094", "scene-1100"]  # mini_train's night scenes
