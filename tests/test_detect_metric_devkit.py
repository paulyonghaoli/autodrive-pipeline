"""Golden test: detect.metric vs nuscenes-devkit's DetectionEval on the same predictions.

Agreement is to ~1e-9 (float rounding in velocities); the tolerance is 1e-6.
Needs nuScenes-mini, the M1 DuckDB with int_keyframe_boxes, and the fixture
(`make devkit-detection-fixtures`); skips otherwise.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv()
FIXTURE = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "fixtures" / "devkit_detection"
pytestmark = pytest.mark.skipif(not (FIXTURE / "metrics.json").exists(),
                                reason="needs `make devkit-detection-fixtures`")


@pytest.fixture(scope="module")
def ours_and_devkit():
    import duckdb

    from detect.boxes import filter_eval, from_submission, ground_truth, keyframe_ego_xy
    from detect.metric import Evaluation
    from detect.splits import keyframes

    con = duckdb.connect(os.environ["DUCKDB_PATH"], read_only=True)
    tokens = keyframes(con, "mini_val")
    sub = json.loads((FIXTURE / "pred.json").read_text())
    pred = from_submission(sub["results"], tokens, keyframe_ego_xy(con, tokens))
    gt = ground_truth(con, tokens)
    ev = Evaluation(filter_eval(gt, gt.racks, ground_truth=True),
                    filter_eval(pred, gt.racks, ground_truth=False))
    return ev.score(), json.loads((FIXTURE / "metrics.json").read_text())


def test_per_class_ap_matches_devkit(ours_and_devkit):
    ours, ref = ours_and_devkit
    for cls, ap in ref["mean_dist_aps"].items():
        assert ours["AP"][cls] == pytest.approx(ap, abs=1e-6), cls


def test_tp_errors_and_nds_match_devkit(ours_and_devkit):
    ours, ref = ours_and_devkit
    for metric, err in ref["tp_errors"].items():
        assert ours["tp_errors"][metric] == pytest.approx(err, abs=1e-6), metric
    for cls, errs in ref["label_tp_errors"].items():
        for metric, err in errs.items():
            mine = ours["class_tp_errors"][f"{cls}/{metric}"]
            assert (np.isnan(mine) and np.isnan(err)) or mine == pytest.approx(err, abs=1e-6)
    assert ours["mAP"] == pytest.approx(ref["mean_ap"], abs=1e-6)
    assert ours["NDS"] == pytest.approx(ref["nd_score"], abs=1e-6)
