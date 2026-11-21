"""Golden test: track.bootstrap's rescoring from per-scene counts, at weight 1 per scene,
reproduces the devkit's TrackingEval numbers on noisy mini_val tracks.

The per-scene counts themselves are checked to sum to the devkit's totals inside
scripts/track_eval_devkit.py before they're written. Needs the fixture
(`make devkit-tracking-fixtures`); skips otherwise.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv()
FIXTURE = Path(os.environ.get("DATA_OUT", "/nonexistent")) / "fixtures" / "devkit_tracking"
pytestmark = pytest.mark.skipif(not (FIXTURE / "per_scene_counts.json").exists(),
                                reason="needs `make devkit-tracking-fixtures`")


@pytest.fixture(scope="module")
def ours_and_devkit():
    from track.bootstrap import load, score
    run = load(FIXTURE)
    ours = score(run, np.ones((1, len(run["scenes"]))))
    return ours, json.loads((FIXTURE / "metrics_summary.json").read_text())


@pytest.mark.parametrize("metric", ["amota", "amotp", "mota", "motp", "recall", "faf",
                                    "ids", "frag", "fp", "fn", "tp", "mt", "ml"])
def test_per_class_metrics_match_devkit(ours_and_devkit, metric):
    ours, ref = ours_and_devkit
    for cls, v in ref["label_metrics"][metric].items():
        mine = ours[cls][metric][0] if cls in ours else np.nan
        if v is None or np.isnan(v):
            assert np.isnan(mine), cls
        else:
            assert mine == pytest.approx(v, abs=1e-9), cls


@pytest.mark.parametrize("metric", ["amota", "amotp", "mota", "ids", "frag", "fp", "fn"])
def test_overall_matches_devkit(ours_and_devkit, metric):
    ours, ref = ours_and_devkit
    assert ours["all"][metric][0] == pytest.approx(ref[metric], abs=1e-9)
