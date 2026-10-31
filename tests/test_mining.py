"""Mining: the Wilson interval used for every precision@k."""

import pytest

from mining.search import wilson


def test_wilson_known_values_and_bounds():
    lo, hi = wilson(16, 20)  # textbook: 0.80 -> [0.584, 0.919]
    assert lo == pytest.approx(0.584, abs=1e-3) and hi == pytest.approx(0.919, abs=1e-3)
    assert wilson(0, 20)[0] == 0.0 and wilson(20, 20)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)
