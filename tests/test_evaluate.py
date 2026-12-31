import numpy as np
import pandas as pd
import pytest

from car_price.evaluate import inside, price_ranges, scores
from car_price.predict import limits


def test_scores_on_known_numbers():
    result = scores(pd.Series([100.0, 200.0]), np.array([110.0, 100.0]))
    assert result["mae"] == 55.0
    assert result["median_error_pct"] == pytest.approx(30.0)
    assert result["within_20_pct"] == 50.0


def test_price_range_holds_the_asked_share_at_every_price_level():
    random = np.random.default_rng(0)
    predicted = random.uniform(500, 50_000, 20_000)
    spread = np.where(predicted < 3_000, 0.4, 0.1)  # cheap cars are harder to price
    actual = pd.Series(predicted * np.exp(random.normal(0, spread)))
    ranges = price_ranges(actual, predicted, 0.8)
    covered = inside(actual, predicted, ranges)
    assert covered[predicted < 3_000].mean() == pytest.approx(0.8, abs=0.02)
    assert covered[predicted >= 3_000].mean() == pytest.approx(0.8, abs=0.02)
    low, high = limits(2_000, ranges)
    assert high / low > 2 > limits(20_000, ranges)[1] / limits(20_000, ranges)[0]
