import numpy as np
import pandas as pd
import pytest

from car_price.evaluate import inside, price_range, scores


def test_scores_on_known_numbers():
    result = scores(pd.Series([100.0, 200.0]), np.array([110.0, 100.0]))
    assert result["mae"] == 55.0
    assert result["median_error_pct"] == pytest.approx(30.0)
    assert result["within_20_pct"] == 50.0


def test_price_range_holds_the_asked_share_of_cars():
    random = np.random.default_rng(0)
    predicted = random.uniform(1_000, 50_000, 5_000)
    actual = pd.Series(predicted * random.lognormal(0, 0.2, 5_000))
    low, high = price_range(actual, predicted, 0.8)
    assert low < 1 < high
    assert inside(actual, predicted, low, high).mean() == pytest.approx(0.8, abs=0.01)
