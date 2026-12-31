"""Checks the trained model that ships with the app, and opens every page."""

from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from car_price.config import DATA_YEAR, ROOT
from car_price.predict import Car, Estimate, Estimator

APP = str(ROOT / "streamlit_app.py")
CRETA = Car("Hyundai", "Hyundai Creta", "Diesel", "Manual", 2016, 50_000, "First", "Mumbai", "1.6 CRDi SX",
            1582, 126.2, 5, 19.67)


@pytest.fixture(scope="module")
def estimator():
    return Estimator()


def test_prices_follow_common_sense(estimator):
    newer, normal, older = estimator.estimate(replace(CRETA, year=2018), CRETA, replace(CRETA, year=2015))
    assert newer.price > normal.price > older.price
    assert normal.low < normal.price < normal.high


def test_category_follows_the_price(estimator):
    low, _, high = estimator.classes["edges"]
    assert estimator.category(Estimate(low - 1, 0, 0)) == "Budget"
    assert estimator.category(Estimate(low + 1, 0, 0)) == "Mid-range"
    assert estimator.category(Estimate(high + 1, 0, 0)) == "Luxury"


def test_missing_specs_still_give_a_price(estimator):
    car = replace(CRETA, engine_cc=None, power_bhp=None, seats=None, fuel_economy_kmpl=None)
    assert estimator.estimate(car)[0].price == pytest.approx(estimator.estimate(CRETA)[0].price, rel=0.1)


def test_warnings_for_cars_the_model_hardly_knows(estimator):
    assert estimator.warnings(CRETA) == []
    assert "rough guess" in estimator.warnings(replace(CRETA, fuel="Electric"))[0]
    assert "this year is a guess" in estimator.warnings(replace(CRETA, year=2005))[0]


@pytest.mark.parametrize("change", [{"year": DATA_YEAR + 1}, {"kilometers": 0}, {"kilometers": 900_000}])
def test_impossible_cars_are_refused(change):
    with pytest.raises(ValueError, match="cannot be priced|Kilometers must be"):
        replace(CRETA, **change)


@pytest.mark.parametrize(("asking", "answer"), [(5_000, "below"), (10_000, "inside"), (20_000, "above")])
def test_asking_price(asking, answer):
    assert Estimate(10_000, 8_000, 12_000).judge(asking) == answer


@pytest.mark.parametrize("page", ["estimate", "models", "categories", "data", "market", "about"])
def test_pages_open(page):
    app = AppTest.from_file(APP, default_timeout=60).run()
    if page != "estimate":
        app.switch_page(f"app_pages/{page}.py").run()
    assert not app.exception
    assert app.title


def test_choosing_another_car_changes_the_price():
    app = AppTest.from_file(APP, default_timeout=60).run()
    before = app.metric[0].value
    app.selectbox[0].select("BMW").run()
    assert not app.exception
    assert app.metric[0].value != before
    app.number_input[2].set_value(1_000_000.0).run()
    assert "above the estimate" in app.warning[0].value
