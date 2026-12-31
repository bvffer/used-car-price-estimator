import numpy as np
import pandas as pd

from car_price.catalog import build_catalog
from car_price.data import clean
from car_price.insights import like_for_like


def test_catalog_has_one_row_per_version(raw):
    catalog = build_catalog(clean(raw))
    creta = catalog[catalog["model"] == "Hyundai Creta"].iloc[0]
    assert len(catalog) == 3
    assert (creta["engine_cc"], creta["cars_seen"], creta["first_year"]) == (1582.0, 1, 2015)


def test_like_for_like_finds_a_known_effect():
    """Prices are built to lose exactly 10% a year, for a cheap and an expensive car."""
    random = np.random.default_rng(0)
    age = np.tile(np.arange(10.0), 8)
    model = np.repeat(["Cheap", "Expensive"], 40)
    cars = pd.DataFrame({
        "model": model, "fuel": "Petrol", "transmission": "Manual", "age": age,
        "kilometers": random.uniform(10_000, 90_000, 80),
        "owner": random.choice(["First", "Second", "Third"], 80),
        "price_usd": np.where(model == "Cheap", 3_000.0, 30_000.0) * 0.9**age,
    })
    effects = like_for_like(cars)
    assert effects["one_year_older"] == -10.0
    assert abs(effects["ten_thousand_km_more"]) < 0.1
