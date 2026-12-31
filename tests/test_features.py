import numpy as np
import pandas as pd

from car_price.data import clean
from car_price.features import CategoryTable, FillFromSimilarCars


def test_missing_specs_come_from_the_same_model_then_brand_then_all(raw):
    cars = pd.concat([clean(raw)] * 2, ignore_index=True)
    cars.loc[0, "power_bhp"] = np.nan  # the second Wagon R still has 58.16
    filled = FillFromSimilarCars().fit(cars).transform(cars)
    assert filled.loc[0, "power_bhp"] == 58.16
    # No Honda has a power value, so the middle of all cars is used.
    assert filled.loc[2, "power_bhp"] == cars["power_bhp"].median()
    assert np.isnan(cars.loc[0, "power_bhp"])  # the input is not changed


def test_unknown_categories_become_other(raw):
    cars = pd.concat([clean(raw)] * 4, ignore_index=True)
    table = CategoryTable().fit(cars)
    new = cars.head(1).assign(city="Paris")
    assert table.transform(new)["city"].iloc[0] == "Other"
