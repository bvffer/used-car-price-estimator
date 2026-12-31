"""Runs the whole training cycle on a small made-up file with three quick models."""

import json

import numpy as np
import pandas as pd
import pytest

from car_price import classify, train
from car_price.config import DATA_YEAR
from car_price.models import CANDIDATES
from car_price.predict import Car, Estimator

QUICK = {"Always the middle price", "Ridge", "Decision tree"}


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    random = np.random.default_rng(1)
    cars = [("Honda City", 1497, 117, 9.0), ("Maruti Swift", 1197, 82, 5.0), ("BMW 3 Series", 1995, 190, 30.0)]
    rows = []
    for number in range(400):
        name, engine, power, price = cars[number % 3]
        trim = random.choice(["VX", "SV Diesel"])
        year = int(random.integers(2005, DATA_YEAR + 1))
        rows.append({
            "S.No.": number, "Name": f"{name} {trim}", "Location": random.choice(["Pune", "Delhi"]), "Year": year,
            "Kilometers_Driven": int(random.integers(5_000, 120_000)), "Fuel_Type": "Petrol",
            "Transmission": "Manual", "Owner_Type": random.choice(["First", "Second", "Third"]),
            "Mileage": f"{random.integers(12, 24)}.0 kmpl", "Engine": f"{engine} CC", "Power": f"{power} bhp",
            "Seats": random.choice([5.0, 7.0]), "New_Price": None,
            "Price": round(price * 0.9 ** (DATA_YEAR - year) * random.lognormal(0, 0.05), 2),
        })
    path = tmp_path_factory.mktemp("data") / "used_cars_data.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_full_cycle(data_file, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "WORST_ALLOWED_ERROR", 3_000)
    metrics = train.run(data_file, tmp_path, [model for model in CANDIDATES if model.name in QUICK])

    assert metrics["chosen"] == "Ridge"
    assert metrics["test"]["Ridge"]["r2"] > 0.95
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))["chosen"] == "Ridge"

    quick = {name: classify.CLASSIFIERS[name] for name in ("Always the same category", "Decision tree")}
    classes = classify.run(data_file, tmp_path, quick)
    assert classes["chosen"] == classify.BY_PRICE
    assert classes["comparison"][0]["test_accuracy"] > 0.8
    assert sum(map(sum, classes["confusion"])) == metrics["rows"]["test"]

    estimator = Estimator(tmp_path)
    car = Car("Honda", "Honda City", "Petrol", "Manual", 2015, 40_000, "First", "Pune", "VX", 1497, 117, 5, 17)
    estimate = estimator.estimate(car)[0]
    assert estimate.price == pytest.approx(9.0 * 0.9**4 * 1069.8, rel=0.15)
    assert estimate.low < estimate.price < estimate.high


def test_a_bad_model_is_not_saved(data_file, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "WORST_ALLOWED_ERROR", 1)
    with pytest.raises(SystemExit, match="Nothing was saved"):
        train.run(data_file, tmp_path, [model for model in CANDIDATES if model.name in QUICK])
    assert not list(tmp_path.iterdir())
