"""Loads the trained model and prices one car."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from car_price.config import (
    ARTIFACTS_DIR,
    CATALOG_FILE,
    DATA_YEAR,
    FEATURES,
    INSIGHTS_FILE,
    MAX_KILOMETERS,
    METRICS_FILE,
    MODEL_FILE,
    PREDICTIONS_FILE,
)

# Below this many similar cars the app tells the user to be careful.
FEW_CARS = 10


@dataclass(frozen=True)
class Car:
    """What the model needs to know about a car."""

    brand: str
    model: str
    fuel: str
    transmission: str
    year: int
    kilometers: float
    owner: str
    city: str
    engine_cc: float | None = None
    power_bhp: float | None = None
    seats: float | None = None
    fuel_economy_kmpl: float | None = None

    def __post_init__(self) -> None:
        if self.year > DATA_YEAR:
            raise ValueError(f"The data ends in {DATA_YEAR}, so newer cars cannot be priced")
        if not 0 < self.kilometers <= MAX_KILOMETERS:
            raise ValueError(f"Kilometers must be between 1 and {MAX_KILOMETERS:,}")


@dataclass(frozen=True)
class Estimate:
    """A price in lakh and the range that most similar cars sell in."""

    price: float
    low: float
    high: float

    def judge(self, asking: float) -> str:
        """Say if an asking price is below, inside or above the usual range."""
        if asking < self.low:
            return "below"
        return "above" if asking > self.high else "inside"


def to_features(cars: list[Car]) -> pd.DataFrame:
    """Build the table the model expects."""
    table = pd.DataFrame([asdict(car) for car in cars])
    table["age"] = float(DATA_YEAR) - table["year"]
    numbers = ["kilometers", "engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"]
    table[numbers] = table[numbers].astype(float)
    return table[FEATURES]


class Estimator:
    """The trained model together with everything the app shows about it."""

    def __init__(self, folder: Path = ARTIFACTS_DIR) -> None:
        self.model = joblib.load(folder / MODEL_FILE)
        self.metrics = json.loads((folder / METRICS_FILE).read_text(encoding="utf-8"))
        self.insights = json.loads((folder / INSIGHTS_FILE).read_text(encoding="utf-8"))
        self.catalog = pd.read_csv(folder / CATALOG_FILE)
        self.test_predictions = pd.read_csv(folder / PREDICTIONS_FILE)

    def estimate(self, *cars: Car) -> list[Estimate]:
        """Price one or more cars."""
        prices = self.model.predict(to_features(list(cars)))
        low, high = self.metrics["range"]["low"], self.metrics["range"]["high"]
        return [Estimate(float(price), float(price * low), float(price * high)) for price in prices]

    def version(self, car: Car) -> pd.Series | None:
        """The catalog row for this brand, model, fuel and gearbox."""
        rows = self.catalog[
            (self.catalog["brand"] == car.brand)
            & (self.catalog["model"] == car.model)
            & (self.catalog["fuel"] == car.fuel)
            & (self.catalog["transmission"] == car.transmission)
        ]
        return None if rows.empty else rows.iloc[0]

    def warnings(self, car: Car) -> list[str]:
        """Reasons to trust this estimate less."""
        version = self.version(car)
        if version is None:
            return ["The model never saw this version of the car, so the price is a rough guess."]
        notes = []
        if version["cars_seen"] < FEW_CARS:
            seen = int(version["cars_seen"])
            cars = "car" if seen == 1 else "cars"
            notes.append(f"The model learned from only {seen} {cars} like this one.")
        if not version["first_year"] <= car.year <= version["last_year"]:
            notes.append(
                f"The cars it saw were from {int(version['first_year'])} to {int(version['last_year'])}."
            )
        return notes


def spec(value: float) -> float | None:
    """Turn an empty catalog cell into None."""
    return None if value is None or np.isnan(value) else float(value)
