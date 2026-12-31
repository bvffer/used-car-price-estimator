"""Loads the trained model and prices one car."""

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from car_price.config import (
    ARTIFACTS_DIR,
    CATALOG_FILE,
    CLASS_PREDICTIONS_FILE,
    CLASSES_FILE,
    DATA_YEAR,
    DEEP_FILE,
    FEATURES,
    INSIGHTS_FILE,
    LIGHT_MODEL_FILE,
    MARKET_DIR,
    MARKET_MODELS_FILE,
    MARKET_REPORT_FILE,
    MAX_KILOMETERS,
    METRICS_FILE,
    MODEL_FILE,
    PREDICTIONS_FILE,
)
from car_price.light import LightModel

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
    trim: str = ""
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
    """A price in dollars and the range that most similar cars sell in."""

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


def limits(predicted: float, ranges: list[dict]) -> tuple[float, float]:
    """The lowest and highest usual price for one prediction."""
    row = next(row for row in ranges if row["up_to"] is None or predicted < row["up_to"])
    return predicted * row["low"], predicted * row["high"]


def load_model(folder: Path):
    """The light version when there is one, because it opens faster and needs less."""
    if (folder / LIGHT_MODEL_FILE).exists():
        return LightModel(folder / LIGHT_MODEL_FILE)
    import joblib

    return joblib.load(folder / MODEL_FILE)


class Estimator:
    """The trained model together with everything the app shows about it.

    Each file is read when it is first needed, so a page never waits for data that it does not show.
    """

    def __init__(self, folder: Path = ARTIFACTS_DIR) -> None:
        self.folder = folder

    def _json(self, name: str) -> dict:
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    @cached_property
    def model(self):
        return load_model(self.folder)

    @cached_property
    def metrics(self) -> dict:
        return self._json(METRICS_FILE)

    @cached_property
    def insights(self) -> dict:
        return self._json(INSIGHTS_FILE)

    @cached_property
    def classes(self) -> dict:
        return self._json(CLASSES_FILE)

    @cached_property
    def market_data(self) -> dict:
        return json.loads((MARKET_DIR / MARKET_REPORT_FILE).read_text(encoding="utf-8"))

    @cached_property
    def market_models(self) -> dict | None:
        """The results for all countries, or None while that model is still training."""
        file = MARKET_DIR / MARKET_MODELS_FILE
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    @cached_property
    def deep_learning(self) -> dict | None:
        """The deep learning test. It does not run on GitHub, so its results can be missing."""
        file = MARKET_DIR / DEEP_FILE
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    @cached_property
    def catalog(self) -> pd.DataFrame:
        return pd.read_csv(self.folder / CATALOG_FILE).fillna({"trim": ""})

    @cached_property
    def test_categories(self) -> pd.DataFrame:
        return pd.read_csv(self.folder / CLASS_PREDICTIONS_FILE)

    @cached_property
    def test_predictions(self) -> pd.DataFrame:
        return pd.read_csv(self.folder / PREDICTIONS_FILE)

    def estimate(self, *cars: Car) -> list[Estimate]:
        """Price one or more cars."""
        prices = self.model.predict(to_features(list(cars)))
        levels = self.metrics["range"]["levels"]
        return [Estimate(float(price), *limits(float(price), levels)) for price in prices]

    def category(self, estimate: Estimate) -> str:
        """Budget, Mid-range, Premium or Luxury, always in line with the estimated price."""
        return self.classes["categories"][int(np.digitize(estimate.price, self.classes["edges"], right=True))]

    def similar(self, car: Car) -> pd.DataFrame:
        """The catalog rows with the same model, fuel and gearbox, for any trim."""
        return self.catalog[
            (self.catalog["model"] == car.model)
            & (self.catalog["fuel"] == car.fuel)
            & (self.catalog["transmission"] == car.transmission)
        ]

    def warnings(self, car: Car) -> list[str]:
        """Reasons to trust this estimate less."""
        similar = self.similar(car)
        if similar.empty:
            return ["The model never saw this version of the car, so the price is a rough guess."]
        notes = []
        seen = int(similar["cars_seen"].sum())
        if seen < FEW_CARS:
            cars = "car" if seen == 1 else "cars"
            notes.append(f"The model learned from only {seen} {cars} like this one.")
        first, last = int(similar["first_year"].min()), int(similar["last_year"].max())
        if not first <= car.year <= last:
            years = f"from {first}" if first == last else f"from {first} to {last}"
            notes.append(f"The cars like this one that it saw were {years}, so this year is a guess.")
        return notes


def spec(value: float) -> float | None:
    """Turn an empty catalog cell into None."""
    return None if value is None or np.isnan(value) else float(value)
