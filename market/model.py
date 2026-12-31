"""The price model for all countries. It learns in two steps:

1. VersionWords is a linear model that gives every word of the version text a value, such as "quattro" or "gti",
   in general and in each country.
2. LightGBM gets the price of step 1 together with the age, distance, power and the other columns, and corrects it.

All models learn the logarithm of the price, so a 10% mistake counts the same on every car.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from lightgbm import LGBMRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from car_price.config import RANDOM_STATE

NUMBERS = ["age", "kilometers", "engine_cc", "power_hp", "price_year"]
CATEGORIES = ["country", "brand", "name", "fuel", "transmission", "body", "drive", "condition", "damaged"]
FACTS = ["fuel", "transmission", "body", "drive", "condition", "damaged"]
MIN_CARS = 5  # a name seen less often becomes "Other"
STEP_ONE_FOLDS = 5


def add_features(cars: pd.DataFrame) -> pd.DataFrame:
    cars = cars.assign(age=cars["price_year"] - cars["year"], name=cars["brand"] + " " + cars["model"].astype(str))
    cars[FACTS] = cars[FACTS].astype(object).fillna("Unknown")
    cars["version"] = cars["version"].fillna("")
    cars[NUMBERS] = cars[NUMBERS].astype("float32")
    return cars


def same_car(cars: pd.DataFrame) -> np.ndarray:
    """Listings of one car get one number, so a car is never in both the training and the test cars."""
    return cars.groupby(["country", "name", "year", "kilometers"]).ngroup().to_numpy()


class VersionWords:
    """A linear model on the words of each car. Fast, also with millions of cars."""

    def _text(self, cars: pd.DataFrame) -> list[str]:
        places = cars["country"].str.replace(" ", "")
        texts = cars["name"] + " " + cars["version"]
        return [
            f"{text} {' '.join(f'{place}_{word}' for word in text.split())}"
            for place, text in zip(places, texts, strict=True)
        ]

    def _numbers(self, cars: pd.DataFrame) -> sp.csr_matrix:
        age = cars["age"].clip(0, 40).to_numpy() / 10
        distance = np.log1p(cars["kilometers"].to_numpy()) / 10 - 1
        engine, power = cars["engine_cc"], cars["power_hp"]
        numbers = np.column_stack([
            np.ones(len(cars)), age, age**2, distance, distance**2, age * distance,
            engine.fillna(0) / 2000, engine.isna(), power.fillna(0) / 150, power.isna(),
        ]).astype("float32")
        countries = self._dummies(cars["country"], self.known["country"])
        each_country = [countries.multiply(numbers[:, [column]]) for column in range(numbers.shape[1])]
        facts = [self._dummies(cars[name], self.known[name]) for name in FACTS]
        return sp.hstack([*each_country, sp.csr_matrix(numbers), *facts]).tocsr()

    @staticmethod
    def _dummies(values: pd.Series, known: list[str]) -> sp.csr_matrix:
        codes = pd.Categorical(values, categories=known).codes
        rows = np.flatnonzero(codes >= 0)
        return sp.csr_matrix((np.ones(len(rows), "float32"), (rows, codes[rows])), shape=(len(values), len(known)))

    def _table(self, cars: pd.DataFrame, words: sp.csr_matrix) -> sp.csr_matrix:
        return sp.hstack([words, self._numbers(cars)]).tocsr()

    def _ridge(self, table: sp.csr_matrix, target: np.ndarray) -> Ridge:
        return Ridge(1.0, solver="sparse_cg", tol=1e-3).fit(table, target)

    def fit(self, cars: pd.DataFrame, target: pd.Series, estimate: bool = False) -> "VersionWords":
        """With `estimate`, also keep a prediction for each training car, made without that car."""
        self.known = {name: sorted(cars[name].unique()) for name in ["country", *FACTS]}
        self.words = TfidfVectorizer(token_pattern=r"\S+", min_df=4, sublinear_tf=True, dtype=np.float32)
        table, target = self._table(cars, self.words.fit_transform(self._text(cars))), np.asarray(target)
        self.ridge = self._ridge(table, target)
        if estimate:
            self.estimates = np.empty(len(cars))
            for learn, check in GroupKFold(STEP_ONE_FOLDS).split(cars, groups=same_car(cars)):
                self.estimates[check] = self._ridge(table[learn], target[learn]).predict(table[check])
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return self.ridge.predict(self._table(cars, self.words.transform(self._text(cars))))


class Boosted:
    """A boosting model that understands categories. The rare names are found in the training cars only."""

    def __init__(self, model) -> None:
        self.model = model

    def _table(self, cars: pd.DataFrame) -> pd.DataFrame:
        table = cars[[*NUMBERS, *CATEGORIES]].copy()
        for column, known in self.known.items():
            table[column] = pd.Categorical(table[column].where(table[column].isin(known), "Other"), categories=known)
        return table

    def _learn_names(self, cars: pd.DataFrame) -> None:
        self.known = {}
        for column in CATEGORIES:
            counts = cars[column].value_counts()
            self.known[column] = sorted({*counts[counts >= MIN_CARS].index, "Other"})

    def fit(self, cars: pd.DataFrame, target: pd.Series) -> "Boosted":
        self._learn_names(cars)
        self.model.fit(self._table(cars), target)
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._table(cars))


class TwoSteps(Boosted):
    def fit(self, cars: pd.DataFrame, target: pd.Series, keep_estimates: bool = False) -> "TwoSteps":
        self._learn_names(cars)
        self.first = VersionWords().fit(cars, target, estimate=True)
        table = self._table(cars).assign(words=self.first.estimates)
        if not keep_estimates:
            del self.first.estimates
        self.model.fit(table, target)
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._table(cars).assign(words=self.first.predict(cars)))


class CountryMiddle:
    def fit(self, cars: pd.DataFrame, target: pd.Series) -> "CountryMiddle":
        self.middle = target.groupby(cars["country"]).median()
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return cars["country"].map(self.middle).to_numpy()


def lightgbm(trees: int = 3000, leaves: int = 127, objective: str = "l1") -> LGBMRegressor:
    """The "l1" objective makes the average error as small as possible, and odd prices pull less on it."""
    return LGBMRegressor(
        objective=objective, n_estimators=trees, learning_rate=0.04, num_leaves=leaves, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.6, min_child_samples=15, cat_smooth=5, verbose=-1,
        random_state=RANDOM_STATE,
    )
