"""Turns cleaned cars into the numbers a model can learn from.

Everything here learns from the training cars only, because it runs inside each model's pipeline.
"""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from car_price.config import CATEGORICAL, MODEL_NAME, NUMERIC, RANDOM_STATE, TRIM

SPECS = ["engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"]
RATIOS = ["km_per_year", "bhp_per_litre", "log_kilometers"]
# A trim word such as "sx" or "crdi" must appear in this many cars to be used.
MIN_TRIM_CARS = 4
MIN_CATEGORY_CARS = 3


def trim_words() -> CountVectorizer:
    """One yes/no column for each common word in the trim, such as "sx", "at" or "1.6"."""
    return CountVectorizer(binary=True, min_df=MIN_TRIM_CARS, token_pattern=r"[^\s()]+")


class FillFromSimilarCars(TransformerMixin, BaseEstimator):
    """Fill missing specs with the usual value of the same model, then brand, then all cars."""

    def fit(self, cars: pd.DataFrame, y=None) -> Self:
        self.by_model_ = cars.groupby(MODEL_NAME)[SPECS].median()
        self.by_brand_ = cars.groupby("brand")[SPECS].median()
        self.overall_ = cars[SPECS].median()
        return self

    def transform(self, cars: pd.DataFrame) -> pd.DataFrame:
        cars = cars.copy()
        for column in SPECS:
            cars[column] = (
                cars[column]
                .fillna(cars[MODEL_NAME].map(self.by_model_[column]))
                .fillna(cars["brand"].map(self.by_brand_[column]))
                .fillna(self.overall_[column])
            )
        return cars


class AddRatios(TransformerMixin, BaseEstimator):
    """Extra columns made from the others. Tested, but they did not help the best model."""

    def fit(self, cars: pd.DataFrame, y=None) -> Self:
        self.fitted_ = True
        return self

    def transform(self, cars: pd.DataFrame) -> pd.DataFrame:
        return cars.assign(
            km_per_year=cars["kilometers"] / (cars["age"] + 1),
            bhp_per_litre=cars["power_bhp"] / cars["engine_cc"] * 1000,
            log_kilometers=np.log(cars["kilometers"]),
        )


class CategoryTable(TransformerMixin, BaseEstimator):
    """A table for boosting models that understand categories without one-hot columns."""

    def fit(self, cars: pd.DataFrame, y=None) -> Self:
        self.categories_ = {}
        for column in [*CATEGORICAL, MODEL_NAME]:
            counts = cars[column].value_counts()
            common = sorted(counts[counts >= MIN_CATEGORY_CARS].index)
            self.categories_[column] = [*common, "Other"]
        self.words_ = trim_words().fit(cars[TRIM])
        return self

    def transform(self, cars: pd.DataFrame) -> pd.DataFrame:
        table = cars[NUMERIC].copy()
        for column, known in self.categories_.items():
            values = cars[column].where(cars[column].isin(known), "Other")
            table[column] = pd.Categorical(values, categories=known)
        words = self.words_.transform(cars[TRIM]).toarray()
        names = [f"trim_{number}" for number in range(words.shape[1])]
        return table.join(pd.DataFrame(words, columns=names, index=cars.index))


def one_hot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_CARS)


def scaled_table(
    *, categories: bool = True, car_model: bool = True, similar: bool = True, trim: bool = True, ratios: bool = False
) -> Pipeline:
    """Scaled numbers and one-hot columns, for models that measure distance or add up effects.

    The switches exist so training can measure what each group of features adds.
    """
    numbers = [*NUMERIC, *(RATIOS if ratios else [])]
    parts = [("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers)]
    if categories:
        parts.append(("categories", one_hot(), CATEGORICAL))
    if car_model:
        parts.append(("car_model", one_hot(), [MODEL_NAME]))
    if trim:
        parts.append(("trim", trim_words(), TRIM))

    steps = []
    if similar:
        steps.append(("fill", FillFromSimilarCars()))
    if ratios:
        steps.append(("ratios", AddRatios()))
    return Pipeline([*steps, ("table", ColumnTransformer(parts))])


def tree_table(target: str = "continuous") -> Pipeline:
    """For trees and forests: the car model becomes the average price (or category) of that model."""
    return Pipeline([
        ("fill", FillFromSimilarCars()),
        ("table", ColumnTransformer([
            ("numbers", "passthrough", NUMERIC),
            ("categories", one_hot(), CATEGORICAL),
            ("car_model", TargetEncoder(target_type=target, random_state=RANDOM_STATE), [MODEL_NAME]),
            ("trim", trim_words(), TRIM),
        ], sparse_threshold=0)),
    ])
