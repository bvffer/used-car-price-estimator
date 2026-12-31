"""RealMLP, the only deep learning model in the project, and its average with LightGBM.

It needs PyTorch (requirements-deep.txt). Without a graphics card it is slow, so it learns from at most
MOST_CARS cars. LightGBM has no such limit.
"""

import numpy as np
import pandas as pd

from car_price.config import RANDOM_STATE
from market.model import CATEGORIES, TwoSteps, VersionWords, lightgbm

MOST_CARS = 300_000


class RealMLP(TwoSteps):
    """The same two steps as TwoSteps, but the second step is a neural network."""

    def __init__(self, epochs: int = 256) -> None:
        self.epochs = epochs

    def _numbers_filled(self, cars: pd.DataFrame, words: np.ndarray) -> pd.DataFrame:
        table = self._table(cars).assign(words=words.astype("float32"), distance=np.log1p(cars["kilometers"]))
        for column, middle in self.middles.items():
            table[f"no_{column}"] = table[column].isna().astype("float32")
            table[column] = table[column].fillna(middle)
        return table

    def fit(self, cars: pd.DataFrame, target: pd.Series) -> "RealMLP":
        return self.fit_second(cars, target, VersionWords().fit(cars, target, estimate=True))

    def fit_second(self, cars: pd.DataFrame, target: pd.Series, first) -> "RealMLP":
        """Train the network on a first step that is ready."""
        from pytabkit import RealMLP_TD_Regressor

        self.first, estimates = first, first.estimates
        if len(cars) > MOST_CARS:
            chosen = np.random.default_rng(RANDOM_STATE).choice(len(cars), MOST_CARS, replace=False)
            cars, target, estimates = cars.iloc[chosen], target.iloc[chosen], estimates[chosen]
        self._learn_names(cars)
        self.middles = {name: float(cars[name].median()) for name in ("engine_cc", "power_hp")}
        self.model = RealMLP_TD_Regressor(
            n_cv=1, n_refit=0, n_epochs=self.epochs, random_state=RANDOM_STATE, verbosity=0,
            train_metric_name="mae", val_metric_name="mae",
        )
        self.model.fit(self._numbers_filled(cars, estimates), target, cat_col_names=CATEGORIES)
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return np.ravel(self.model.predict(self._numbers_filled(cars, self.first.predict(cars))))


class Together:
    """The average of LightGBM and RealMLP. They make different mistakes, and the average cancels some of them."""

    def __init__(self, trees: int = 3000, leaves: int = 127, epochs: int = 256) -> None:
        self.boosting, self.network = TwoSteps(lightgbm(trees, leaves)), RealMLP(epochs)

    def fit(self, cars: pd.DataFrame, target: pd.Series) -> "Together":
        self.boosting.fit(cars, target, keep_estimates=True)
        self.network.fit_second(cars, target, self.boosting.first)
        del self.boosting.first.estimates
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return (self.boosting.predict(cars) + self.network.predict(cars)) / 2
