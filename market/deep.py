"""The deep learning test. It runs on a computer with a graphics card, not on GitHub:

    pip install -r requirements-deep.txt
    python -m market.ingest
    python -m market.deep

RealMLP, a neural network for tables, gets the same cars, the same split and the same first step as LightGBM.
The results go to market_data/deep.json. The report on Hugging Face is made from them.
"""

import json
import logging
import platform
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from car_price.config import MARKET_DIR, RANDOM_STATE
from car_price.evaluate import scores
from market.ingest import TRAINING_FILE
from market.model import CATEGORIES, TwoSteps, VersionWords, add_features, lightgbm, same_car
from market.train import FOLDS, split_market

log = logging.getLogger("market.deep")
RESULTS = MARKET_DIR / "deep.json"
NETWORK, BOOSTING, AVERAGE = "RealMLP", "LightGBM", "Average of both"


class RealMLP(TwoSteps):
    """The same two steps as TwoSteps, but the second step is a neural network."""

    def __init__(self) -> None:
        pass

    def _filled(self, cars: pd.DataFrame, words: np.ndarray) -> pd.DataFrame:
        """A network cannot use empty numbers, so they get the middle value and a column that says so."""
        table = self._table(cars).assign(words=words.astype("float32"), distance=np.log1p(cars["kilometers"]))
        for column, middle in self.middles.items():
            table[f"no_{column}"] = table[column].isna().astype("float32")
            table[column] = table[column].fillna(middle)
        return table

    def fit(self, cars: pd.DataFrame, target: pd.Series, first: VersionWords) -> "RealMLP":
        from pytabkit import RealMLP_TD_Regressor

        self.first = first
        self._learn_names(cars)
        self.middles = {name: float(cars[name].median()) for name in ("engine_cc", "power_hp")}
        self.model = RealMLP_TD_Regressor(
            n_cv=1, n_refit=0, random_state=RANDOM_STATE, verbosity=0, train_metric_name="mae", val_metric_name="mae",
        )
        self.model.fit(self._filled(cars, first.estimates), target, cat_col_names=CATEGORIES)
        return self

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        return np.ravel(self.model.predict(self._filled(cars, self.first.predict(cars))))


def machine() -> dict[str, str]:
    import torch

    card = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"Graphics card": card, "System": f"{platform.system()} {platform.release()}",
            "Python": platform.python_version(), "PyTorch": torch.__version__}


def test_once(train: pd.DataFrame, check: pd.DataFrame, name: str) -> dict:
    """Train both models on the same cars and measure them, and their average, on the same other cars."""
    target, prices = np.log(train["price_usd"]), check["price_usd"]
    start = time.perf_counter()
    boosting = TwoSteps(lightgbm()).fit(train, target, keep_estimates=True)
    middle = time.perf_counter()
    network = RealMLP().fit(train, target, boosting.first)
    seconds = {BOOSTING: middle - start, NETWORK: time.perf_counter() - middle}
    logs = {BOOSTING: boosting.predict(check), NETWORK: network.predict(check)}
    logs[AVERAGE] = (logs[BOOSTING] + logs[NETWORK]) / 2
    result = {model: scores(prices, np.exp(value)) | {"seconds": seconds.get(model, sum(seconds.values()))}
              for model, value in logs.items()}
    for model, row in result.items():
        log.info("%-14s %-16s average error $%.0f, typical %.1f%% (%.0f s)", name, model, row["mae"],
                 row["median_error_pct"], row["seconds"])
    return {"name": name, "learned_from": len(train), "tested_on": len(check), "models": result}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore")
    train, locked = split_market(add_features(pd.read_parquet(TRAINING_FILE)))
    train = train[train["published"]]
    result = {"machine": machine(), "tests": []}
    folds = GroupKFold(FOLDS).split(train, groups=same_car(train))
    parts = [(f"Round {place}", train.iloc[a], train.iloc[b]) for place, (a, b) in enumerate(folds, 1)]
    for name, learn, check in [*parts, ("Locked cars", train, locked)]:
        result["tests"].append(test_once(learn, check, name))
        RESULTS.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
