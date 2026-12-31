"""The deep learning test. It runs on a computer with a graphics card, not on GitHub:

    pip install -r requirements/deep.txt
    python -m market.ingest
    python -m market.deep

RealMLP, a neural network for tables, gets the same cars, the same split and the same first step as LightGBM.
The results go to market_data/deep.json. The report on Hugging Face is made from them.
"""

import argparse
import json
import logging
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from car_price.config import DEEP_FILE, MARKET_DIR, RANDOM_STATE
from car_price.evaluate import scores
from market.ingest import TRAINING_FILE
from market.model import CATEGORIES, TwoSteps, VersionWords, add_features, lightgbm, same_car
from market.train import FOLDS, split_market

log = logging.getLogger("market.deep")
RESULTS = MARKET_DIR / DEEP_FILE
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


def test_once(train: pd.DataFrame, check: pd.DataFrame, name: str, threads: int) -> dict:
    """Train both models on the same cars and measure them, and their average, on the same other cars."""
    target, prices = np.log(train["price_usd"]), check["price_usd"]
    start = time.perf_counter()
    boosting = TwoSteps(lightgbm().set_params(n_jobs=threads)).fit(train, target, keep_estimates=True)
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


def parts() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """The cars to learn from and to check, for each test. Only the published cars are read, to save memory."""
    cars = pd.read_parquet(TRAINING_FILE, filters=[("published", "==", True)])
    train, locked = split_market(add_features(cars))
    folds = GroupKFold(FOLDS).split(train, groups=same_car(train))
    rounds = {f"Round {place}": (train.iloc[a], train.iloc[b]) for place, (a, b) in enumerate(folds, 1)}
    return rounds | {"Locked cars": (train, locked)}


def run_part(name: str, threads: int) -> dict:
    """One test, in its own process."""
    import torch

    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    log.setLevel(logging.INFO)
    warnings.filterwarnings("ignore")
    torch.set_num_threads(threads)
    return test_once(*parts()[name], name, threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--together", type=int, default=4, help="how many tests run at the same time")
    together = parser.parse_args().together
    names = [*(f"Round {place}" for place in range(1, FOLDS + 1)), "Locked cars"]
    threads = max(1, (os.cpu_count() or 1) // together)
    start, tests = time.perf_counter(), {}
    # The network learns in small batches, so one training leaves the graphics card mostly idle.
    with ProcessPoolExecutor(together, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(run_part, name, threads): name for name in names}
        for job in as_completed(jobs):
            tests[jobs[job]] = job.result()
    result = {
        "machine": machine(), "together": together, "seconds": time.perf_counter() - start,
        "tests": [tests[name] for name in names],
    }
    RESULTS.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
