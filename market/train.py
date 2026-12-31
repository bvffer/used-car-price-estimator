"""Compares price models on the cars from all countries, and tests if those cars also help the Indian model:

    python -m market.ingest    # first: builds the data
    python -m market.train

All prices are in US dollars. The results go to market_data/models.json.
"""

import argparse
import importlib.util
import json
import logging
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder
from xgboost import XGBRegressor

from car_price import data as indian_data
from car_price.config import CV_FOLDS, DATA_YEAR, MARKET_MODELS_FILE, MODEL_NAME, RANDOM_STATE, ROOT, TEST_SHARE, TRIM
from car_price.evaluate import scores
from market.deep import RealMLP, Together
from market.ingest import OUTPUT_DIR, TRAINING_FILE
from market.model import (
    CATEGORIES,
    NUMBERS,
    Boosted,
    CountryMiddle,
    TwoSteps,
    VersionWords,
    add_features,
    lightgbm,
    same_car,
)
from market.standardize import clean_versions, family, plain

log = logging.getLogger("market.train")
R = RANDOM_STATE
BASELINE = "Middle price of the country"
FOLDS = 3


def with_target_encoder(model):
    numbers = SimpleImputer(strategy="median", add_indicator=True)
    columns = make_column_transformer((numbers, NUMBERS), (TargetEncoder(random_state=R), CATEGORIES))
    return make_pipeline(columns, model)


MODELS: dict[str, Callable] = {
    BASELINE: CountryMiddle,
    "Version words (Ridge)": VersionWords,
    "Extra trees": lambda: with_target_encoder(
        ExtraTreesRegressor(200, min_samples_leaf=2, max_features=0.6, n_jobs=-1, random_state=R)),
    "Histogram boosting": lambda: with_target_encoder(
        HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.06, max_leaf_nodes=63, l2_regularization=5, random_state=R)),
    "XGBoost": lambda: Boosted(XGBRegressor(
        n_estimators=1500, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.7,
        enable_categorical=True, random_state=R)),
    "LightGBM": lambda: Boosted(lightgbm()),
    "Version words + LightGBM": lambda: TwoSteps(lightgbm()),
}
if importlib.util.find_spec("pytabkit"):  # the packages of requirements-deep.txt
    MODELS |= {"RealMLP (deep learning)": RealMLP, "LightGBM and RealMLP together": Together}
# The final model learns from millions of cars, so it can be larger.
FINAL: dict[str, Callable] = MODELS | {"Version words + LightGBM": lambda: TwoSteps(lightgbm(5000, 255))}
if "LightGBM and RealMLP together" in MODELS:
    FINAL |= {"LightGBM and RealMLP together": lambda: Together(5000, 255)}


def fit_predict(build: Callable, train: pd.DataFrame, check: pd.DataFrame) -> np.ndarray:
    return np.exp(build().fit(train, np.log(train["price_usd"])).predict(check))


def compare(train: pd.DataFrame, models: dict[str, Callable]) -> list[dict]:
    folds = list(GroupKFold(FOLDS).split(train, groups=same_car(train)))
    rows = []
    for name, build in models.items():
        start = time.perf_counter()
        results = pd.DataFrame([
            scores(train["price_usd"].iloc[check], fit_predict(build, train.iloc[learn], train.iloc[check]))
            for learn, check in folds
        ]).mean()
        rows.append({"model": name, **{key: float(value) for key, value in results.items()}})
        log.info("%-28s average error $%.0f, typical %.1f%% (%.0f s)", name, results["mae"],
                 results["median_error_pct"], time.perf_counter() - start)
    return sorted(rows, key=lambda row: row["mae"])


def indian_cars(file: Path) -> pd.DataFrame:
    """The training cars of the Indian model in the shared columns. Its locked test cars are not touched."""
    cars, _ = indian_data.split_cars(indian_data.clean(indian_data.load(file)))
    cars = cars.reset_index(drop=True)
    brands = cars["brand"].replace({"Maruti Suzuki": "Suzuki", "Maruti": "Suzuki"})
    names = [
        family(shared, plain(model).removeprefix(f"{plain(brand)} "))
        for model, brand, shared in zip(cars[MODEL_NAME], cars["brand"], brands, strict=True)
    ]
    return add_features(pd.DataFrame({
        "country": "India", "brand": brands, "model": names, "year": DATA_YEAR - cars["age"],
        "version": clean_versions(cars[MODEL_NAME] + " " + cars[TRIM], cars["brand"]),
        "kilometers": cars["kilometers"], "fuel": cars["fuel"].replace({"CNG": "CNG or LPG", "LPG": "CNG or LPG"}),
        "transmission": cars["transmission"], "engine_cc": cars["engine_cc"], "power_hp": cars["power_bhp"],
        "body": None, "drive": None, "condition": None, "damaged": None,
        "price_year": DATA_YEAR, "price_usd": cars["price_usd"],
    }))


def test_on_india(indian: pd.DataFrame, market: pd.DataFrame, build: Callable) -> list[dict]:
    """The same model and the same Indian cars, with and without the extra data."""
    extras = {
        "Indian file only": market.iloc[:0],
        "+ Indian cars from other datasets": market[market["country"] == "India"],
        "+ cars from all countries": market[market["published"]],
    }
    rows = []
    for name, extra in extras.items():
        errors = []
        for learn, check in KFold(CV_FOLDS, shuffle=True, random_state=R).split(indian):
            train = pd.concat([indian.iloc[learn], extra], ignore_index=True) if len(extra) else indian.iloc[learn]
            errors.append(scores(indian["price_usd"].iloc[check], fit_predict(build, train, indian.iloc[check]))["mae"])
        rows.append({"data": name, "mae": float(np.mean(errors))})
        log.info("%-36s average error on Indian cars $%.0f", name, rows[-1]["mae"])
    return rows


def split_market(market: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All cars for training, and locked test cars from the published table. No car is in both."""
    cars = same_car(market)
    published = np.flatnonzero(market["published"])
    split = GroupShuffleSplit(1, test_size=TEST_SHARE, random_state=R)
    _, locked = next(split.split(published, groups=cars[published]))
    locked = published[locked]
    return market[~np.isin(cars, cars[locked])], market.iloc[locked]


def run(market: pd.DataFrame, indian: pd.DataFrame, models: dict = MODELS, final: dict = FINAL) -> tuple[dict, object]:
    """Choose with cross-validation on the published cars, train on all cars, then test once on the locked cars."""
    train, test = split_market(add_features(market))
    comparison = compare(train[train["published"]], models)
    chosen = comparison[0]["model"]
    india = test_on_india(indian, train, models[chosen])

    small = fit_predict(models[chosen], train[train["published"]], test)
    start = time.perf_counter()
    model = final[chosen]().fit(train, np.log(train["price_usd"]))
    log.info("Trained on %d cars in %.0f s", len(train), time.perf_counter() - start)
    predicted = pd.Series(np.exp(model.predict(test)), index=test.index)
    countries = [
        {"country": name, "cars": len(cars), "middle_price": float(cars["price_usd"].median()),
         **scores(cars["price_usd"], predicted[cars.index].to_numpy())}
        for name, cars in test.groupby("country")
    ]
    return {
        "chosen": chosen, "comparison": comparison, "india": india,
        "rows": {"compared": int(train["published"].sum()), "train": len(train), "test": len(test)},
        "test": scores(test["price_usd"], predicted.to_numpy()),
        "test_fewer_cars": scores(test["price_usd"], small),
        "countries": sorted(countries, key=lambda row: row["median_error_pct"]),
    }, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--indian-data", type=Path, help="path to used_cars_data.csv (downloaded if left out)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", message="Found unknown categories")

    if not TRAINING_FILE.exists():
        raise SystemExit("Build the data first: python -m market.ingest")
    indian = indian_cars(arguments.indian_data or indian_data.download())
    result, model = run(pd.read_parquet(TRAINING_FILE), indian)
    (OUTPUT_DIR / MARKET_MODELS_FILE).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    # Too large for the repo. GitHub keeps it as a download on the page of the training run.
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "market.joblib", compress=3)
    log.info("Best: %s, $%.0f on the locked cars, typical error %.1f%%", result["chosen"], result["test"]["mae"],
             result["test"]["median_error_pct"])


if __name__ == "__main__":
    main()
