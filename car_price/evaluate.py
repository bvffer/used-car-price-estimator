"""Error measurements and the checks that explain a model."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RepeatedKFold

from car_price.config import CV_FOLDS, CV_REPEATS, MODEL_NAME, RANDOM_STATE, TRIM

# Columns that only make sense together are shuffled together.
FEATURE_GROUPS = {
    "Brand and model": ["brand", MODEL_NAME],
    "Trim": [TRIM],
    "Year": ["age"],
    "Kilometers driven": ["kilometers"],
    "Engine and power": ["engine_cc", "power_bhp"],
    "Seats": ["seats"],
    "Fuel economy": ["fuel_economy_kmpl"],
    "Fuel": ["fuel"],
    "Gearbox": ["transmission"],
    "Owner": ["owner"],
    "City": ["city"],
}
PRICE_EDGES = [0, 3_000, 6_000, 10_000, 25_000, np.inf]


def scores(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """The error measurements used everywhere in this project. Prices are in dollars."""
    actual = np.asarray(actual, dtype=float)
    error = np.abs(predicted - actual)
    relative = error / actual
    squared = (predicted - actual) ** 2
    return {
        "mae": float(error.mean()),
        "rmse": float(np.sqrt(squared.mean())),
        "r2": float(1 - squared.sum() / ((actual - actual.mean()) ** 2).sum()),
        "median_error_pct": float(np.median(relative) * 100),
        "within_20_pct": float((relative <= 0.2).mean() * 100),
    }


def cross_validate(build: Callable, X: pd.DataFrame, y: pd.Series, repeats: int = CV_REPEATS) -> pd.DataFrame:
    """Scores of each fold. The model never sees the cars it is scored on."""
    folds = RepeatedKFold(n_splits=CV_FOLDS, n_repeats=repeats, random_state=RANDOM_STATE)
    results = []
    for train, check in folds.split(X):
        model = build().fit(X.iloc[train], y.iloc[train])
        result = scores(y.iloc[check], model.predict(X.iloc[check]))
        result["train_mae"] = scores(y.iloc[train], model.predict(X.iloc[train]))["mae"]
        results.append(result)
    return pd.DataFrame(results)


def out_of_fold(build: Callable, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """A prediction for every car, made by a model that was trained without that car."""
    predicted = np.empty(len(y))
    for train, check in KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X):
        predicted[check] = build().fit(X.iloc[train], y.iloc[train]).predict(X.iloc[check])
    return predicted


def price_ranges(actual: pd.Series, predicted: np.ndarray, coverage: float) -> list[dict]:
    """How far real prices usually are from the prediction, as two multipliers.

    Each price level gets its own pair, because cheap cars are harder to price than middle ones.
    """
    actual = np.asarray(actual)
    rows = []
    for start, end in zip(PRICE_EDGES[:-1], PRICE_EDGES[1:], strict=True):
        band = (predicted >= start) & (predicted < end)
        # A level with very few cars uses all of them instead.
        ratio = actual[band] / predicted[band] if band.sum() >= 50 else actual / predicted
        low, high = np.quantile(ratio, [(1 - coverage) / 2, (1 + coverage) / 2])
        rows.append({"up_to": end if np.isfinite(end) else None, "low": float(low), "high": float(high)})
    return rows


def limits(predicted: float, ranges: list[dict]) -> tuple[float, float]:
    """The lowest and highest usual price for one prediction."""
    row = next(row for row in ranges if row["up_to"] is None or predicted < row["up_to"])
    return predicted * row["low"], predicted * row["high"]


def inside(actual: pd.Series, predicted: np.ndarray, ranges: list[dict]) -> np.ndarray:
    pairs = [limits(price, ranges) for price in predicted]
    return np.array([low <= price <= high for price, (low, high) in zip(actual, pairs, strict=True)])


def importance(model, X: pd.DataFrame, y: pd.Series, repeats: int = 5) -> list[dict]:
    """How much the average error grows when one kind of information is mixed up between cars."""
    normal = scores(y, model.predict(X))["mae"]
    random = np.random.default_rng(RANDOM_STATE)
    rows = []
    for name, columns in FEATURE_GROUPS.items():
        worse = []
        for _ in range(repeats):
            mixed = X.copy()
            order = random.permutation(len(X))
            for column in columns:
                mixed[column] = X[column].to_numpy()[order]
            worse.append(scores(y, model.predict(mixed))["mae"] - normal)
        rows.append({"feature": name, "extra_error": float(np.mean(worse))})
    return sorted(rows, key=lambda row: -row["extra_error"])


def by_price(actual: pd.Series, predicted: np.ndarray, ranges: list[dict]) -> list[dict]:
    """Errors for cheap, middle and expensive cars."""
    actual = np.asarray(actual)
    covered = inside(actual, predicted, ranges)
    rows = []
    for start, end in zip(PRICE_EDGES[:-1], PRICE_EDGES[1:], strict=True):
        band = (actual >= start) & (actual < end)
        if band.any():
            result = scores(actual[band], predicted[band])
            rows.append({
                "from": float(actual[band].min()), "to": float(actual[band].max()), "cars": int(band.sum()),
                "mae": result["mae"], "median_error_pct": result["median_error_pct"],
                "bias_pct": float((np.median(predicted[band] / actual[band]) - 1) * 100),
                "coverage": float(covered[band].mean()),
            })
    return rows


def learning_curve(build: Callable, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Average error when only a part of the training cars is used."""
    rows = []
    for share in (0.1, 0.25, 0.5, 0.75, 1.0):
        errors, used = [], 0
        for train, check in KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X):
            part = train if share == 1 else np.random.default_rng(RANDOM_STATE).choice(
                train, int(len(train) * share), replace=False
            )
            used = len(part)
            model = build().fit(X.iloc[part], y.iloc[part])
            errors.append(scores(y.iloc[check], model.predict(X.iloc[check]))["mae"])
        rows.append({"cars": used, "mae": float(np.mean(errors))})
    return rows
