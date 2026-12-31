"""The full training cycle. Run with: python -m car_price.train

1. Download and clean the data, and lock 20% of the cars away for the final test.
2. Compare every model with cross-validation on the other 80%.
3. Tune the settings of the best few and choose the one with the lowest average error.
4. Measure what each group of features adds.
5. Test once on the locked cars, stop if the result is too bad, then train on all cars and save.
"""

import argparse
import json
import logging
import time
import warnings
from functools import partial
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline

from car_price import evaluate
from car_price.catalog import build_catalog
from car_price.config import (
    ARTIFACTS_DIR,
    CATALOG_FILE,
    CV_FOLDS,
    CV_REPEATS,
    DATA_YEAR,
    FEATURES,
    FINALISTS,
    INSIGHTS_FILE,
    METRICS_FILE,
    MODEL_FILE,
    MODEL_NAME,
    PREDICTIONS_FILE,
    RANDOM_STATE,
    RANGE_COVERAGE,
    TARGET,
    TEST_SHARE,
    WORST_ALLOWED_ERROR,
)
from car_price.data import clean, download, load
from car_price.features import scaled_table
from car_price.insights import build_insights
from car_price.models import CANDIDATES, Candidate

log = logging.getLogger("train")

FEATURE_STEPS = [
    ("Numbers only", {"categories": False, "car_model": False, "similar": False, "trim": False}),
    ("+ brand, fuel, gearbox, owner, city", {"car_model": False, "similar": False, "trim": False}),
    ("+ car model", {"similar": False, "trim": False}),
    ("+ missing specs from similar cars", {"trim": False}),
    ("+ words in the trim", {}),
    ("+ calculated ratios (not used)", {"ratios": True}),
]


def summary(folds: pd.DataFrame) -> dict[str, float]:
    """The average over all folds, with names that say it is a cross-validation result."""
    row = {f"cv_{name}": float(value) for name, value in folds.drop(columns="train_mae").mean().items()}
    return {**row, "cv_mae_std": float(folds["mae"].std()), "train_mae": float(folds["train_mae"].mean())}


def compare(candidates: list[Candidate], X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """First round: every model with its starting settings."""
    rows = []
    for candidate in candidates:
        started = time.perf_counter()
        folds = evaluate.cross_validate(candidate.build, X, y)
        seconds = (time.perf_counter() - started) / len(folds)
        rows.append({
            "model": candidate.name, "family": candidate.family, **summary(folds), "seconds": round(seconds, 1),
        })
        log.info("%-24s average error $%.0f (%.1fs per fold)", candidate.name, rows[-1]["cv_mae"], seconds)
    return sorted(rows, key=lambda row: row["cv_mae"])


def tune(candidates: list[Candidate], X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Second round: try the listed settings of each finalist."""
    rows = []
    for candidate in candidates:
        for settings in ParameterGrid(candidate.search):
            error = evaluate.cross_validate(partial(candidate.build, **settings), X, y)["mae"].mean()
            rows.append({"model": candidate.name, "settings": settings, "cv_mae": float(error)})
            log.info("%-24s %s $%.0f", candidate.name, settings, error)
    return sorted(rows, key=lambda row: row["cv_mae"])


def test_features(candidate: Candidate, settings: dict, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Add one group of features at a time and see if the error really goes down."""
    if candidate.table is not scaled_table:
        return []

    def build(options: dict) -> TransformedTargetRegressor:
        model = candidate.build(**settings)
        model.regressor = Pipeline([("features", scaled_table(**options)), model.regressor.steps[1]])
        return model

    rows = []
    for name, options in FEATURE_STEPS:
        error = evaluate.cross_validate(partial(build, options), X, y)["mae"].mean()
        rows.append({"features": name, "cv_mae": float(error)})
        log.info("%-40s $%.0f", name, error)
    return rows


def write_json(path: Path, content: dict) -> None:
    def tidy(value):
        if isinstance(value, dict):
            return {key: tidy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [tidy(item) for item in value]
        return round(value, 4) if isinstance(value, float) else value

    path.write_text(json.dumps(tidy(content), indent=1, allow_nan=False) + "\n", encoding="utf-8")


def report(metrics: dict) -> str:
    """The results as Markdown, shown on the GitHub Actions run page."""
    chosen = metrics["chosen"]
    test = metrics["test"][chosen]
    lines = [
        "# Training results", "",
        f"Chosen model: **{chosen}** with `{metrics['settings']}`", "",
        f"On {metrics['rows']['test']:,} test cars it had never seen: average error ${test['mae']:,.0f}, "
        f"typical error {test['median_error_pct']:.1f}%, {test['within_20_pct']:.0f}% of cars within 20% "
        f"of the real price, R² {test['r2']:.3f}.", "",
        "| Model | Cross-validation error | Test error | Test R² |", "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {row['model']} | ${row['cv_mae']:,.0f} | ${metrics['test'][row['model']]['mae']:,.0f} | "
        f"{metrics['test'][row['model']]['r2']:.3f} |"
        for row in metrics["comparison"]
    ]
    return "\n".join(lines) + "\n"


def run(data_file: Path, folder: Path = ARTIFACTS_DIR, candidates: list[Candidate] = CANDIDATES) -> dict:
    raw = load(data_file)
    cars = clean(raw)
    train, test = train_test_split(cars, test_size=TEST_SHARE, random_state=RANDOM_STATE)
    X, y = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    log.info("%d cars for training, %d locked away for the final test", len(train), len(test))

    by_name = {candidate.name: candidate for candidate in candidates}
    comparison = compare(candidates, X, y)
    finalists = [by_name[row["model"]] for row in comparison if by_name[row["model"]].search][:FINALISTS]
    tuning = tune(finalists, X, y)

    # Each finalist is shown with its best settings from here on.
    best = {}
    for row in tuning:
        best.setdefault(row["model"], row)
    for row in comparison:
        tuned = best.get(row["model"])
        row["starting_cv_mae"] = row["cv_mae"]
        if tuned and tuned["cv_mae"] < row["cv_mae"]:
            folds = evaluate.cross_validate(partial(by_name[row["model"]].build, **tuned["settings"]), X, y)
            row.update({**summary(folds), "settings": tuned["settings"]})
    comparison.sort(key=lambda row: row["cv_mae"])
    winner = comparison[0]
    candidate, settings = by_name[winner["model"]], winner.get("settings", {})
    build = partial(candidate.build, **settings)
    log.info("Chosen: %s %s", candidate.name, settings)

    feature_test = test_features(candidate, settings, X, y)
    low, high = evaluate.price_range(y, evaluate.out_of_fold(build, X, y), RANGE_COVERAGE)

    # The test cars are used only from here on, after every choice has been made.
    test_scores, predictions = {}, pd.DataFrame({
        "model": test[MODEL_NAME], "year": (DATA_YEAR - test["age"]).astype(int), "actual": y_test,
    })
    fitted = None
    for row in comparison:
        model = by_name[row["model"]].build(**row.get("settings", {})).fit(X, y)
        predictions[row["model"]] = model.predict(X_test)
        test_scores[row["model"]] = evaluate.scores(y_test, predictions[row["model"]].to_numpy())
        if row is winner:
            fitted = model
    chosen_test = predictions[candidate.name].to_numpy()

    metrics = {
        "chosen": candidate.name,
        "settings": settings,
        "rows": {"train": len(train), "test": len(test)},
        "cv": {"folds": CV_FOLDS, "repeats": CV_REPEATS},
        "comparison": comparison,
        "tuning": tuning,
        "feature_test": feature_test,
        "test": test_scores,
        "range": {
            "low": low, "high": high, "target_coverage": RANGE_COVERAGE,
            "test_coverage": float(evaluate.inside(y_test, chosen_test, low, high).mean()),
        },
        "by_price": evaluate.by_price(y_test, chosen_test, low, high),
        "importance": evaluate.importance(fitted, X_test, y_test),
        "learning_curve": evaluate.learning_curve(build, X, y),
    }
    error = test_scores[candidate.name]["mae"]
    if error > WORST_ALLOWED_ERROR:
        raise SystemExit(f"Average test error is ${error:,.0f}, above ${WORST_ALLOWED_ERROR:,}. Nothing was saved.")

    # Everything is calculated before the first file is written, so a failure cannot leave a mix of old and new.
    final = build().fit(cars[FEATURES], cars[TARGET])
    insights, catalog = build_insights(raw, cars), build_catalog(cars)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, folder / MODEL_FILE, compress=3)
    write_json(folder / METRICS_FILE, metrics)
    write_json(folder / INSIGHTS_FILE, insights)
    catalog.to_csv(folder / CATALOG_FILE, index=False, lineterminator="\n")
    predictions.round(0).to_csv(folder / PREDICTIONS_FILE, index=False, lineterminator="\n")
    (folder / "report.md").write_text(report(metrics), encoding="utf-8")
    log.info("Test error $%.0f. Saved to %s", error, folder)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="path to used_cars_data.csv (downloaded from Kaggle if left out)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Fires for rare categories that only appear outside the training folds, which is handled.
    warnings.filterwarnings("ignore", message="Found unknown categories")
    run(arguments.data or download())


if __name__ == "__main__":
    main()
