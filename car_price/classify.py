"""The second task: is a car Budget, Mid-range, Premium or Luxury? Run after car_price.train:

    python -m car_price.classify

The limits are the quartiles of the training prices, so each category starts with a quarter of the cars.
Every classifier is compared with a simple rival: take the price from the price model and look up its category.
"""

import argparse
import json
import logging
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import RepeatedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from car_price.config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    CLASS_PREDICTIONS_FILE,
    CLASSES_FILE,
    CV_FOLDS,
    CV_REPEATS,
    FEATURES,
    METRICS_FILE,
    MODEL_NAME,
    RANDOM_STATE,
    TARGET,
)
from car_price.data import clean, download, load, split_cars
from car_price.features import CategoryTable, scaled_table, tree_table
from car_price.models import CANDIDATES, dense_table
from car_price.train import write_json

log = logging.getLogger("classify")
R = RANDOM_STATE
BY_PRICE = "Category of the predicted price"


class Boosted(ClassifierMixin, BaseEstimator):
    """Lets XGBoost, LightGBM and CatBoost work with our tables and category numbers."""

    def __init__(self, library: str = "lightgbm") -> None:
        self.library = library

    def fit(self, X, y):
        if self.library == "xgboost":
            from xgboost import XGBClassifier

            self.model_ = XGBClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.5,
                enable_categorical=True, random_state=R,
            ).fit(X, y)
        elif self.library == "lightgbm":
            from lightgbm import LGBMClassifier

            self.model_ = LGBMClassifier(
                n_estimators=250, learning_rate=0.04, num_leaves=15, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.5, verbose=-1, random_state=R,
            ).fit(X, y)
        else:
            from catboost import CatBoostClassifier

            self.model_ = CatBoostClassifier(
                iterations=400, learning_rate=0.1, depth=6, verbose=0, allow_writing_files=False, random_seed=R,
            ).fit(X, y, cat_features=list(X.select_dtypes("category").columns))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(X)).ravel().astype(int)


def tree_classes() -> Pipeline:
    return tree_table("multiclass")


# name: (type, table, classifier)
CLASSIFIERS: dict[str, tuple[str, Callable, Callable]] = {
    "Always the same category": ("Baseline", scaled_table, lambda: DummyClassifier(strategy="most_frequent")),
    "Logistic regression": ("Linear", scaled_table, lambda: LogisticRegression(C=3, max_iter=3000)),
    "Ridge classifier": ("Linear", scaled_table, lambda: RidgeClassifier(alpha=1.0)),
    "Linear SVC": ("Linear", scaled_table, lambda: LinearSVC(C=0.3, max_iter=20_000, random_state=R)),
    "Linear discriminant": (
        "Linear", dense_table, lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    ),
    "Naive Bayes": ("Probability", scaled_table, BernoulliNB),
    "Nearest neighbors": ("Neighbors", scaled_table, lambda: KNeighborsClassifier(7, weights="distance")),
    "Decision tree": (
        "Trees", tree_classes, lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, random_state=R),
    ),
    "Random forest": (
        "Trees", tree_classes, lambda: RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=R),
    ),
    "Extra trees": (
        "Trees", tree_classes, lambda: ExtraTreesClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=R),
    ),
    "Gradient boosting": (
        "Boosting", tree_classes,
        lambda: GradientBoostingClassifier(
            n_estimators=150, max_depth=4, subsample=0.8, max_features=0.3, random_state=R),
    ),
    "Histogram boosting": (
        "Boosting", CategoryTable,
        lambda: HistGradientBoostingClassifier(
            categorical_features="from_dtype", learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
            l2_regularization=5, early_stopping=False, random_state=R),
    ),
    "XGBoost": ("Boosting", CategoryTable, lambda: Boosted("xgboost")),
    "LightGBM": ("Boosting", CategoryTable, lambda: Boosted("lightgbm")),
    "CatBoost": ("Boosting", CategoryTable, lambda: Boosted("catboost")),
    "SVC": ("Kernel", scaled_table, lambda: SVC(C=10, gamma=0.01)),
    "Neural network": (
        "Neural network", scaled_table,
        lambda: MLPClassifier((64, 32), alpha=1.0, max_iter=300, early_stopping=True, random_state=R),
    ),
}


def to_category(prices, edges: list[float]) -> np.ndarray:
    """0 = Budget, 1 = Mid-range, 2 = Premium, 3 = Luxury. A price on a limit belongs to the lower category."""
    return np.digitize(prices, edges, right=True)


def class_scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "f1": float(f1_score(actual, predicted, average="macro")),
        "one_off": float((np.abs(actual - predicted) <= 1).mean()),
    }


def price_model(folder: Path) -> Callable:
    """Rebuild the winning price model with the settings that training chose."""
    metrics = json.loads((folder / METRICS_FILE).read_text(encoding="utf-8"))
    candidate = next(candidate for candidate in CANDIDATES if candidate.name == metrics["chosen"])
    return lambda: candidate.build(**metrics["settings"])


def run(data_file: Path, folder: Path = ARTIFACTS_DIR, classifiers: dict = CLASSIFIERS) -> dict:
    train, test = split_cars(clean(load(data_file)))
    X, X_test = train[FEATURES], test[FEATURES]
    # The limits come from the training cars only.
    edges = [float(edge) for edge in train[TARGET].quantile([0.25, 0.5, 0.75])]
    y, y_test = to_category(train[TARGET], edges), to_category(test[TARGET], edges)
    build_price = price_model(folder)

    def fit_predict(name: str, learn, check) -> np.ndarray:
        """Train on some of the training cars and name the category of other cars."""
        if name == BY_PRICE:
            return to_category(build_price().fit(X.iloc[learn], train[TARGET].iloc[learn]).predict(check), edges)
        _, table, classifier = classifiers[name]
        model = Pipeline([("features", table()), ("classifier", classifier())])
        return model.fit(X.iloc[learn], y[learn]).predict(check)

    folds = list(RepeatedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=R).split(X))
    everything = np.arange(len(X))
    comparison, predictions = [], pd.DataFrame({"model": test[MODEL_NAME], "actual": y_test})
    for name in [BY_PRICE, *classifiers]:
        results = pd.DataFrame(
            [class_scores(y[check], fit_predict(name, learn, X.iloc[check])) for learn, check in folds]
        )
        predictions[name] = fit_predict(name, everything, X_test)
        comparison.append({
            "model": name, "family": "Price model" if name == BY_PRICE else classifiers[name][0],
            **{f"cv_{column}": float(value) for column, value in results.mean().items()},
            "cv_accuracy_std": float(results["accuracy"].std()),
            **{f"test_{column}": value for column, value in class_scores(y_test, predictions[name].to_numpy()).items()},
        })
        log.info("%-34s accuracy %.3f", name, comparison[-1]["cv_accuracy"])
    comparison.sort(key=lambda row: -row["cv_accuracy"])

    chosen = comparison[0]["model"]
    best = predictions[chosen]
    precision, recall, f1, cars = precision_recall_fscore_support(y_test, best, labels=range(4), zero_division=0)
    result = {
        "categories": CATEGORIES, "edges": edges, "chosen": chosen, "comparison": comparison,
        "confusion": confusion_matrix(y_test, best, labels=range(4)).tolist(),
        "by_category": [
            {"category": name, "precision": float(p), "recall": float(r), "f1": float(f), "cars": int(count)}
            for name, p, r, f, count in zip(CATEGORIES, precision, recall, f1, cars, strict=True)
        ],
    }
    write_json(folder / CLASSES_FILE, result)
    predictions.to_csv(folder / CLASS_PREDICTIONS_FILE, index=False, lineterminator="\n")
    log.info("Best: %s, %.1f%% of the test cars right", chosen, comparison[0]["test_accuracy"] * 100)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="path to used_cars_data.csv (downloaded from Kaggle if left out)")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    warnings.filterwarnings("ignore", message="Found unknown categories")
    run(arguments.data or download())


if __name__ == "__main__":
    main()
