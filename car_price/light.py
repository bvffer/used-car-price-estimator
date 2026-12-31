"""The trained SVR as plain numbers, so the app in the browser does not have to download scikit-learn.

scikit-learn and SciPy are more than a third of what a first visit would download, and pricing a car needs
only one formula. tests/test_light.py checks that both ways give the same prices.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

WORD = re.compile(r"[^\s()]+")


def export(model, file: Path) -> bool:
    """Save a trained model for LightModel. Returns False if it is not an SVR with the usual features."""
    pipeline = model.regressor_
    svr = pipeline.steps[-1][1]
    steps = getattr(pipeline.steps[0][1], "named_steps", {})
    usual_features = set(steps) == {"fill", "table"} and "trim" in steps["table"].named_transformers_
    if type(svr).__name__ != "SVR" or not usual_features:
        file.unlink(missing_ok=True)
        return False

    fill, table = steps["fill"], steps["table"]
    numbers = table.named_transformers_["numbers"]
    imputer, scaler = numbers[0], numbers[1]
    one_hot = []
    for name, _, columns in table.transformers_:
        if name not in ("categories", "car_model"):
            continue
        encoder = table.named_transformers_[name]
        for column, known, rare in zip(columns, encoder.categories_, encoder.infrequent_categories_, strict=True):
            rare = set() if rare is None else set(rare)
            one_hot.append({
                "column": column, "values": [value for value in known if value not in rare], "has_other": bool(rare),
            })
    words = table.named_transformers_["trim"].vocabulary_
    settings = {
        "numbers": list(table.transformers_[0][2]),
        "medians": imputer.statistics_.tolist(), "means": scaler.mean_.tolist(), "scales": scaler.scale_.tolist(),
        "by_model": json.loads(fill.by_model_.to_json(orient="columns", double_precision=15)),
        "by_brand": json.loads(fill.by_brand_.to_json(orient="columns", double_precision=15)),
        "overall": {key: float(value) for key, value in fill.overall_.items()},
        "one_hot": one_hot, "words": {word: int(place) for word, place in words.items()},
        "gamma": float(svr._gamma), "intercept": float(svr.intercept_[0]),
    }
    vectors, weights = svr.support_vectors_.tocsr(), svr.dual_coef_
    np.savez_compressed(
        file, settings=np.array(json.dumps(settings)), shape=vectors.shape, data=vectors.data,
        indices=vectors.indices, indptr=vectors.indptr,
        weights=np.asarray(weights.todense() if hasattr(weights, "todense") else weights).ravel(),
    )
    return True


class LightModel:
    """Prices cars with NumPy and pandas only."""

    def __init__(self, file: Path) -> None:
        with np.load(file) as saved:
            self.settings = json.loads(str(saved["settings"]))
            self.weights = saved["weights"]
            self.vectors = np.zeros(saved["shape"])
            rows = np.repeat(np.arange(len(self.vectors)), np.diff(saved["indptr"]))
            self.vectors[rows, saved["indices"]] = saved["data"]
        self.lengths = (self.vectors**2).sum(axis=1)

    def table(self, cars: pd.DataFrame) -> np.ndarray:
        """The same columns that the model was trained on."""
        s = self.settings
        numbers = cars[s["numbers"]].astype(float).copy()
        for column, usual in s["overall"].items():
            for key, known in (("model", s["by_model"]), ("brand", s["by_brand"])):
                numbers[column] = numbers[column].fillna(cars[key].map(known[column]).astype(float))
            numbers[column] = numbers[column].fillna(usual)
        numbers = numbers.fillna(dict(zip(s["numbers"], s["medians"], strict=True)))
        parts = [(numbers.to_numpy() - s["means"]) / s["scales"]]

        for group in s["one_hot"]:
            place = {value: number for number, value in enumerate(group["values"])}
            part = np.zeros((len(cars), len(place) + group["has_other"]))
            for row, value in enumerate(cars[group["column"]]):
                if value in place:
                    part[row, place[value]] = 1
                elif group["has_other"]:
                    part[row, -1] = 1
            parts.append(part)

        part = np.zeros((len(cars), len(s["words"])))
        for row, trim in enumerate(cars["trim"]):
            for word in WORD.findall(trim.lower()):
                if word in s["words"]:
                    part[row, s["words"][word]] = 1
        return np.hstack([*parts, part])

    def predict(self, cars: pd.DataFrame) -> np.ndarray:
        table = self.table(cars)
        distances = (table**2).sum(axis=1)[:, None] + self.lengths - 2 * table @ self.vectors.T
        return np.exp(np.exp(-self.settings["gamma"] * distances) @ self.weights + self.settings["intercept"])
