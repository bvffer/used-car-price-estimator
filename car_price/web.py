"""Writes the website: one small page that runs only the winning model, and the results page.

    python -m car_price.web

The winner is saved as plain numbers in model.json, and web/price.js needs nothing else. So a visitor does not
download Python, and no training or testing happens on the website.
"""

import json
import shutil
from pathlib import Path

import numpy as np

from car_price import site
from car_price.config import (
    ARTIFACTS_DIR,
    DATA_YEAR,
    LIGHT_MODEL_FILE,
    MAX_KILOMETERS,
    ROOT,
)
from car_price.light import LightModel
from car_price.predict import Estimator

WEB_DIR = ROOT / "web"
FILES = ("style.css", "theme.js", "app.js", "price.js", "icon.svg")


def short(value: float) -> float:
    """Eight digits are enough: the prices stay the same to the cent."""
    return float(f"{value:.8g}")


def proof(app: Estimator) -> dict:
    """The main test results, for the text below the estimate."""
    metrics, market = app.metrics, app.market_models
    test = metrics["test"][metrics["chosen"]]
    return {
        "india": {"models": len(metrics["comparison"]), "cars": metrics["rows"]["test"],
                  "typical": test["median_error_pct"], "within20": test["within_20_pct"]},
        "market": market and {"train": market["rows"]["train"], "countries": len(market["countries"]),
                              "typical": market["test"]["median_error_pct"]},
    }


def compiled(folder: Path = ARTIFACTS_DIR) -> dict:
    """Everything that the page needs, as plain numbers and text."""
    if not (folder / LIGHT_MODEL_FILE).exists():
        raise SystemExit("The website can only run an SVR, but another model won. web/price.js needs a new formula.")
    light, app = LightModel(folder / LIGHT_MODEL_FILE), Estimator(folder)
    s, first_yes = light.settings, len(light.settings["numbers"])
    if not np.isin(light.vectors[:, first_yes:], (0, 1)).all():
        raise SystemExit("web/price.js expects only yes/no columns after the numbers.")
    catalog = app.catalog.astype(object).where(app.catalog.notna(), None)
    return {
        "numbers": s["numbers"], "medians": s["medians"], "means": s["means"], "scales": s["scales"],
        "byModel": s["by_model"], "byBrand": s["by_brand"], "overall": s["overall"], "words": s["words"],
        "oneHot": [{"column": g["column"], "values": g["values"], "hasOther": g["has_other"]} for g in s["one_hot"]],
        "gamma": s["gamma"], "intercept": s["intercept"],
        "cars": [
            [short(weight), [short(value) for value in row[:first_yes]], np.flatnonzero(row[first_yes:]).tolist()]
            for weight, row in zip(light.weights, light.vectors, strict=True)
        ],
        "ranges": app.metrics["range"]["levels"], "coverage": app.metrics["range"]["test_coverage"],
        "categories": app.classes["categories"], "edges": app.classes["edges"],
        "cities": sorted(row["group"] for row in app.insights["by_city"]),
        "proof": proof(app),
        "lastYear": DATA_YEAR, "mostKilometers": MAX_KILOMETERS,
        "catalog": {"columns": list(catalog.columns), "rows": catalog.to_numpy().tolist()},
    }


def write(target: Path = ROOT / "_site") -> Path:
    target.mkdir(parents=True, exist_ok=True)
    text = json.dumps(compiled(), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    (target / "model.json").write_text(text, encoding="utf-8")
    for name in FILES:
        shutil.copyfile(WEB_DIR / name, target / name)
    page = site.outside_links((WEB_DIR / "index.html").read_text(encoding="utf-8"))
    (target / "index.html").write_text(page, encoding="utf-8", newline="\n")
    shutil.copytree(WEB_DIR / "fonts", target / "fonts", dirs_exist_ok=True)
    site.write(target / "results")
    return target


if __name__ == "__main__":
    print(f"Written to {write()}")
