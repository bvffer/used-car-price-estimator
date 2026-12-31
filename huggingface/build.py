"""Puts everything for the three Hugging Face pages in _huggingface/:

    python -m huggingface.build

    model/     the trained models, their results and the full documentation
    dataset/   the clean table with all prices in US dollars
    space/     the app, which runs inside the browser

The description pages are the .md files next to this one. Their numbers always come from the latest results.
"""

import json
import re
import shutil
from pathlib import Path

from car_price.config import (
    ARTIFACTS_DIR,
    CHARTS_DIR,
    CLASSES_FILE,
    DEEP_FILE,
    INSIGHTS_FILE,
    MARKET_DIR,
    MARKET_MODELS_FILE,
    MARKET_REPORT_FILE,
    METRICS_FILE,
    ROOT,
)
from huggingface.sync import RESULTS_FILE

HERE = Path(__file__).parent
TARGET = ROOT / "_huggingface"
GITHUB = "https://github.com/bvffer/used-car-price-estimator"
MARKET_MODEL = ROOT / "models" / "market.joblib"


def usd(value: float) -> str:
    return f"${value:,.0f}"


def percent(value: float) -> str:
    return f"{value:.1f}%"


def rows(lines: list[list]) -> str:
    return "\n".join(f"| {' | '.join(map(str, line))} |" for line in lines)


def markdown_table(head: list[str], lines: list[list]) -> str:
    return rows([head, ["---"] * len(head), *lines])


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def market_facts() -> dict[str, object]:
    report = read(MARKET_DIR / MARKET_REPORT_FILE)
    sources = report["sources"]

    def link(source: dict) -> str:
        return f"[{source['id']}](https://www.kaggle.com/datasets/{source['kaggle']})"

    return {
        "MS": len(sources), "MC": len({row["country"] for row in sources}), "MK": len(report["skipped"]),
        "MR": f"{report['rows']:,}", "MD": f"{sum(row['downloaded'] for row in sources):,}",
        "MTABLE": rows([
            [link(row), row["country"], row["licence"], f"{row['downloaded']:,}", f"{sum(row['removed'].values()):,}",
             f"{row['copies']:,}", f"{row['kept']:,}"] for row in sources
        ]),
        "SOURCES": markdown_table(["Source", "Country", "Collected", "Licence", "Cars"], [
            [link(row), row["country"], row["price_year"], row["licence"], f"{row['kept']:,}"] for row in sources
        ]),
        "WUSABLE": f"{sum(row['usable'] for row in sources):,}", "WKEPT": f"{report['training_rows']:,}",
    }


def result_facts() -> dict[str, object]:
    """The results for all countries. Empty while that model is still training."""
    if not (MARKET_DIR / MARKET_MODELS_FILE).exists():
        return {}
    models = read(MARKET_DIR / MARKET_MODELS_FILE)
    test, fewer, cars = models["test"], models["test_fewer_cars"], models["rows"]
    return {
        "WCOMP": f"{cars['compared']:,}", "WTRAIN": f"{cars['train']:,}", "WTEST": f"{cars['test']:,}",
        "WBEST": models["chosen"], "WN": len(models["comparison"]),
        "WMAE": usd(test["mae"]), "WTYP": percent(test["median_error_pct"]), "WW": f"{test['within_20_pct']:.0f}%",
        "WSMAE": usd(fewer["mae"]), "WSTYP": percent(fewer["median_error_pct"]),
        "WSW": f"{fewer['within_20_pct']:.0f}%",
        "WTABLE": markdown_table(["Model", "Average error", "Typical error", "Within 20%"], [
            [row["model"], usd(row["mae"]), percent(row["median_error_pct"]), f"{row['within_20_pct']:.0f}%"]
            for row in models["comparison"]
        ]),
        "WCOUNTRIES": markdown_table(["Country", "Test cars", "Middle price", "Average error", "Typical error"], [
            [row["country"], f"{row['cars']:,}", usd(row["middle_price"]), usd(row["mae"]),
             percent(row["median_error_pct"])] for row in models["countries"]
        ]),
        "WINDIA": rows([[row["data"], usd(row["mae"])] for row in models["india"]]),
    }


def indian_facts() -> dict[str, object]:
    metrics, insights = read(ARTIFACTS_DIR / METRICS_FILE), read(ARTIFACTS_DIR / INSIGHTS_FILE)
    models, chosen, effects = metrics["comparison"], metrics["chosen"], insights["like_for_like"]
    test = metrics["test"][chosen]
    return {
        "N": len(models), "CHOSEN": chosen, "TRAIN": f"{metrics['rows']['train']:,}",
        "MAE": usd(test["mae"]), "TYP": percent(test["median_error_pct"]), "W20": f"{test['within_20_pct']:.0f}%",
        "TABLE": rows([
            [place, row["model"], row["family"], usd(row["cv_mae"]), percent(row["cv_median_error_pct"]),
             f"{row['cv_within_20_pct']:.0f}%", f"{row['cv_r2']:.3f}", usd(metrics["test"][row["model"]]["mae"])]
            for place, row in enumerate(models, 1)
        ]),
        "STEPS": rows([[step["features"], usd(step["cv_mae"])] for step in metrics["feature_test"]]),
        "BANDS": rows([
            [f"{usd(band['from'])} to {usd(band['to'])}", band["cars"], percent(band["median_error_pct"]),
             f"{band['bias_pct']:+.1f}%", f"{band['coverage']:.0%}"] for band in metrics["by_price"]
        ]),
        "SETTINGS": ", ".join(f"`{name}={value}`" for name, value in metrics["settings"].items()) or "its defaults",
        "FINAL": ", ".join(dict.fromkeys(row["model"] for row in metrics["tuning"])),
        "TRIALS": len(metrics["tuning"]), "COV": f"{metrics['range']['test_coverage']:.0%}",
        "NOPRICE": f"{insights['rows']['without_price']:,}",
        "AGE": f"{-effects['one_year_older']:.0f}%", "KM": percent(-effects["ten_thousand_km_more"]),
        "OWN2": f"{-effects['second_owner']:.0f}%", "OWN3": f"{-effects['third_owner']:.0f}%",
    }


def category_facts() -> dict[str, object]:
    classes = read(ARTIFACTS_DIR / CLASSES_FILE)
    methods, best = classes["comparison"], classes["comparison"][0]
    direct = next(row for row in methods if row["family"] not in ("Price model", "Baseline"))
    by_price = next(row for row in methods if row["family"] == "Price model")
    return {
        **{f"E{place}": usd(edge) for place, edge in enumerate(classes["edges"], 1)},
        "NC": len(methods), "CBEST": best["model"], "CACC": f"{best['test_accuracy']:.1%}",
        "COFF": f"{best['test_one_off']:.1%}", "CDIR": direct["model"], "CDIRCV": f"{direct['cv_accuracy']:.1%}",
        "CPRCV": f"{by_price['cv_accuracy']:.1%}",
        "CTABLE": rows([
            [place, row["model"], row["family"], f"{row['cv_accuracy']:.1%}", f"{row['cv_f1']:.3f}",
             f"{row['test_accuracy']:.1%}"] for place, row in enumerate(methods, 1)
        ]),
    }


def deep_table(results: list[dict]) -> str:
    """The average of one or more tests, for each model."""
    def mean(model: str, name: str) -> float:
        return sum(row["models"][model][name] for row in results) / len(results)

    return markdown_table(["Model", "Average error", "Typical error", "Within 20%", "Training time"], [
        [model, usd(mean(model, "mae")), percent(mean(model, "median_error_pct")),
         f"{mean(model, 'within_20_pct'):.0f}%", f"{mean(model, 'seconds') / 60:.1f} min"]
        for model in results[0]["models"]
    ])


def deep_facts(result: dict) -> dict[str, object]:
    *rounds, locked = result["tests"]
    errors = {model: row["mae"] for model, row in locked["models"].items()}
    best = min(errors, key=errors.get)
    return {
        "GITHUB": GITHUB, "DROUNDS": len(rounds), "DTEST": deep_table([locked]), "DCV": deep_table(rounds),
        "DLOCKED": f"{locked['tested_on']:,}", "DTRAIN": f"{locked['learned_from']:,}",
        "DRESULT": f"**{best}** had the smallest average error on the locked cars: {usd(errors[best])}. The others: "
                   + ", ".join(f"{model} {usd(error)}" for model, error in errors.items() if model != best) + ".",
        "DMACHINE": markdown_table(["Part", "Used"], [[part, name] for part, name in result["machine"].items()]),
        "DTOGETHER": result["together"], "DMINUTES": f"{result['seconds'] / 60:.0f}",
    }


def facts() -> dict[str, object]:
    return {"GITHUB": GITHUB, **market_facts(), **result_facts(), **indian_facts(), **category_facts()}


def write_page(name: str, folder: Path, values: dict[str, object], file: str = "README.md") -> None:
    text = (HERE / f"{name}.md").read_text(encoding="utf-8")
    # Parts between "<!-- trained -->" and "<!-- end -->" need the results, and "<!-- training -->" is for before that.
    hidden = "training" if "WMAE" in values else "trained"
    text = re.sub(rf"<!-- {hidden} -->\n.*?<!-- end -->\n", "", text, flags=re.DOTALL)
    text = re.sub(r"<!-- (trained|training|end) -->\n", "", text)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    # "{{ }}" is also the shape of a hexagon in Mermaid, so only names in capitals count.
    if unknown := re.findall(r"\{\{[A-Z0-9]+\}\}", text):
        raise ValueError(f"{name}.md has names that build.py does not know: {sorted(set(unknown))}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / file).write_text(text, encoding="utf-8", newline="\n")


def build(target: Path = TARGET) -> Path:
    values = facts()
    for name in ("model", "dataset", "space"):
        write_page(name, target / name, values)
    if (MARKET_DIR / MARKET_MODELS_FILE).exists():
        shutil.copy(MARKET_DIR / MARKET_MODELS_FILE, target / "model" / RESULTS_FILE)
    if (MARKET_DIR / DEEP_FILE).exists():  # this test does not run on GitHub
        write_page("deep-learning", target / "model", deep_facts(read(MARKET_DIR / DEEP_FILE)), "deep-learning.md")
        shutil.copy(MARKET_DIR / DEEP_FILE, target / "model" / DEEP_FILE)
    shutil.copytree(ARTIFACTS_DIR, target / "model" / "india", dirs_exist_ok=True)
    shutil.copytree(CHARTS_DIR, target / "model" / "charts", dirs_exist_ok=True)
    if MARKET_MODEL.exists():  # only after a training. Otherwise the model on Hugging Face stays.
        shutil.copy(MARKET_MODEL, target / "model" / MARKET_MODEL.name)
    for name in ("cars.csv.gz", MARKET_REPORT_FILE):
        shutil.copy(MARKET_DIR / name, target / "dataset" / name)
    return target


if __name__ == "__main__":
    print(build())
