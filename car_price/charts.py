"""Saves the analysis as pictures. Run with: python -m car_price.charts

It only reads the files in artifacts/, so it needs no data download.
"""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from car_price.config import (
    ARTIFACTS_DIR,
    CHARTS_DIR,
    CLASSES_FILE,
    INSIGHTS_FILE,
    MARKET_DIR,
    MARKET_MODELS_FILE,
    METRICS_FILE,
    PREDICTIONS_FILE,
)

mpl.use("Agg")
MAIN, SECOND, MUTED = "#1757ac", "#e06a1b", "#b8bfc8"
TEXT, SOFT_TEXT = "#1f1f1f", "#595959"
DOLLARS = FuncFormatter(lambda value, _: f"${value:,.0f}")
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": TEXT, "axes.labelcolor": SOFT_TEXT,
    "xtick.color": SOFT_TEXT, "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#ececec",
    "axes.axisbelow": True, "ytick.left": False, "figure.facecolor": "white",
}


class Album:
    """Gives every picture the same title style and saves it."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder

    def start(self, title: str, note: str, height: float = 5.0) -> tuple[plt.Figure, plt.Axes]:
        figure, axes = plt.subplots(figsize=(9, height), layout="constrained")
        axes.set_title(f"{note}\n", loc="left", fontsize=11, color=SOFT_TEXT)
        figure.suptitle(title, x=0.01, ha="left", fontsize=16, fontfamily="DejaVu Serif")
        return figure, axes

    def save(self, figure: plt.Figure, name: str) -> None:
        figure.savefig(self.folder / f"{name}.png", dpi=150, metadata={"Software": None})
        plt.close(figure)


def _bars(axes: plt.Axes, names, values, texts, colors=MAIN) -> None:
    """Horizontal bars, first row on top, with the number next to each bar."""
    bars = axes.barh(list(names), list(values), color=colors, height=0.68)
    axes.bar_label(bars, labels=list(texts), padding=5, color=TEXT, fontsize=10)
    axes.invert_yaxis()
    axes.grid(axis="y", visible=False)
    axes.margins(x=0.12)


def data_charts(album: Album, insights: dict) -> None:
    used = insights["rows"]["used"]

    bands = pd.DataFrame(insights["price_bands"])
    figure, axes = album.start("Most used cars are cheap", f"Number of cars by price, {used:,} listings")
    bars = axes.bar(bands["band"], bands["cars"], color=MAIN, width=0.85)
    axes.bar_label(bars, padding=3, fontsize=10)
    axes.grid(axis="x", visible=False)
    axes.set_xlabel("Price in US dollars")
    album.save(figure, "01_price_spread")

    years = pd.DataFrame(insights["by_year"]).sort_values("group")
    low, median, high = (years[column] for column in ("low", "median", "high"))
    figure, axes = album.start("Newer cars cost more", "The line is the middle price. The shade holds the middle half.")
    axes.fill_between(years["group"], low, high, color=MAIN, alpha=0.18, linewidth=0)
    axes.plot(years["group"], median, color=MAIN, linewidth=2, marker="o")
    axes.yaxis.set_major_formatter(DOLLARS)
    axes.set_ylim(bottom=0)
    axes.set_xlabel("Year the car was made")
    album.save(figure, "02_price_by_year")

    effects = insights["like_for_like"]
    names = ["One year older", "10,000 km more", "Second owner", "Third owner"]
    values = [effects[key] for key in ("one_year_older", "ten_thousand_km_more", "second_owner", "third_owner")]
    figure, axes = album.start("Age matters far more than distance", "Price change for the same car", 3.4)
    _bars(axes, names, [-value for value in values], [f"{value:+.1f}%" for value in values])
    axes.set_xlabel("Price lost")
    axes.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    album.save(figure, "03_same_car_effects")

    kept = pd.DataFrame(insights["value_kept"])
    figure, axes = album.start("Which brands lose value slowest", "Price lost per year of age, brands with 60+ cars", 6)
    _bars(axes, kept["brand"], kept["drop_per_year"], kept["drop_per_year"].map("{:.1f}%".format))
    axes.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    album.save(figure, "04_value_by_brand")

    brands = pd.DataFrame(insights["by_brand"])
    figure, axes = album.start("Prices by brand", "Dot: middle price. Bar: the middle half of the cars.", 7)
    axes.hlines(brands["group"], brands["low"], brands["high"], MAIN, linewidth=6, alpha=0.3)
    axes.plot(brands["median"], brands["group"], "o", color=MAIN, markersize=8)
    axes.invert_yaxis()
    axes.xaxis.set_major_formatter(DOLLARS)
    axes.set_xlim(left=0)
    album.save(figure, "05_price_by_brand")


def model_charts(album: Album, metrics: dict, tests: pd.DataFrame) -> None:
    chosen = metrics["chosen"]
    models = pd.DataFrame(metrics["comparison"])
    real = models[models["family"] != "Baseline"]
    figure, axes = album.start(
        f"{chosen} has the lowest error of {len(models)} models",
        "Average error in cross-validation, shorter is better", 8,
    )
    dollars = real["cv_mae"]
    _bars(axes, real["model"], dollars, dollars.map("${:,.0f}".format),
          [MAIN if name == chosen else MUTED for name in real["model"]])
    axes.xaxis.set_major_formatter(DOLLARS)
    album.save(figure, "06_model_comparison")

    figure, axes = album.start(
        "Which models memorize?",
        "Average error on known cars (grey) and on new cars (blue). A long line means memory.", 8,
    )
    known, new = real["train_mae"], real["cv_mae"]
    axes.hlines(real["model"], known, new, "#d9d9d9", linewidth=3)
    axes.plot(known, real["model"], "o", color="#7d7d7d", markersize=8, label="Cars it trained on")
    axes.plot(new, real["model"], "o", color=MAIN, markersize=8, label="New cars")
    axes.invert_yaxis()
    axes.set_xlim(left=0)
    axes.xaxis.set_major_formatter(DOLLARS)
    axes.legend(frameon=False, loc="upper right")
    album.save(figure, "07_known_and_new_cars")

    result = metrics["test"][chosen]
    figure, axes = album.start(
        "Predicted and real prices", f"{len(tests):,} test cars {chosen} had never seen. On the line = perfect.", 7
    )
    axes.scatter(tests["actual"], tests[chosen], s=22, color=MAIN, alpha=0.4, linewidth=0)
    limits = np.array([400, 200_000])
    axes.plot(limits, limits, color=SECOND, linewidth=2)
    axes.set(xscale="log", yscale="log", xlim=limits, ylim=limits, xlabel="Real price", ylabel="Predicted price")
    axes.xaxis.set_major_formatter(DOLLARS)
    axes.yaxis.set_major_formatter(DOLLARS)
    label = f"Typical error {result['median_error_pct']:.1f}%\nR² {result['r2']:.3f}"
    axes.text(0.03, 0.9, label, transform=axes.transAxes)
    album.save(figure, "08_predicted_and_real")

    error = (tests[chosen] / tests["actual"] - 1) * 100
    figure, axes = album.start(
        "How far off is it?",
        f"Error of {chosen} on each test car. Below zero = guessed too low. Larger errors are counted at ±60%."
    )
    axes.hist(error.clip(-60, 60), bins=np.arange(-60, 61, 5), color=MAIN, edgecolor="white", linewidth=1.5)
    axes.axvline(0, color=SECOND, linewidth=2)
    axes.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes.set_ylabel("Test cars")
    axes.grid(axis="x", visible=False)
    album.save(figure, "09_error_spread")

    important = pd.DataFrame(metrics["importance"])
    extra = important["extra_error"]
    figure, axes = album.start("What the model looks at", "Extra average error when this information is mixed up")
    _bars(axes, important["feature"], extra, extra.map("${:,.0f}".format))
    axes.xaxis.set_major_formatter(DOLLARS)
    album.save(figure, "10_feature_importance")

    if metrics["feature_test"]:
        steps = pd.DataFrame(metrics["feature_test"])
        dollars = steps["cv_mae"]
        figure, axes = album.start(
            "What each group of features adds", "Average error after adding one group at a time", 4
        )
        _bars(axes, steps["features"], dollars, dollars.map("${:,.0f}".format),
              [MAIN] * (len(steps) - 1) + [MUTED])
        axes.xaxis.set_major_formatter(DOLLARS)
        album.save(figure, "11_feature_steps")

    curve = pd.DataFrame(metrics["learning_curve"])
    figure, axes = album.start("Would more data help?", "Average error by number of training cars")
    axes.plot(curve["cars"], curve["mae"], color=MAIN, linewidth=2, marker="o")
    axes.yaxis.set_major_formatter(DOLLARS)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes.set_xlabel("Cars used for training")
    album.save(figure, "12_learning_curve")


def category_charts(album: Album, result: dict) -> None:
    methods = pd.DataFrame(result["comparison"])
    real, names = methods[methods["family"] != "Baseline"], result["categories"]
    figure, axes = album.start(
        "Which method finds the right category?", "Share of cars in the right one of four price categories", 8
    )
    _bars(axes, real["model"], real["cv_accuracy"] * 100, (real["cv_accuracy"] * 100).map("{:.1f}%".format),
          [MAIN if name == result["chosen"] else MUTED for name in real["model"]])
    axes.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    album.save(figure, "13_category_comparison")

    cars = np.array(result["confusion"])
    share = cars / cars.sum(axis=1, keepdims=True)
    figure, axes = album.start("Where are the category mistakes?", f"Test cars, {result['chosen'].lower()}", 6.5)
    axes.imshow(share, cmap="Blues", vmin=0, vmax=1.1)
    for row, column in np.ndindex(cars.shape):
        color = "white" if share[row, column] > 0.5 else TEXT
        axes.text(column, row, cars[row, column], ha="center", va="center", color=color, fontsize=15)
    axes.set_xticks(range(len(names)), names)
    axes.set_yticks(range(len(names)), names)
    axes.set(xlabel="Predicted category", ylabel="Real category")
    axes.grid(visible=False)
    axes.spines["bottom"].set_visible(False)
    album.save(figure, "14_category_mistakes")


def market_charts(album: Album, result: dict) -> None:
    models = pd.DataFrame(result["comparison"])
    figure, axes = album.start(
        f"{result['chosen']} is the best model for {len(result['countries'])} countries",
        "Average error in cross-validation, shorter is better",
    )
    _bars(axes, models["model"], models["mae"], models["mae"].map("${:,.0f}".format),
          [MAIN if name == result["chosen"] else MUTED for name in models["model"]])
    axes.xaxis.set_major_formatter(DOLLARS)
    album.save(figure, "15_market_models")

    countries = pd.DataFrame(result["countries"])
    figure, axes = album.start("Which countries are easiest to price?", "Typical error on the locked test cars", 6)
    _bars(axes, countries["country"], countries["median_error_pct"],
          countries["median_error_pct"].map("{:.1f}%".format))
    axes.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    album.save(figure, "16_market_countries")


def draw(source: Path = ARTIFACTS_DIR, folder: Path = CHARTS_DIR) -> None:
    """Draw every chart from the saved training results."""
    metrics = json.loads((source / METRICS_FILE).read_text(encoding="utf-8"))
    insights = json.loads((source / INSIGHTS_FILE).read_text(encoding="utf-8"))
    tests = pd.read_csv(source / PREDICTIONS_FILE)
    market = MARKET_DIR / MARKET_MODELS_FILE
    classes = json.loads((source / CLASSES_FILE).read_text(encoding="utf-8"))
    with mpl.rc_context(STYLE):
        album = Album(folder)
        data_charts(album, insights)
        model_charts(album, metrics, tests)
        category_charts(album, classes)
        if market.exists():  # missing while that model is still training
            market_charts(album, json.loads(market.read_text(encoding="utf-8")))


if __name__ == "__main__":
    draw()
