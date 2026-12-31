"""Writes the plain results page: HTML and pictures, for visitors who do not want to wait for the app.

    python -m car_price.site

Every number comes from artifacts/ and every picture from charts/, so the page always matches the last training.
"""

import json
import shutil
from html import escape
from pathlib import Path

from car_price.config import (
    ARTIFACTS_DIR,
    CHARTS_DIR,
    CLASSES_FILE,
    DEEP_FILE,
    HUB_PAGE,
    INSIGHTS_FILE,
    MARKET_DIR,
    MARKET_MODELS_FILE,
    MARKET_REPORT_FILE,
    METRICS_FILE,
    ROOT,
)

REPO = "https://github.com/bvffer/used-car-price-estimator"
DATASET = "https://www.kaggle.com/datasets/sukhmanibedi/cars4u"
SITE_DIR = ROOT / "_site" / "results"

STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #fff; color: #1f1f1f; font: 1.125rem/1.65 Georgia, "Times New Roman", serif; }
main, footer { max-width: 60rem; margin: 0 auto; padding: 0 1.25rem; }
header { padding: 3.5rem 0 1rem; }
h1 { font-size: clamp(2rem, 6vw, 3rem); line-height: 1.15; margin: 0 0 1rem; }
h2 { font-size: 1.75rem; line-height: 1.25; margin: 4rem 0 .75rem; }
h3 { font-size: 1.25rem; margin: 2.25rem 0 .5rem; }
p, li { max-width: 44rem; }
a { color: #1757ac; }
a:focus-visible, summary:focus-visible, .scroll:focus-visible { outline: 3px solid #1757ac; outline-offset: 3px; }
nav a { display: inline-block; padding: .5rem 1rem .5rem 0; }
dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr)); gap: 1.5rem; margin: 2rem 0; }
dl div { border-top: 2px solid #1757ac; padding-top: .75rem; }
dt { color: #595959; font-size: 1rem; }
dd { margin: 0; font-size: 2rem; line-height: 1.3; }
img { display: block; width: 100%; min-width: 34rem; height: auto; }
.scroll { overflow-x: auto; margin: 1.5rem 0; }
table { border-collapse: collapse; width: 100%; font-size: 1rem; font-variant-numeric: tabular-nums; }
th, td { padding: .55rem .75rem; border-bottom: 1px solid #ddd; text-align: right; white-space: nowrap; }
th { color: #595959; font-weight: normal; }
.text { text-align: left; }
td.text { white-space: normal; }
.best td { font-weight: bold; background: #f3f8fe; }
summary { cursor: pointer; padding: .75rem 0; color: #1757ac; }
footer { margin-top: 4rem; padding-top: 1.5rem; padding-bottom: 3rem; border-top: 1px solid #ddd; color: #595959; }
"""


def usd(value: float) -> str:
    return f"${value:,.0f}"


def table(columns: list[str], rows: list[list[str]], label: str, text_columns: int = 1, best: int | None = None) -> str:
    """An HTML table. The first columns hold text, the others hold numbers."""

    def cells(tag: str, values: list[str]) -> str:
        return "".join(
            f'<{tag}{" class=text" if place < text_columns else ""}>{escape(value)}</{tag}>'
            for place, value in enumerate(values)
        )

    body = "".join(
        f'<tr{" class=best" if number == best else ""}>{cells("td", row)}</tr>' for number, row in enumerate(rows)
    )
    return (
        f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(label)}"><table>'
        f"<thead><tr>{cells('th', columns)}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def picture(name: str, description: str) -> str:
    """A chart. On a phone it keeps a readable size and scrolls sideways."""
    label = escape(description)
    image = f'<img src="charts/{name}.png" alt="{label}" loading="lazy">'
    return f'<div class="scroll" tabindex="0" role="region" aria-label="{label}">{image}</div>'


def market_results(models: dict) -> str:
    test, fewer, cars = models["test"], models["test_fewer_cars"], models["rows"]
    country_table = table(
        ["Country", "Test cars", "Middle price", "Average error", "Typical error"],
        [[row["country"], f"{row['cars']:,}", usd(row["middle_price"]), usd(row["mae"]),
          f"{row['median_error_pct']:.1f}%"] for row in models["countries"]],
        "Results by country",
    )
    india_table = table(
        ["Trained on", "Average error on Indian cars"],
        [[row["data"], usd(row["mae"])] for row in models["india"]], "Test of the extra data",
    )
    size_table = table(
        ["Learned from", "Average error", "Typical error", "Within 20%"],
        [[f"{size:,} cars", usd(row["mae"]), f"{row['median_error_pct']:.1f}%", f"{row['within_20_pct']:.0f}%"]
         for size, row in ((cars["compared"], fewer), (cars["train"], test))],
        "Did more cars help?", 1, 1,
    )
    return f"""<p>{len(models['comparison'])} models were compared. <strong>{escape(models['chosen'])}</strong>
was the best, with a
typical error of <strong>{test['median_error_pct']:.1f}%</strong> and an average error of
<strong>{usd(test['mae'])}</strong> on {cars['test']:,} cars it had never seen.</p>
{size_table}
{picture("15_market_models", "Average error of every model on the cars of all countries")}
{picture("16_market_countries", "Typical error in each country")}
{country_table}
<h3>Did the extra data help the Indian model?</h3>
{india_table}"""


def deep_learning(result: dict | None) -> str:
    """The deep learning test. It does not run on GitHub, so its results can be missing."""
    if not result:
        return ""
    locked = result["tests"][-1]
    scores = table(
        ["Model", "Average error", "Typical error", "Within 20%", "Training time"],
        [[name, usd(row["mae"]), f"{row['median_error_pct']:.1f}%", f"{row['within_20_pct']:.0f}%",
          f"{row['seconds'] / 60:.1f} min"]
         for name, row in locked["models"].items()],
        "Deep learning test",
    )
    return f"""<h3>Would deep learning be better?</h3>
<p>RealMLP, a neural network for tables, was tested on a computer with a graphics card
({escape(result['machine']['Graphics card'])}). Each model learned from the same {locked['learned_from']:,} cars and was
checked on the same {locked['tested_on']:,} others. RealMLP used its standard settings.</p>
{scores}
<p><a href="https://huggingface.co/{HUB_PAGE}/blob/main/deep-learning.md">Full deep learning report</a></p>"""


MARKET_STEPS = """<h3>How this data was made</h3>
<ol>
<li><strong>Collecting.</strong> One settings file says how to read each dataset, so a new one needs no new code.</li>
<li><strong>Same units and words.</strong> Miles became kilometers, and "3er", "3 serisi" and "320i" all became the BMW
3 series.</li>
<li><strong>US dollars.</strong> Each price uses the World Bank exchange rate of the year it was collected.</li>
<li><strong>Empty columns.</strong> A version such as "1.6 TDI 110 PS DSG" also gives the engine, fuel, power and
gearbox.</li>
<li><strong>Weak records.</strong> Cars without a price, year, distance or known brand were removed, and so were new
cars and impossible values.</li>
<li><strong>Copies.</strong> The same car counts once, also when it is in two datasets.</li>
<li><strong>A fair test.</strong> Some cars were locked away for the end. Listings of the same car always stay on one
side.</li>
</ol>"""


def market_section(market: dict, models: dict | None, deep: dict | None) -> str:
    """The second dataset: many sources in one table. The results are missing while the model is still training."""
    sources = market["sources"]
    source_table = table(
        ["Source", "Country", "Year", "Licence", "Downloaded", "Bad rows", "Copies", "Published"],
        [[row["id"], row["country"], str(row["price_year"]), row["licence"], f"{row['downloaded']:,}",
          f"{sum(row['removed'].values()):,}", f"{row['copies']:,}", f"{row['kept']:,}"] for row in sources],
        "All data sources", 2,
    )
    skipped = table(["Dataset", "Why it was left out"], [[r["kaggle"], r["reason"]] for r in market["skipped"]],
                    "Datasets that were left out", 2)
    results = market_results(models) if models else (
        "<p>The final model is still training on GitHub Actions. Its results will appear here.</p>")
    return f"""<h2 id="market">{len({row['country'] for row in sources})} countries, one model</h2>
<p>{len(sources)} Kaggle datasets were cleaned and joined in one table, with the same columns, units, words and US
dollars. Bad rows and copies were removed.</p>
<dl>
<div><dt>Rows downloaded</dt><dd>{sum(row['downloaded'] for row in sources):,}</dd></div>
<div><dt>Passed every check</dt><dd>{sum(row['usable'] for row in sources):,}</dd></div>
<div><dt>Chosen for the model</dt><dd>{market['training_rows']:,}</dd></div>
</dl>
<p>The number of cars from each source is limited, so the largest ones cannot hide the smaller countries.</p>
<h3>The result</h3>
{results}
{deep_learning(deep)}
{MARKET_STEPS}
<details><summary>All {len(sources)} sources</summary>{source_table}</details>
<details><summary>{len(market['skipped'])} datasets that were checked and left out</summary>{skipped}</details>"""


def page(
    metrics: dict, insights: dict, classes: dict, market: dict, market_models: dict | None, deep: dict | None,
) -> str:
    chosen, models, rows = metrics["chosen"], metrics["comparison"], insights["rows"]
    result, effects = metrics["test"][chosen], insights["like_for_like"]
    methods, best_method = classes["comparison"], classes["comparison"][0]
    direct = next(row for row in methods if row["family"] not in ("Price model", "Baseline"))
    baseline = next(row for row in models if row["family"] == "Baseline")
    settings = ", ".join(f"{name} = {value}" for name, value in metrics["settings"].items()) or "starting settings"
    test_cars, train_cars = f"{metrics['rows']['test']:,}", f"{metrics['rows']['train']:,}"
    countries = len({row["country"] for row in market["sources"]})
    low, middle, high = (usd(edge) for edge in classes["edges"])

    model_table = table(
        ["Model", "Type", "Average error", "Typical error", "Within 20%", "R²", "Test cars: average error"],
        [[row["model"], row["family"], usd(row["cv_mae"]), f"{row['cv_median_error_pct']:.1f}%",
          f"{row['cv_within_20_pct']:.0f}%", f"{row['cv_r2']:.3f}", usd(metrics["test"][row["model"]]["mae"])]
         for row in models],
        "All price models", 2, [row["model"] for row in models].index(chosen),
    )
    band_table = table(
        ["Price of the car", "Test cars", "Typical error", "Inside the price range"],
        [[f"{usd(band['from'])} to {usd(band['to'])}", f"{band['cars']}", f"{band['median_error_pct']:.1f}%",
          f"{band['coverage']:.0%}"] for band in metrics["by_price"]],
        "Results by price",
    )
    method_table = table(
        ["Method", "Type", "Right category", "F1", "Test cars: right category"],
        [[row["model"], row["family"], f"{row['cv_accuracy']:.1%}", f"{row['cv_f1']:.3f}",
          f"{row['test_accuracy']:.1%}"] for row in methods],
        "All category methods", 2, 0,
    )
    category_table = table(
        ["Category", "Test cars", "Cars it finds", "When it says so, it is right"],
        [[row["category"], f"{row['cars']}", f"{row['recall']:.0%}", f"{row['precision']:.0%}"]
         for row in classes["by_category"]],
        "Results by category",
    )
    feature_section = ""
    if metrics["feature_test"]:
        steps = table(
            ["Information used", "Average error"],
            [[step["features"], usd(step["cv_mae"])] for step in metrics["feature_test"]], "Feature steps",
        )
        feature_section = f"<h3>Did each group of features help?</h3>{steps}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Used car price estimator: results</title>
<meta name="description" content="Used car prices in {countries} countries: results and charts.">
<style>{STYLE}</style>
</head>
<body>
<main>
<header>
<h1>What is a used car worth?</h1>
<p>One model for {countries} countries, with {market['training_rows']:,} used cars, and a smaller one for
{rows['used']:,} cars in India.
These are the results, in US dollars.</p>
<nav aria-label="Sections"><a href="#market">{countries} countries</a> <a href="#price">India</a>
<a href="#categories">Categories</a> <a href="#data">What moves the price</a>
<a href="#method">How it was made</a> <a href="{REPO}">Code on GitHub</a></nav>
</header>

{market_section(market, market_models, deep)}

<h2 id="price">The Indian model</h2>
<p>The website uses this smaller model to price a car. The other models are only shown here.</p>
<p>The best model is <strong>{escape(chosen)}</strong>. It was tested once on {test_cars} cars it had never seen.</p>
<dl>
<div><dt>Average error</dt><dd>{usd(result['mae'])}</dd></div>
<div><dt>Typical error</dt><dd>{result['median_error_pct']:.1f}%</dd></div>
<div><dt>Within 20% of the real price</dt><dd>{result['within_20_pct']:.0f}%</dd></div>
<div><dt>R² (1 is perfect)</dt><dd>{result['r2']:.3f}</dd></div>
</dl>
<p>Always guessing the middle price is wrong by {usd(baseline['cv_mae'])} on average.</p>
{picture("06_model_comparison", "Bar chart of the average error of every price model")}
<details><summary>All {len(models)} models with their numbers</summary>
{model_table}
<p>The model was chosen by the cross-validation error. The last column is only a final check.</p></details>
{picture("08_predicted_and_real", "Predicted price against real price for the test cars")}
<h3>Where it works less well</h3>
{band_table}
<p>Each estimate comes with a price range. It was built to hold 80% of cars and held
{metrics['range']['test_coverage']:.0%} of the test cars.</p>
{picture("10_feature_importance", "Bar chart of what the model looks at the most")}
{feature_section}

<h2 id="categories">Budget, Mid-range, Premium or Luxury?</h2>
<p>The second task puts each car in one of four groups: Budget (up to {low}), Mid-range (up to {middle}), Premium
(up to {high}) and Luxury. {len(methods)} methods were compared.</p>
<dl>
<div><dt>Right category</dt><dd>{best_method['test_accuracy']:.1%}</dd></div>
<div><dt>Right or next to it</dt><dd>{best_method['test_one_off']:.1%}</dd></div>
<div><dt>F1 score (1 is perfect)</dt><dd>{best_method['test_f1']:.2f}</dd></div>
</dl>
<p>Best method: <strong>{escape(best_method['model'])}</strong>. The best direct classifier was
{escape(direct['model'])}, with {direct['cv_accuracy']:.1%} in cross-validation against
{best_method['cv_accuracy']:.1%} for the best method.</p>
{picture("13_category_comparison", "Bar chart of how often each method finds the right category")}
<details><summary>All {len(methods)} methods with their numbers</summary>{method_table}</details>
{picture("14_category_mistakes", "Table of real categories against predicted categories for the test cars")}
{category_table}

<h2 id="data">What moves the price</h2>
<p>For the same car with one thing different:</p>
<dl>
<div><dt>One year older</dt><dd>{effects['one_year_older']:.0f}%</dd></div>
<div><dt>10,000 km more</dt><dd>{effects['ten_thousand_km_more']:.1f}%</dd></div>
<div><dt>Second owner</dt><dd>{effects['second_owner']:.0f}%</dd></div>
<div><dt>Third owner</dt><dd>{effects['third_owner']:.0f}%</dd></div>
</dl>
{picture("02_price_by_year", "Price by the year the car was made")}
{picture("04_value_by_brand", "Price lost per year of age for each brand")}
{picture("05_price_by_brand", "Usual price of each brand")}
{picture("01_price_spread", "How the prices are spread")}

<h2 id="method">How the Indian model was made</h2>
<ol>
<li><strong>Data.</strong> <a href="{DATASET}">Cars4U on Kaggle</a>, {rows['downloaded']:,} rows.</li>
<li><strong>Cleaning.</strong> {rows['without_price']:,} rows without a price were left out. Repeated rows and
impossible distances were removed, text became numbers, and prices became US dollars. {rows['used']:,} cars were left:
{rows['models']} models from {rows['brands']} brands.</li>
<li><strong>A fair test.</strong> {test_cars} cars were locked away and used once, at the end.</li>
<li><strong>Features.</strong> Numbers, categories, the car model, and common words in the version name. Missing engine
details come from similar cars.</li>
<li><strong>Comparison.</strong> Every model learned from the same {train_cars} cars, with
{metrics['cv']['folds']}-fold cross-validation done {metrics['cv']['repeats']} times.</li>
<li><strong>Tuning.</strong> {len(metrics['tuning'])} combinations of settings were tried on the best models.
The winner:
{escape(chosen)} with {escape(settings)}.</li>
<li><strong>Automation.</strong> GitHub Actions trains the models, runs the tests and publishes this page.</li>
</ol>
{picture("12_learning_curve", "Average error as the number of training cars grows")}
<h3>Limits</h3>
<ul>
<li>The prices are from India and end in 2019. Do not use them for another country or for today.</li>
<li>The model does not know about accidents, service history or extras.</li>
<li>Rare and very expensive cars have few examples, so their estimates are less certain.</li>
</ul>
</main>
<footer><p>The models, data and full documentation are
<a href="https://huggingface.co/{HUB_PAGE}">on Hugging Face</a>, and the code is <a href="{REPO}">on GitHub</a>.
You can also <a href="../">price a car in the app</a>.</p></footer>
</body>
</html>
"""


def write(target: Path = SITE_DIR, source: Path = ARTIFACTS_DIR, charts: Path = CHARTS_DIR) -> Path:
    market = json.loads((MARKET_DIR / MARKET_REPORT_FILE).read_text(encoding="utf-8"))
    market_models, deep = (
        json.loads(file.read_text(encoding="utf-8")) if file.exists() else None
        for file in (MARKET_DIR / MARKET_MODELS_FILE, MARKET_DIR / DEEP_FILE)
    )
    metrics, insights, classes = (
        json.loads((source / name).read_text(encoding="utf-8"))
        for name in (METRICS_FILE, INSIGHTS_FILE, CLASSES_FILE)
    )
    target.mkdir(parents=True, exist_ok=True)
    (target / "index.html").write_text(page(metrics, insights, classes, market, market_models, deep), encoding="utf-8")
    shutil.copytree(charts, target / "charts", dirs_exist_ok=True)
    return target


if __name__ == "__main__":
    print(f"Written to {write()}")
