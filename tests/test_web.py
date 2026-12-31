"""The winner on the website must give the same prices as the Python model."""

import json
import re
import shutil
import subprocess
from dataclasses import asdict

import pytest

from car_price import web
from car_price.predict import Car, Estimator

RUN = """
import { readFileSync } from "node:fs";
import { estimate, warnings } from "./price.js";
const model = JSON.parse(readFileSync("model.json", "utf-8"));
const { cars, versions, years } = JSON.parse(readFileSync("cars.json", "utf-8"));
const notes = years.map((year) => warnings(versions, year));
console.log(JSON.stringify({ prices: cars.map((car) => estimate(model, car)), notes }));
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return web.write(tmp_path_factory.mktemp("site"))


def test_same_prices_as_python(folder):
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    app = Estimator()
    rows = app.catalog.sample(60, random_state=1).to_dict("records")
    cars = [
        Car(row["brand"], row["model"], row["fuel"], row["transmission"], row["last_year"], 10_000.0 + 2_000 * place,
            ("First", "Second", "Third")[place % 3], "Mumbai", row["trim"],
            *([None] * 4 if place % 4 == 0 else [None if row[name] != row[name] else row[name] for name in
                                                 ("engine_cc", "power_bhp", "seats", "fuel_economy_kmpl")]))
        for place, row in enumerate(rows)
    ]
    cars += [Car("New brand", "New model", "Electric", "Automatic", 2005, 90_000, "Third", "Pune", "SX (O)")]
    versions = app.similar(cars[0])
    years = [1998, cars[0].year]
    data = {
        "cars": [asdict(car) for car in cars], "years": years,
        "versions": versions[["cars_seen", "first_year", "last_year"]].to_dict("records"),
    }
    (folder / "cars.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "run.mjs").write_text(RUN, encoding="utf-8")
    (folder / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    done = subprocess.run(["node", "run.mjs"], cwd=folder, capture_output=True, text=True, encoding="utf-8", check=True)
    answer = json.loads(done.stdout)

    for ours, theirs in zip(app.estimate(*cars), answer["prices"], strict=True):
        assert theirs["price"] == pytest.approx(ours.price, rel=1e-5)
        assert (theirs["low"], theirs["high"]) == pytest.approx((ours.low, ours.high), rel=1e-5)
        assert theirs["category"] == app.category(ours)
    assert answer["notes"] == [app.warnings(Car(**asdict(cars[0]) | {"year": year})) for year in years]


def test_the_website_is_small_and_has_only_the_winner(folder):
    files = {path.name for path in folder.iterdir() if path.is_file()} - {"cars.json", "run.mjs", "package.json"}
    assert files == {"index.html", "style.css", "theme.js", "price.js", "app.js", "icon.svg", "model.json"}
    assert (folder / "model.json").stat().st_size < 1_500_000


def test_other_websites_open_in_a_new_tab(folder):
    """The frame of Hugging Face refuses to show other websites, so a normal link would do nothing."""
    for page in ("index.html", "results/index.html"):
        links = re.findall(r'<a [^>]*href="https://[^>]*>', (folder / page).read_text(encoding="utf-8"))
        assert links and all('target="_blank"' in link for link in links)
