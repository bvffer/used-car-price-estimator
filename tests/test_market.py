"""Checks the rules that make many datasets look the same."""

import pandas as pd
import pytest

from market import ingest, standardize

SETTINGS = ingest.read_settings()
RATES = ingest.read_rates()


@pytest.mark.parametrize(("text", "number"), [
    ("133 760 km", 133_760), ("$8,684", 8_684), ("1,95,000", 195_000), ("200 000 - 249 999", 224_999.5), ("none", None),
])
def test_numbers(text, number):
    found = standardize.to_number(pd.Series([text, "x"]))[0]
    assert pd.isna(found) if number is None else found == number


def test_prices_in_words():
    prices = standardize.to_price(pd.Series(["₹2.60 Lakh", "1.2 Crore", "₹ 1,95,000"]))
    assert prices.tolist() == [260_000, 12_000_000, 195_000]


def test_years_and_engines():
    assert list(standardize.to_year(pd.Series(["10/1995", "BMW 320 2024", 2013.0]))) == [1995, 2024, 2013]
    assert list(standardize.to_engine(pd.Series(["1582 CC", "1.6", "300.0HP 3.7L V6"]))) == [1582, 1600, 3700]


def test_brands_and_models_are_written_the_same():
    brands = standardize.to_brand(pd.Series(["mercedes", "Mercedes-Benz", "MERCEDES BENZ", "vw", "Škoda", "unknown"]))
    assert brands.tolist()[:5] == ["Mercedes-Benz"] * 3 + ["Volkswagen", "Skoda"]
    assert pd.isna(brands[5])
    models = standardize.to_model(pd.Series(["BMW 316", "316"]), pd.Series(["BMW", "BMW"]))
    assert models.tolist() == ["316", "316"]
    title = standardize.split_title(pd.Series(["2013 Toyota Etios GD"])).iloc[0]
    assert title.tolist() == ["Toyota", "etios"]


def test_long_model_names_become_the_usual_name():
    cars = pd.DataFrame({
        "source": ["a", "b", "c", "d", "d"], "brand": "Toyota",
        "model": ["corolla", "corolla", "corolla", "corolla gli 1 6", "rare car"],
    })
    assert standardize.shorten_models(cars).tolist() == ["corolla"] * 4 + ["rare car"]


@pytest.mark.parametrize(("word", "fuel"), [
    ("benzin", "Petrol"), ("Petrol + CNG", "CNG or LPG"), ("Hybrid (petrol/electric)", "Hybrid"), ("Dizel", "Diesel"),
    ("gas", "Petrol"), ("Electric", "Electric"), ("?", None),
])
def test_fuel_words(word, fuel):
    assert standardize.to_word(pd.Series([word], dtype=object), standardize.FUELS)[0] == fuel


def test_every_source_is_complete():
    ids = [source["id"] for source in SETTINGS["source"]]
    assert len(ids) == len(set(ids)) >= 30
    for source in SETTINGS["source"]:
        assert source["licence"] in {"CC0", "CC BY 4.0", "MIT", "Apache 2.0"}
        assert standardize.rate(source["currency"], source["price_year"], RATES) > 0
        assert {"price", "distance"} <= set(source["columns"])


def test_whole_pipeline(tmp_path):
    rows = pd.DataFrame({
        "make": ["Audi", "Audi", "bmw", "Audi", "Audi"], "model": ["A3", "a3", "X5", "A4", "A6"],
        "year": [2015, 2015, 2018, 2016, 1700], "miles": ["50,000", "50000", "10", "30000", "100"],
        "price": ["£9,000", "9000", "£30,000", None, "5000"],
    })
    source = {
        "id": "test", "kaggle": "me/test", "licence": "CC0", "country": "United Kingdom", "currency": "GBP",
        "price_year": 2020, "files": "*.csv", "distance": "miles",
        "columns": {"brand": "make", "model": "model", "year": "year", "distance": "miles", "price": "price"},
    }
    (tmp_path / "me__test").mkdir()
    rows.to_csv(tmp_path / "me__test" / "cars.csv", index=False)
    cars, report = ingest.build([source], RATES, tmp_path)
    assert len(cars) == 1
    assert cars["kilometers"][0] == round(50_000 * 1.609344)
    assert cars["price_usd"][0] == round(9_000 / RATES["GBP"]["2020"])
    result = report["sources"][0]
    assert result["copies"] == 1
    assert result["downloaded"] == sum(result["removed"].values()) + result["copies"] + result["usable"] == 5


def test_equal_share():
    assert ingest.equal_share(pd.Series([10, 100, 100]), 110) == 50
    assert ingest.equal_share(pd.Series([10, 20]), 100) == 20
