"""Checks the rules that make many datasets look the same."""

import numpy as np
import pandas as pd
import pytest

from market import ingest, model, standardize, train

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
    assert models.tolist() == ["3 series", "3 series"]
    title = standardize.split_title(pd.Series(["2013 Toyota Etios GD"])).iloc[0]
    assert title.tolist() == ["Toyota", "etios gd"]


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
    assert not {"price_local", "currency"} & set(cars)  # only US dollars are published
    assert cars["price_usd"][0] == round(9_000 / RATES["GBP"]["2020"])
    result = report["sources"][0]
    assert result["copies"] == 1
    assert result["downloaded"] == sum(result["removed"].values()) + result["copies"] + result["usable"] == 5


def test_equal_share():
    assert ingest.equal_share(pd.Series([10, 100, 100]), 110) == 50
    assert ingest.equal_share(pd.Series([10, 20]), 100) == 20


def made_up_cars(rows: int = 400) -> pd.DataFrame:
    random = np.random.default_rng(0)
    year = random.integers(2005, 2020, rows)
    country = random.choice(["India", "Egypt"], rows)
    return pd.DataFrame({
        "country": country, "brand": "Audi", "model": random.choice(["a3", "a4"], rows), "year": year,
        "kilometers": random.integers(1_000, 200_000, rows), "fuel": "Petrol", "transmission": None,
        "engine_cc": 1600.0, "price_year": 2020, "version": "s line", "power_hp": 110.0, "body": None, "drive": None,
        "condition": None, "damaged": None, "published": random.random(rows) < 0.7,
        "price_usd": np.exp(8 + (year - 2005) * 0.1 + (country == "Egypt")),
    })


def test_training_on_all_countries():
    cars = made_up_cars()
    indian = model.add_features(cars[cars["country"] == "India"])
    quick = {train.BASELINE: model.CountryMiddle, "Two steps": lambda: model.TwoSteps(model.lightgbm(100, 7))}
    result, _ = train.run(cars, indian, quick, quick)
    assert result["chosen"] == "Two steps"
    assert result["test"]["median_error_pct"] < 15
    assert {row["country"] for row in result["countries"]} == {"India", "Egypt"}
    assert len(result["india"]) == 3


def test_one_car_gets_one_number():
    cars = model.add_features(pd.concat([made_up_cars(5), made_up_cars(5)]))
    assert len(set(model.same_car(cars))) == 5


def test_no_locked_car_is_used_for_training():
    cars = model.add_features(pd.concat([made_up_cars(), made_up_cars()], ignore_index=True))
    learn, locked = train.split_market(cars)
    key = ["country", "name", "year", "kilometers"]
    assert locked["published"].all()
    assert learn.merge(locked, on=key).empty


@pytest.mark.parametrize(("brand", "names", "one_name"), [
    ("BMW", ["3er", "3 series", "3 serisi", "320i", "seria 3", "3"], "3 series"),
    ("Mercedes-Benz", ["c200", "c class", "c klasse", "c 180"], "c class"),
    ("BMW", ["x5"], "x5"), ("Audi", ["a3"], "a3"),
])
def test_model_families(brand, names, one_name):
    assert {standardize.family(brand, name) for name in names} == {one_name}


def test_facts_from_the_version_text():
    found = standardize.from_version(pd.Series(["Golf 1.6 TDI 110 PS DSG 4x4 Kombi", "Clio"]))
    assert found.iloc[0].to_dict() == {
        "engine_cc": 1600, "power_hp": 110, "fuel": "Diesel", "transmission": "Automatic", "body": "Wagon",
        "drive": "All wheels",
    }
    assert found.iloc[1].isna().all()


def test_the_version_text_cannot_hold_the_price():
    text = standardize.clean_versions(pd.Series(["Audi A4 2015 S line 12500 EUR"]), pd.Series(["Audi"]))[0]
    assert text == "a4 s line eur"


def test_impossible_distance_for_the_age():
    car = {"brand": "Audi", "model": "a3", "price_usd": 9_000.0, "price_year": 2016}
    cars = pd.DataFrame([{**car, "year": 2016, "kilometers": 150_000}, {**car, "year": 2010, "kilometers": 150_000}])
    assert ingest.problems(cars).notna().tolist() == [True, False]
