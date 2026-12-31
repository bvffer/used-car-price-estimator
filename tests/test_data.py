import pandas as pd
import pytest

from car_price.data import clean, load, split_name


@pytest.mark.parametrize(("title", "expected"), [
    ("Maruti Wagon R LXI CNG", ("Maruti Suzuki", "Wagon R", "LXI CNG")),
    ("Maruti Swift Dzire VDI", ("Maruti Suzuki", "Swift Dzire", "VDI")),
    ("Maruti Dzire VDI", ("Maruti Suzuki", "Swift Dzire", "VDI")),
    ("Maruti Swift VDI", ("Maruti Suzuki", "Swift", "VDI")),
    ("Hyundai Grand i10 Sportz", ("Hyundai", "Grand i10", "Sportz")),
    ("Mercedes-Benz New C-Class C 220 CDI", ("Mercedes-Benz", "C-Class", "C 220 CDI")),
    ("BMW 3 Series 320d", ("BMW", "3 Series", "320d")),
    ("Land Rover Range Rover Evoque 2.0 TD4", ("Land Rover", "Range Rover Evoque", "2.0 TD4")),
    ("Land Rover Range Rover 2.2L Pure", ("Land Rover", "Range Rover", "2.2L Pure")),
    ("Ford Classic 1.4 Duratorq", ("Ford", "Fiesta Classic", "1.4 Duratorq")),
    ("Ambassador Classic Nova Diesel", ("Ambassador", "Classic", "Nova Diesel")),
])
def test_split_name(title, expected):
    assert split_name(title) == expected


def test_clean_drops_repeats_missing_prices_and_impossible_distances(raw):
    cars = clean(raw)
    assert list(cars["model"]) == ["Maruti Suzuki Wagon R", "Hyundai Creta", "Honda Jazz"]


def test_clean_reads_numbers_and_leaves_other_units_out(raw):
    cars = clean(raw)
    assert cars.loc[1, ["engine_cc", "power_bhp", "fuel_economy_kmpl"]].tolist() == [1582.0, 126.2, 19.67]
    assert pd.isna(cars.loc[0, "fuel_economy_kmpl"])  # km/kg is not km per litre
    assert cars.loc[2, ["power_bhp", "seats", "fuel_economy_kmpl"]].isna().all()
    assert cars.loc[1, "age"] == 4


def test_load_reports_missing_columns(tmp_path):
    path = tmp_path / "used_cars_data.csv"
    path.write_text("S.No.,Name\n0,Honda Jazz V\n")
    with pytest.raises(ValueError, match="missing these columns"):
        load(path)
