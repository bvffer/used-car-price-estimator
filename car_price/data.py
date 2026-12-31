"""Downloads, loads and cleans the Cars4U listings."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from car_price.config import (
    DATA_PATTERN,
    DATA_YEAR,
    FEATURES,
    KAGGLE_DATASET,
    MAX_KILOMETERS,
    MODEL_NAME,
    RANDOM_STATE,
    TARGET,
    TEST_SHARE,
    TRIM,
    USD_PER_LAKH,
)

REQUIRED_COLUMNS = {
    "Name", "Location", "Year", "Kilometers_Driven", "Fuel_Type", "Transmission",
    "Owner_Type", "Mileage", "Engine", "Power", "Seats", "Price",
}
BRAND_NAMES = {"Bmw": "BMW", "Maruti": "Maruti Suzuki", "Mini": "MINI", "Land": "Land Rover"}

# First words that are only half of a model name: "Wagon" -> "Wagon R".
ALWAYS_JOIN = {
    "Wagon", "Grand", "Elite", "Vitara", "Santa", "Kuv", "Tuv", "Ssangyong", "Redi", "Force", "E", "F",
    "S", "1", "3", "5", "6", "7", "A", "B", "Gla",
}
# Second words that mean a different car: a "Swift Dzire" is not a "Swift".
SEPARATE_CARS = {
    "Alto": {"800", "K10"},
    "Cooper": {"Countryman", "Convertible", "Clubman"},
    "Discovery": {"Sport", "3", "4"},
    "Etios": {"Liva", "Cross"},
    "Fiesta": {"Classic"},
    "Figo": {"Aspire"},
    "Indica": {"Vista"},
    "Innova": {"Crysta"},
    "Pajero": {"Sport"},
    "Range Rover": {"Evoque", "Sport", "Vogue"},
    "Santro": {"Xing"},
    "Swift": {"Dzire"},
    "Zen": {"Estilo"},
}
# The same car written in different ways, and names that title case spoils.
MODEL_NAMES = {
    "A Class": "A-Class", "B Class": "B-Class", "Aspire": "Figo Aspire", "Br-V": "BR-V", "Brv": "BR-V",
    "Cla": "CLA", "Ford Classic": "Fiesta Classic", "Clubman": "Cooper Clubman",
    "Countryman": "Cooper Countryman", "Cr-V": "CR-V", "Dzire": "Swift Dzire", "E Verito": "E-Verito",
    "Ecosport": "EcoSport", "Elite I20": "Elite i20", "Estilo": "Zen Estilo", "F Type": "F-Type",
    "Gla Class": "GLA", "Glc": "GLC", "Gle": "GLE", "Gls": "GLS", "Gl-Class": "GL-Class",
    "Grand I10": "Grand i10", "I10": "i10", "I20": "i20", "Kuv 100": "KUV100", "Mux": "MU-X",
    "Nuvosport": "NuvoSport", "Redi Go": "Redi-GO", "Redi-Go": "Redi-GO", "Rs5": "RS5", "S Class": "S-Class",
    "S Cross": "S-Cross", "Slc": "SLC", "Slk-Class": "SLK-Class", "Sl-Class": "SL-Class", "Sx4": "SX4",
    "Cls-Class": "CLS-Class", "Tt": "TT", "Tuv 300": "TUV300", "Wr-V": "WR-V", "Wrv": "WR-V", "Xc60": "XC60",
    "Xc90": "XC90", "Xe": "XE", "Xf": "XF", "Xj": "XJ", "Xuv300": "XUV300", "Xuv500": "XUV500",
}


def download() -> Path:
    """Download the data from Kaggle (no account needed) and return the CSV path."""
    import kagglehub

    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    files = sorted(folder.rglob(DATA_PATTERN))
    if not files:
        raise FileNotFoundError(f"{DATA_PATTERN} is not in the Kaggle dataset {KAGGLE_DATASET}")
    return files[0]


def load(path: Path) -> pd.DataFrame:
    """Read the raw CSV and check that the expected columns are there."""
    raw = pd.read_csv(path, index_col=0)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"The data file is missing these columns: {sorted(missing)}")
    return raw


def split_name(name: str) -> tuple[str, str, str]:
    """Split a listing title into brand, model and trim.

    "Maruti Wagon R LXI CNG" -> ("Maruti Suzuki", "Wagon R", "LXI CNG")
    """
    written = name.split()
    words = name.title().split()
    brand = BRAND_NAMES.get(words[0], words[0])
    at = 2 if brand == "Land Rover" else 1
    if len(words) > at + 1 and words[at] == "New":
        at += 1
    if len(words) <= at:
        return brand, "Unknown", ""

    model = words[at]
    at += 1
    if model == "Range" and len(words) > at:
        model = "Range Rover"
        at += 1
    if len(words) > at and (model in ALWAYS_JOIN or words[at] in SEPARATE_CARS.get(model, set())):
        model = f"{model} {words[at]}"
        at += 1
    model = MODEL_NAMES.get(f"{brand} {model}", MODEL_NAMES.get(model, model))
    return brand, model, " ".join(written[at:])


def split_cars(cars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training cars and the locked test cars. Always the same split, for every task."""
    return train_test_split(cars, test_size=TEST_SHARE, random_state=RANDOM_STATE)


def _number(column: pd.Series, unit: str) -> pd.Series:
    """Take the number out of text such as "1582 CC". Zero or a wrong unit becomes missing."""
    text = column.astype("string").str.extract(rf"([0-9]*\.?[0-9]+)\s*{unit}\b", expand=False)
    values = pd.to_numeric(text, errors="coerce").astype(float)
    return values.where(values > 0)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw listings into model-ready rows. Rows without a price are dropped."""
    repeated = raw.assign(Name=raw["Name"].str.strip().str.title()).duplicated()
    raw = raw[~repeated]
    names = raw["Name"].map(split_name)
    seats = pd.to_numeric(raw["Seats"], errors="coerce").astype(float)

    cars = pd.DataFrame({
        "kilometers": pd.to_numeric(raw["Kilometers_Driven"], errors="coerce").astype(float),
        "age": (DATA_YEAR - raw["Year"]).astype(float),
        "engine_cc": _number(raw["Engine"], "CC"),
        "power_bhp": _number(raw["Power"], "bhp"),
        "seats": seats.where(seats > 0),
        # km/kg (CNG and LPG cars) is a different unit, so it is left out.
        "fuel_economy_kmpl": _number(raw["Mileage"], "kmpl"),
        "brand": names.str[0],
        "city": raw["Location"].str.strip(),
        "fuel": raw["Fuel_Type"].str.strip(),
        "transmission": raw["Transmission"].str.strip(),
        "owner": raw["Owner_Type"].str.strip(),
        MODEL_NAME: names.str[0] + " " + names.str[1],
        TRIM: names.str[2],
        TARGET: pd.to_numeric(raw["Price"], errors="coerce").astype(float) * USD_PER_LAKH,
    })
    cars = cars.replace([np.inf, -np.inf], np.nan)
    keep = (cars[TARGET] > 0) & (cars["age"] >= 0) & cars["kilometers"].between(1, MAX_KILOMETERS)
    return cars.loc[keep, [*FEATURES, TARGET]]
