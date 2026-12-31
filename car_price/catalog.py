"""Usual specifications for each car, so the app can fill them in for the user."""

import pandas as pd

from car_price.config import DATA_YEAR, MODEL_NAME, TRIM

VERSION = ["brand", MODEL_NAME, "fuel", "transmission", TRIM]
SPECS = ["engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"]


def build_catalog(cars: pd.DataFrame) -> pd.DataFrame:
    """One row per brand, model, fuel, gearbox and trim, with the usual specs and years seen."""
    # Titles use different capitals for the same trim, so the most common spelling is used.
    spelling = cars.groupby(cars[TRIM].str.lower())[TRIM].agg(lambda names: names.mode().iloc[0])
    cars = cars.assign(**{TRIM: cars[TRIM].str.lower().map(spelling)})
    groups = cars.groupby(VERSION, sort=True)
    catalog = groups[SPECS].median()
    catalog["seats"] = catalog["seats"].round()
    catalog["cars_seen"] = groups.size()
    catalog["first_year"] = (DATA_YEAR - groups["age"].max()).astype(int)
    catalog["last_year"] = (DATA_YEAR - groups["age"].min()).astype(int)
    return catalog.round(2).reset_index()
