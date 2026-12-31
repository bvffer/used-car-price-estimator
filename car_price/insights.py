"""Summary tables for the data page. Only totals are kept, never single listings."""

import numpy as np
import pandas as pd

from car_price.config import DATA_YEAR, MODEL_NAME, NUMERIC, TARGET

# Groups smaller than this are too small to say anything useful.
MIN_CARS = 20


def _summary(cars: pd.DataFrame, by: str) -> pd.DataFrame:
    prices = cars.groupby(by)[TARGET]
    table = prices.quantile([0.25, 0.5, 0.75]).unstack()
    table.columns = ["low", "median", "high"]
    table["cars"] = prices.size()
    return table[table["cars"] >= MIN_CARS].round(0).reset_index(names="group")


def like_for_like(cars: pd.DataFrame) -> dict[str, float]:
    """Price change from one factor while the car and the other factors stay the same.

    Each car is compared with the average of its own model, fuel and gearbox. This matters because,
    for example, big diesel cars are driven more and also cost more.
    """
    same_car = cars.groupby([MODEL_NAME, "fuel", "transmission"])
    enough = cars[same_car[TARGET].transform("size") >= 10]
    factors = pd.DataFrame({
        "one_year_older": enough["age"],
        "ten_thousand_km_more": enough["kilometers"] / 10_000,
        "second_owner": (enough["owner"] == "Second").astype(float),
        "third_owner": (enough["owner"] == "Third").astype(float),
        "log_price": np.log(enough[TARGET]),
    })
    keys = [enough[column] for column in (MODEL_NAME, "fuel", "transmission")]
    centred = factors - factors.groupby(keys).transform("mean")
    inputs = centred.drop(columns="log_price")
    effects, *_ = np.linalg.lstsq(inputs.to_numpy(), centred["log_price"].to_numpy(), rcond=None)
    changes = (np.exp(effects) - 1) * 100
    return {"cars": len(enough), **dict(zip(inputs.columns, changes.round(1).tolist(), strict=True))}


def value_kept(cars: pd.DataFrame, min_cars: int = 60) -> pd.DataFrame:
    """Yearly price drop for each brand, comparing every car with its own model."""
    rows = []
    for brand, group in cars.groupby("brand"):
        if len(group) < min_cars:
            continue
        keys = [group[column] for column in (MODEL_NAME, "fuel", "transmission")]
        age = group["age"] - group.groupby(keys)["age"].transform("mean")
        log_price = np.log(group[TARGET])
        log_price = log_price - log_price.groupby(keys).transform("mean")
        slope = (age * log_price).sum() / (age**2).sum()
        rows.append({"brand": brand, "drop_per_year": round((1 - np.exp(slope)) * 100, 1), "cars": len(group)})
    return pd.DataFrame(rows).sort_values("drop_per_year", ignore_index=True)


def build_insights(raw: pd.DataFrame, cars: pd.DataFrame) -> dict:
    """Everything the data page shows, ready to be saved as JSON."""
    by_age = _summary(cars, "age")
    by_age["group"] = (DATA_YEAR - by_age["group"]).astype(int)
    edges = [0, 2_000, 4_000, 6_000, 8_000, 10_000, 15_000, 20_000, 30_000, 50_000, np.inf]
    labels = ["0-2k", "2-4k", "4-6k", "6-8k", "8-10k", "10-15k", "15-20k", "20-30k", "30-50k", "50k+"]
    price_bands = pd.cut(cars[TARGET], edges, labels=labels).value_counts(sort=False)
    correlation = cars[[*NUMERIC, TARGET]].corr("spearman")[TARGET].drop(TARGET)

    return {
        "rows": {
            "downloaded": len(raw),
            "without_price": int(raw["Price"].isna().sum()),
            "used": len(cars),
            "models": int(cars[MODEL_NAME].nunique()),
            "brands": int(cars["brand"].nunique()),
        },
        "missing": {column: int(count) for column, count in cars.isna().sum().items() if count},
        "price": {
            "median": round(float(cars[TARGET].median()), 2),
            "mean": round(float(cars[TARGET].mean()), 2),
            "max": float(cars[TARGET].max()),
        },
        "price_bands": [{"band": band, "cars": int(count)} for band, count in price_bands.items()],
        "correlation": {column: round(float(value), 2) for column, value in correlation.items()},
        "like_for_like": like_for_like(cars),
        "value_kept": value_kept(cars).to_dict("records"),
        "by_year": by_age.to_dict("records"),
        **{
            f"by_{name}": _summary(cars, name).sort_values("median", ascending=False).to_dict("records")
            for name in ("brand", "fuel", "transmission", "owner", "city")
        },
    }
