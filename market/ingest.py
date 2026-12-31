"""Builds one clean table from every dataset in sources.toml:

    python -m market.ingest

    download -> same columns -> remove bad rows -> remove copies -> take an equal share -> save

The raw files stay in data/market/ (not in the repo). The result goes to market_data/.
"""

import argparse
import json
import logging
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from car_price.config import RANDOM_STATE, ROOT
from market.standardize import shorten_models, standardize

log = logging.getLogger("market")
HERE = Path(__file__).parent
RAW_DIR = ROOT / "data" / "market"
OUTPUT_DIR = ROOT / "market_data"
TARGET_ROWS = 100_000
# Two listings with all of these the same are one car, also when they come from different datasets.
SAME_CAR = ["country", "brand", "model", "year", "kilometers", "price_local"]


def read_settings() -> dict:
    return tomllib.loads((HERE / "sources.toml").read_text(encoding="utf-8"))


def read_rates() -> dict:
    return json.loads((HERE / "rates.json").read_text(encoding="utf-8"))


def download(source: dict, folder: Path = RAW_DIR) -> Path:
    """Get the raw files from Kaggle once. They are never changed."""
    target = folder / source["kaggle"].replace("/", "__")
    if not target.exists():
        import kagglehub

        kagglehub.dataset_download(source["kaggle"], output_dir=str(target))
    return target


def read_raw(source: dict, folder: Path) -> pd.DataFrame:
    """All files of a source in one table. Only the needed columns are read."""
    needed = set(source["columns"].values())
    brands = source.get("brand_by_file")
    tables = []
    for file in sorted(folder.rglob(source["files"])):
        if brands and file.stem not in brands:
            continue
        table = pd.read_csv(
            file, usecols=lambda name: name.strip() in needed, encoding=source.get("encoding", "utf-8"),
            encoding_errors="replace", on_bad_lines="skip", engine="python" if "encoding" in source else "c",
            **({} if "encoding" in source else {"low_memory": False}),
        ).rename(columns=str.strip)
        table = table.loc[:, ~table.columns.duplicated()]
        if brands:
            table["brand"] = brands[file.stem]
        tables.append(table)
    if not tables:
        raise FileNotFoundError(f"{source['id']}: no file matches {source['files']}")
    raw = pd.concat(tables, ignore_index=True)
    if missing := needed - set(raw):
        raise ValueError(f"{source['id']}: the columns {sorted(missing)} are not in the file any more")
    return raw


def problems(cars: pd.DataFrame) -> pd.Series:
    """Why a row cannot be used, or None. Only the first problem is given."""
    rules = [
        ("No known brand", cars["brand"].isna()),
        ("No model", cars["model"].isna()),
        ("No price", cars["price_usd"].isna() | (cars["price_usd"] <= 0)),
        ("Price below $300 or above $500,000", ~cars["price_usd"].between(300, 500_000)),
        ("No year or a wrong year", ~cars["year"].between(1980, cars["price_year"] + 1)),
        ("No distance", cars["kilometers"].isna()),
        ("New car (under 100 km)", cars["kilometers"] < 100),
        ("Distance above 500,000 km", cars["kilometers"] > 500_000),
    ]
    return pd.Series(
        np.select([rule for _, rule in rules], [name for name, _ in rules], default=""), index=cars.index
    ).replace("", None)


def equal_share(sizes: pd.Series, total: int) -> int:
    """The most rows one source may give, so that all of them together give about `total`."""
    if sizes.sum() <= total:
        return int(sizes.max())
    low, high = 0, int(sizes.max())
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if sizes.clip(upper=middle).sum() <= total else (low, middle - 1)
    return low


def build(sources: list[dict], rates: dict, folder: Path = RAW_DIR, total: int = TARGET_ROWS):
    """The clean table and a report about every source."""
    clean, report = [], []
    for source in sources:
        cars = standardize(read_raw(source, download(source, folder)), source, rates)
        reasons = problems(cars)
        good = cars[reasons.isna()]
        report.append({
            **{key: source[key] for key in ("id", "kaggle", "licence", "country", "price_year")},
            "downloaded": len(cars), "removed": reasons.value_counts().to_dict(),
            "filled": {name: float(good[name].notna().mean()) for name in ("fuel", "transmission", "engine_cc")},
        })
        clean.append(good)
        log.info("%-26s %8d rows, %8d usable", source["id"], len(cars), len(good))
    cars = pd.concat(clean, ignore_index=True)
    cars["year"] = cars["year"].astype(int)
    cars[["kilometers", "price_usd"]] = cars[["kilometers", "price_usd"]].round()

    cars["model"] = shorten_models(cars)

    usable = cars["source"].value_counts()
    cars = cars.drop_duplicates(SAME_CAR)
    unique = cars["source"].value_counts()
    share = equal_share(unique, total)
    # Shuffle once, then the first rows of each source are a random sample of it.
    cars = cars.sample(frac=1, random_state=RANDOM_STATE)
    cars = cars[cars.groupby("source").cumcount() < share].sort_values(["source", "brand", "model", "year"])
    kept = cars["source"].value_counts()
    for row in report:
        row["copies"] = int(usable.get(row["id"], 0) - unique.get(row["id"], 0))
        row["usable"], row["kept"] = int(unique.get(row["id"], 0)), int(kept.get(row["id"], 0))
    return cars.reset_index(drop=True), {"rows": len(cars), "share": share, "sources": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="folder with the raw files")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = read_settings()
    cars, report = build(settings["source"], read_rates(), arguments.raw)
    report["skipped"] = settings["skipped"]
    OUTPUT_DIR.mkdir(exist_ok=True)
    cars.to_csv(OUTPUT_DIR / "cars.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (OUTPUT_DIR / "report.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    countries = cars["country"].nunique()
    log.info("Saved %d cars from %d sources in %d countries", len(cars), len(settings["source"]), countries)


if __name__ == "__main__":
    main()
