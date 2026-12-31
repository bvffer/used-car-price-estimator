"""Turns the columns of any source into the same columns, units and words."""

import re
import unicodedata

import numpy as np
import pandas as pd

KM_PER_MILE = 1.609344
COLUMNS = [
    "source", "country", "brand", "model", "year", "kilometers", "fuel", "transmission", "engine_cc",
    "price_local", "currency", "price_year", "price_usd",
]

# Written in small letters without accents or signs. Longer names come first when a brand is read from a title.
BRANDS = [
    "Abarth", "Acura", "Alfa Romeo", "Aston Martin", "Audi", "BAIC", "Bentley", "BMW", "Brilliance", "Buick", "BYD",
    "Cadillac", "Changan", "Chery", "Chevrolet", "Chrysler", "Citroen", "Cupra", "Dacia", "Daewoo", "Daihatsu",
    "Datsun", "DFSK", "Dodge", "DS", "FAW", "Ferrari", "Fiat", "Force", "Ford", "GAC", "Geely", "Genesis", "GMC",
    "Great Wall", "Haval", "Honda", "Hummer", "Hyundai", "Infiniti", "Isuzu", "Iveco", "JAC", "Jaguar", "Jeep",
    "Jetour", "Kia", "Lada", "Lamborghini", "Lancia", "Land Rover", "Lexus", "Lincoln", "Mahindra", "Maserati",
    "Mazda", "McLaren", "Mercedes-Benz", "Mercury", "MG", "MINI", "Mitsubishi", "Nissan", "Opel", "Peugeot",
    "Plymouth", "Polestar", "Pontiac", "Porsche", "Prince", "Proton", "RAM", "Renault", "Rolls-Royce", "Rover", "Saab",
    "Saturn", "Scion", "SEAT", "Senova", "Skoda", "Smart", "Speranza", "SsangYong", "Subaru", "Suzuki", "Tata",
    "Tesla", "Tofas", "Toyota", "Trabant", "Volkswagen", "Volvo", "Zotye",
]
OTHER_NAMES = {
    "vw": "Volkswagen", "mercedes": "Mercedes-Benz", "chevy": "Chevrolet", "maruti": "Suzuki",
    "maruti suzuki": "Suzuki",
    "alfa": "Alfa Romeo", "rover land": "Land Rover", "range rover": "Land Rover", "vauxhall": "Opel",
    "tofas fiat": "Tofas", "rolls": "Rolls-Royce", "citroen ds": "DS",
}
FUELS = {
    "Hybrid": r"hybr|hibrit|hybryd|petrol & electric|electric.?(petrol|gasoline|diesel)",
    "Electric": r"electr|elektr",
    "CNG or LPG": r"\b(cng|lpg|gpl|gaz|natural gas|autogas)\b|\+ ?(cng|lpg)",
    "Diesel": r"diesel|dizel",
    "Petrol": r"petrol|gasoline|gasolina|benz|benz[iy]n|essence|\bgas\b|super|regular|flex",
}
GEARBOXES = {
    "Automatic": r"auto|otomatik|cvt|tiptronic|dsg|steptronic|dct|variator|a/t",
    "Manual": r"man|düz|duz|m/t|schalt",
}


def plain(text: str) -> str:
    """Small letters, no accents, single spaces: "Mercedes-Benz" and "MERCEDES benz" become the same."""
    text = unicodedata.normalize("NFKD", str(text).lower().translate({ord("ı"): "i", ord("ł"): "l"}))
    text = "".join(letter for letter in text if not unicodedata.combining(letter))
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


KNOWN_BRANDS = {plain(name): name for name in BRANDS} | OTHER_NAMES
_names = "|".join(sorted(map(re.escape, KNOWN_BRANDS), key=len, reverse=True))
BRAND_START = re.compile(rf"^(?:(?:used|new|19\d{{2}}|20\d{{2}}) )*({_names})\b")


def to_number(values: pd.Series) -> pd.Series:
    """ "133 760 km", "$8,684" and "1,95,000" become numbers. A range such as "10 - 20" becomes its middle."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    text = values.astype("string").str.replace(r"(?<=\d),(?=\d)|(?<=\d)[\s'](?=\d{3}(?!\d))", "", regex=True)
    ends = text.str.extract(r"(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?").astype(float)
    return ends[1].fillna(ends[0]).add(ends[0]).div(2).astype(float)


def to_year(values: pd.Series) -> pd.Series:
    """The last year in the text: "10/1995" is 1995 and "BMW 320 2024" is 2024."""
    years = {}
    for value in values.dropna().unique():
        found = re.findall(r"(?<!\d)(?:19[5-9]|20[0-3])\d(?!\d)", str(value))
        years[value] = float(found[-1]) if found else np.nan
    return values.map(years).astype(float)


def to_price(values: pd.Series) -> pd.Series:
    """Also understands Indian prices such as "2.60 Lakh" and "1.2 Crore"."""
    prices = to_number(values)
    if pd.api.types.is_numeric_dtype(values):
        return prices
    text = values.astype("string").str.lower()
    prices = prices.mask(text.str.contains("lakh|lac", na=False), prices * 100_000)
    return prices.mask(text.str.contains("crore", na=False), prices * 10_000_000)


def to_engine(values: pd.Series) -> pd.Series:
    """Engine size in cc from "1582 CC", "1.6" or "300.0HP 3.7L V6"."""
    litres = values.astype("string").str.extract(r"(\d\.\d)\s*L\b", flags=re.IGNORECASE)[0].astype(float)
    size = litres.fillna(to_number(values))
    return size.where(size >= 20, size * 1000).round().where(lambda cc: cc.between(500, 9000))


def to_word(values: pd.Series, rules: dict[str, str]) -> pd.Series:
    """The first rule that matches gives the word. Anything else is left empty."""
    unique = pd.Series(values.dropna().unique())
    # Some sources store {"label": "Automatic", ...} instead of a word.
    text = unique.astype(str)
    text = text.str.extract(r"'label': '([^']*)'")[0].fillna(text).str.lower()
    words = {}
    for raw, value in zip(unique, text, strict=True):
        words[raw] = next((word for word, rule in rules.items() if re.search(rule, value)), None)
    return values.map(words).astype(object).where(lambda found: found.notna(), None)


def split_title(values: pd.Series) -> pd.DataFrame:
    """ "Honda Vezel 2019 Hybrid" becomes brand Honda and model Vezel."""
    rows = {}
    for title in values.dropna().unique():
        text = plain(title)
        found = BRAND_START.match(text)
        rest = re.sub(r"\b(19|20)\d{2}\b.*", "", text[found.end():] if found else "").split()
        rows[title] = (KNOWN_BRANDS[found[1]] if found else None, rest[0] if rest else None)
    pairs = [rows.get(title, (None, None)) for title in values]
    return pd.DataFrame(pairs, columns=["brand", "model"], index=values.index)


def to_brand(values: pd.Series) -> pd.Series:
    return values.map({raw: KNOWN_BRANDS.get(plain(raw)) for raw in values.dropna().unique()})


def to_model(models: pd.Series, brands: pd.Series) -> pd.Series:
    """A simple model name without the brand: "BMW 316" and "316" are the same."""
    names = {}
    for brand, model in set(zip(brands, models, strict=True)):
        if pd.isna(brand) or pd.isna(model):
            continue
        text = plain(model)
        for start in (plain(brand), *(other for other, name in OTHER_NAMES.items() if name == brand)):
            text = text.removeprefix(f"{start} ")
        names[brand, model] = text or None
    return pd.Series([names.get(pair) for pair in zip(brands, models, strict=True)], index=models.index, dtype=object)


def shorten_models(cars: pd.DataFrame, least_sources: int = 3) -> pd.Series:
    """Some sources write "corolla gli 1.6" and others "corolla".

    A name used by several sources is a real model name. Longer names that start with it become that name.
    """
    sources = cars.groupby(["brand", "model"])["source"].nunique()
    known = set(sources[sources >= least_sources].index)
    names = {}
    for brand, model in cars[["brand", "model"]].drop_duplicates().itertuples(index=False):
        words = model.split()
        starts = (" ".join(words[:count]) for count in range(len(words), 0, -1))
        names[brand, model] = next((start for start in starts if (brand, start) in known), model)
    return pd.Series([names[pair] for pair in zip(cars["brand"], cars["model"], strict=True)], index=cars.index)


def standardize(raw: pd.DataFrame, source: dict, rates: dict[str, dict[str, float]]) -> pd.DataFrame:
    """One source in the shared columns. Nothing is removed here."""
    raw = raw.reset_index(drop=True)
    names = source["columns"]

    def column(name: str) -> pd.Series:
        return raw[names[name]] if name in names else pd.Series(np.nan, index=raw.index, dtype=object)

    table = pd.DataFrame(index=raw.index)
    if "title" in names:
        table[["brand", "model"]] = split_title(column("title"))
    if "brand" in names:
        table["brand"] = to_brand(column("brand"))
    elif "brand_by_file" in source:
        table["brand"] = raw["brand"]
    if "model" in names:
        table["model"] = to_model(column("model"), table["brand"])
    table["source"], table["country"], table["currency"] = source["id"], source["country"], source["currency"]
    table["price_year"] = source["price_year"]
    table["year"] = source["price_year"] - to_number(column("age")) if "age" in names else to_year(column("year"))
    table["kilometers"] = to_number(column("distance")) * (KM_PER_MILE if source.get("distance") == "miles" else 1)
    table["engine_cc"] = to_engine(column("engine"))
    table["fuel"] = to_word(column("fuel"), FUELS)
    table["transmission"] = to_word(column("transmission"), GEARBOXES)
    table["price_local"] = to_price(column("price")) * source.get("price_unit", 1)
    table["price_usd"] = table["price_local"] / rate(source["currency"], source["price_year"], rates)
    return table[COLUMNS]


def rate(currency: str, year: int, rates: dict[str, dict[str, float]]) -> float:
    """Local money for one dollar, on average in that year, or in the latest year that is known."""
    if currency == "USD":
        return 1.0
    known = rates[currency]
    return known[str(min(year, max(map(int, known))))]
