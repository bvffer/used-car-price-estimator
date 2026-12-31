"""Turns the columns of any source into the same columns, units and words."""

import re
import unicodedata

import numpy as np
import pandas as pd

KM_PER_MILE = 1.609344
HP_PER_KW = 1.35962
COLUMNS = [
    "source", "country", "brand", "model", "version", "year", "kilometers", "fuel", "transmission", "engine_cc",
    "power_hp", "body", "drive", "condition", "damaged",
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
    "Automatic": r"auto|otomatik|cvt|tiptronic|dsg|steptronic|dct|variator|a/t|^yes$",
    "Manual": r"man|düz|duz|m/t|schalt|^no$",
}
BODIES = {
    "SUV": r"suv|jeep|off.?road|crossover|geländewagen",
    "Van": r"van|bus|minivan|mpv|transporter|microbus",
    "Pickup": r"pick.?up|supercrew|truck|\bcab\b",
    "Wagon": r"wagon|kombi|estate|universal|station",
    "Convertible": r"cabrio|convertible|roadster",
    "Coupe": r"coup",
    "Hatchback": r"hatch|kleinwagen|compact",
    "Sedan": r"sedan|limousine|saloon",
}
DRIVES = {
    "All wheels": r"4x4|4wd|awd|all.?wheel|four.?wheel|4matic|quattro",
    "Front": r"front|fwd",
    "Rear": r"rear|rwd",
}
# Only words with one clear meaning, for the text about the version.
VERSION_WORDS = {
    "fuel": {
        "Hybrid": r"\b(hybrid|hybride|phev|e-?tron tfsi|e-power)\b", "Electric": r"\b(electric|bev)\b",
        "CNG or LPG": r"\b(cng|lpg)\b",
        "Diesel": r"\b(diesel|dizel|tdi|cdi|tdci|dci|(blue)?hdi|crdi|cdti|jtdm?|multijet|m-?jet|d-?4d|ddis)\b",
        "Petrol": r"\b(tsi|tfsi|fsi|tce|vti|vvti|vvt-i|puretech|ecoboost|gdi|t-gdi|thp|mpi|benzin|petrol)\b",
    },
    "transmission": {
        "Automatic": r"\b(automati[ck]|automat|dsg|edc|cvt|(step|tip|s[ -]?)tronic|dct|eat[68]|prosmatec)\b",
        "Manual": r"\b(manual|schaltgetriebe|[56][ -]?speed manual)\b",
    },
    "body": {
        "Convertible": r"\b(cabrio|cabriolet|convertible|roadster)\b", "Coupe": r"\bcoupe\b",
        "Wagon": r"\b(avant|touring|turnier|kombi|estate|sportwagen|sports tourer|wagon)\b",
        "Pickup": r"\b(crew cab|supercrew|double cab|quad cab|pickup|pick up)\b",
        "Hatchback": r"\b(hatchback|sportback)\b", "Sedan": r"\bsedan\b",
    },
    "drive": {
        "All wheels": r"\b(4x4|4wd|awd|quattro|4matic|xdrive|4motion)\b", "Front": r"\bfwd\b", "Rear": r"\brwd\b",
    },
}
DAMAGED = {"No": r"^(nein|no|none.*|0(\.0)?)$", "Yes": r"^(ja|yes|at least.*|1(\.0)?)$"}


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


def to_power(values: pd.Series) -> pd.Series:
    """Horsepower from "103.6 bhp", 116 or "300.0HP 3.7L V6". Text must name the unit when it has other numbers."""
    if not pd.api.types.is_numeric_dtype(values):
        named = values.astype("string").str.extract(r"(\d+(?:\.\d+)?)\s*(?:hp|bhp|ps)", flags=re.IGNORECASE)[0]
        values = named.astype(float).fillna(pd.to_numeric(values, errors="coerce"))
    return values.astype(float)


def to_condition(values: pd.Series) -> pd.Series:
    """Words stay words. Auction grades are 1 to 5, and some are written as 10 to 50."""
    grades = pd.to_numeric(values, errors="coerce")
    grades = grades.where(grades <= 5, grades / 10).round()
    words = values.map({raw: plain(raw) or None for raw in values.dropna().unique()}).astype(object)
    return words.where(grades.isna(), "grade " + grades.astype("Int64").astype("string")).astype(object)


def from_version(texts: pd.Series) -> pd.DataFrame:
    """Facts that sellers write in the text, such as "1.6 TDI 110 PS DSG 4x4"."""
    text = texts.fillna("").str.lower()
    litres = text.str.extract(r"(?<![\d.,])([0-8][.,]\d)(?![\d.,])")[0].str.replace(",", ".").astype(float)
    power = text.str.extract(r"(?<!\d)(\d{2,3}) ?(?:ps|hp|bhp)\b")[0].astype(float)
    return pd.DataFrame({
        "engine_cc": (litres * 1000).where(litres.between(0.6, 8.5)), "power_hp": power.where(power.between(20, 1500)),
        **{name: to_word(text, rules) for name, rules in VERSION_WORDS.items()},
    })


def clean_versions(texts: pd.Series, brands: pd.Series) -> pd.Series:
    """What the seller wrote about the version, in small letters: "a4 avant 2 0 tdi s line".

    Years and long numbers are removed, so the text cannot contain the price.
    """
    cleaned = []
    for brand, text in zip(brands, texts, strict=True):
        words = [word for word in plain(text).split() if not re.fullmatch(r"(19|20)\d\d|\d{4,}", word)]
        cleaned.append(" ".join(dict.fromkeys(words)).removeprefix(f"{plain(brand)} ")[:120].strip() or None)
    return pd.Series(cleaned, index=texts.index, dtype=object)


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
    """ "Honda Vezel 2019 Hybrid" becomes brand Honda and model "vezel"."""
    rows = {}
    for title in values.dropna().unique():
        text = plain(title)
        found = BRAND_START.match(text)
        brand = KNOWN_BRANDS[found[1]] if found else None
        rest = re.sub(r"\b(19|20)\d{2}\b.*", "", text[found.end():] if found else "").strip()
        rows[title] = (brand, family(brand, rest) if rest else None)
    pairs = [rows.get(title, (None, None)) for title in values]
    return pd.DataFrame(pairs, columns=["brand", "model"], index=values.index)


def family(brand: str, model: str) -> str:
    """One name for a model range. The exact version stays in the version text.

    BMW "320i", "3er", "3 serisi" and "3" are the 3 series, and Mercedes-Benz "c200" and "c klasse" the c class.
    """
    if brand == "BMW":
        found = re.match(
            r"(?:seria |serie )?(\d)(?:er|\d\d ?[a-z]*)?(?: (?:series|serisi|serie|seria|er))?(?= |$)", model)
        return f"{found[1]} series" if found else model
    if brand == "Mercedes-Benz":
        found = re.match(r"(?:klasa |classe )?(cla|clk|cls|cl|gla|glb|glc|gle|glk|gls|gl|ml|slk|slc|sl|[abcegrsvx])"
                         r"(?: ?(?:class|klasse|klasa|classe|serisi|series|\d{2,3} ?[a-z]*))?(?= |$)", model)
        return f"{found[1]} class" if found else model
    return model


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
        if brand == "Mercedes-Benz":
            text = text.removeprefix("benz ")
        names[brand, model] = family(brand, text) if text else None
    return pd.Series([names.get(pair) for pair in zip(brands, models, strict=True)], index=models.index, dtype=object)


def shorten_models(cars: pd.DataFrame, least_sources: int = 3) -> pd.Series:
    """Some sources write "corolla gli 1.6" and others "corolla".

    A name used by several sources is a real model name. Longer names that start with it become that name.
    Other names keep their first two words.
    """
    sources = cars.groupby(["brand", "model"])["source"].nunique()
    known = set(sources[sources >= least_sources].index)
    names = {}
    for brand, model in cars[["brand", "model"]].drop_duplicates().itertuples(index=False):
        words = model.split()
        starts = (" ".join(words[:count]) for count in range(len(words), 0, -1))
        names[brand, model] = next((start for start in starts if (brand, start) in known), " ".join(words[:2]))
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
    power = to_power(column("power")) * (HP_PER_KW if source.get("power_unit") == "kW" else 1)
    table["power_hp"] = power.round().where(power.between(20, 1500))
    table["body"] = to_word(column("body"), BODIES)
    table["drive"] = to_word(column("drive"), DRIVES)
    table["condition"] = to_condition(column("condition"))
    table["damaged"] = to_word(column("damaged"), DAMAGED)
    texts = [column("title" if "title" in names else "model"), *(raw[name] for name in source.get("version", []))]
    # Only joined here. ingest.py cleans the text of the cars that are kept, because this is slow for millions.
    table["version"] = texts[0].fillna("").astype(str)
    for text in texts[1:]:
        table["version"] += " " + text.fillna("").astype(str)
    table["price_local"] = to_price(column("price")) * source.get("price_unit", 1)
    table["price_usd"] = table["price_local"] / rate(source["currency"], source["price_year"], rates)
    return table[COLUMNS]


def rate(currency: str, year: int, rates: dict[str, dict[str, float]]) -> float:
    """Local money for one dollar, on average in that year, or in the latest year that is known."""
    if currency == "USD":
        return 1.0
    known = rates[currency]
    return known[str(min(year, max(map(int, known))))]
