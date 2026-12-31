"""Price one car, check an asking price and see how age and distance change it."""

from dataclasses import replace

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, convert, currency_picker, get_estimator, money, show_chart
from car_price.config import DATA_YEAR, MAX_KILOMETERS, USD_PER_LAKH
from car_price.predict import Car, spec

estimator = get_estimator()
catalog = estimator.catalog
coverage = estimator.metrics["range"]["test_coverage"]

st.title("What is this used car worth?")
st.write(
    f"Get a price range, not just one number, for cars sold in India up to {DATA_YEAR}. "
    "It learned from 6,014 real listings."
)
currency = currency_picker()

left, right = st.columns(2)
brands = sorted(catalog["brand"].unique())
brand = left.selectbox("Brand", brands, index=brands.index("Hyundai"))
brand_rows = catalog[catalog["brand"] == brand]
by_count = brand_rows.groupby("model")["cars_seen"].sum().sort_values(ascending=False)
model = right.selectbox(
    "Model", list(by_count.index), format_func=lambda name: name.removeprefix(f"{brand} "),
    help="Most common models first.",
)
versions = brand_rows[brand_rows["model"] == model].sort_values("cars_seen", ascending=False)
row = left.selectbox(
    "Fuel and gearbox", list(versions.index),
    format_func=lambda index: f"{versions.loc[index, 'fuel']}, {versions.loc[index, 'transmission'].lower()}",
)
version = versions.loc[row]
first_year, last_year = int(version["first_year"]), int(version["last_year"])
year = right.number_input(
    "Year", min_value=1998, max_value=DATA_YEAR, value=(first_year + last_year + 1) // 2, key=f"year_{row}",
    help=f"The model saw this version from {first_year} to {last_year}.",
)
kilometers = left.number_input(
    "Kilometers driven", min_value=500, max_value=MAX_KILOMETERS, value=50_000, step=5_000
)
owner = right.selectbox("Owner", ["First", "Second", "Third", "Fourth & Above"])
cities = sorted(row["group"] for row in estimator.insights["by_city"])
city = left.selectbox("City", cities, index=cities.index("Mumbai"))
asking = right.number_input(
    f"Asking price ({currency}), optional", min_value=0.0, value=None,
    step=500.0 if currency == "USD" else 0.5, placeholder="Check if a price is fair",
)

with st.expander("Engine details (already filled in)"):
    st.caption("These are the usual numbers for this version. Change them only if yours is different.")
    a, b = st.columns(2)
    engine = a.number_input("Engine (cc)", 50.0, 7000.0, spec(version["engine_cc"]), 50.0, key=f"cc_{row}")
    power = b.number_input("Power (bhp)", 20.0, 700.0, spec(version["power_bhp"]), 5.0, key=f"bhp_{row}")
    seats = a.number_input("Seats", 2.0, 10.0, spec(version["seats"]), 1.0, format="%.0f", key=f"seats_{row}")
    economy = b.number_input(
        "Fuel economy (km per litre)", 4.0, 40.0, spec(version["fuel_economy_kmpl"]), 0.5, key=f"kmpl_{row}"
    )

car = Car(
    brand=brand, model=model, fuel=version["fuel"], transmission=version["transmission"], year=int(year),
    kilometers=float(kilometers), owner=owner, city=city, engine_cc=engine, power_bhp=power, seats=seats,
    fuel_economy_kmpl=economy,
)
estimate = estimator.estimate(car)[0]

with st.container(border=True):
    st.metric("Estimated price", money(estimate.price, currency))
    st.write(f"Usual range: **{money(estimate.low, currency)} to {money(estimate.high, currency)}**")
    st.caption(
        f"In a test on cars the model had never seen, {coverage:.0%} really sold inside this kind of range."
    )
    if asking:
        asking_lakh = asking / USD_PER_LAKH if currency == "USD" else asking
        gap = abs(asking_lakh / estimate.price - 1)
        verdict = estimate.judge(asking_lakh)
        if verdict == "inside":
            st.success("The asking price is inside the usual range.", icon=":material/check:")
        elif verdict == "above":
            st.warning(
                f"The asking price is {gap:.0%} above the estimate and outside the usual range. "
                "Ask what makes this car special.", icon=":material/arrow_upward:",
            )
        else:
            st.warning(
                f"The asking price is {gap:.0%} below the estimate and outside the usual range. "
                "Check for damage or missing papers.", icon=":material/arrow_downward:",
            )

for note in estimator.warnings(car):
    st.warning(note, icon=":material/info:")

st.subheader("How the price changes")
what = st.segmented_control(
    "Change one thing and keep the rest the same", ["Year", "Kilometers", "Owner", "City"], default="Year",
    required=True,
)
if what == "Year":
    values = list(range(min(first_year, car.year), max(last_year, car.year) + 1))
    others = [replace(car, year=value) for value in values]
elif what == "Kilometers":
    values = sorted({*range(10_000, 160_000, 10_000), int(car.kilometers)})
    others = [replace(car, kilometers=float(value)) for value in values]
elif what == "Owner":
    values = ["First", "Second", "Third"]
    others = [replace(car, owner=value) for value in values]
else:
    values = cities
    others = [replace(car, city=value) for value in values]

curve = pd.DataFrame({
    what: values,
    "Price": [convert(item.price, currency) for item in estimator.estimate(*others)],
})
number = "$,.0f" if currency == "USD" else ".2f"
tooltip = [alt.Tooltip(what), alt.Tooltip("Price", format=number, title=f"Price ({currency})")]
price_axis = alt.Axis(format=number, title=f"Price ({currency})")
if what in ("Year", "Kilometers"):
    axis = alt.Axis(format="d" if what == "Year" else ",", title=what, tickMinStep=1)
    base = alt.Chart(curve).encode(
        x=alt.X(what, type="quantitative", scale=alt.Scale(zero=False), axis=axis),
        y=alt.Y("Price", axis=price_axis, scale=alt.Scale(zero=True)),
        tooltip=tooltip,
    )
    line = base.mark_line(color=colors()["main"], strokeWidth=2, point={"size": 60, "color": colors()["main"]})
    here = car.year if what == "Year" else car.kilometers
    mine = base.transform_filter(alt.datum[what] == here).mark_point(
        color=colors()["second"], size=180, filled=True
    )
    show_chart(line + mine)
    st.caption("The orange dot is your car.")
else:
    show_chart(
        alt.Chart(curve).mark_bar(color=colors()["main"], cornerRadiusEnd=4, height={"band": 0.7}).encode(
            y=alt.Y(what, sort="-x", title=None), x=alt.X("Price", axis=price_axis), tooltip=tooltip,
        )
    )

st.caption(
    "This is an estimate from old listings, not an offer. It does not know about accidents, service history or "
    f"extras, and prices have changed since {DATA_YEAR}."
)
