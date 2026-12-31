"""Price one car, check an asking price and see how age and distance change it."""

from dataclasses import replace

import pandas as pd
import streamlit as st

from app_pages.shared import colors, get_estimator, money, money_md, show_chart
from car_price.config import DATA_YEAR, MAX_KILOMETERS
from car_price.predict import Car, spec

estimator = get_estimator()
catalog = estimator.catalog
coverage = estimator.metrics["range"]["test_coverage"]

st.title("What is this used car worth?")
st.write(
    f"Get a price range, not just one number, for cars listed in India up to {DATA_YEAR}. "
    f"It learned from {estimator.insights['rows']['used']:,} real listings."
)

left, right = st.columns(2)
brands = sorted(catalog["brand"].unique())
brand = left.selectbox("Brand", brands, index=brands.index("Hyundai"))
brand_rows = catalog[catalog["brand"] == brand]
by_count = brand_rows.groupby("model")["cars_seen"].sum().sort_values(ascending=False)
model = right.selectbox(
    "Model", list(by_count.index), format_func=lambda name: name.removeprefix(f"{brand} "),
    help="Most common models first.",
)
model_rows = brand_rows[brand_rows["model"] == model]
gearboxes = model_rows.groupby(["fuel", "transmission"])["cars_seen"].sum().sort_values(ascending=False)
fuel, transmission = left.selectbox(
    "Fuel and gearbox", list(gearboxes.index), format_func=lambda pair: f"{pair[0]}, {pair[1].lower()}"
)
versions = model_rows[(model_rows["fuel"] == fuel) & (model_rows["transmission"] == transmission)]
versions = versions.sort_values(["cars_seen", "trim"], ascending=[False, True])
row = right.selectbox(
    "Version", list(versions.index), format_func=lambda index: versions.loc[index, "trim"] or "Standard",
    help="The version changes the equipment, so it changes the price. Most common first.",
)
version = versions.loc[row]
first_year, last_year = int(versions["first_year"].min()), int(versions["last_year"].max())
year = left.number_input(
    "Year", min_value=1998, max_value=DATA_YEAR, value=int(version["first_year"] + version["last_year"] + 1) // 2,
    key=f"year_{row}", help=f"The model saw this car from {first_year} to {last_year}.",
)
kilometers = right.number_input(
    "Kilometers driven", min_value=500, max_value=MAX_KILOMETERS, value=50_000, step=5_000
)
owner = left.selectbox("Owner", ["First", "Second", "Third", "Fourth & Above"])
cities = sorted(row["group"] for row in estimator.insights["by_city"])
city = right.selectbox("City", cities, index=cities.index("Mumbai"))
asking = st.number_input(
    "Asking price (USD), optional", min_value=0.0, value=None,
    step=500.0, placeholder="Check if a price is fair",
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
    brand=brand, model=model, trim=version["trim"], fuel=fuel, transmission=transmission, year=int(year),
    kilometers=float(kilometers), owner=owner, city=city, engine_cc=engine, power_bhp=power, seats=seats,
    fuel_economy_kmpl=economy,
)
estimate = estimator.estimate(car)[0]

with st.container(border=True):
    price_column, category_column = st.columns(2)
    price_column.metric("Estimated price", money(estimate.price))
    category_column.metric("Category", estimator.category(estimate), help="See the page Price categories.")
    st.write(f"Usual range: **{money_md(estimate.low)} to {money_md(estimate.high)}**")
    st.caption(
        f"In a test on cars the model had never seen, {coverage:.0%} had a real price inside this kind of range."
    )
    if asking:
        gap = abs(asking / estimate.price - 1)
        verdict = estimate.judge(asking)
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
    "Price": [item.price for item in estimator.estimate(*others)],
})

# Altair is slow to load, so the price above is shown first and the chart follows.
import altair as alt  # noqa: E402

tooltip = [alt.Tooltip(what), alt.Tooltip("Price", format="$,.0f", title="Price (USD)")]
price_axis = alt.Axis(format="$,.0f", title="Price (USD)")
if what in ("Year", "Kilometers"):
    axis = alt.Axis(format="d" if what == "Year" else ",.0f", title=what, tickMinStep=1)
    base = alt.Chart(curve).encode(
        x=alt.X(what, type="quantitative", scale=alt.Scale(zero=False), axis=axis),
        y=alt.Y("Price", axis=price_axis, scale=alt.Scale(zero=True)),
        tooltip=tooltip,
    )
    line = base.mark_line(color=colors()["main"], strokeWidth=2, point={"size": 60, "color": colors()["main"]})
    here = car.year if what == "Year" else car.kilometers
    mine = base.transform_filter(alt.datum[what] == here).mark_point(
        color=colors()["second"], size=180, filled=True, opacity=1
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
