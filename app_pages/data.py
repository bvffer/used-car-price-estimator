"""What 6,014 listings say about used car prices."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, convert, currency_picker, get_estimator, money, show_chart

insights = get_estimator().insights
rows, effects = insights["rows"], insights["like_for_like"]

st.title("What moves the price of a used car?")
st.write(
    f"The data has {rows['used']:,} cars with a price: {rows['models']} models from {rows['brands']} brands, "
    "in 11 Indian cities."
)
currency = currency_picker()
number = "$,.0f" if currency == "USD" else ".2f"


def price_table(name: str) -> pd.DataFrame:
    table = pd.DataFrame(insights[name])
    for column in ("low", "median", "high"):
        table[column] = table[column].map(lambda value: convert(value, currency))
    return table


tooltip = [
    alt.Tooltip("group", title="Group"),
    alt.Tooltip("median", title="Middle price", format=number),
    alt.Tooltip("low", title="A quarter cost less than", format=number),
    alt.Tooltip("high", title="A quarter cost more than", format=number),
    alt.Tooltip("cars", title="Cars", format=","),
]

st.subheader("The same car, with one thing different")
a, b, c, d = st.columns(4)
a.metric("One year older", f"{effects['one_year_older']:+.0f}%")
b.metric("10,000 km more", f"{effects['ten_thousand_km_more']:+.1f}%")
c.metric("Second owner", f"{effects['second_owner']:+.0f}%")
d.metric("Third owner", f"{effects['third_owner']:+.0f}%")
st.write(
    "Age matters much more than distance. These numbers compare each car with others of the same model, fuel "
    f"and gearbox ({effects['cars']:,} cars), so an expensive brand cannot hide the effect."
)

st.subheader("Newer cars cost more, but the gap between cars grows too")
by_year = price_table("by_year")
base = alt.Chart(by_year).encode(x=alt.X("group:Q", title="Year the car was made", axis=alt.Axis(format="d")))
area = base.mark_area(color=colors()["main"], opacity=0.2).encode(
    y=alt.Y("low", title=f"Price ({currency})", axis=alt.Axis(format=number)), y2="high"
)
line = base.mark_line(color=colors()["main"], strokeWidth=2, point={"size": 60, "color": colors()["main"]}).encode(
    y="median", tooltip=tooltip
)
show_chart(area + line)
st.caption("The line is the middle price. The shaded part holds the middle half of the cars.")

st.subheader("Which brands keep their value?")
kept = pd.DataFrame(insights["value_kept"])
kept["drop"] = kept["drop_per_year"] / 100
show_chart(
    alt.Chart(kept).mark_bar(color=colors()["main"], cornerRadiusEnd=4, height={"band": 0.7}).encode(
        y=alt.Y("brand", sort="x", title=None),
        x=alt.X("drop", title="Price lost per year of age", axis=alt.Axis(format=".0%")),
        tooltip=[alt.Tooltip("brand", title="Brand"), alt.Tooltip("drop", title="Lost per year", format=".1%"),
                 alt.Tooltip("cars", title="Cars", format=",")],
    )
)
best, worst = kept.iloc[0], kept.iloc[-1]
st.caption(
    f"{best['brand']} loses about {best['drop_per_year']:.0f}% a year and {worst['brand']} about "
    f"{worst['drop_per_year']:.0f}%. Brands with fewer than 60 cars are left out, and brands with few cars are less "
    "certain."
)

st.subheader("Prices by group")
groups = {
    "Brand": "by_brand", "Gearbox": "by_transmission", "Fuel": "by_fuel", "Owner": "by_owner", "City": "by_city",
}
group = st.segmented_control("Group by", list(groups), default="Brand", required=True)
table = price_table(groups[group])
base = alt.Chart(table).encode(y=alt.Y("group", sort=list(table["group"]), title=None))
ranges = base.mark_rule(color=colors()["main"], strokeWidth=6, opacity=0.3).encode(
    x=alt.X("low", title=f"Price ({currency})", axis=alt.Axis(format=number)), x2="high", tooltip=tooltip
)
dots = base.mark_point(color=colors()["main"], size=110, filled=True, opacity=1).encode(x="median", tooltip=tooltip)
show_chart(ranges + dots)
st.caption(
    "The dot is the middle price and the bar holds the middle half of the cars. These groups are not like for like: "
    "automatic cars, for example, are often luxury cars."
)
with st.expander("See the table"):
    st.dataframe(
        table.rename(columns={
            "group": group, "low": "Lower quarter", "median": "Middle price", "high": "Upper quarter", "cars": "Cars",
        }).round(2), hide_index=True, width="stretch",
    )

st.subheader("How the prices are spread")
bands = pd.DataFrame(insights["price_bands"])
show_chart(
    alt.Chart(bands).mark_bar(color=colors()["main"], cornerRadiusEnd=4).encode(
        x=alt.X("band", sort=None, title="Price in lakh rupees", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("cars", title="Cars"),
        tooltip=[alt.Tooltip("band", title="Lakh rupees"), alt.Tooltip("cars", title="Cars", format=",")],
    )
)
price = insights["price"]
st.write(
    f"Most cars are cheap and a few are very expensive. The middle price is {money(price['median'], currency)}, but "
    f"the average is {money(price['mean'], currency)} because of the expensive ones. For this reason the models learn "
    "the logarithm of the price, so a 10% mistake counts the same on a cheap car and on an expensive one."
)

with st.expander("How the data was cleaned"):
    missing = insights["missing"]
    st.markdown(
        f"- {rows['downloaded']:,} rows downloaded; {rows['without_price']:,} had no price and were left out.\n"
        "- Repeated rows were removed, and so were cars showing more than 500,000 km "
        "(one showed 6,500,000 km, a typing error).\n"
        f"- Fuel economy is missing for {missing['fuel_economy_kmpl']} cars, partly because gas cars use km per kg, "
        "which is a different unit.\n"
        f"- Missing power ({missing['power_bhp']} cars), seats ({missing['seats']}) and engine size "
        f"({missing['engine_cc']}) are handled inside each model."
    )
