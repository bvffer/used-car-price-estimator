"""Every model that was tested, and what each one predicted for cars it had never seen."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, convert, currency_picker, get_estimator, money, show_chart

estimator = get_estimator()
metrics = estimator.metrics
chosen = metrics["chosen"]
tests = estimator.test_predictions
number_tests = f"{len(tests):,}"

st.title("Which model is best?")
st.write(
    f"{len(metrics['comparison'])} models were compared on the training cars with "
    f"{metrics['cv']['folds']}-fold cross-validation, repeated {metrics['cv']['repeats']} times. "
    f"**{chosen}** had the lowest average error, so it is the one that prices cars in this app."
)
currency = currency_picker()

result = metrics["test"][chosen]
a, b, c = st.columns(3)
a.metric("Average error", money(result["mae"], currency), help="How far the estimate is from the real price.")
b.metric("Typical error", f"{result['median_error_pct']:.1f}%", help="Half of the cars are closer than this.")
c.metric("Within 20% of the real price", f"{result['within_20_pct']:.0f}%")
st.caption(f"Measured once, at the end, on {number_tests} cars that were kept away from training.")

st.subheader("Average error of each model")
comparison = pd.DataFrame(metrics["comparison"])
comparison["Average error"] = comparison["cv_mae"].map(lambda value: convert(value, currency))
comparison["Used in the app"] = comparison["model"].eq(chosen).map({True: "Yes", False: "No"})
number = "$,.0f" if currency == "USD" else ".2f"
bars = alt.Chart(comparison).encode(y=alt.Y("model", sort="x", title=None, axis=alt.Axis(labelLimit=240)))
show_chart(
    bars.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X("Average error", title=f"Average error ({currency}), shorter is better", axis=alt.Axis(format=number)),
        color=alt.condition(
            alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])
        ),
        tooltip=[alt.Tooltip("model", title="Model"), alt.Tooltip("Average error", format=number), "Used in the app"],
    )
)
with st.expander("All the numbers"):
    test = pd.DataFrame(metrics["test"]).T
    table = pd.DataFrame({
        "Model": comparison["model"],
        "Average error in cross-validation": comparison["cv_mae"].map(lambda value: money(value, currency)),
        "Average error on test cars": [money(test.loc[name, "mae"], currency) for name in comparison["model"]],
        "Typical error": [f"{test.loc[name, 'median_error_pct']:.1f}%" for name in comparison["model"]],
        "Within 20%": [f"{test.loc[name, 'within_20_pct']:.0f}%" for name in comparison["model"]],
        "R²": [round(test.loc[name, "r2"], 3) for name in comparison["model"]],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("The choice was made with the cross-validation column only. The test columns are just a check.")

st.subheader("Pick a car and see every prediction")
st.write("These cars were never used for training, so this is a fair test.")
names = tests["model"] + ", " + tests["year"].astype(str)
order = names.sort_values().index
start = int((tests["actual"] - 6).abs().idxmin())
picked = st.selectbox(
    "Test car", list(order), index=list(order).index(start),
    format_func=lambda index: f"{names[index]} (sold for {money(tests.loc[index, 'actual'], currency)})",
)
car = tests.loc[picked]
model_names = [name for name in comparison["model"] if name in tests.columns]
predictions = pd.DataFrame({"model": model_names, "lakh": [float(car[name]) for name in model_names]})
predictions["Prediction"] = predictions["lakh"].map(lambda value: convert(value, currency))
predictions["Error"] = predictions["lakh"] / car["actual"] - 1
actual = pd.DataFrame({"Real price": [convert(car["actual"], currency)]})
points = alt.Chart(predictions).mark_point(size=130, filled=True, opacity=1).encode(
    y=alt.Y("model", sort=model_names, title=None, axis=alt.Axis(labelLimit=240, grid=True)),
    x=alt.X("Prediction", title=f"Price ({currency})", scale=alt.Scale(zero=False), axis=alt.Axis(format=number)),
    color=alt.condition(alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])),
    tooltip=[alt.Tooltip("model", title="Model"), alt.Tooltip("Prediction", format=number),
             alt.Tooltip("Error", format="+.0%")],
)
rule = alt.Chart(actual).mark_rule(color=colors()["second"], strokeWidth=2).encode(
    x="Real price", tooltip=alt.Tooltip("Real price", format=number)
)
show_chart(rule + points)
st.caption(f"The orange line is the real price. The blue dot is {chosen}, the model used in this app.")

st.subheader("Predicted and real prices")
shown = st.selectbox("Model", model_names, index=model_names.index(chosen))
scatter = pd.DataFrame({
    "Car": names,
    "Real price": tests["actual"].map(lambda value: convert(value, currency)),
    "Predicted price": tests[shown].map(lambda value: convert(value, currency)),
})
limits = [convert(0.4, currency), convert(200, currency)]
ticks = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000] if currency == "USD" else [
    0.5, 1, 2, 5, 10, 20, 50, 100, 200
]
scale = alt.Scale(type="log", domain=limits, nice=False)
axis = alt.Axis(values=ticks, format="$,.0f" if currency == "USD" else "~g")
dots = alt.Chart(scatter).mark_circle(size=45, opacity=0.45, color=colors()["main"]).encode(
    x=alt.X("Real price", scale=scale, axis=axis), y=alt.Y("Predicted price", scale=scale, axis=axis),
    tooltip=["Car", alt.Tooltip("Real price", format=number), alt.Tooltip("Predicted price", format=number)],
)
perfect = alt.Chart(pd.DataFrame({"x": limits, "y": limits})).mark_line(
    color=colors()["second"], strokeWidth=2
).encode(x=alt.X("x", scale=scale), y=alt.Y("y", scale=scale))
show_chart((dots + perfect).properties(height=420))
st.caption("Dots on the orange line are perfect predictions. Each step on the axes multiplies the price.")

st.subheader("Where it works less well")
bands = pd.DataFrame(metrics["by_price"])
bands["Price of the car"] = [
    f"{money(low, currency)} to {money(high, currency)}" for low, high in zip(bands["from"], bands["to"], strict=True)
]
bands["Typical error"] = bands["median_error_pct"].map("{:.1f}%".format)
bands["Inside the price range"] = bands["coverage"].map("{:.0%}".format)
bands = bands.rename(columns={"cars": "Test cars"})
st.dataframe(
    bands[["Price of the car", "Test cars", "Typical error", "Inside the price range"]],
    hide_index=True, width="stretch",
)
