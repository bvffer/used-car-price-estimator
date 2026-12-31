"""Every model that was tested, and what each one predicted for cars it had never seen."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, exact, get_estimator, money, money_md, show_chart

estimator = get_estimator()
metrics = estimator.metrics
chosen = metrics["chosen"]
tests = estimator.test_predictions
number_tests = f"{len(tests):,}"

st.title("Which model is best?")
st.write(
    f"{len(metrics['comparison'])} models were compared on the training cars with "
    f"{metrics['cv']['folds']}-fold cross-validation, done {metrics['cv']['repeats']} times. "
    f"**{chosen}** had the lowest average error, so it is the one that prices cars in this app."
)

result = metrics["test"][chosen]
a, b, c = st.columns(3)
a.metric("Average error", exact(result["mae"]), help="How far the estimate is from the real price.")
b.metric("Typical error", f"{result['median_error_pct']:.1f}%", help="Half of the cars are closer than this.")
c.metric("Within 20% of the real price", f"{result['within_20_pct']:.0f}%")
st.caption(f"Measured once, at the end, on {number_tests} cars that were kept away from training.")

st.subheader("Average error of each model")
comparison = pd.DataFrame(metrics["comparison"])
comparison["Average error"] = comparison["cv_mae"]
# The baseline is about five times worse, so it would squeeze all the other bars together.
baseline = comparison[comparison["family"] == "Baseline"].iloc[0]
real_models = comparison[comparison["family"] != "Baseline"]
bars = alt.Chart(real_models).mark_bar(cornerRadiusEnd=4, height={"band": 0.7})
show_chart(bars.encode(
    y=alt.Y("model", sort="x", title=None, axis=alt.Axis(labelLimit=240)),
    x=alt.X("Average error", title="Average error (USD), shorter is better", axis=alt.Axis(format="$,.0f")),
    color=alt.condition(alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])),
    tooltip=[alt.Tooltip("model", title="Model"), alt.Tooltip("family", title="Type"),
             alt.Tooltip("Average error", format="$,.0f")],
))
st.caption(
    f"For comparison, always guessing the middle price is wrong by {money_md(baseline['cv_mae'])} on average."
)
test = pd.DataFrame(metrics["test"]).T
with st.expander("All the numbers"):
    st.dataframe(pd.DataFrame({
        "Model": comparison["model"],
        "Type": comparison["family"],
        "Average error": [exact(value) for value in comparison["cv_mae"]],
        "Typical error": comparison["cv_median_error_pct"].map("{:.1f}%".format),
        "Within 20%": comparison["cv_within_20_pct"].map("{:.0f}%".format),
        "R²": comparison["cv_r2"].round(3),
        "Test cars: average error": [exact(test.loc[name, "mae"]) for name in comparison["model"]],
        "Test cars: R²": [round(test.loc[name, "r2"], 3) for name in comparison["model"]],
        "Training time": comparison["seconds"].map("{:.1f} s".format),
    }), hide_index=True, width="stretch")
    st.caption("The choice was made with cross-validation only. The test columns are a final check.")

st.subheader("Look inside one model")
model_names = list(comparison["model"])
shown = st.selectbox("Model", model_names, index=model_names.index(chosen))
details = comparison.set_index("model").loc[shown]
a, b, c = st.columns(3)
a.metric("Average error", exact(details["cv_mae"]))
b.metric("On cars it trained on", exact(details["train_mae"]))
c.metric("Change between rounds", f"±{exact(details['cv_mae_std'])}")
if details["train_mae"] < 0.5 * details["cv_mae"]:
    st.write("It does much better on cars it already knows, so part of what it learned is memory, not a rule.")
elif details["cv_mae"] > 1.5 * comparison["cv_mae"].min():
    st.write("Its errors are high even on cars it already knows, so it is too simple for this data.")
elif details["train_mae"] < 0.8 * details["cv_mae"]:
    st.write("It does better on cars it already knows. Some of that is memory, which is normal, but most carries over.")
else:
    st.write("Its results on known and new cars are close, so it learned rules that carry over.")
if shown in {row["model"] for row in metrics["tuning"]}:
    trials = pd.DataFrame([row for row in metrics["tuning"] if row["model"] == shown])
    settings = ", ".join(f"{name} = {value}" for name, value in trials.iloc[0]["settings"].items())
    st.write(f"This model reached the final round. {len(trials)} settings were tried and the best was {settings}.")

names = tests["model"] + ", " + tests["year"].astype(str)
scatter = pd.DataFrame({
    "Car": names,
    "Real price": tests["actual"],
    "Predicted price": tests[shown],
})
limits = [400, 200_000]
ticks = [500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
scale = alt.Scale(type="log", domain=limits, nice=False, clamp=True)
axis = alt.Axis(values=ticks, format="$,.0f")
dots = alt.Chart(scatter).mark_circle(size=45, opacity=0.45, color=colors()["main"]).encode(
    x=alt.X("Real price", scale=scale, axis=axis), y=alt.Y("Predicted price", scale=scale, axis=axis),
    tooltip=["Car", alt.Tooltip("Real price", format="$,.0f"), alt.Tooltip("Predicted price", format="$,.0f")],
)
perfect = alt.Chart(pd.DataFrame({"x": limits, "y": limits})).mark_line(
    color=colors()["second"], strokeWidth=2
).encode(x=alt.X("x", scale=scale, title="Real price"), y=alt.Y("y", scale=scale, title="Predicted price"))
show_chart((dots + perfect).properties(height=420))
st.caption(f"{number_tests} test cars. Dots on the orange line are perfect predictions.")

st.subheader("Pick a car and see every prediction")
st.write("These cars were never used for training, so this is a fair test.")
order = names.sort_values().index
start = int((tests["actual"] - 6_500).abs().idxmin())
picked = st.selectbox(
    "Test car", list(order), index=list(order).index(start),
    format_func=lambda index: f"{names[index]} (real price {money(tests.loc[index, 'actual'])})",
)
car = tests.loc[picked]
predictions = pd.DataFrame({"model": model_names, "Prediction": [float(car[name]) for name in model_names]})
predictions["Error"] = predictions["Prediction"] / car["actual"] - 1
actual = pd.DataFrame({"Real price": [car["actual"]]})
points = alt.Chart(predictions).mark_point(size=130, filled=True, opacity=1).encode(
    y=alt.Y("model", sort=model_names, title=None, axis=alt.Axis(labelLimit=240, grid=True)),
    x=alt.X("Prediction", title="Price (USD)", scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")),
    color=alt.condition(alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])),
    tooltip=[alt.Tooltip("model", title="Model"), alt.Tooltip("Prediction", format="$,.0f"),
             alt.Tooltip("Error", format="+.0%")],
)
rule = alt.Chart(actual).mark_rule(color=colors()["second"], strokeWidth=2).encode(
    x="Real price", tooltip=alt.Tooltip("Real price", format="$,.0f")
)
show_chart(rule + points)
st.caption(f"The orange line is the real price. The blue dot is {chosen}, the model used in this app.")

st.subheader(f"What {chosen} looks at")
importance = pd.DataFrame(metrics["importance"])
importance["Extra error"] = importance["extra_error"]
show_chart(
    alt.Chart(importance).mark_bar(color=colors()["main"], cornerRadiusEnd=4, height={"band": 0.7}).encode(
        y=alt.Y("feature", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("Extra error", title="How much worse without it (USD)", axis=alt.Axis(format="$,.0f")),
        tooltip=[alt.Tooltip("feature", title="Information"), alt.Tooltip("Extra error", format="$,.0f")],
    )
)
st.caption("Each kind of information was mixed up between test cars, one at a time, to see how much the error grows.")

if metrics["feature_test"]:
    st.subheader("Did each group of features help?")
    steps = pd.DataFrame(metrics["feature_test"])
    steps["Average error"] = steps["cv_mae"]
    base = alt.Chart(steps).encode(
        y=alt.Y("features", sort=None, title=None, axis=alt.Axis(labelLimit=280)),
        x=alt.X("Average error", axis=alt.Axis(format="$,.0f"), title="Average error (USD)"),
        tooltip=[alt.Tooltip("features", title="Features"), alt.Tooltip("Average error", format="$,.0f")],
    )
    show_chart(
        base.mark_bar(color=colors()["main"], cornerRadiusEnd=4, height={"band": 0.7})
        + base.mark_text(align="left", dx=6, color=colors()["text"]).encode(
            text=alt.Text("Average error", format="$,.0f")
        )
    )
    st.caption(
        "Each row adds one group to the row above it. The last row was tried and left out of the final model."
    )

st.subheader("Would more data help?")
curve = pd.DataFrame(metrics["learning_curve"])
curve["Average error"] = curve["mae"]
show_chart(
    alt.Chart(curve).mark_line(color=colors()["main"], strokeWidth=2, point={"size": 60, "color": colors()["main"]})
    .encode(
        x=alt.X("cars", title="Cars used for training", axis=alt.Axis(format=",.0f")),
        y=alt.Y("Average error", title="Average error (USD)", axis=alt.Axis(format="$,.0f")),
        tooltip=[alt.Tooltip("cars", title="Cars", format=","), alt.Tooltip("Average error", format="$,.0f")],
    )
)

st.subheader("Where it works less well")
bands = pd.DataFrame(metrics["by_price"])
bands["Price of the car"] = [
    f"{money(low)} to {money(high)}" for low, high in zip(bands["from"], bands["to"], strict=True)
]
bands["Typical error"] = bands["median_error_pct"].map("{:.1f}%".format)
bands["Inside the price range"] = bands["coverage"].map("{:.0%}".format)
bands = bands.rename(columns={"cars": "Test cars"})
st.dataframe(
    bands[["Price of the car", "Test cars", "Typical error", "Inside the price range"]],
    hide_index=True, width="stretch",
)
