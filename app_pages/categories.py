"""The second task: Budget, Mid-range, Premium or Luxury."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, exact, get_estimator, show_chart

estimator = get_estimator()
result, tests = estimator.classes, estimator.test_categories
names, chosen = result["categories"], result["chosen"]
comparison = pd.DataFrame(result["comparison"])
best = comparison.iloc[0]
low, middle, high = (exact(edge).replace("$", r"\$") for edge in result["edges"])

st.title("Budget, Mid-range, Premium or Luxury?")
best_name = chosen.lower() if chosen.startswith("Category") else chosen
st.write(
    "The same cars, with a simpler question: which of four price groups does a car belong to? "
    f"{len(comparison)} methods were compared. The best one is **{best_name}**."
)
a, b, c = st.columns(3)
a.metric("Right category", f"{best['test_accuracy']:.0%}")
b.metric("Right or next to it", f"{best['test_one_off']:.1%}")
c.metric("F1 score", f"{best['test_f1']:.2f}", help="Balances wrong alarms and missed cars. 1 is perfect.")
st.caption(
    f"Measured once on {len(tests):,} cars that were kept away from training. "
    "Guessing would be right about 25% of the time."
)
st.markdown(
    f"- **Budget:** up to {low}\n- **Mid-range:** {low} to {middle}\n- **Premium:** {middle} to {high}\n"
    f"- **Luxury:** above {high}\n\nThe limits split the training cars into four equal groups."
)

st.subheader("Which method is best?")
real = comparison[comparison["family"] != "Baseline"]
show_chart(
    alt.Chart(real).mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
        y=alt.Y("model", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("cv_accuracy", title="Cars in the right category, longer is better", axis=alt.Axis(format=".0%")),
        color=alt.condition(alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])),
        tooltip=[alt.Tooltip("model", title="Method"), alt.Tooltip("family", title="Type"),
                 alt.Tooltip("cv_accuracy", title="Right category", format=".1%"),
                 alt.Tooltip("cv_f1", title="F1", format=".3f")],
    )
)
with st.expander("All the numbers"):
    st.dataframe(pd.DataFrame({
        "Method": comparison["model"], "Type": comparison["family"],
        "Right category": comparison["cv_accuracy"].map("{:.1%}".format),
        "Right or next to it": comparison["cv_one_off"].map("{:.1%}".format),
        "F1": comparison["cv_f1"].round(3),
        "Test cars: right category": comparison["test_accuracy"].map("{:.1%}".format),
    }), hide_index=True, width="stretch")
    st.caption("The choice was made with cross-validation only. The test column is a final check.")

st.subheader("Where are the mistakes?")
shown = st.selectbox("Method", list(comparison["model"]))
table = pd.crosstab(tests["actual"], tests[shown]).reindex(index=range(4), columns=range(4), fill_value=0)
cells = table.rename_axis(index="actual").reset_index().melt("actual", var_name="predicted", value_name="cars")
cells["predicted"] = cells["predicted"].astype(int)
cells["share"] = cells["cars"] / cells.groupby("actual")["cars"].transform("sum")
cells["Real category"] = cells["actual"].map(dict(enumerate(names)))
cells["Predicted category"] = cells["predicted"].map(dict(enumerate(names)))
dark = st.context.theme.type == "dark"
ramp = ["#191919", "#338ced"] if dark else ["#f3f8fe", "#1757ac"]
base = alt.Chart(cells).encode(
    x=alt.X("Predicted category", sort=names, axis=alt.Axis(labelAngle=0)), y=alt.Y("Real category", sort=names),
    tooltip=["Real category", "Predicted category", alt.Tooltip("cars", title="Cars"),
             alt.Tooltip("share", title="Share of the real category", format=".0%")],
)
squares = base.mark_rect(stroke=ramp[0], strokeWidth=2).encode(
    color=alt.Color("share", scale=alt.Scale(domain=[0, 1], range=ramp), legend=None)
)
numbers = base.mark_text(fontSize=16).encode(
    text="cars", color=alt.condition(alt.datum.share > 0.45, alt.value("#ffffff"), alt.value(colors()["text"]))
)
show_chart((squares + numbers).properties(height=340))
st.caption("Each row is a real category. Cars on the diagonal are right. Mistakes are mostly one step away.")

st.subheader(f"Each category with {best_name}")
by_category = pd.DataFrame(result["by_category"])
st.dataframe(pd.DataFrame({
    "Category": by_category["category"],
    "When it says so, it is right": by_category["precision"].map("{:.0%}".format),
    "Cars it finds": by_category["recall"].map("{:.0%}".format),
    "F1": by_category["f1"].round(2), "Test cars": by_category["cars"],
}), hide_index=True, width="stretch")
st.write(
    "The two middle groups are harder, because their price limits are close together. A car priced just above a limit "
    "looks almost the same as one just below it."
)
