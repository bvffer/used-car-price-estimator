"""The second dataset: one model for 13 countries, and what the extra data did for the Indian model."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.shared import colors, exact, get_estimator, show_chart

estimator = get_estimator()
data, result = estimator.market_data, estimator.market_models
sources = pd.DataFrame(data["sources"])

st.title(f"One model for {sources['country'].nunique()} countries")
st.write(
    f"{len(sources)} Kaggle datasets were cleaned and joined, with all prices in US dollars. "
    f"{sources['usable'].sum():,} cars passed every check. The largest sources are limited, so they cannot hide the "
    "smaller countries."
)


def show_results(result: dict) -> None:
    countries, comparison = pd.DataFrame(result["countries"]), pd.DataFrame(result["comparison"])
    chosen, test = result["chosen"], result["test"]
    st.write(
        f"{len(comparison)} models were compared. The best, **{chosen}**, learned from "
        f"{result['rows']['train']:,} cars."
    )
    a, b, c = st.columns(3)
    a.metric("Average error", exact(test["mae"]))
    b.metric("Typical error", f"{test['median_error_pct']:.1f}%")
    c.metric("Within 20% of the real price", f"{test['within_20_pct']:.0f}%")
    st.caption(f"Measured on {result['rows']['test']:,} cars that were kept away from training.")

    st.subheader("Average error of each model")
    show_chart(
        alt.Chart(comparison).mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
            y=alt.Y("model", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
            x=alt.X("mae", title="Average error, shorter is better", axis=alt.Axis(format="$,.0f")),
            color=alt.condition(alt.datum.model == chosen, alt.value(colors()["main"]), alt.value(colors()["muted"])),
            tooltip=[alt.Tooltip("model", title="Model"), alt.Tooltip("mae", title="Average error", format="$,.0f")],
        )
    )

    st.subheader("Where is it most exact?")
    show_chart(
        alt.Chart(countries).mark_bar(cornerRadiusEnd=4, height={"band": 0.7}, color=colors()["main"]).encode(
            y=alt.Y("country", sort="x", title=None),
            x=alt.X("median_error_pct", title="Typical error (%), shorter is better"),
            tooltip=[alt.Tooltip("country", title="Country"), alt.Tooltip("cars", title="Test cars", format=","),
                     alt.Tooltip("median_error_pct", title="Typical error (%)", format=".1f"),
                     alt.Tooltip("mae", title="Average error", format="$,.0f")],
        )
    )
    with st.expander("All the numbers"):
        st.dataframe(pd.DataFrame({
            "Country": countries["country"], "Test cars": countries["cars"],
            "Middle price": countries["middle_price"].map(exact), "Average error": countries["mae"].map(exact),
            "Typical error": countries["median_error_pct"].map("{:.1f}%".format),
        }), hide_index=True, width="stretch")

    st.subheader("Did the extra data help the Indian model?")
    india = pd.DataFrame(result["india"])
    st.dataframe(
        pd.DataFrame({"Trained on": india["data"], "Average error": india["mae"].map(exact)}),
        hide_index=True, width="stretch",
    )
    st.caption("Measured on the same Indian cars, with the same model, each time. Only the training data changes.")


if result:
    show_results(result)
else:
    st.info(
        f"The final model is still training, with {data['training_rows']:,} cars. Its results will appear here.",
        icon=":material/hourglass_top:",
    )
    if estimator.deep_learning:
        st.page_link("app_pages/about.py", label="See the results of a smaller test", icon=":material/menu_book:")

with st.expander(f"All {len(sources)} sources"):
    st.dataframe(pd.DataFrame({
        "Source": sources["id"], "Country": sources["country"], "Licence": sources["licence"],
        "Downloaded": sources["downloaded"], "Published": sources["kept"],
    }), hide_index=True, width="stretch")
st.write("Countries and years are not directly comparable, because taxes, supply and inflation differ.")
