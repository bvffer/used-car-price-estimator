"""Helpers used by every page."""

import altair as alt
import streamlit as st

from car_price.config import USD_PER_LAKH
from car_price.predict import Estimator

LIGHT = {"main": "#257de0", "second": "#f47230", "muted": "#9a9a9a"}
DARK = {"main": "#338ced", "second": "#e76624", "muted": "#7d7d7d"}


@st.cache_resource(show_spinner="Loading the model")
def get_estimator() -> Estimator:
    return Estimator()


def colors() -> dict[str, str]:
    return DARK if st.context.theme.type == "dark" else LIGHT


def currency_picker() -> str:
    """Keep the chosen currency when the user moves between pages."""
    st.session_state.setdefault("saved_currency", "USD")
    options = ["USD", "Lakh rupees"]
    choice = st.segmented_control(
        "Currency", options, default=st.session_state.saved_currency, required=True,
        help=f"1 lakh is 100,000 Indian rupees. Fixed rate: 1 lakh = ${USD_PER_LAKH:,.2f}.",
    )
    st.session_state.saved_currency = choice
    return choice


def convert(lakh: float, currency: str) -> float:
    return lakh * USD_PER_LAKH if currency == "USD" else lakh


def money(lakh: float, currency: str) -> str:
    """Show a price rounded to what the model can really tell."""
    if currency != "USD":
        return f"₹{lakh:.2f} lakh"
    dollars = lakh * USD_PER_LAKH
    return f"${round(dollars, -2 if dollars >= 1000 else -1):,.0f}"


def show_chart(chart: alt.Chart) -> None:
    st.altair_chart(chart, width="stretch")
