"""Helpers used by every page."""

from typing import TYPE_CHECKING

import streamlit as st

from car_price.predict import Estimator

if TYPE_CHECKING:
    import altair as alt

LIGHT = {"main": "#257de0", "second": "#f47230", "muted": "#9a9a9a", "text": "#191919"}
DARK = {"main": "#338ced", "second": "#e76624", "muted": "#7d7d7d", "text": "#efefef"}


@st.cache_resource(show_spinner="Loading the model")
def get_estimator() -> Estimator:
    return Estimator()


def colors() -> dict[str, str]:
    return DARK if st.context.theme.type == "dark" else LIGHT


def money(dollars: float) -> str:
    """Show a price rounded to what the model can really tell."""
    return f"${round(dollars, -2 if dollars >= 1000 else -1):,.0f}"


def exact(dollars: float) -> str:
    """Not rounded to hundreds, for comparing models that are close to each other."""
    return f"${dollars:,.0f}"


def money_md(dollars: float) -> str:
    """The same for Markdown text, where two plain dollar signs would start a formula."""
    return money(dollars).replace("$", r"\$")


def show_chart(chart: alt.Chart) -> None:
    st.altair_chart(chart, width="stretch")
