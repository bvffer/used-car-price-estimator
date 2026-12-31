"""Used car price estimator. Run with: python run.py app"""

import streamlit as st

st.set_page_config(page_title="Used car price estimator", page_icon=":material/directions_car:")

pages = [
    st.Page("estimate.py", title="Price a car", icon=":material/sell:", default=True),
    st.Page("models.py", title="Compare the models", icon=":material/leaderboard:"),
    st.Page("categories.py", title="Price categories", icon=":material/category:"),
    st.Page("data.py", title="What moves the price", icon=":material/bar_chart:"),
    st.Page("market.py", title="13 countries", icon=":material/public:"),
    st.Page("about.py", title="How it was made", icon=":material/menu_book:"),
]
st.navigation(pages, position="top").run()
