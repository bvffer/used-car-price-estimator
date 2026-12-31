"""Used car price estimator. Run with: streamlit run streamlit_app.py"""

import streamlit as st

st.set_page_config(page_title="Used car price estimator", page_icon=":material/directions_car:")

pages = [
    st.Page("app_pages/estimate.py", title="Price a car", icon=":material/sell:", default=True),
    st.Page("app_pages/models.py", title="Compare the models", icon=":material/leaderboard:"),
    st.Page("app_pages/categories.py", title="Price categories", icon=":material/category:"),
    st.Page("app_pages/data.py", title="What moves the price", icon=":material/bar_chart:"),
    st.Page("app_pages/market.py", title="13 countries", icon=":material/public:"),
    st.Page("app_pages/about.py", title="How it was made", icon=":material/menu_book:"),
]
st.navigation(pages, position="top").run()
