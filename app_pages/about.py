"""Documentation of the whole project, written with the numbers from the last training."""

import pandas as pd
import streamlit as st

from app_pages.shared import exact, get_estimator
from car_price.config import HUB_PAGE, MAX_KILOMETERS, RANGE_COVERAGE, USD_PER_LAKH, WORST_ALLOWED_ERROR

REPO = "https://github.com/bvffer/used-car-price-estimator"
CODE = f"{REPO}/blob/main"
DATASET = "https://www.kaggle.com/datasets/sukhmanibedi/cars4u"

estimator = get_estimator()
metrics, insights = estimator.metrics, estimator.insights
rows, missing = insights["rows"], insights["missing"]
comparison = pd.DataFrame(metrics["comparison"])
chosen = metrics["chosen"]
result = metrics["test"][chosen]
data, market = estimator.market_data, estimator.market_models
sources = data["sources"]
countries = len({row["country"] for row in sources})


def usd(value: float) -> str:
    return exact(value).replace("$", r"\$")


st.title("How it was made")
st.write(
    "This project is a full machine learning cycle, from raw files to this website. It has two parts: a large one with "
    f"{countries} countries, and a smaller one for India, which prices the cars in this app. Every number on this page "
    f"comes from the last training. The [models and data](https://huggingface.co/{HUB_PAGE}) are on Hugging Face, and "
    f"the [code]({REPO}) is on GitHub."
)

st.header(f"Part 1: {countries} countries")
a, b, c = st.columns(3)
a.metric("Rows downloaded", f"{sum(row['downloaded'] for row in sources):,}")
b.metric("Cars that passed every check", f"{sum(row['usable'] for row in sources):,}")
c.metric("Cars chosen for the model", f"{data['training_rows']:,}")

st.subheader("Collecting")
st.write(
    f"{len(sources)} datasets come from Kaggle. Each one has different column names, units, languages and currencies. "
    "One settings file says how to read each of them, so a new dataset needs an entry and no new code. "
    f"{len(data['skipped'])} other datasets were checked and left out, for example because they were copies or had no "
    "prices."
)

st.subheader("Cleaning")
st.dataframe(pd.DataFrame([
    ("Different units", "Miles become km, liters become cc, and kW becomes horsepower."),
    ("Different money", "All prices become US dollars, with the World Bank rate of the year they were collected."),
    ("Different words", "\"Dizel\" is \"Diesel\", and \"3er\", \"3 serisi\" and \"320i\" are the BMW 3 series."),
    ("Empty columns", "\"1.6 TDI 110 PS DSG\" also gives the engine, fuel, power and gearbox."),
    ("Weak records", "Rows with no price, year, distance or known brand are removed, and so are new cars."),
    ("Wrong years", "More than 80,000 km for each year of age is not believable, so the car is removed."),
    ("Prices that are not real", "One source repeats the same few low prices, so its prices below $2,000 are removed."),
    ("Copies", "The same car counts once, also when it is in two datasets."),
], columns=["Problem", "What was done"]), hide_index=True, width="stretch")

st.subheader("Choosing the records")
st.write(
    "More cars made the model better, but the largest sources would hide the smaller countries. So each source gives "
    f"a limited number of random cars: {data['training_rows']:,} in total."
)

st.subheader("Models")
if market:
    cars = market["rows"]
    st.write(
        f"{len(market['comparison'])} models were compared with cross-validation on {cars['compared']:,} cars. "
        f"**{market['chosen']}** won and then learned from {cars['train']:,} cars. {cars['test']:,} other cars were "
        "locked away and used once, at the end. Listings of the same car always stay together, so no car is on "
        "both sides."
    )
    fewer, more = market["test_fewer_cars"], market["test"]
    st.dataframe(pd.DataFrame([
        (f"{size:,} cars", exact(row["mae"]), f"{row['median_error_pct']:.1f}%", f"{row['within_20_pct']:.0f}%")
        for size, row in ((cars["compared"], fewer), (cars["train"], more))
    ], columns=["Learned from", "Average error", "Typical error", "Within 20%"]), hide_index=True, width="stretch")
else:
    st.info("The final model is still training. Its results will appear here.", icon=":material/hourglass_top:")
st.page_link("app_pages/market.py", label="See the results for each country", icon=":material/public:")

if deep := estimator.deep_learning:
    locked = deep["tests"][-1]
    st.subheader("Deep learning")
    st.write(
        "RealMLP, a neural network for tables, was tested on a personal computer with a graphics card "
        f"({deep['machine']['Graphics card']}). It learned from the same {locked['learned_from']:,} cars as LightGBM, "
        f"and both were checked on the same {locked['tested_on']:,} locked cars."
    )
    st.dataframe(pd.DataFrame([
        (name, exact(row["mae"]), f"{row['median_error_pct']:.1f}%", f"{row['within_20_pct']:.0f}%")
        for name, row in locked["models"].items()
    ], columns=["Model", "Average error", "Typical error", "Within 20%"]), hide_index=True, width="stretch")
    st.markdown(f"[Full deep learning report](https://huggingface.co/{HUB_PAGE}/blob/main/deep-learning.md)")

st.header("Part 2: India")
st.write(
    "This is the model that prices a car. It is small enough to run on a website, and its file has details "
    "that most other sources do not have, such as the city and the number of owners."
)

st.subheader("1. The question")
st.write(
    "A buyer wants to know if a price is fair. A seller wants to know what to ask. One number is not enough for that, "
    "because two similar cars rarely have the same price. So the goal was a price **range**, plus a clear warning when "
    "the model knows little about a car."
)

st.subheader("2. The data")
st.markdown(
    f"[Cars4U on Kaggle]({DATASET}): {rows['downloaded']:,} used cars listed in India, up to 2019. Each row has the "
    "car's name, city, year, distance, fuel, gearbox, owner, fuel economy, engine, power, seats and price."
)

st.subheader("3. Cleaning")
st.dataframe(pd.DataFrame([
    ("Rows without a price", f"{rows['without_price']:,} left out. A model cannot learn from them."),
    ("Repeated rows", "Removed, also when only the capital letters differ."),
    ("Impossible distances", f"Above {MAX_KILOMETERS:,} km removed. One car showed 6,500,000 km."),
    ("Numbers written as text", "\"1582 CC\" becomes 1582, and \"126.2 bhp\" becomes 126.2."),
    ("Mixed units", "Gas cars use km per kg, not km per litre, so that value counts as missing."),
    ("Zeros", "0 seats or 0 km per litre is not real, so it counts as missing."),
    ("Car names", "Split into brand, model and version. \"Dzire\" and \"Swift Dzire\" become one car."),
    ("Currency", f"Lakh rupees become US dollars at a fixed rate: 1 lakh = ${USD_PER_LAKH:,.2f}."),
], columns=["Problem", "What was done"]), hide_index=True, width="stretch")
st.write(
    f"This left **{rows['used']:,} cars**: {rows['models']} models from {rows['brands']} brands. Some values are still "
    f"missing, such as power for {missing['power_bhp']} cars. They are filled later, inside the training. "
    "Expensive cars were kept, because they are real."
)

st.subheader("4. A fair test")
st.write(
    f"Before any model was tried, {metrics['rows']['test']:,} cars (20%) were locked away. They were used once, at "
    f"the end. Every decision below used only the other {metrics['rows']['train']:,} cars, with "
    f"cross-validation: the cars "
    f"are split in {metrics['cv']['folds']} parts, the model learns from "
    f"{metrics['cv']['folds'] - 1} and is checked on "
    f"the last one, and this is repeated until each part was the check. All of it was done {metrics['cv']['repeats']} "
    "times. Filling, scaling and encoding are learned again each time from the learning parts only, so nothing leaks."
)

st.subheader("5. Features")
st.markdown(
    "- **Numbers:** distance, age, engine, power, seats and fuel economy, put on the same scale.\n"
    "- **Categories:** brand, city, fuel, gearbox and owner become yes/no columns.\n"
    "- **Car model:** the same, and models seen fewer than 3 times share one column.\n"
    "- **Missing specs:** filled from cars of the same model, then the same brand, then all cars.\n"
    "- **Version words:** \"1.6 CRDi SX\" becomes yes/no columns for its common words.\n"
    "- **Price:** the models learn its logarithm, so a 10% mistake counts the same on every car."
)
if metrics["feature_test"]:
    steps = pd.DataFrame(metrics["feature_test"])
    before, after = steps["cv_mae"].iloc[0], steps["cv_mae"].iloc[-2]
    st.write(
        f"The groups were added one at a time to check each one. Together they cut the average error "
        f"from {usd(before)} to {usd(after)}. "
        "Calculated ratios, such as km per year, were tested too and left out of the final model."
    )

st.subheader("6. Models")
families = comparison.groupby("family", sort=False).agg(
    Models=("model", ", ".join), best=("cv_mae", "min")
).reset_index()
families["Best average error"] = families["best"].map(exact)
st.write(f"{len(comparison)} models of {len(families)} types were compared on the same cars:")
st.dataframe(
    families.rename(columns={"family": "Type"})[["Type", "Models", "Best average error"]],
    hide_index=True, width="stretch",
)
finalists = list(dict.fromkeys(row["model"] for row in metrics["tuning"]))
settings = ", ".join(f"{name} = {value}" for name, value in metrics["settings"].items()) or "its starting settings"
st.write(
    f"The best models that have settings to try ({', '.join(finalists)}) went to a final round with "
    f"{len(metrics['tuning'])} combinations. **{chosen}** won, with {settings}."
)
if chosen == "SVR":
    st.write(
        "SVR (support vector regression) draws a smooth curve through the cars and ignores small errors. Prices change "
        "smoothly with age and power, so it fits better here than tree models, which make steps."
    )
st.page_link("app_pages/models.py", label="See every model and its predictions", icon=":material/leaderboard:")

st.subheader("7. The final test")
st.markdown(
    f"On the {metrics['rows']['test']:,} locked cars, {chosen} had:\n"
    f"- an average error of **{usd(result['mae'])}**\n"
    f"- a typical error of **{result['median_error_pct']:.1f}%** (half of the cars are closer than this)\n"
    f"- **{result['within_20_pct']:.0f}%** of cars within 20% of the real price\n"
    f"- an R² of **{result['r2']:.3f}** (1 is perfect)"
)
st.write(
    f"If the average error is ever above {usd(WORST_ALLOWED_ERROR)}, training stops and the old model stays. After the "
    "test, the final model learned again from all the cars."
)

st.subheader("8. The price range")
st.write(
    "The range comes from the model's own mistakes in cross-validation, measured separately for each price level. It "
    f"is built to hold {RANGE_COVERAGE:.0%} of real prices, and it held {metrics['range']['test_coverage']:.0%} on the "
    "test cars."
)

st.subheader("9. Four price categories")
classes = estimator.classes
methods = pd.DataFrame(classes["comparison"])
direct = methods[~methods["family"].isin(["Price model", "Baseline"])].iloc[0]
by_price = methods[methods["family"] == "Price model"].iloc[0]
low, middle, high = (usd(edge) for edge in classes["edges"])
st.write(
    f"The second task puts each car in one of four groups: Budget (up to {low}), Mid-range (up to {middle}), Premium "
    f"(up to {high}) and Luxury. The limits are the quartiles of the training prices. {len(methods)} methods were "
    "compared with the same cross-validation and the same locked cars."
)
st.write(
    f"The best classifier, {direct['model']}, was right for {direct['cv_accuracy']:.1%} of cars in cross-validation. "
    f"Estimating the price first and then looking up its group was right for {by_price['cv_accuracy']:.1%}. A price "
    "says more than a group: a classifier never learns that a car was just above a limit."
)
st.page_link("app_pages/categories.py", label="See the categories and their mistakes", icon=":material/category:")

st.header("Automation")
st.dataframe(pd.DataFrame([
    ("Tests", "Every change", "Checks the code style, the cleaning, the training and every page of this app."),
    ("Collect the data and train", "When its code changes", "Builds the large table and trains the model of part 1."),
    ("Train the price model", "When the training code changes", "Runs the Indian price cycle."),
    ("Train the classifiers", "After the price model, or alone", "Compares the methods for the four categories."),
    ("Publish on Hugging Face", "After each training", "Uploads the models, the data and this app."),
], columns=["GitHub workflow", "When", "What it does"]), hide_index=True, width="stretch")
st.write(
    "The public website runs only the winning model, as plain JavaScript in the visitor's browser. It has no server, "
    "and a test checks that its prices match the Python model. This Streamlit app runs on your own computer."
)

st.header("Limits")
st.markdown(
    "- The app's prices are from India and end in 2019. Do not use them for another country or for today.\n"
    "- In part 1, countries and years are not directly comparable, and most prices are asking prices.\n"
    "- The Indian model does not know about accidents, service history or extras.\n"
    "- The file does not say if its prices are asking prices or final prices.\n"
    "- Rare and very expensive cars have few examples, so their estimates are less certain.\n"
    "- Some odd prices were left in, because nothing proves that they are wrong."
)

st.header("Where to find each step in the code")
st.markdown(
    f"- [market]({REPO}/tree/main/market): everything in part 1\n"
    f"- [data.py]({CODE}/car_price/data.py): download and cleaning\n"
    f"- [features.py]({CODE}/car_price/features.py): features\n"
    f"- [models.py]({CODE}/car_price/models.py): the {len(comparison)} models\n"
    f"- [train.py]({CODE}/car_price/train.py): the full cycle\n"
    f"- [classify.py]({CODE}/car_price/classify.py): the four price categories\n"
    f"- [evaluate.py]({CODE}/car_price/evaluate.py): errors, price range and importance"
    f"\n- [charts](https://huggingface.co/{HUB_PAGE}/tree/main/charts): every chart as a picture"
)
