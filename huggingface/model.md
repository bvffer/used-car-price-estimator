---
license: other
license_name: see-data-sources
license_link: https://huggingface.co/datasets/bvffer/used-car-price-estimator
library_name: lightgbm
pipeline_tag: tabular-regression
tags: [tabular, regression, used-cars, price-prediction, lightgbm]
datasets: [bvffer/used-car-price-estimator]
metrics: [mae, r_squared]
---

# Used car price estimator

**[Open the app](https://huggingface.co/spaces/bvffer/used-car-price-estimator)** · **[The data](https://huggingface.co/datasets/bvffer/used-car-price-estimator)** · **[The code]({{GITHUB}})**

<!-- trained -->
There are two models. Both give prices in US dollars.

| | {{MC}} countries | India |
|---|---|---|
| File | `market.joblib` | `india/` |
| Learned from | {{WTRAIN}} cars | {{TRAIN}} cars |
| Best model | {{WBEST}} | {{CHOSEN}} |
| Typical error | **{{WTYP}}** | **{{TYP}}** |
| Average error | {{WMAE}} | {{MAE}} |
| Within 20% of the real price | {{WW}} | {{W20}} |

The errors come from cars that the models never saw. The first model has the harder task: {{MC}} countries, and more expensive cars.
<!-- end -->
<!-- training -->
There are two models. Both give prices in US dollars.

- **{{MC}} countries:** this model is still training, with {{WKEPT}} cars. The file and its results will appear here.
- **India** (`india/`): the best of {{N}} models is {{CHOSEN}}, which learned from {{TRAIN}} cars. On cars it never saw, its typical error is **{{TYP}}** and its average error {{MAE}}. {{W20}} of its prices are within 20% of the real one.
<!-- end -->

## Part 1: {{MC}} countries

<!-- trained -->
```mermaid
flowchart LR
    A[{{MS}} Kaggle datasets<br/>{{MD}} rows] --> B[Same columns, units,<br/>words and US dollars]
    B --> C[Remove bad rows<br/>and copies<br/>{{WUSABLE}} cars left]
    C --> D[Largest sources<br/>are limited<br/>{{WKEPT}} cars]
    D --> E[Lock away<br/>{{WTEST}} test cars]
    D --> F[Compare {{WN}} models]
    F --> G[Train the best one on<br/>{{WTRAIN}} cars]
    G --> H[Final test]
    E --> H
```
<!-- end -->

### Cleaning

- **One entry for each source.** [`sources.toml`]({{GITHUB}}/blob/main/market/sources.toml) says which column is which, the currency, the unit and the licence. A new dataset needs an entry, not new code.
- **Units.** Miles become kilometers, liters become cc, and "₹2.60 Lakh" becomes 260,000.
- **Words.** "Dizel" and "Diesel" are one fuel, "vw" and "Volkswagen" one brand, and "corolla gli 1.6" becomes "corolla". BMW "3er", "3 serisi" and "320i" are all the 3 series. The full text stays in the `version` column.
- **Facts in the text.** "1.6 TDI 110 PS DSG" also gives the engine size, fuel, power and gearbox when their columns are empty.
- **Dollars.** Each price uses the average World Bank rate of the year it was collected. There is no 2026 average yet, so 2026 listings use 2025.
- **Bad rows.** Rows without a price, year, distance, brand or model are removed, and so are impossible values and new cars. A car with more than 80,000 km for each year of its age has a wrong year, so it is removed too. In `georgia-2022`, prices below $2,000 are left out: the same few low prices repeat hundreds of times, also for recent cars. The report counts each reason.
- **Copies.** Two listings with the same country, brand, model, year, distance and price count as one car, also across datasets.
- **Licences.** Only CC0, CC BY 4.0, MIT and Apache 2.0, as stated on Kaggle. {{MK}} other datasets were checked and left out, each with its reason.

<details>
<summary>All {{MS}} sources</summary>

| Source | Country | Licence | Downloaded | Bad rows | Copies | Published |
|---|---|---|---:|---:|---:|---:|
{{MTABLE}}

</details>

### Which records are used

{{WUSABLE}} cars passed every check. More cars made the model better, but a few large sources, mostly from the United States, would hide the smaller countries. So each source gives a limited number of random cars, {{WKEPT}} in total. The [published table](https://huggingface.co/datasets/bvffer/used-car-price-estimator) is a random part of them: {{MR}} cars.

### The models

<!-- trained -->
{{WN}} models were compared with cross-validation on {{WCOMP}} cars:

{{WTABLE}}

![Average error of each model](charts/15_market_models.png)
<!-- end -->
<!-- training -->
The final comparison is still running. These are the main parts:
<!-- end -->

- **Version words.** A linear model gives every word of the version text a value, such as "quattro" or "gti", in general and in each country.
- **LightGBM** gets that first price together with age, distance, power and the other columns, and corrects it. It is trained directly on the average error, so odd prices pull less on it.
- **Deep learning.** RealMLP, a neural network for tables, was tested separately on a computer with a graphics card. See the [deep learning report](deep-learning.md).

<!-- trained -->
### Did more data help?

The same method, tested on the same {{WTEST}} locked cars:

| Learned from | Average error | Typical error | Within 20% |
|---|---:|---:|---:|
| {{WCOMP}} cars | {{WSMAE}} | {{WSTYP}} | {{WSW}} |
| **{{WTRAIN}} cars** | **{{WMAE}}** | **{{WTYP}}** | **{{WW}}** |

Listings of the same car always stay together, so a car is never in both the training and the test cars.

### Results by country

{{WCOUNTRIES}}

![Typical error in each country](charts/16_market_countries.png)
<!-- end -->

## Part 2: India

The website uses this model, because it is small enough to run in a browser. It learned from one file with more details for each car, such as the city and the number of owners.

<!-- trained -->
### Did the large dataset help this model?

The same method was tested on the same Indian cars, and only the training data changed:

| Trained on | Average error on Indian cars |
|---|---:|
{{WINDIA}}
<!-- end -->

### How it was made

![Average error of every model](charts/06_model_comparison.png)

#### 1. Clean the data

`car_price/data.py`

- {{NOPRICE}} rows have no price and are left out.
- Repeated rows are removed, also when they differ only in capital letters.
- Cars above 500,000 km are removed. One showed 6,500,000 km.
- Text becomes numbers: `1582 CC` → 1582.
- Fuel economy in km per kg (gas cars) is a different unit from km per litre, so it counts as missing.
- Car names are split into brand, model and version, and different spellings are joined: "Dzire" and "Swift Dzire" are one car.
- Prices are in lakh (100,000 rupees) in the file. They are turned into US dollars at a fixed 1 lakh = $1,069.80.

#### 2. Extract features

`car_price/features.py`

Each group was added one at a time, to check that it really lowers the average error:

| Features | Average error |
|---|---:|
{{STEPS}}

The version text ("1.6 CRDi SX Option") is turned into yes/no columns for its common words. The calculated ratios, such as km per year, are not used in the final model.

#### 3. Compare {{N}} models

`car_price/models.py`, `car_price/train.py`

Every model gets the same {{TRAIN}} training cars and learns the logarithm of the price, so a 10% mistake counts the same on a cheap car and on an expensive one. Scores come from 5-fold cross-validation, repeated twice. The three best models that have settings to try ({{FINAL}}) were tuned with {{TRIALS}} combinations.

<details>
<summary>All {{N}} models</summary>

| # | Model | Type | Average error | Typical error | Within 20% | R² | Error on test cars |
|---:|---|---|---:|---:|---:|---:|---:|
{{TABLE}}

The choice uses the cross-validation error only. The last column is a check made after the choice.

</details>

#### 4. Test once, then explain

`car_price/evaluate.py`

The final settings of {{CHOSEN}} are {{SETTINGS}}. The locked cars are used once, at the end. If the average error is above $1,400, training stops and nothing is saved.

![Predicted and real prices](charts/08_predicted_and_real.png)

The price range comes from the model's own mistakes in cross-validation. Each price level has its own width, because cheap cars are harder to price. It was built to hold 80% of cars, and it held {{COV}} of the test cars.

| Real price | Test cars | Typical error | Leans | Inside the range |
|---|---:|---:|---:|---:|
{{BANDS}}

"Leans" shows if it usually guesses too high (+) or too low (−) for that group.

#### 5. Sort cars into four categories

`car_price/classify.py`

The same cars also get a category. The limits are the quartiles of the training prices: Budget (up to {{E1}}), Mid-range (up to {{E2}}), Premium (up to {{E3}}) and Luxury. {{NC}} methods were compared, with the same cross-validation and the same locked cars.

The best method is **{{CBEST}}**: the right category for **{{CACC}}** of the test cars, and the right one or the one next to it for {{COFF}}. The best direct classifier in cross-validation was {{CDIR}} ({{CDIRCV}}, against {{CPRCV}} for estimating the price first).

![Category mistakes](charts/14_category_mistakes.png)

<details>
<summary>All {{NC}} methods</summary>

| | Method | Type | Right category (cross-validation) | F1 | Right category (test cars) |
|---:|---|---|---:|---:|---:|
{{CTABLE}}

</details>

### What the data says

For the same car with one thing different:

- One year older: about **{{AGE}}** cheaper.
- 10,000 km more: about **{{KM}}** cheaper.
- Second owner: about **{{OWN2}}** cheaper. Third owner: about **{{OWN3}}**.

![Price change for the same car](charts/03_same_car_effects.png)
![Which brands lose value slowest](charts/04_value_by_brand.png)
![What the model looks at](charts/10_feature_importance.png)

<!-- trained -->
## How to use it

The model needs the code from the [GitHub repo]({{GITHUB}}). A `.joblib` file can run code when it is opened, so only open files from people you trust.

```bash
git clone {{GITHUB}}.git
cd used-car-price-estimator
pip install -r requirements/dev.txt
```

```python
import joblib
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from market.model import add_features

model = joblib.load(hf_hub_download("bvffer/used-car-price-estimator", "market.joblib"))
car = add_features(pd.DataFrame([{
    "country": "Germany", "brand": "Volkswagen", "model": "golf", "version": "golf 1 6 tdi comfortline",
    "year": 2016, "price_year": 2023, "kilometers": 90_000, "engine_cc": 1600, "power_hp": 110,
    "fuel": "Diesel", "transmission": "Manual", "body": None, "drive": None, "condition": None, "damaged": None,
}]))
print(np.exp(model.predict(car))[0])  # US dollars
```
<!-- end -->

## Limits

- Most prices are asking prices, not final sale prices.
- Each country has prices from only a few years (2015 to 2026), and the Indian model stops at 2019. Do not use them for today's prices without new data.
- Some countries have much more data than others. The results by country show where the model is weaker.
- Most sources do not mention accidents or service history.
- Do not use a price from here as the only basis for a loan, an insurance payment or a legal decision.

## Data

The {{MS}} sources and their licences are listed on the [dataset page](https://huggingface.co/datasets/bvffer/used-car-price-estimator). The Indian model learned from [Cars4U on Kaggle](https://www.kaggle.com/datasets/sukhmanibedi/cars4u). Its licence is listed as unknown, so that file is not stored here.
