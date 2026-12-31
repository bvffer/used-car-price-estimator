# Used car price estimator

[![Tests](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml/badge.svg)](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml)
[![Train](https://github.com/bvffer/used-car-price-estimator/actions/workflows/train.yml/badge.svg)](https://github.com/bvffer/used-car-price-estimator/actions/workflows/train.yml)

Tells you what a used car is worth, as a price range, and whether an asking price is fair. It learned from 6,014 listings in India.

The live app will open at https://bvffer.github.io/used-car-price-estimator/ when the training finishes.

> The final training is running on GitHub. Results, tables and charts will be added here when it finishes.

## What the app does

- **Price a car.** Choose the brand, model and version; the engine details fill themselves in. You get an estimate, the usual range, and a chart of how the price changes with year, distance, owner or city.
- **Check an asking price.** It says if the price is below, inside or above the usual range.
- **Warn you.** It tells you when it has seen few cars like yours or none from that year.
- **Compare the models.** See the error of every model, look inside each one, and pick a real test car to see what all 22 predicted.
- **Show what moves the price.** Charts of age, distance, owners, brands and cities.
- **Explain itself.** One page documents every step, from the raw file to the website.

## How it works

```mermaid
flowchart LR
    A[Kaggle file<br/>7,253 rows] --> B[Clean<br/>6,014 cars]
    B --> C[Lock away 20%<br/>for the final test]
    B --> D[Compare 22 models<br/>on the other 80%]
    D --> E[Tune the best 3]
    E --> F[Test the features]
    F --> G[Final test<br/>on the locked cars]
    C --> G
    G --> H[Model, results<br/>and charts]
    H --> I[Streamlit app]
```

### 1. Clean the data

`car_price/data.py`

- 1,234 rows have no price and are left out.
- Repeated rows are removed, also when they differ only in capital letters.
- Cars above 500,000 km are removed. One showed 6,500,000 km.
- Text becomes numbers: `1582 CC` → 1582.
- Fuel economy in km per kg (gas cars) is a different unit from km per litre, so it counts as missing.
- Car names are split into brand, model and version, and different spellings are joined: "Dzire" and "Swift Dzire" are one car.
- Prices are in lakh (100,000 rupees) in the file. They are turned into US dollars at a fixed 1 lakh = $1,069.80.

### 2. Extract features

`car_price/features.py`

Each group was added one at a time, to check that it really lowers the average error. The version text ("1.6 CRDi SX Option") is turned into yes/no columns for its common words. The calculated ratios, such as km per year, are not used in the final model.

### 3. Compare 22 models

`car_price/models.py`, `car_price/train.py`

Every model gets the same 4,811 training cars and learns the logarithm of the price, so a 10% mistake counts the same on a cheap car and on an expensive one. Scores come from 5-fold cross-validation, repeated twice. The three best models that have settings to try are then tuned.

### 4. Test once, then explain

`car_price/evaluate.py`

The locked cars are used once, at the end. If the average error is above $1,400, training stops and nothing is saved.

The price range comes from the model's own mistakes in cross-validation. Each price level has its own width, because cheap cars are harder to price. It was built to hold 80% of cars.

## Run it

You need Python 3.14.

```bash
git clone https://github.com/bvffer/used-car-price-estimator.git
cd used-car-price-estimator
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app needs the trained model in `artifacts/`. To train it yourself:

```bash
pip install -r requirements-dev.txt
python -m car_price.train     # downloads the data from Kaggle, no account needed
python -m car_price.charts    # draws the pictures
python -m pytest tests -q     # runs the tests
```

If you already have the file, use `python -m car_price.train --data used_cars_data.csv`.

You can also price a car from Python:

```python
from car_price.predict import Car, Estimator

car = Car(brand="Hyundai", model="Hyundai Creta", trim="1.6 CRDi SX", fuel="Diesel", transmission="Manual",
          year=2016, kilometers=50_000, owner="First", city="Mumbai")
print(Estimator().estimate(car)[0])
```

## Project layout

```
car_price/            the Python package
├── config.py         paths, column names and fixed values
├── data.py           download and cleaning
├── features.py       feature extraction
├── models.py         the 22 models and their settings
├── kernel.py         a small addition to scikit-learn's kernel ridge
├── train.py          the full training cycle
├── evaluate.py       error measurements, price range, importance
├── insights.py       numbers for the data page
├── catalog.py        usual specs of each version, to fill the form
├── charts.py         saves the analysis as pictures
└── predict.py        loads the model and prices a car
app_pages/            the four pages of the app
streamlit_app.py      starts the app
artifacts/            trained model and results, written by training
charts/               pictures, written by training
tests/                automatic checks
web/                  page that runs the app in the browser
.github/workflows/    tests, training and publishing
```

## Automation

| Workflow | When it runs | What it does |
|---|---|---|
| `tests.yml` | Every push and pull request | Style check and tests, including opening every app page |
| `train.yml` | When the training code changes, or by hand | Trains, checks, and saves the model and charts to the repo |
| `website.yml` | When the app or the model changes | Publishes the live app |

There is no training schedule, because the data never changes.

The live app has no server. [Stlite](https://github.com/whitphx/stlite) runs Streamlit and the model inside the visitor's browser, so GitHub Pages can host it for free.

## Limits

- The listings are from India and end in 2019. Do not use the prices for another country or for today.
- It does not know about accidents, service history or extras.
- The file does not say if its prices are asking prices or final prices.
- Rare and very expensive cars have few examples, so their estimates are less certain.
- Some odd prices were left in, because nothing proves that they are wrong.

## Data

[Cars4U on Kaggle](https://www.kaggle.com/datasets/sukhmanibedi/cars4u). Its licence is listed as unknown, so the file is not stored here; training downloads it. The repo keeps the trained model, summary tables, usual specs, and the predicted and real prices of the test cars.
