# Used car price estimator

[![Tests](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml/badge.svg)](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml)
[![Train](https://github.com/bvffer/used-car-price-estimator/actions/workflows/train.yml/badge.svg)](https://github.com/bvffer/used-car-price-estimator/actions/workflows/train.yml)

Tells you what a used car is worth, as a price range, and whether an asking price is fair. It learned from 6,014 listings in India.

**[Open the app](https://bvffer.github.io/used-car-price-estimator/)** (free, no sign-in; the first visit can take up to a minute) · **[See only the results](https://bvffer.github.io/used-car-price-estimator/results/)** (opens right away)

![The app showing a price range for a car](charts/app.png)

## Results

22 models were compared. **SVR** won and is the only one used for prices. On 1,203 cars it had never seen:

| Measure | Result |
|---|---:|
| Average error | **$1,088** |
| Typical error (half of the cars are closer) | **7.1%** |
| Cars within 20% of the real price | **87%** |
| R² | **0.953** |

Always guessing the middle price would be wrong by $6,391 on average.

![Average error of every model](charts/06_model_comparison.png)

## What the app does

- **Price a car.** Choose the brand, model and version; the engine details fill themselves in. You get an estimate, the usual range, and a chart of how the price changes with year, distance, owner or city.
- **Check an asking price.** It says if the price is below, inside or above the usual range.
- **Warn you.** It tells you when it has seen few cars like yours or none from that year.
- **Compare the models.** See the error of every model, look inside each one, and pick a real test car to see what all 22 predicted.
- **Sort cars into four categories.** Budget, Mid-range, Premium or Luxury, with every classifier and its mistakes.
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

Each group was added one at a time, to check that it really lowers the average error:

| Features | Average error |
|---|---:|
| Numbers only | $2,419 |
| + brand, fuel, gearbox, owner, city | $1,509 |
| + car model | $1,177 |
| + missing specs from similar cars | $1,178 |
| + words in the trim | $1,121 |
| + calculated ratios (not used) | $1,136 |

The version text ("1.6 CRDi SX Option") is turned into yes/no columns for its common words. The calculated ratios, such as km per year, are not used in the final model.

### 3. Compare 22 models

`car_price/models.py`, `car_price/train.py`

Every model gets the same 4,811 training cars and learns the logarithm of the price, so a 10% mistake counts the same on a cheap car and on an expensive one. Scores come from 5-fold cross-validation, repeated twice. The three best models that have settings to try (SVR, Kernel ridge, LightGBM) were tuned with 40 combinations.

<details>
<summary>All 22 models</summary>

| # | Model | Type | Average error | Typical error | Within 20% | R² | Error on test cars |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | **SVR** | Kernel | $1,121 | 7.4% | 86% | 0.925 | $1,088 |
| 2 | Kernel ridge | Kernel | $1,190 | 7.8% | 85% | 0.920 | $1,116 |
| 3 | LightGBM | Boosting | $1,239 | 7.8% | 85% | 0.904 | $1,180 |
| 4 | Histogram boosting | Boosting | $1,281 | 8.2% | 83% | 0.901 | $1,215 |
| 5 | CatBoost | Boosting | $1,320 | 8.6% | 83% | 0.896 | $1,259 |
| 6 | XGBoost | Boosting | $1,340 | 8.7% | 82% | 0.903 | $1,324 |
| 7 | Neural network | Neural network | $1,384 | 9.1% | 82% | 0.902 | $1,376 |
| 8 | Gradient boosting | Boosting | $1,398 | 9.3% | 81% | 0.897 | $1,349 |
| 9 | Bayesian ridge | Linear | $1,402 | 9.3% | 80% | 0.901 | $1,370 |
| 10 | Ridge | Linear | $1,403 | 9.3% | 80% | 0.902 | $1,377 |
| 11 | Linear SVR | Linear | $1,421 | 9.2% | 80% | 0.888 | $1,368 |
| 12 | Huber regression | Linear | $1,451 | 9.1% | 81% | 0.841 | $1,392 |
| 13 | Linear regression | Linear | $1,482 | 9.2% | 80% | 0.801 | $1,427 |
| 14 | Extra trees | Trees | $1,504 | 9.8% | 79% | 0.871 | $1,384 |
| 15 | Bagged trees | Trees | $1,510 | 10.0% | 78% | 0.878 | $1,333 |
| 16 | Random forest | Trees | $1,517 | 10.1% | 78% | 0.876 | $1,396 |
| 17 | Elastic net | Linear | $1,537 | 10.1% | 78% | 0.885 | $1,580 |
| 18 | Lasso | Linear | $1,550 | 10.1% | 77% | 0.881 | $1,582 |
| 19 | AdaBoost | Boosting | $1,589 | 11.7% | 75% | 0.887 | $1,522 |
| 20 | Nearest neighbors | Neighbors | $1,811 | 12.5% | 69% | 0.853 | $1,749 |
| 21 | Decision tree | Trees | $1,980 | 13.5% | 67% | 0.824 | $1,848 |
| 22 | Always the middle price | Baseline | $6,391 | 50.6% | 22% | -0.115 | $6,663 |

The choice uses the cross-validation error only. The last column is a check made after the choice.

</details>

### 4. Test once, then explain

`car_price/evaluate.py`

The final settings of SVR are `C=10`, `epsilon=0.03`, `gamma=0.01`. The locked cars are used once, at the end. If the average error is above $1,400, training stops and nothing is saved.

![Predicted and real prices](charts/08_predicted_and_real.png)

The price range comes from the model's own mistakes in cross-validation. Each price level has its own width, because cheap cars are harder to price. It was built to hold 80% of cars, and it held 81% of the test cars.

| Real price | Test cars | Typical error | Leans | Inside the range |
|---|---:|---:|---:|---:|
| $546 to $2,995 | 191 | 10.7% | +4.1% | 77% |
| $3,049 to $5,991 | 402 | 6.4% | -0.0% | 83% |
| $6,023 to $9,960 | 259 | 5.8% | -1.0% | 80% |
| $10,035 to $24,605 | 228 | 7.3% | -0.9% | 82% |
| $25,087 to $77,026 | 123 | 8.7% | -3.7% | 80% |

"Leans" shows if it usually guesses too high (+) or too low (−) for that group.

### 5. Sort cars into four categories

`car_price/classify.py`

The same cars also get a category. The limits are the quartiles of the training prices: Budget (up to $3,744), Mid-range (up to $5,991), Premium (up to $10,431) and Luxury. 18 methods were compared, with the same cross-validation and the same locked cars.

The best method is **category of the predicted price**: the right category for **88.3%** of the test cars, and the right one or the one next to it for 99.8%. The best direct classifier in cross-validation was Histogram boosting (84.6%, against 87.3% for estimating the price first).

![Category mistakes](charts/14_category_mistakes.png)

<details>
<summary>All 18 methods</summary>

| | Method | Type | Right category (cross-validation) | F1 | Right category (test cars) |
|---:|---|---|---:|---:|---:|
| 1 | Category of the predicted price | Price model | 87.3% | 0.873 | 88.3% |
| 2 | Histogram boosting | Boosting | 84.6% | 0.845 | 86.5% |
| 3 | Neural network | Neural network | 84.6% | 0.845 | 85.7% |
| 4 | SVC | Kernel | 84.4% | 0.844 | 85.3% |
| 5 | Logistic regression | Linear | 84.2% | 0.841 | 85.4% |
| 6 | LightGBM | Boosting | 84.2% | 0.840 | 85.9% |
| 7 | XGBoost | Boosting | 83.9% | 0.838 | 85.9% |
| 8 | Gradient boosting | Boosting | 83.3% | 0.832 | 84.8% |
| 9 | CatBoost | Boosting | 83.0% | 0.829 | 85.0% |
| 10 | Random forest | Trees | 79.9% | 0.797 | 81.9% |
| 11 | Linear SVC | Linear | 79.4% | 0.791 | 80.3% |
| 12 | Extra trees | Trees | 78.2% | 0.780 | 81.1% |
| 13 | Decision tree | Trees | 78.0% | 0.779 | 79.1% |
| 14 | Nearest neighbors | Neighbors | 77.9% | 0.777 | 80.7% |
| 15 | Ridge classifier | Linear | 75.1% | 0.748 | 76.1% |
| 16 | Linear discriminant | Linear | 74.2% | 0.744 | 75.6% |
| 17 | Naive Bayes | Probability | 71.3% | 0.712 | 73.3% |
| 18 | Always the same category | Baseline | 25.5% | 0.102 | 25.8% |

</details>

## What the data says

For the same car with one thing different:

- One year older: about **11%** cheaper.
- 10,000 km more: about **0.7%** cheaper.
- Second owner: about **4%** cheaper. Third owner: about **13%**.

![Price change for the same car](charts/03_same_car_effects.png)
![Which brands lose value slowest](charts/04_value_by_brand.png)
![What the model looks at](charts/10_feature_importance.png)

All pictures are in [`charts/`](charts).

## Run it

You need Python 3.14.

```bash
git clone https://github.com/bvffer/used-car-price-estimator.git
cd used-car-price-estimator
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The trained model is in the repo, so the app works right away. To train again:

```bash
pip install -r requirements-dev.txt
python -m car_price.train     # downloads the data from Kaggle, no account needed
python -m car_price.classify  # compares the classifiers for the four categories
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
├── classify.py       the four price categories
├── evaluate.py       error measurements, price range, importance
├── insights.py       numbers for the data page
├── catalog.py        usual specs of each version, to fill the form
├── light.py          prices cars without scikit-learn, for the browser
├── site.py           writes the results page
├── charts.py         saves the analysis as pictures
└── predict.py        loads the model and prices a car
app_pages/            the five pages of the app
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
| `classify.yml` | After `train.yml`, when `classify.py` changes, or by hand | Compares the classifiers for the four categories and saves the results |
| `website.yml` | When the app or the results change | Publishes the app and the results page |

There is no training schedule, because the data never changes.

The live app has no server. [Stlite](https://github.com/whitphx/stlite) runs Streamlit inside the visitor's browser, so GitHub Pages can host it for free. The model is also saved as plain numbers (`light.py`), so the browser does not have to download scikit-learn and SciPy.

## Limits

- The listings are from India and end in 2019. Do not use the prices for another country or for today.
- It does not know about accidents, service history or extras.
- The file does not say if its prices are asking prices or final prices.
- Rare and very expensive cars have few examples, so their estimates are less certain.
- Some odd prices were left in, because nothing proves that they are wrong.

## Data

[Cars4U on Kaggle](https://www.kaggle.com/datasets/sukhmanibedi/cars4u). Its licence is listed as unknown, so the file is not stored here; training downloads it. The repo keeps the trained model, summary tables, usual specs, and the predicted and real prices of the test cars.
