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

## One table from 30 datasets

`market/`

A second pipeline collects used-car listings from Kaggle and puts them in one clean table: **99,990 cars from 13 countries**, chosen from 3,814,315 downloaded rows. It is separate from the price model above, which learned only from the Indian file.

```mermaid
flowchart LR
    A[30 Kaggle datasets] --> B[Raw files<br/>never changed]
    B --> C[Same columns, units,<br/>words and US dollars]
    C --> D[Remove bad rows,<br/>count the reasons]
    D --> E[Remove copies]
    E --> F[Equal share<br/>from each source]
    F --> G[cars.csv.gz<br/>and report.json]
```

- **One entry for each source.** [`sources.toml`](market/sources.toml) says which column is which, the currency, the unit and the licence. A new dataset needs an entry, not new code.
- **Units.** Miles become kilometers, liters become cc, and "₹2.60 Lakh" becomes 260,000.
- **Words.** "Dizel" and "Diesel" are one fuel, "vw" and "Volkswagen" one brand, and "corolla gli 1.6" becomes "corolla".
- **Dollars.** Each price uses the average World Bank rate of the year it was collected. There is no 2026 average yet, so 2026 listings use 2025.
- **Bad rows.** Rows without a price, year, distance, brand or model are removed, and so are impossible values and new cars. The report counts each reason.
- **Copies.** Two listings with the same country, brand, model, year, distance and price count as one car, also across datasets.
- **Licences.** Only CC0, CC BY 4.0, MIT and Apache 2.0, as stated on Kaggle. 20 other datasets were checked and left out, each with its reason.

<details>
<summary>All 30 sources</summary>

| Source | Country | Licence | Downloaded | Bad rows | Copies | Used |
|---|---|---|---:|---:|---:|---:|
| [egypt-2026](https://www.kaggle.com/datasets/horiaradwan/egypt-used-cars-until-aug-2026) | Egypt | Apache 2.0 | 24,857 | 1,650 | 2,148 | 3,333 |
| [egypt-2026-hatla2ee](https://www.kaggle.com/datasets/amrreffat7/egyptian-used-cars-prices-specs-and-mileage) | Egypt | MIT | 14,277 | 3,776 | 2,771 | 3,333 |
| [egypt-2024](https://www.kaggle.com/datasets/abdelrahmanahmed110/used-cars-for-sale-in-egypt) | Egypt | Apache 2.0 | 33,559 | 3,634 | 10,212 | 3,333 |
| [saudi-2021](https://www.kaggle.com/datasets/saudidata2030/saudi-used-cars-market) | Saudi Arabia | Apache 2.0 | 8,035 | 2,627 | 29 | 3,333 |
| [morocco-2024](https://www.kaggle.com/datasets/lalit7881/moroccan-used-cars-dataset-mucars-2024) | Morocco | CC0 | 101,896 | 26,547 | 16,399 | 3,333 |
| [turkey-2025](https://www.kaggle.com/datasets/eyupyilmazx/turkish-used-cars-dataset-december-2025) | Turkey | CC0 | 253,344 | 116 | 4,191 | 3,333 |
| [turkey-2025-october](https://www.kaggle.com/datasets/selcukwashere/turkish-recent-automobile-sales) | Turkey | MIT | 3,744 | 25 | 70 | 3,333 |
| [poland-2022](https://www.kaggle.com/datasets/aleksandrglotov/car-prices-poland) | Poland | CC0 | 117,927 | 10,920 | 6,255 | 3,333 |
| [poland-2022-may](https://www.kaggle.com/datasets/krzysztofdogowski/used-cars-poland-with-links-may-2022) | Poland | CC0 | 152,943 | 13,914 | 16,314 | 3,333 |
| [poland-2023](https://www.kaggle.com/datasets/wspirat/poland-used-cars-offers) | Poland | CC0 | 91,523 | 11,084 | 8,113 | 3,333 |
| [germany-2016](https://www.kaggle.com/datasets/sijovm/used-cars-data-from-ebay-kleinanzeigen) | Germany | CC0 | 371,528 | 45,364 | 132,816 | 3,333 |
| [germany-2019](https://www.kaggle.com/datasets/duygujones/autoscout24-car-sales2019) | Germany | Apache 2.0 | 15,915 | 2,362 | 1,648 | 3,333 |
| [germany-2021](https://www.kaggle.com/datasets/ander289386/cars-germany) | Germany | CC0 | 46,405 | 3,860 | 1,430 | 3,333 |
| [germany-2023](https://www.kaggle.com/datasets/wspirat/germany-used-cars-dataset-2023) | Germany | CC0 | 251,079 | 16,741 | 5,745 | 3,333 |
| [uk-2020](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) | United Kingdom | CC0 | 99,187 | 2,298 | 1,475 | 3,333 |
| [pakistan-2020](https://www.kaggle.com/datasets/spideysloth/pakwheels-cars-dataset) | Pakistan | CC0 | 56,186 | 1,580 | 3,049 | 3,333 |
| [pakistan-2021](https://www.kaggle.com/datasets/mustafaimam/used-car-prices-in-pakistan-2021) | Pakistan | CC0 | 80,572 | 6,102 | 6,798 | 3,333 |
| [pakistan-2021-december](https://www.kaggle.com/datasets/ebrahimhaquebhatti/75000-used-cars-dataset-with-specifications) | Pakistan | CC0 | 76,690 | 5,293 | 12,762 | 3,333 |
| [pakistan-2022](https://www.kaggle.com/datasets/saleh846/used-cars-for-sale-data-pakistan) | Pakistan | CC0 | 75,899 | 8,267 | 9,000 | 3,333 |
| [india-2021](https://www.kaggle.com/datasets/vrajesh0sharma7/used-car-price-prediction) | India | CC0 | 7,400 | 13 | 1 | 3,333 |
| [india-2024](https://www.kaggle.com/datasets/mohitkumar282/used-car-dataset) | India | CC0 | 14,993 | 340 | 1,355 | 3,333 |
| [india-2025](https://www.kaggle.com/datasets/pankajmaulekhi/indian-second-hand-cars-dataset) | India | CC0 | 10,224 | 288 | 367 | 3,333 |
| [usa-2015-auctions](https://www.kaggle.com/datasets/tunguz/used-car-auction-prices) | United States | CC0 | 558,837 | 13,685 | 112 | 3,333 |
| [usa-2022](https://www.kaggle.com/datasets/juanmerinobermejo/us-sales-cars-dataset) | United States | Apache 2.0 | 144,867 | 89,365 | 83 | 3,333 |
| [usa-2023](https://www.kaggle.com/datasets/andreinovikov/used-cars-dataset) | United States | CC0 | 762,091 | 7,966 | 9,186 | 3,333 |
| [usa-2023-february](https://www.kaggle.com/datasets/georgejnr/used-and-new-cars-datasets) | United States | CC0 | 115,762 | 48,350 | 3,134 | 3,333 |
| [usa-2023-cars-com](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) | United States | CC BY 4.0 | 4,009 | 179 | 13 | 3,333 |
| [canada-2022](https://www.kaggle.com/datasets/samsullivandelgobbo/autotraderca-vehicle-listings-w-price-250k) | Canada | CC0 | 259,240 | 66,101 | 7,850 | 3,333 |
| [georgia-2022](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge) | Georgia | CC0 | 19,237 | 1,860 | 3,139 | 3,333 |
| [russia-2024](https://www.kaggle.com/datasets/volkanastasia/dataset-of-used-cars) | Russia | Apache 2.0 | 42,089 | 1,616 | 172 | 3,333 |

</details>

Prices from different countries and years are not directly comparable: taxes, supply and inflation differ. Most are asking prices, but `usa-2015-auctions` has final auction prices.

## Run it on your computer

You need Python 3.14.

```bash
git clone https://github.com/bvffer/used-car-price-estimator.git
cd used-car-price-estimator
python -m venv .venv
.venv\Scripts\activate            # on Mac or Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
python run.py app
```

| Command | What it does |
|---|---|
| `python run.py app` | Opens the app. The trained model is in the repo, so it works right away |
| `python run.py data` | Downloads the 30 datasets (about 1 GB unpacked) and builds the clean table |
| `python run.py train` | Compares the price models and the classifiers, and draws the charts (about 20 minutes) |
| `python run.py results` | Writes the results page and opens it |
| `python run.py test` | Checks the code style and runs the tests |

Kaggle needs no account for this. If you only want the app, `requirements.txt` is enough.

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
run.py                one command for each task
artifacts/            trained model and results, written by training
charts/               pictures, written by training
market/               the pipeline for many datasets
├── sources.toml      one entry for each dataset
├── rates.json        yearly exchange rates from the World Bank
├── standardize.py    same columns, units and words
└── ingest.py         download, checks, copies and saving
market_data/          the clean table and its report, written by the pipeline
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
| `data.yml` | When the data pipeline changes, or by hand | Downloads every dataset and builds the table |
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
