# Used car price estimator

[![Tests](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml/badge.svg)](https://github.com/bvffer/used-car-price-estimator/actions/workflows/tests.yml)

> **Everything except the code is on Hugging Face now.**
>
> - **[Open the app](https://huggingface.co/spaces/bvffer/used-car-price-estimator)** (free, no sign-in)
> - **[Models, results, charts and full documentation](https://huggingface.co/bvffer/used-car-price-estimator)**
> - **[The clean data](https://huggingface.co/datasets/bvffer/used-car-price-estimator)**, with all prices in US dollars

This repo has the code of two price models for used cars:

| | 13 countries | India |
|---|---|---|
| Data | 30 Kaggle datasets, cleaned into one table | One Kaggle file |
| Training cars | About 1 million | 4,811 |
| Code | `market/` | `car_price/` |
| Used for | The results page, and as a download | Pricing a car on the website |

## How it works

```mermaid
flowchart LR
    A[30 Kaggle datasets] --> B[Clean: same columns,<br/>units, words, US dollars]
    B --> C[Compare models<br/>and test the best one]
    D[Indian file] --> E[Clean]
    E --> F[Compare 22 models<br/>and test the best one]
    C --> G[Hugging Face:<br/>models, data, app]
    F --> G
```

The training runs on GitHub Actions. Only the deep learning test runs on a computer with a graphics card.

## How it was made

1. **Collect.** 30 Kaggle datasets with open licences. `market/sources.toml` says how to read each one, so a new dataset needs an entry and no new code.
2. **Clean.** Miles become kilometers, all prices become US dollars, and different names for one thing are joined ("3er" and "320i" are both the BMW 3 series). Rows with missing or impossible values are removed, and so are copies.
3. **Choose the records.** More cars made the model better, but a few large sources would hide the smaller countries. So each source gives a limited number of random cars, about 1 million in total.
4. **Lock away test cars.** They are used once, at the end. Listings of the same car always stay on one side.
5. **Compare models.** From a simple baseline to gradient boosting, all with cross-validation on the same cars.
6. **Train and test.** The best model learns from all training cars and is measured on the locked ones, for each country.
7. **Test deep learning.** RealMLP, a neural network for tables, gets the same cars as LightGBM on a personal computer.
8. **Publish.** The models, the data, the results and the app go to Hugging Face.

The results, and every step in detail, are on the [model page](https://huggingface.co/bvffer/used-car-price-estimator).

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
| `python run.py app` | Opens the full Streamlit app with every chart. The first time, it downloads the models from Hugging Face |
| `python run.py update` | Gets the latest models and results from Hugging Face |
| `python run.py data` | Downloads the 30 datasets (about 1 GB unpacked) and builds the clean table |
| `python run.py train` | Trains everything except the deep learning test |
| `python run.py deep` | The deep learning test. It needs an Nvidia graphics card and `pip install -r requirements-deep.txt` |
| `python run.py results` | Builds the website and opens its results page |
| `python run.py test` | Checks the code style and runs the tests |

Kaggle and Hugging Face need no account for this. If you only want the app, `requirements.txt` is enough.

## Project layout

```
car_price/            the Python package
├── config.py         paths, column names and fixed values
├── data.py           download and cleaning
├── features.py       feature extraction
├── models.py         the models and their settings
├── kernel.py         a small addition to scikit-learn's kernel ridge
├── train.py          the full training cycle
├── classify.py       the four price categories
├── evaluate.py       error measurements, price range, importance
├── insights.py       numbers for the data page
├── catalog.py        usual specs of each version, to fill the form
├── light.py          prices cars without scikit-learn
├── site.py           writes the results page
├── web.py            saves the winner as plain numbers for the website
├── charts.py         saves the analysis as pictures
└── predict.py        loads the model and prices a car
app_pages/            the six pages of the app
streamlit_app.py      starts the app
run.py                one command for each task
market/               the pipeline for many datasets
├── sources.toml      one entry for each dataset
├── rates.json        yearly exchange rates from the World Bank
├── model.py          the price model for all countries
├── deep.py           the deep learning test, for a computer with a graphics card
├── train.py          compares the models and tests the best one
├── standardize.py    same columns, units and words
└── ingest.py         download, checks, copies and saving
huggingface/          downloads and uploads the models, and their description pages
tests/                automatic checks
web/                  the website: the form, its style, the winning model in JavaScript, and the "moved" page
.github/workflows/    tests, training and publishing
```

## Automation

| Workflow | When it runs | What it does |
|---|---|---|
| `tests.yml` | Every push and pull request | Style check and tests, including opening every app page |
| `data.yml` | When `market/` changes, or by hand | Downloads every dataset, builds the table and trains the 13-country model |
| `train.yml` | When the training code changes, or by hand | Trains the Indian price model |
| `classify.yml` | After `train.yml`, when `classify.py` changes, or by hand | Compares the classifiers for the four price categories |
| `huggingface.yml` | After a training, or when the app changes | Publishes the models, the table and the app |
| `website.yml` | When `web/moved.html` changes | Sends visitors of the old address to Hugging Face |

The trainings pass their results to `huggingface.yml` and never write to this repo. There is no password in it: Hugging Face trusts that workflow through its Trusted Publishers setting.

## The website

It has no server and runs no training. `car_price/web.py` saves the winning model as plain numbers, and `web/price.js` calculates a price from them inside the visitor's browser. A test checks that JavaScript and Python give the same prices. The scores of all the other models are shown on the results page as text and pictures.
