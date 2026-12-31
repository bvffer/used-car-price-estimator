"""Paths and fixed values used by training and the app."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
CHARTS_DIR = ROOT / "charts"
MARKET_DIR = ROOT / "market_data"
MARKET_REPORT_FILE = "report.json"
HUB_PAGE = "bvffer/used-car-price-estimator"  # the same name for the model, the dataset and the app
MARKET_MODELS_FILE = "models.json"
DEEP_FILE = "deep.json"  # the deep learning test, which runs on a computer with a graphics card
MODEL_FILE = "model.joblib"
LIGHT_MODEL_FILE = "model_light.npz"
METRICS_FILE = "metrics.json"
CATALOG_FILE = "catalog.csv"
INSIGHTS_FILE = "insights.json"
PREDICTIONS_FILE = "test_predictions.csv"
CLASSES_FILE = "classification.json"
CLASS_PREDICTIONS_FILE = "test_categories.csv"

KAGGLE_DATASET = "sukhmanibedi/cars4u"
DATA_PATTERN = "used_cars_data*.csv"

# The newest cars in the data are from 2019, so age is counted from that year.
DATA_YEAR = 2019
# The file has prices in lakh (100,000 Indian rupees). They are turned into dollars at this fixed rate.
USD_PER_LAKH = 1069.80
# Higher readings are typing errors (one car shows 6,500,000 km).
MAX_KILOMETERS = 500_000

TARGET = "price_usd"
CATEGORIES = ["Budget", "Mid-range", "Premium", "Luxury"]
NUMERIC = ["kilometers", "age", "engine_cc", "power_bhp", "seats", "fuel_economy_kmpl"]
CATEGORICAL = ["brand", "city", "fuel", "transmission", "owner"]
MODEL_NAME = "model"
# The version of the car as written in the listing, for example "1.6 CRDi SX Option".
TRIM = "trim"
FEATURES = [*NUMERIC, *CATEGORICAL, MODEL_NAME, TRIM]

RANDOM_STATE = 42
TEST_SHARE = 0.2
# 8 out of 10 cars should sell inside the price range.
RANGE_COVERAGE = 0.80

CV_FOLDS = 5
CV_REPEATS = 2
# The best models from the first round get their settings tuned.
FINALISTS = 3
# Training stops if the final model is worse than this on the test cars (average error in dollars).
WORST_ALLOWED_ERROR = 1_400
