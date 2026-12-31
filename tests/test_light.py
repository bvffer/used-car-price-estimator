"""The model without scikit-learn must give the same prices as the original."""

import subprocess
import sys

import joblib
import numpy as np
import pytest

from car_price.config import ARTIFACTS_DIR, LIGHT_MODEL_FILE, MODEL_FILE, ROOT
from car_price.light import LightModel
from car_price.predict import Car, to_features


def test_same_prices_as_scikit_learn():
    if not (ARTIFACTS_DIR / LIGHT_MODEL_FILE).exists():
        pytest.skip("the chosen model is not an SVR")
    makes = [("Hyundai", "Hyundai Creta", "1.6 CRDi SX (O)"), ("BMW", "BMW Z4", ""), ("New brand", "New model", "SX")]
    cars = to_features([
        Car(brand, model, fuel, gearbox, year, 50_000, owner, "Mumbai", trim, engine, engine and 120.0)
        for brand, model, trim in makes
        for fuel, gearbox, owner in [("Diesel", "Manual", "First"), ("Electric", "Automatic", "Third")]
        for year in (2005, 2016)
        for engine in (None, 1582.0)
    ])
    original = joblib.load(ARTIFACTS_DIR / MODEL_FILE).predict(cars)
    np.testing.assert_allclose(LightModel(ARTIFACTS_DIR / LIGHT_MODEL_FILE).predict(cars), original, rtol=1e-6)


def test_browser_app_does_not_load_scikit_learn():
    if not (ARTIFACTS_DIR / LIGHT_MODEL_FILE).exists():
        pytest.skip("the chosen model is not an SVR")
    code = "import sys; from car_price.predict import Estimator; Estimator().model; import app_pages.shared; "
    code += "assert not {'sklearn', 'altair'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
