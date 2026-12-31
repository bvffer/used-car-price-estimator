"""The models that training compares. All of them learn the logarithm of the price."""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from car_price.config import RANDOM_STATE
from car_price.features import CategoryTable, scaled_table, tree_table
from car_price.kernel import CenteredKernelRidge


class CatBoost(CatBoostRegressor):
    """CatBoost that finds the category columns itself, so scikit-learn can copy it."""

    def fit(self, X, y):
        return super().fit(X, y, cat_features=list(X.select_dtypes("category").columns))


def to_dense(table):
    return table.toarray()


def dense_table() -> Pipeline:
    """The scaled table for models that cannot read compressed (sparse) tables."""
    return Pipeline([("table", scaled_table()), ("dense", FunctionTransformer(to_dense, accept_sparse=True))])


@dataclass(frozen=True)
class Candidate:
    """A model to test. `search` lists the settings to try if it reaches the final round."""

    name: str
    family: str
    table: Callable[[], BaseEstimator]
    regressor: Callable[[], BaseEstimator]
    search: dict[str, list] = field(default_factory=dict)

    def build(self, **settings) -> TransformedTargetRegressor:
        pipeline = Pipeline([("features", self.table()), ("regressor", self.regressor().set_params(**settings))])
        return TransformedTargetRegressor(regressor=pipeline, func=np.log, inverse_func=np.exp)


R = RANDOM_STATE
LINEAR, NEIGHBORS, TREES, BOOSTING, KERNEL, NEURAL = (
    "Linear", "Neighbors", "Trees", "Boosting", "Kernel", "Neural network",
)

CANDIDATES = [
    Candidate("Always the middle price", "Baseline", scaled_table, lambda: DummyRegressor(strategy="median")),
    Candidate("Linear regression", LINEAR, scaled_table, LinearRegression),
    Candidate("Ridge", LINEAR, scaled_table, lambda: Ridge(alpha=1.0), {"alpha": [0.3, 1.0, 3.0]}),
    Candidate("Lasso", LINEAR, scaled_table, lambda: Lasso(alpha=0.0003, max_iter=5000)),
    Candidate("Elastic net", LINEAR, scaled_table, lambda: ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=5000)),
    Candidate("Bayesian ridge", LINEAR, dense_table, BayesianRidge),
    Candidate("Huber regression", LINEAR, scaled_table, lambda: HuberRegressor(max_iter=2000)),
    Candidate("Linear SVR", LINEAR, scaled_table, lambda: LinearSVR(C=1.0, max_iter=20_000, random_state=R)),
    Candidate(
        "Nearest neighbors", NEIGHBORS, scaled_table, lambda: KNeighborsRegressor(7, weights="distance"),
        {"n_neighbors": [5, 7, 10]},
    ),
    Candidate("Decision tree", TREES, tree_table,
              lambda: DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=R)),
    Candidate("Bagged trees", TREES, tree_table, lambda: BaggingRegressor(n_estimators=100, n_jobs=-1, random_state=R)),
    Candidate("Random forest", TREES, tree_table,
              lambda: RandomForestRegressor(300, max_features=0.4, min_samples_leaf=2, n_jobs=-1, random_state=R)),
    Candidate("Extra trees", TREES, tree_table,
              lambda: ExtraTreesRegressor(300, max_features=0.5, min_samples_leaf=2, n_jobs=-1, random_state=R)),
    Candidate("AdaBoost", BOOSTING, tree_table,
              lambda: AdaBoostRegressor(DecisionTreeRegressor(max_depth=8), n_estimators=100, random_state=R)),
    Candidate("Gradient boosting", BOOSTING, tree_table,
              lambda: GradientBoostingRegressor(
                  n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, max_features=0.3, random_state=R)),
    Candidate(
        "Histogram boosting", BOOSTING, CategoryTable,
        lambda: HistGradientBoostingRegressor(
            categorical_features="from_dtype", learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
            l2_regularization=5, random_state=R),
        {"max_leaf_nodes": [15, 31], "l2_regularization": [5, 20]},
    ),
    Candidate(
        "XGBoost", BOOSTING, CategoryTable,
        lambda: XGBRegressor(
            n_estimators=1000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5,
            enable_categorical=True, random_state=R),
        {"max_depth": [4, 6], "colsample_bytree": [0.3, 0.5]},
    ),
    Candidate(
        "LightGBM", BOOSTING, CategoryTable,
        lambda: LGBMRegressor(
            n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=10, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, verbose=-1, random_state=R),
        {"num_leaves": [15, 31], "colsample_bytree": [0.3, 0.5]},
    ),
    Candidate("CatBoost", BOOSTING, CategoryTable,
              lambda: CatBoost(
                  iterations=800, learning_rate=0.08, depth=6, verbose=0, allow_writing_files=False, random_seed=R)),
    Candidate(
        "Kernel ridge", KERNEL, scaled_table, CenteredKernelRidge,
        {"alpha": [0.03, 0.1, 0.3], "gamma": [0.003, 0.006, 0.01]},
    ),
    Candidate(
        "SVR", KERNEL, scaled_table, lambda: SVR(C=10, gamma=0.01, epsilon=0.05, cache_size=500),
        {"C": [3, 10, 30], "gamma": [0.003, 0.006, 0.01], "epsilon": [0.03, 0.05, 0.1]},
    ),
    # A network learns badly from numbers far from zero, so it also gets the log price scaled.
    Candidate("Neural network", NEURAL, scaled_table,
              lambda: TransformedTargetRegressor(
                  MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=0.002, max_iter=300,
                               early_stopping=True, random_state=R),
                  transformer=StandardScaler())),
]
