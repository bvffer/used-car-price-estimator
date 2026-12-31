"""Kept apart from models.py so the app can load the trained model without the boosting libraries."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.kernel_ridge import KernelRidge


class CenteredKernelRidge(RegressorMixin, BaseEstimator):
    """Kernel ridge has no intercept, so the average is removed first and added back after."""

    def __init__(self, alpha: float = 0.1, gamma: float = 0.01) -> None:
        self.alpha = alpha
        self.gamma = gamma

    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        self.model_ = KernelRidge(kernel="rbf", alpha=self.alpha, gamma=self.gamma).fit(X, np.asarray(y) - self.mean_)
        return self

    def predict(self, X):
        return self.model_.predict(X) + self.mean_
