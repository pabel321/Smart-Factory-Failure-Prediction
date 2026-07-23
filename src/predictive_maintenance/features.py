from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .constants import RAW_FEATURES

ENGINEERED_FEATURES = [
    "Temperature difference [K]",
    "Mechanical power proxy",
    "Torque-wear interaction",
    "Wear-temperature interaction",
]


class MaintenanceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-inspired predictive-maintenance features.

    The transformer accepts a DataFrame and returns a DataFrame, making it safe
    to place at the beginning of a scikit-learn Pipeline.
    """

    def fit(self, X: pd.DataFrame, y=None):
        self._validate(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        frame = X.loc[:, RAW_FEATURES].copy()
        frame["Temperature difference [K]"] = (
            frame["Process temperature [K]"] - frame["Air temperature [K]"]
        )
        angular_speed = frame["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
        frame["Mechanical power proxy"] = frame["Torque [Nm]"] * angular_speed
        frame["Torque-wear interaction"] = frame["Torque [Nm]"] * frame["Tool wear [min]"]
        frame["Wear-temperature interaction"] = (
            frame["Tool wear [min]"] * frame["Process temperature [K]"]
        )
        return frame

    @staticmethod
    def _validate(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("MaintenanceFeatureEngineer requires a pandas DataFrame.")
        missing = [column for column in RAW_FEATURES if column not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
