from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .constants import CATEGORICAL_FEATURES, NUMERIC_RAW_FEATURES
from .features import ENGINEERED_FEATURES, MaintenanceFeatureEngineer

NUMERIC_MODEL_FEATURES = NUMERIC_RAW_FEATURES + ENGINEERED_FEATURES


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_MODEL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_binary_pipeline(name: str, random_state: int = 42, scale_pos_weight: float = 1.0):
    name = name.lower()
    if name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=True)
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=350,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=False)
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=False)
    elif name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install xgboost to train the xgboost model.") from exc
        estimator = XGBClassifier(
            n_estimators=350,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=max(float(scale_pos_weight), 1.0),
            n_jobs=-1,
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=False)
    else:
        raise ValueError(f"Unknown binary model: {name}")

    return Pipeline(
        [
            ("features", MaintenanceFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def build_multiclass_pipeline(name: str, random_state: int = 42):
    name = name.lower()
    if name == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2500,
            class_weight="balanced",
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=True)
    elif name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
        preprocessor = build_preprocessor(scale_numeric=False)
    else:
        raise ValueError(f"Unknown multiclass model: {name}")

    return Pipeline(
        [
            ("features", MaintenanceFeatureEngineer()),
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
