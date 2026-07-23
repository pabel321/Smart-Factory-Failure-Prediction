from __future__ import annotations

from typing import Any
import warnings

import numpy as np
import pandas as pd


def transformed_feature_names(pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]


def _transform(pipeline, frame: pd.DataFrame) -> np.ndarray:
    engineered = pipeline.named_steps["features"].transform(frame)
    transformed = pipeline.named_steps["preprocessor"].transform(engineered)
    return np.asarray(transformed, dtype=float)


def explain_binary_prediction(
    pipeline,
    frame: pd.DataFrame,
    background: pd.DataFrame | None = None,
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Return local SHAP drivers for one record.

    TreeExplainer is used for supported tree estimators. For other models, a
    model-agnostic SHAP explainer is used with a small background sample.
    """
    if len(frame) != 1:
        raise ValueError("Local explanation requires exactly one row.")
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError("SHAP is not installed. Run `pip install shap`.") from exc

    names = transformed_feature_names(pipeline)
    model = pipeline.named_steps["model"]
    x = _transform(pipeline, frame)

    tree_like = model.__class__.__name__ in {
        "RandomForestClassifier",
        "XGBClassifier",
        "HistGradientBoostingClassifier",
    }
    values = None
    if tree_like:
        try:
            explainer = shap.TreeExplainer(model)
            raw = explainer.shap_values(x)
            if isinstance(raw, list):
                values = np.asarray(raw[-1])[0]
            else:
                raw = np.asarray(raw)
                if raw.ndim == 3:
                    values = raw[0, :, -1]
                else:
                    values = raw[0]
        except Exception as exc:
            warnings.warn(f"Tree SHAP failed; using model-agnostic SHAP: {exc}", stacklevel=2)

    if values is None:
        if background is None:
            background = pd.concat([frame] * 20, ignore_index=True)
        background_array = _transform(pipeline, background.head(100))
        def predict_positive(values):
            return model.predict_proba(values)[:, 1]

        explainer = shap.Explainer(predict_positive, background_array)
        values = np.asarray(explainer(x).values)[0]

    pairs = sorted(zip(names, values), key=lambda item: abs(float(item[1])), reverse=True)[:top_n]
    return [
        {
            "feature": name,
            "shap_value": float(value),
            "direction": "increases risk" if value > 0 else "decreases risk",
        }
        for name, value in pairs
    ]
