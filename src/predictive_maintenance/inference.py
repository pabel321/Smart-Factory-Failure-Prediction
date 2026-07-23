from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .constants import RAW_FEATURES
from .explain import explain_binary_prediction


class ModelNotReadyError(RuntimeError):
    pass


class MaintenancePredictor:
    def __init__(self, model_dir: str | Path | None = None):
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))
        self.binary_path = self.model_dir / "binary_model.joblib"
        self.type_path = self.model_dir / "failure_type_model.joblib"
        self.metadata_path = self.model_dir / "metadata.joblib"
        self.background_path = self.model_dir / "explanation_background.joblib"
        self.binary_model = None
        self.type_model = None
        self.explanation_background = None
        self.metadata: dict[str, Any] = {}
        self.reload()

    @property
    def ready(self) -> bool:
        return self.binary_model is not None and self.type_model is not None

    def reload(self) -> None:
        self.binary_model = joblib.load(self.binary_path) if self.binary_path.exists() else None
        self.type_model = joblib.load(self.type_path) if self.type_path.exists() else None
        self.metadata = joblib.load(self.metadata_path) if self.metadata_path.exists() else {}
        self.explanation_background = (
            joblib.load(self.background_path) if self.background_path.exists() else None
        )

    def _require_ready(self) -> None:
        if not self.ready:
            raise ModelNotReadyError(
                "Trained model artifacts are missing. Run `python -m predictive_maintenance.train "
                "--config config/default.yaml` first."
            )

    @staticmethod
    def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in RAW_FEATURES if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        clean = frame[RAW_FEATURES].copy()
        clean["Type"] = clean["Type"].astype(str).str.upper()
        invalid_types = sorted(set(clean["Type"]) - {"L", "M", "H"})
        if invalid_types:
            raise ValueError(f"Type must be one of L, M or H; received {invalid_types}")
        return clean

    def predict(self, frame: pd.DataFrame, include_explanation: bool = False) -> list[dict[str, Any]]:
        self._require_ready()
        clean = self.validate_frame(frame)
        probabilities = self.binary_model.predict_proba(clean)[:, 1]
        threshold = float(self.metadata.get("prediction_threshold", 0.5))
        binary_labels = (probabilities >= threshold).astype(int)
        type_predictions = self.type_model.predict(clean)
        type_probabilities = self.type_model.predict_proba(clean)

        results = []
        for index in range(len(clean)):
            best_type_index = int(np.argmax(type_probabilities[index]))
            result = {
                "failure_risk": float(probabilities[index]),
                "failure_prediction": int(binary_labels[index]),
                "status": "Failure risk" if binary_labels[index] else "Normal operation",
                "predicted_failure_type": str(type_predictions[index]),
                "failure_type_confidence": float(type_probabilities[index, best_type_index]),
                "prediction_threshold": threshold,
            }
            if include_explanation:
                result["top_drivers"] = explain_binary_prediction(
                    self.binary_model,
                    clean.iloc[[index]],
                    background=self.explanation_background,
                    top_n=6,
                )
            results.append(result)
        return results
