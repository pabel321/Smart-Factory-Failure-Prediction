from pathlib import Path
import joblib
import pandas as pd

from predictive_maintenance.data import make_demo_dataset
from predictive_maintenance.inference import MaintenancePredictor, ModelNotReadyError
from predictive_maintenance.models import build_binary_pipeline, build_multiclass_pipeline


def test_predictor_requires_artifacts(tmp_path: Path):
    predictor = MaintenancePredictor(tmp_path)
    assert predictor.ready is False
    try:
        predictor.predict(pd.DataFrame())
    except ModelNotReadyError:
        pass
    else:
        raise AssertionError("Expected ModelNotReadyError")


def test_predictor_with_small_models(tmp_path: Path):
    frame = make_demo_dataset(800, random_state=3)
    columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]
    X = frame[columns]
    binary = build_binary_pipeline("logistic_regression", random_state=3).fit(
        X, frame["Machine failure"]
    )
    failure_type = build_multiclass_pipeline("logistic_regression", random_state=3).fit(
        X, frame["Failure type"]
    )
    joblib.dump(binary, tmp_path / "binary_model.joblib")
    joblib.dump(failure_type, tmp_path / "failure_type_model.joblib")
    joblib.dump({"prediction_threshold": 0.5}, tmp_path / "metadata.joblib")
    predictor = MaintenancePredictor(tmp_path)
    result = predictor.predict(X.head(1))[0]
    assert 0 <= result["failure_risk"] <= 1
    assert "predicted_failure_type" in result
