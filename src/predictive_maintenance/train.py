from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from .config import load_config
from .data import load_dataset, make_demo_dataset, split_dataset
from .drift import create_reference_profile
from .metrics import binary_metrics, multiclass_metrics
from .models import build_binary_pipeline, build_multiclass_pipeline
from .utils import write_json


def _start_mlflow(config: dict):
    try:
        import mlflow
    except ImportError:
        return None
    uri = config["artifacts"].get("mlflow_tracking_uri", "file:./mlruns")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config["project"].get("experiment_name", "predictive-maintenance"))
    return mlflow


def _log_run(mlflow_module, run_name: str, params: dict, metrics: dict):
    if mlflow_module is None:
        return
    try:
        with mlflow_module.start_run(run_name=run_name):
            mlflow_module.log_params(params)
            mlflow_module.log_metrics(metrics)
    except Exception as exc:
        warnings.warn(f"MLflow logging skipped: {exc}", stacklevel=2)


def _save_confusion_matrix(model, X, y, path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = model.predict(X)
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y, predictions, ax=axis, xticks_rotation=45)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def train(config_path: str, demo_data: bool = False) -> dict:
    config = load_config(config_path)
    random_state = int(config["project"].get("random_state", 42))
    if demo_data:
        frame = make_demo_dataset(n_rows=1600, random_state=random_state)
    else:
        frame = load_dataset(config["data"]["raw_csv"])

    splits = split_dataset(
        frame,
        test_size=float(config["data"].get("test_size", 0.2)),
        validation_size=float(config["data"].get("validation_size", 0.2)),
        random_state=random_state,
    )
    model_dir = Path(config["artifacts"].get("model_dir", "models"))
    report_dir = Path(config["artifacts"].get("report_dir", "reports"))
    model_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "figures").mkdir(parents=True, exist_ok=True)

    positives = max(int(splits["yb_train"].sum()), 1)
    negatives = max(int((splits["yb_train"] == 0).sum()), 1)
    scale_pos_weight = negatives / positives
    selection_metric = config["training"].get("selection_metric", "average_precision")
    threshold = float(config["training"].get("prediction_threshold", 0.5))
    mlflow_module = _start_mlflow(config)

    binary_rows = []
    binary_candidates = {}
    for model_name in config["training"].get("models", []):
        pipeline = build_binary_pipeline(model_name, random_state, scale_pos_weight)
        pipeline.fit(splits["X_train"], splits["yb_train"])
        probabilities = pipeline.predict_proba(splits["X_val"])[:, 1]
        metrics = binary_metrics(splits["yb_val"], probabilities, threshold)
        binary_rows.append({"model": model_name, **metrics})
        binary_candidates[model_name] = pipeline
        _log_run(
            mlflow_module,
            f"binary-{model_name}",
            {"task": "binary", "model": model_name, "threshold": threshold},
            metrics,
        )

    binary_results = pd.DataFrame(binary_rows).sort_values(selection_metric, ascending=False)
    best_binary_name = str(binary_results.iloc[0]["model"])
    best_binary = binary_candidates[best_binary_name]
    X_binary_full = pd.concat([splits["X_train"], splits["X_val"]])
    y_binary_full = pd.concat([splits["yb_train"], splits["yb_val"]])
    best_binary.fit(X_binary_full, y_binary_full)
    binary_test_probabilities = best_binary.predict_proba(splits["X_test"])[:, 1]
    binary_test_metrics = binary_metrics(splits["yb_test"], binary_test_probabilities, threshold)

    multiclass_rows = []
    multiclass_candidates = {}
    for model_name in config["training"].get("multiclass_models", []):
        pipeline = build_multiclass_pipeline(model_name, random_state)
        pipeline.fit(splits["X_train"], splits["yt_train"])
        predictions = pipeline.predict(splits["X_val"])
        metrics = multiclass_metrics(splits["yt_val"], predictions)
        multiclass_rows.append({"model": model_name, **metrics})
        multiclass_candidates[model_name] = pipeline
        _log_run(
            mlflow_module,
            f"failure-type-{model_name}",
            {"task": "multiclass", "model": model_name},
            metrics,
        )

    multiclass_results = pd.DataFrame(multiclass_rows).sort_values("macro_f1", ascending=False)
    best_type_name = str(multiclass_results.iloc[0]["model"])
    best_type = multiclass_candidates[best_type_name]
    X_type_full = pd.concat([splits["X_train"], splits["X_val"]])
    y_type_full = pd.concat([splits["yt_train"], splits["yt_val"]])
    best_type.fit(X_type_full, y_type_full)
    type_test_predictions = best_type.predict(splits["X_test"])
    type_test_metrics = multiclass_metrics(splits["yt_test"], type_test_predictions)

    joblib.dump(best_binary, model_dir / "binary_model.joblib")
    joblib.dump(best_type, model_dir / "failure_type_model.joblib")
    background_rows = X_binary_full.sample(
        n=min(100, len(X_binary_full)), random_state=random_state
    )
    joblib.dump(background_rows, model_dir / "explanation_background.joblib")
    metadata = {
        "best_binary_model": best_binary_name,
        "best_failure_type_model": best_type_name,
        "prediction_threshold": threshold,
        "binary_test_metrics": binary_test_metrics,
        "failure_type_test_metrics": type_test_metrics,
        "trained_with_demo_data": bool(demo_data),
        "training_rows": int(len(X_binary_full)),
    }
    joblib.dump(metadata, model_dir / "metadata.joblib")

    binary_results.to_csv(report_dir / "binary_model_comparison.csv", index=False)
    multiclass_results.to_csv(report_dir / "failure_type_model_comparison.csv", index=False)
    write_json(metadata, report_dir / "test_metrics.json")
    write_json(
        classification_report(splits["yt_test"], type_test_predictions, output_dict=True, zero_division=0),
        report_dir / "failure_type_classification_report.json",
    )
    create_reference_profile(X_binary_full, model_dir / "reference_profile.json")
    _save_confusion_matrix(
        best_binary,
        splits["X_test"],
        splits["yb_test"],
        report_dir / "figures" / "binary_confusion_matrix.png",
        "Binary Failure Prediction",
    )
    _save_confusion_matrix(
        best_type,
        splits["X_test"],
        splits["yt_test"],
        report_dir / "figures" / "failure_type_confusion_matrix.png",
        "Failure Type Prediction",
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train predictive-maintenance models.")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--demo-data",
        action="store_true",
        help="Train on generated demo data. Do not report these metrics as portfolio results.",
    )
    args = parser.parse_args()
    metadata = train(args.config, demo_data=args.demo_data)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
