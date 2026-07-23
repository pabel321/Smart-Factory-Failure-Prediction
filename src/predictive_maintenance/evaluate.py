from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report

from .config import load_config
from .data import load_dataset, split_dataset
from .metrics import binary_metrics, multiclass_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved predictive-maintenance models.")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    frame = load_dataset(config["data"]["raw_csv"])
    splits = split_dataset(
        frame,
        test_size=float(config["data"].get("test_size", 0.2)),
        validation_size=float(config["data"].get("validation_size", 0.2)),
        random_state=int(config["project"].get("random_state", 42)),
    )
    model_dir = Path(config["artifacts"].get("model_dir", "models"))
    binary = joblib.load(model_dir / "binary_model.joblib")
    failure_type = joblib.load(model_dir / "failure_type_model.joblib")
    metadata = joblib.load(model_dir / "metadata.joblib")
    probabilities = binary.predict_proba(splits["X_test"])[:, 1]
    type_predictions = failure_type.predict(splits["X_test"])
    report = {
        "binary": binary_metrics(
            splits["yb_test"], probabilities, metadata.get("prediction_threshold", 0.5)
        ),
        "failure_type": multiclass_metrics(splits["yt_test"], type_predictions),
        "failure_type_details": classification_report(
            splits["yt_test"], type_predictions, output_dict=True, zero_division=0
        ),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
