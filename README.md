# Smart Factory Failure Prediction with MLOps

An end-to-end machine-learning portfolio project that predicts **machine failure risk** and the most likely **failure type** from industrial sensor readings.

The repository goes beyond a notebook. It includes feature engineering, imbalanced classification, model comparison, SHAP explainability, MLflow tracking, drift detection, a FastAPI service, a Streamlit dashboard, Docker, tests and GitHub Actions.

> **Portfolio and educational use only.** This project must not be the sole basis for safety-critical maintenance decisions.

## What the system predicts

For every machine reading, the system returns:

- Failure probability between 0 and 1
- Binary warning: normal operation or failure risk
- Predicted failure type
- Failure-type confidence
- Optional local SHAP drivers

Example:

```text
Failure risk: 82%
Status: Failure risk
Predicted type: Heat Dissipation Failure
Main drivers: high torque, low temperature difference, high tool wear
```

## Dataset

The project uses the **AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository. It is a synthetic industrial dataset designed to reflect realistic predictive-maintenance signals.

The dataset is downloaded by script and is intentionally not committed to GitHub.

## Architecture

```text
UCI AI4I CSV
    │
    ├── validation and target derivation
    ├── domain feature engineering
    ├── train / validation / test split
    ├── binary model comparison
    │     ├── Logistic Regression
    │     ├── Random Forest
    │     ├── Histogram Gradient Boosting
    │     └── XGBoost
    ├── failure-type model comparison
    ├── MLflow experiment tracking
    ├── saved model artifacts and reference profile
    ├── SHAP explanations
    ├── PSI + KS drift monitoring
    ├── FastAPI
    └── Streamlit dashboard
```

## Engineered features

Besides the original measurements, the pipeline creates:

- Process–air temperature difference
- Mechanical power proxy: torque × angular speed
- Torque–tool-wear interaction
- Tool-wear–temperature interaction

All feature engineering is inside the saved scikit-learn pipeline, preventing training/serving mismatch.

## Project structure

```text
smart-factory-failure-prediction/
├── config/default.yaml
├── data/raw/
├── models/
├── reports/figures/
├── examples/
├── notebooks/
├── scripts/
├── src/predictive_maintenance/
│   ├── api.py
│   ├── app.py
│   ├── data.py
│   ├── drift.py
│   ├── explain.py
│   ├── features.py
│   ├── inference.py
│   ├── models.py
│   └── train.py
├── tests/
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Quick start on Windows

### 1. Open PowerShell in the project folder

```powershell
cd smart-factory-failure-prediction
```

### 2. Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

When PowerShell blocks activation, run once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. Install the project

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 4. Download the dataset

```powershell
python scripts/download_data.py
```

### 5. Train and compare models

```powershell
python -m predictive_maintenance.train --config config/default.yaml
```

Created artifacts:

```text
models/binary_model.joblib
models/failure_type_model.joblib
models/explanation_background.joblib
models/metadata.joblib
models/reference_profile.json
reports/binary_model_comparison.csv
reports/failure_type_model_comparison.csv
reports/test_metrics.json
reports/figures/*.png
```

### 6. Run the dashboard

```powershell
streamlit run src/predictive_maintenance/app.py
```

Open the local address shown in PowerShell, normally `http://localhost:8501`.

### 7. Run the API

```powershell
uvicorn predictive_maintenance.api:app --reload
```

Open API documentation at `http://127.0.0.1:8000/docs`.

## Run without downloading data

This command trains a quick software demonstration on generated data:

```powershell
python -m predictive_maintenance.train --config config/default.yaml --demo-data
```

Do **not** present demo-data metrics as project results. Train on the UCI dataset before adding performance numbers to your CV or README.

## API request

```bash
curl -X POST "http://127.0.0.1:8000/predict"   -H "Content-Type: application/json"   -d @examples/sample_payload.json
```

The API deliberately returns HTTP 503 instead of a fake prediction when trained model files are missing.

## MLflow

Training logs parameters and validation metrics to a local MLflow store.

```powershell
mlflow ui --backend-store-uri .\mlruns --port 5000
```

Then open `http://127.0.0.1:5000`.

## Drift monitoring

Generate a demonstration showing intentional sensor drift:

```powershell
python scripts/generate_drift_report.py --demo
```

Outputs:

```text
reports/drift_report.json
reports/drift_report.html
```

For production-like data:

```powershell
python scripts/generate_drift_report.py --current-csv data/current_readings.csv
```

The project uses Population Stability Index (PSI) for all monitored fields and a Kolmogorov–Smirnov test for numeric fields.

## Tests

```powershell
pytest
```

The tests cover feature engineering, dataset target creation, drift detection, model pipelines, inference safeguards and the API health endpoint.

## Docker

Train locally first so that the model files exist, then run:

```powershell
docker compose up --build
```

- API: `http://localhost:8000/docs`
- Dashboard: `http://localhost:8501`

## Suggested GitHub screenshots

After training, add these images to the README:

1. Streamlit single-machine prediction
2. SHAP top-drivers table
3. MLflow model comparison
4. Binary confusion matrix
5. Drift HTML report

## What to write on your CV

**Smart Factory Predictive Maintenance Platform** — Developed an end-to-end ML system that predicts equipment failure risk and failure category from industrial sensor data. Compared Logistic Regression, Random Forest, Gradient Boosting and XGBoost; handled class imbalance; added SHAP explanations, MLflow experiment tracking, PSI/KS drift monitoring, FastAPI deployment, Docker and CI tests.

## Important limitations

- AI4I is synthetic and does not represent a specific factory.
- Rare failure classes can have unstable metrics.
- Probability calibration should be validated before operational use.
- Maintenance cost and missed-failure cost should determine the final threshold.
- Drift detection indicates distribution change, not necessarily model failure.
- Human engineers must review safety-critical decisions.

See [MODEL_CARD.md](MODEL_CARD.md), [DATA_CARD.md](DATA_CARD.md) and [VALIDATION.md](VALIDATION.md).

## License

Source code: MIT License. Dataset terms remain governed by the UCI dataset page.
