install:
	python -m pip install -e .

install-dev:
	python -m pip install -e ".[dev]"

download:
	python scripts/download_data.py

train:
	python -m predictive_maintenance.train --config config/default.yaml

test:
	pytest

api:
	uvicorn predictive_maintenance.api:app --reload --port 8000

app:
	streamlit run src/predictive_maintenance/app.py

mlflow:
	mlflow ui --backend-store-uri ./mlruns --port 5000

drift-demo:
	python scripts/generate_drift_report.py --demo
