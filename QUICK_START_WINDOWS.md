# Windows quick start

## 1. Extract the ZIP

Right-click the downloaded ZIP and choose **Extract All**.

## 2. Open PowerShell in the folder

Open the extracted folder, click the address bar, type `powershell`, and press Enter.

## 3. Create the Python environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## 4. Download data and train

```powershell
python scripts/download_data.py
python -m predictive_maintenance.train --config config/default.yaml
```

## 5. Open the app

```powershell
streamlit run src/predictive_maintenance/app.py
```

## 6. Test the project

```powershell
pytest
```

## Fast software-only test

When you only want to verify that the project runs:

```powershell
python -m predictive_maintenance.train --config config/default.yaml --demo-data
```

Train again using the real UCI dataset before publishing performance results.
