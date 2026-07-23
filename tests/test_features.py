import pandas as pd

from predictive_maintenance.features import MaintenanceFeatureEngineer


def test_feature_engineering_creates_expected_columns():
    frame = pd.DataFrame([{
        "Type": "L",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100,
    }])
    transformed = MaintenanceFeatureEngineer().fit_transform(frame)
    assert transformed.loc[0, "Temperature difference [K]"] == 10.0
    assert transformed.loc[0, "Torque-wear interaction"] == 4000.0
    assert "Mechanical power proxy" in transformed.columns
