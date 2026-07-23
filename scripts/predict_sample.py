import json
import pandas as pd

from predictive_maintenance.inference import MaintenancePredictor


sample = pd.DataFrame([{
    "Type": "L",
    "Air temperature [K]": 300.1,
    "Process temperature [K]": 309.2,
    "Rotational speed [rpm]": 1390,
    "Torque [Nm]": 56.7,
    "Tool wear [min]": 205,
}])

predictor = MaintenancePredictor()
print(json.dumps(predictor.predict(sample, include_explanation=True), indent=2))
