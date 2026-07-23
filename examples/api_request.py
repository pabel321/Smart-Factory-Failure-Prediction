import json
import requests

payload = {
    "records": [
        {
            "Type": "L",
            "Air temperature [K]": 300.1,
            "Process temperature [K]": 309.2,
            "Rotational speed [rpm]": 1390,
            "Torque [Nm]": 56.7,
            "Tool wear [min]": 205,
        }
    ],
    "include_explanation": False,
}

response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=30)
print(response.status_code)
print(json.dumps(response.json(), indent=2))
