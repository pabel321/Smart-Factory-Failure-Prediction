from predictive_maintenance.data import make_demo_dataset
from predictive_maintenance.models import build_binary_pipeline


def test_binary_pipeline_smoke():
    frame = make_demo_dataset(500, random_state=2)
    X = frame[[
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ]]
    y = frame["Machine failure"]
    model = build_binary_pipeline("logistic_regression", random_state=2)
    model.fit(X, y)
    probabilities = model.predict_proba(X.head(4))[:, 1]
    assert len(probabilities) == 4
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
