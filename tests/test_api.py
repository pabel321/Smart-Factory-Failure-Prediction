from fastapi.testclient import TestClient

from predictive_maintenance.api import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert "model_ready" in response.json()
