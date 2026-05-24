from __future__ import annotations

from pathlib import Path

import pytest

from ml_workflows.flask_app import create_app


MODEL_PATH = Path("models/heart_model.joblib")


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model artifact has not been trained yet")
def test_flask_health_endpoint() -> None:
    app = create_app(MODEL_PATH)

    response = app.test_client().get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}

