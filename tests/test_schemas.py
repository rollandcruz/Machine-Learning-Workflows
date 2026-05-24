from __future__ import annotations

import pytest
from pydantic import ValidationError

from ml_workflows.schemas import HEART_FEATURE_COLUMNS, PredictionRequest


def valid_payload() -> dict[str, float]:
    return {
        "age": 52,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 212,
        "fbs": 0,
        "restecg": 1,
        "thalach": 168,
        "exang": 0,
        "oldpeak": 1,
        "slope": 2,
        "ca": 2,
        "thal": 3,
    }


def test_prediction_request_validates_expected_features() -> None:
    payload = PredictionRequest.model_validate(valid_payload())

    assert payload.age == 52
    assert set(payload.model_dump()) == set(HEART_FEATURE_COLUMNS)


def test_prediction_request_rejects_extra_fields() -> None:
    payload = valid_payload()
    payload["unexpected"] = 1

    with pytest.raises(ValidationError):
        PredictionRequest.model_validate(payload)

