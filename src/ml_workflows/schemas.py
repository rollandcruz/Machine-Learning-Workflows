from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


HEART_FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


class PredictionResponse(BaseModel):
    prediction: int = Field(description="Predicted target class.")
    prediction_probability: float = Field(description="Probability for class 1.")
    model_metrics: dict[str, float]

