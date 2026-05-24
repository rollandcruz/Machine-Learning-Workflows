from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ml_workflows.artifacts import load_artifact
from ml_workflows.schemas import HEART_FEATURE_COLUMNS, PredictionRequest


DEFAULT_MODEL_PATH = Path("models/heart_model.joblib")


def load_model(model_path: Path):
    return load_artifact(model_path)


def main() -> None:
    st.set_page_config(page_title="ML Workflow Predictor", page_icon="ML", layout="centered")
    st.title("Machine Learning Engineering Predictor")

    model_path = Path(st.sidebar.text_input("Model artifact", str(DEFAULT_MODEL_PATH)))
    if not model_path.exists():
        st.error(f"Model artifact not found: {model_path}")
        st.stop()

    artifact = load_model(model_path)
    st.sidebar.metric("Model F1", artifact.metrics.get("f1", 0.0))
    st.sidebar.metric("ROC AUC", artifact.metrics.get("roc_auc", 0.0))

    with st.form("prediction_form"):
        values = {
            "age": st.number_input("Age", min_value=1.0, max_value=120.0, value=52.0),
            "sex": st.selectbox("Sex", [0.0, 1.0], index=1),
            "cp": st.selectbox("Chest pain type", [0.0, 1.0, 2.0, 3.0]),
            "trestbps": st.number_input("Resting blood pressure", value=125.0),
            "chol": st.number_input("Cholesterol", value=212.0),
            "fbs": st.selectbox("Fasting blood sugar > 120", [0.0, 1.0]),
            "restecg": st.selectbox("Resting ECG", [0.0, 1.0, 2.0], index=1),
            "thalach": st.number_input("Maximum heart rate", value=168.0),
            "exang": st.selectbox("Exercise induced angina", [0.0, 1.0]),
            "oldpeak": st.number_input("ST depression", value=1.0),
            "slope": st.selectbox("Slope", [0.0, 1.0, 2.0], index=2),
            "ca": st.selectbox("Major vessels", [0.0, 1.0, 2.0, 3.0, 4.0], index=2),
            "thal": st.selectbox("Thalassemia", [0.0, 1.0, 2.0, 3.0], index=3),
        }
        submitted = st.form_submit_button("Predict")

    if submitted:
        payload = PredictionRequest.model_validate(values)
        frame = pd.DataFrame([{column: getattr(payload, column) for column in HEART_FEATURE_COLUMNS}])
        prediction = int(artifact.pipeline.predict(frame)[0])
        probability = float(artifact.pipeline.predict_proba(frame)[0, 1])
        st.metric("Prediction", prediction)
        st.metric("Class 1 probability", f"{probability:.3f}")


if __name__ == "__main__":
    main()

