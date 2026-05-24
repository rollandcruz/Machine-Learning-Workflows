from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException

from ml_workflows.artifacts import ModelArtifact, load_artifact
from ml_workflows.schemas import PredictionRequest, PredictionResponse


def create_app(model_path: str | Path) -> FastAPI:
    artifact = load_artifact(model_path)
    app = FastAPI(title="Scalable ML Workflow API", version="0.1.0")
    app.state.artifact = artifact

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        artifact: ModelArtifact = app.state.artifact
        row = payload.model_dump()
        missing = sorted(set(artifact.feature_columns) - set(row))
        if missing:
            raise HTTPException(status_code=400, detail=f"Missing feature columns: {missing}")

        frame = pd.DataFrame([{column: row[column] for column in artifact.feature_columns}])
        prediction = int(artifact.pipeline.predict(frame)[0])
        probability = float(artifact.pipeline.predict_proba(frame)[0, 1])
        return PredictionResponse(
            prediction=prediction,
            prediction_probability=probability,
            model_metrics=artifact.metrics,
        )

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the saved model artifact with FastAPI.")
    parser.add_argument("--model", default="models/heart_model.joblib", help="Path to model artifact.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", default=8000, type=int, help="Port to bind.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.model)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
