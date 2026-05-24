from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from pydantic import ValidationError

from ml_workflows.artifacts import ModelArtifact, load_artifact
from ml_workflows.schemas import PredictionRequest, PredictionResponse


def create_app(model_path: str | Path) -> Flask:
    app = Flask(__name__)
    app.config["MODEL_ARTIFACT"] = load_artifact(model_path)

    @app.get("/health")
    def health() -> tuple[dict[str, str], int]:
        return {"status": "ok"}, 200

    @app.post("/predict")
    def predict() -> tuple[dict[str, object], int]:
        artifact: ModelArtifact = app.config["MODEL_ARTIFACT"]
        payload = request.get_json(silent=True) or {}
        try:
            validated = PredictionRequest.model_validate(payload)
        except ValidationError as error:
            return jsonify({"detail": error.errors()}), 400

        row = validated.model_dump()
        missing = sorted(set(artifact.feature_columns) - set(row))
        if missing:
            return jsonify({"detail": f"Missing feature columns: {missing}"}), 400

        frame = pd.DataFrame([{column: row[column] for column in artifact.feature_columns}])
        response = PredictionResponse(
            prediction=int(artifact.pipeline.predict(frame)[0]),
            prediction_probability=float(artifact.pipeline.predict_proba(frame)[0, 1]),
            model_metrics=artifact.metrics,
        )
        return jsonify(response.model_dump()), 200

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the saved model artifact with Flask.")
    parser.add_argument("--model", default="models/heart_model.joblib", help="Path to model artifact.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind.")
    parser.add_argument("--port", default=5000, type=int, help="Port to bind.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(args.model)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

