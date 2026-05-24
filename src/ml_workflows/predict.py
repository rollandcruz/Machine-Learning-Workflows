from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ml_workflows.artifacts import load_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch predictions with a saved model artifact.")
    parser.add_argument("--model", default="models/heart_model.joblib", help="Path to model artifact.")
    parser.add_argument("--input", required=True, help="CSV file containing feature rows.")
    parser.add_argument("--output", required=True, help="CSV output path for predictions.")
    return parser.parse_args()


def predict_dataframe(model_path: str | Path, data: pd.DataFrame) -> pd.DataFrame:
    artifact = load_artifact(model_path)
    prediction_data = data.drop(columns=[artifact.target_column], errors="ignore")
    missing_columns = sorted(set(artifact.feature_columns) - set(prediction_data.columns))
    if missing_columns:
        raise ValueError(f"Input data is missing required feature columns: {missing_columns}")

    ordered = prediction_data[artifact.feature_columns]
    output = data.copy()
    output["prediction"] = artifact.pipeline.predict(ordered)
    output["prediction_probability"] = artifact.pipeline.predict_proba(ordered)[:, 1]
    return output


def main() -> None:
    args = parse_args()
    input_data = pd.read_csv(args.input)
    predictions = predict_dataframe(args.model, input_data)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    print(f"Saved predictions: {output_path}")


if __name__ == "__main__":
    main()

