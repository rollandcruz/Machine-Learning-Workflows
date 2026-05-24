from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_workflows.artifacts import ModelArtifact, save_artifact
from ml_workflows.config import TrainConfig


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))


def split_features_target(data: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    if target_column not in data.columns:
        raise ValueError(f"Target column '{target_column}' was not found in dataset")
    features = data.drop(columns=[target_column])
    target = data[target_column]
    return features, target


def build_pipeline(config: TrainConfig, feature_columns: list[str]) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                feature_columns,
            )
        ],
        remainder="drop",
    )
    classifier = RandomForestClassifier(
        n_estimators=config.model.n_estimators,
        max_depth=config.model.max_depth,
        min_samples_leaf=config.model.min_samples_leaf,
        class_weight=config.model.class_weight,
        random_state=config.random_state,
        n_jobs=config.model.n_jobs,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def evaluate_model(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }


def train_from_config(config: TrainConfig) -> ModelArtifact:
    data = load_dataset(config.data_path)
    features, target = split_features_target(data, config.target_column)
    feature_columns = list(features.columns)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=target,
    )

    pipeline = build_pipeline(config, feature_columns)
    pipeline.fit(x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test)

    artifact = ModelArtifact(
        pipeline=pipeline,
        feature_columns=feature_columns,
        target_column=config.target_column,
        metrics=metrics,
    )
    save_artifact(artifact, config.model_output_path)
    write_metrics(metrics, config.metrics_output_path)
    return artifact


def write_metrics(metrics: dict[str, float], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
