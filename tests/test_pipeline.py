from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml_workflows.config import ModelConfig, TrainConfig
from ml_workflows.pipeline import split_features_target, train_from_config


def test_split_features_target_removes_target_column() -> None:
    data = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})

    features, target = split_features_target(data, "target")

    assert list(features.columns) == ["feature"]
    assert target.tolist() == [0, 1]


def test_train_from_config_writes_artifacts(tmp_path: Path) -> None:
    dataset = tmp_path / "heart.csv"
    data = pd.DataFrame(
        {
            "age": [52, 53, 70, 61, 62, 58, 44, 45, 50, 57, 64, 49],
            "sex": [1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "cp": [0, 0, 0, 0, 1, 2, 1, 0, 2, 1, 2, 0],
            "trestbps": [125, 140, 145, 148, 138, 120, 108, 115, 129, 124, 140, 130],
            "chol": [212, 203, 174, 203, 294, 284, 141, 260, 196, 261, 313, 266],
            "fbs": [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            "restecg": [1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1],
            "thalach": [168, 155, 125, 161, 106, 160, 175, 185, 163, 141, 133, 171],
            "exang": [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "oldpeak": [1.0, 3.1, 2.6, 0.0, 1.9, 1.8, 0.6, 0.0, 0.0, 0.3, 0.2, 0.6],
            "slope": [2, 0, 0, 2, 1, 1, 1, 2, 2, 1, 2, 2],
            "ca": [2, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0],
            "thal": [3, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3, 2],
            "target": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        }
    )
    data.to_csv(dataset, index=False)
    config = TrainConfig(
        data_path=dataset,
        target_column="target",
        model_output_path=tmp_path / "model.joblib",
        metrics_output_path=tmp_path / "metrics.json",
        test_size=0.25,
        random_state=7,
        model=ModelConfig(n_estimators=10, min_samples_leaf=1),
    )

    artifact = train_from_config(config)

    assert config.model_output_path.exists()
    assert config.metrics_output_path.exists()
    assert artifact.feature_columns == [column for column in data.columns if column != "target"]
    assert set(artifact.metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}

