from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class ModelArtifact:
    pipeline: Pipeline
    feature_columns: list[str]
    target_column: str
    metrics: dict[str, float]


def save_artifact(artifact: ModelArtifact, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)


def load_artifact(path: str | Path) -> ModelArtifact:
    artifact = joblib.load(Path(path))
    if not isinstance(artifact, ModelArtifact):
        raise TypeError(f"Expected ModelArtifact, got {type(artifact).__name__}")
    return artifact

