from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 300
    max_depth: int | None = None
    min_samples_leaf: int = 2
    class_weight: str | None = "balanced"
    n_jobs: int = 1


@dataclass(frozen=True)
class TrainConfig:
    data_path: Path
    target_column: str
    model_output_path: Path
    metrics_output_path: Path
    test_size: float = 0.2
    random_state: int = 42
    model: ModelConfig = ModelConfig()


def load_train_config(path: str | Path) -> TrainConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file)

    model_raw = raw.get("model", {}) or {}
    return TrainConfig(
        data_path=Path(raw["data_path"]),
        target_column=raw["target_column"],
        model_output_path=Path(raw["model_output_path"]),
        metrics_output_path=Path(raw["metrics_output_path"]),
        test_size=float(raw.get("test_size", 0.2)),
        random_state=int(raw.get("random_state", 42)),
        model=ModelConfig(**model_raw),
    )
