from __future__ import annotations

import argparse

from ml_workflows.config import load_train_config
from ml_workflows.pipeline import train_from_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the heart disease classifier workflow.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the YAML config file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_train_config(args.config)
    artifact = train_from_config(config)
    print(f"Saved model: {config.model_output_path}")
    print(f"Saved metrics: {config.metrics_output_path}")
    print(f"Metrics: {artifact.metrics}")


if __name__ == "__main__":
    main()

