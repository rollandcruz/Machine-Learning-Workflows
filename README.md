# Machine Learning Engineering: Production-Ready Applications

This project demonstrates how to build and deploy scalable machine learning workflows
using a real tabular classification dataset, production-oriented validation, automated
tests, API serving, an interactive app, and Docker packaging.

The included workflow uses `data/heart.csv` to train a heart disease classifier.

## What This Project Covers

- Machine learning workflow design for repeatable training and inference
- FastAPI model serving with Pydantic request and response schemas
- Flask model serving with the same Pydantic validation layer
- Streamlit interface for interactive predictions
- Docker images for API and app deployment
- pytest coverage for core workflow and schema behavior

## Project Structure

```text
.
|-- configs/              # Training configuration
|-- data/                 # Input datasets
|-- models/               # Saved model artifacts
|-- reports/              # Metrics and prediction outputs
|-- src/ml_workflows/     # Reusable ML workflow package
|-- tests/                # pytest test suite
|-- Dockerfile            # FastAPI container
|-- Dockerfile.flask      # Flask container
|-- Dockerfile.streamlit  # Streamlit container
|-- pyproject.toml        # Dependencies, package metadata, tooling
`-- README.md
```

## Setup

On Windows, use the `py` launcher if `python` is not on PATH:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -e ".[dev]"
```

## Train The Model

```powershell
py -m ml_workflows.train --config configs/train.yaml
```

This writes:

- `models/heart_model.joblib`
- `reports/metrics.json`

## Batch Prediction

```powershell
py -m ml_workflows.predict --model models/heart_model.joblib --input data/heart.csv --output reports/predictions.csv
```

## FastAPI Application

Start the API:

```powershell
py -m ml_workflows.api --model models/heart_model.joblib --host 127.0.0.1 --port 8000
```

Send a prediction request:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/predict `
  -ContentType "application/json" `
  -Body '{"age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,"thalach":168,"exang":0,"oldpeak":1,"slope":2,"ca":2,"thal":3}'
```

Run that version in PowerShell. If you are using Command Prompt (`cmd.exe`), use a single-line `curl` command instead:

```bat
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"age\":52,\"sex\":1,\"cp\":0,\"trestbps\":125,\"chol\":212,\"fbs\":0,\"restecg\":1,\"thalach\":168,\"exang\":0,\"oldpeak\":1,\"slope\":2,\"ca\":2,\"thal\":3}"
```

## Flask Application

Start the Flask API:

```powershell
py -m ml_workflows.flask_app --model models/heart_model.joblib --host 127.0.0.1 --port 5000
```

The Flask app exposes the same endpoints:

- `GET /health`
- `POST /predict`

## Streamlit Application

Start the interactive app:

```powershell
py -m streamlit run src/ml_workflows/streamlit_app.py
```

## Docker

Build and run the FastAPI image:

```powershell
docker build -t heart-workflow-fastapi .
docker run --rm -p 8000:8000 heart-workflow-fastapi
```

Build and run the Flask image:

```powershell
docker build -f Dockerfile.flask -t heart-workflow-flask .
docker run --rm -p 5000:5000 heart-workflow-flask
```

Build and run the Streamlit image:

```powershell
docker build -f Dockerfile.streamlit -t heart-workflow-streamlit .
docker run --rm -p 8501:8501 heart-workflow-streamlit
```

## Testing And Quality

```powershell
py -m pytest -p no:cacheprovider
py -m ruff check . --no-cache
```

## Production Notes

- Keep model behavior behind versioned artifacts.
- Validate all inbound requests with Pydantic before prediction.
- Use separate containers for APIs and user-facing apps.
- Store metrics and predictions as build or run artifacts.
- Push Docker images to a registry before deploying to Cloud Run, ECS/Fargate,
  Azure Container Apps, or Kubernetes.
