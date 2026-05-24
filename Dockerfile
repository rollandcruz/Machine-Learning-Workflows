FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY models ./models

RUN pip install --no-cache-dir .

EXPOSE 8000

CMD ["ml-serve", "--model", "models/heart_model.joblib", "--host", "0.0.0.0", "--port", "8000"]

