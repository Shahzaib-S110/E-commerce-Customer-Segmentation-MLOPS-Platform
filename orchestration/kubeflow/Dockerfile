FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

COPY orchestration/kubeflow/requirements-pipeline.txt .

RUN pip install --no-cache-dir -r requirements-pipeline.txt

COPY src/ ./src/
COPY params.yaml ./params.yaml

RUN mkdir -p data/raw data/processed artifacts/models reports

CMD ["python", "--version"]
