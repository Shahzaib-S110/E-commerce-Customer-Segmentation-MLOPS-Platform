# Python base image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Python environment settings
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Copy API dependencies
COPY requirements-api.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy Flask API
COPY src/api/ ./src/api/

# Copy trained model artifacts
COPY artifacts/models/kmeans_model.pkl ./artifacts/models/
COPY artifacts/models/scaler.pkl ./artifacts/models/
COPY artifacts/models/feature_columns.pkl ./artifacts/models/

# Container port
EXPOSE 5000

# Start API using Gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "src.api.app:app"]
