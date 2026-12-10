# Build from the repo root:  docker build -f 04-mlops-model-serving/Dockerfile -t fraud-serving .
# The registry is mounted read-only at /models. Train with `python -m app.train --registry /models`.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_REGISTRY=/models MODEL_NAME=fraud
COPY packages/aisys_core /tmp/aisys_core
RUN pip install --no-cache-dir /tmp/aisys_core && rm -rf /tmp/aisys_core
WORKDIR /srv/app
COPY 04-mlops-model-serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY 04-mlops-model-serving/ .
RUN useradd --create-home appuser && mkdir -p /models
USER appuser
VOLUME ["/models"]
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
