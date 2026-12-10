# Build from the repo root:  docker build -f 03-invoice-extraction-jobs/Dockerfile -t invoice-jobs .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JOBS_DB=/data/jobs.db
COPY packages/aisys_core /tmp/aisys_core
RUN pip install --no-cache-dir /tmp/aisys_core && rm -rf /tmp/aisys_core
WORKDIR /srv/app
COPY 03-invoice-extraction-jobs/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY 03-invoice-extraction-jobs/ .
RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser
VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
