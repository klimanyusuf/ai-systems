# Build from the repo root:  docker build -f 05-agent-harness/Dockerfile -t agent-harness .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY packages/aisys_core /tmp/aisys_core
RUN pip install --no-cache-dir /tmp/aisys_core && rm -rf /tmp/aisys_core
WORKDIR /srv/app
COPY 05-agent-harness/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY 05-agent-harness/ .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
