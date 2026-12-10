# Build from the repo root:  docker build -f 01-rag-doc-qa/Dockerfile -t rag-doc-qa .
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY packages/aisys_core /tmp/aisys_core
RUN pip install --no-cache-dir /tmp/aisys_core && rm -rf /tmp/aisys_core
WORKDIR /srv/app
COPY 01-rag-doc-qa/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY 01-rag-doc-qa/ .
RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
