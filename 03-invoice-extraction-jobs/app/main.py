import hashlib
import os
import time

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from .extract import InvoiceExtractor
from .jobqueue import JobQueue
from .worker import run_batch

app = FastAPI(title="Invoice extraction jobs", version="0.1.0")
queue = JobQueue(os.getenv("JOBS_DB", "jobs.db"))
extractor = InvoiceExtractor()


class JobIn(BaseModel):
    text: str = Field(min_length=10, max_length=50_000)


@app.post("/jobs", status_code=202)
def submit(body: JobIn, idempotency_key: str | None = Header(default=None)) -> dict:
    key = idempotency_key or hashlib.sha256(body.text.encode("utf-8")).hexdigest()
    job, created = queue.enqueue(key, {"text": body.text}, now=time.time())
    return {**job, "created": created}


@app.get("/jobs/{job_id}")
def get_job(job_id: int) -> dict:
    job = queue.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.post("/jobs/run")
def run_on_demand(max_jobs: int = Query(default=10, ge=1, le=100)) -> dict:
    """Process up to `max_jobs` ready jobs now."""
    return run_batch(queue, extractor, max_jobs=max_jobs, now=time.time)


@app.get("/dead-letter")
def dead_letter() -> list[dict]:
    return queue.dead_letters()
