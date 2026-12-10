"""Batch worker: claims ready jobs and runs them. Triggered on demand (API or CLI), no always-on loop needed."""
from __future__ import annotations

from typing import Callable

from .extract import ExtractionError, InvoiceExtractor
from .jobqueue import JobQueue


def run_batch(
    queue: JobQueue,
    extractor: InvoiceExtractor,
    *,
    max_jobs: int,
    now: Callable[[], float],
    lease_seconds: float = 30.0,
) -> dict:
    report = {"processed": 0, "done": 0, "retried": 0, "dead": 0}
    for _ in range(max_jobs):
        job = queue.claim(now=now(), lease_seconds=lease_seconds)
        if job is None:
            break
        report["processed"] += 1
        try:
            result = extractor.extract(job["payload"]["text"])
        except ExtractionError as e:
            status = queue.fail(job, str(e), now=now(), retryable=False)
        except Exception as e:  # noqa: BLE001 - transient infra errors are retried
            status = queue.fail(job, f"{type(e).__name__}: {e}", now=now())
        else:
            queue.complete(job["id"], result)
            report["done"] += 1
            continue
        report["dead" if status == "dead" else "retried"] += 1
    return report
