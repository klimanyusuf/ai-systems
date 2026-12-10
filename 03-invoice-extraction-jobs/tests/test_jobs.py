import os

os.environ["AISYS_LLM_MODE"] = "offline"

import pytest  # noqa: E402

from aisys_core import build_router  # noqa: E402
from app.extract import ExtractionError, InvoiceExtractor, offline_model, rule_extract  # noqa: E402
from app.jobqueue import DEAD, DONE, QUEUED, JobQueue  # noqa: E402
from app.worker import run_batch  # noqa: E402

INVOICE = "Vendor: Acme\nInvoice #: A-1\nDate: 2026-01-01\nTotal: $10.00"


@pytest.fixture
def queue():
    return JobQueue(":memory:")


def make_extractor(fn=None):
    return InvoiceExtractor(build_router(offline_model, env={}))


def test_rule_extract_parses_symbols_and_codes():
    assert rule_extract(INVOICE)["total"] == 10.0
    assert rule_extract("Vendor: X\nInvoice #: 1\nDate: 2026-01-01\nTotal: EUR 1,000.50")["currency"] == "EUR"


def test_enqueue_is_idempotent(queue):
    a, created_a = queue.enqueue("k", {"text": INVOICE}, now=0)
    b, created_b = queue.enqueue("k", {"text": INVOICE}, now=5)
    assert created_a and not created_b and a["id"] == b["id"]


def test_happy_path_completes_job(queue):
    job, _ = queue.enqueue("ok", {"text": INVOICE}, now=0)
    report = run_batch(queue, make_extractor(), max_jobs=5, now=lambda: 0)
    assert report == {"processed": 1, "done": 1, "retried": 0, "dead": 0}
    done = queue.get(job["id"])
    assert done["status"] == DONE and done["result"]["invoice"]["total"] == 10.0


def test_transient_failure_retries_then_dead_letters(queue):
    job, _ = queue.enqueue("flaky", {"text": INVOICE}, now=0, max_attempts=2)

    class Flaky:
        def extract(self, text):
            raise ConnectionError("provider timeout")

    clock = {"t": 0.0}
    r1 = run_batch(queue, Flaky(), max_jobs=1, now=lambda: clock["t"])
    assert r1["retried"] == 1 and queue.get(job["id"])["status"] == QUEUED
    clock["t"] = 100.0  # backoff elapsed
    r2 = run_batch(queue, Flaky(), max_jobs=1, now=lambda: clock["t"])
    assert r2["dead"] == 1
    assert [d["id"] for d in queue.dead_letters()] == [job["id"]]


def test_non_invoice_text_is_dead_immediately(queue):
    job, _ = queue.enqueue("junk", {"text": "this is not an invoice at all"}, now=0)
    report = run_batch(queue, make_extractor(), max_jobs=1, now=lambda: 0)
    assert report["dead"] == 1
    assert queue.get(job["id"])["attempts"] == 1  # no retry for permanent errors


def test_expired_lease_is_reclaimed_after_worker_crash(queue):
    job, _ = queue.enqueue("crash", {"text": INVOICE}, now=0)
    first = queue.claim(now=0, lease_seconds=30)  # worker claims, then dies
    assert first["id"] == job["id"]
    assert queue.claim(now=10, lease_seconds=30) is None  # lease still valid
    again = queue.claim(now=40, lease_seconds=30)  # lease expired, job recovered
    assert again is not None and again["attempts"] == 2


def test_extractor_falls_back_when_model_returns_bad_json():
    def bad(system, user):
        return "{not json"

    ext = InvoiceExtractor(build_router(bad, env={}))
    out = ext.extract(INVOICE)
    assert out["fallback"] is True and out["invoice"]["invoice_number"] == "A-1"


def test_extractor_rejects_non_invoice():
    with pytest.raises(ExtractionError):
        make_extractor().extract("hello there friend, nothing here")
