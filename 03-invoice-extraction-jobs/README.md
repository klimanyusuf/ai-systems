# 03 · Invoice extraction jobs (on-demand batch, durable queue)

Submit invoice text as jobs. Run a batch on demand. Results are stored and failures are retried or dead-lettered.

- **Durability**: SQLite-backed queue (swap for Postgres with `SELECT … FOR UPDATE SKIP LOCKED` at scale).
- **Idempotent submit**: `Idempotency-Key` header. Re-submitting returns the same job.
- **Leases**: a crashed worker's job is reclaimed once its lease expires.
- **Retries and dead letter**: transient errors back off exponentially; permanent errors (not an invoice) dead-letter at once.
- **Validated extraction**: Pydantic schema on the model output, with a rules fallback.
- **Evals**: `python -m evals.run`, field-level accuracy on 10 labeled invoices. Gate: 95%.

## Run

```powershell
pip install -e ../packages/aisys_core -r requirements.txt
uvicorn app.main:app --reload --port 8003
python -m evals.run
pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/jobs` | Submit `{text}` (202). Returns job with `created` flag |
| POST | `/jobs/run?max_jobs=10` | Process ready jobs now (on demand) |
| GET | `/jobs/{id}` | Status, attempts, result, last error |
| GET | `/dead-letter` | Jobs that need human review |
