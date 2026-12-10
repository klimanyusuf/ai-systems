# 02 · Support ticket triage (validated LLM output + fallback)

Classifies a ticket into a queue and priority. The model output is treated as untrusted: it must parse and match a strict schema, or the rules engine answers instead.

- **Idempotent writes**: `Idempotency-Key` header. A retried POST returns the stored ticket with `replayed: true`.
- **Failover**: Anthropic → deterministic rules, via `FailoverRouter` with circuit breakers.
- **Guardrails**: enum and length validation on every model reply; `fallback: true` flags rejected output.
- **Evals**: `python -m evals.run` scores 20 labeled tickets on queue and priority. Gate: mean score ≥ 0.85.

## Run

```powershell
pip install -e ../packages/aisys_core -r requirements.txt
uvicorn app.main:app --reload --port 8002
python -m evals.run
pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/tickets` | `{text}` → stored ticket with `queue`, `priority`, `summary`, `source`, `fallback` |
| GET | `/tickets/{id}` | Fetch one ticket |
| GET | `/stats` | Counts by queue, by source, and fallbacks |
