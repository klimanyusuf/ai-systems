# 04 · MLOps model serving (registry, gates, canary, drift)

A fraud-scoring model with the release lifecycle around it, using only the Python standard library for the model.

- **Registry**: versioned models with metrics, reference distributions and an audit trail of stage changes.
- **Promotion gate**: a candidate must clear an accuracy floor and must not regress against production. The check is on a fixed evaluation set.
- **Canary**: deterministic hash routing sends a share of traffic to the candidate, per request ID.
- **Auto-rollback**: when the canary error rate exceeds 5 percent over at least 20 requests, it is removed automatically.
- **Drift**: Population Stability Index on each feature versus training. Status is stable, watch, or alert.
- **Evals**: `python -m evals.run` checks that the gates work: good promoted, broken rejected, drift detected.

## Run

```powershell
pip install -e ../packages/aisys_core -r requirements.txt
python -m app.train --registry registry --name fraud
uvicorn app.main:app --reload --port 8004
python -m evals.run
pytest -q
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | `{request_id, amount, hour, country_mismatch, new_device}` → probability, label, `model_version` |
| GET | `/metrics` | Per-version requests, errors, latency; canary state; events |
| GET | `/drift` | PSI per feature over the live window |
| POST | `/admin/canary` | `{version, percent}` to start a canary |
| POST | `/admin/rollback` | Remove the canary |

Routing uses `MODEL_REGISTRY` (default `registry`) and `MODEL_NAME` (default `fraud`).
