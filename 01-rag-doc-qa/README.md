# 01 · RAG document QA (sharded, fault-tolerant)

Ingest documents, ask questions, get grounded answers with citations.

- **Sharding**: consistent hashing on `doc_id` places each document on one of N shards (`RAG_SHARDS`). Queries fan out to all shards and merge.
- **Fault tolerance**: a down shard does not fail the query. The response sets `degraded: true` and lists `failed_shards`.
- **Failover**: generation goes through `FailoverRouter` (Anthropic → deterministic extractive fallback), so the API answers even with no model available.
- **Evals**: `python -m evals.run` measures retrieval, answering and citation on 12 labeled questions. Gate: 90%.
- **Skills**: `skills/grounded-answer/SKILL.md` is the behavior contract the agent prompt is built from.

## Run

```powershell
pip install -e ../packages/aisys_core -r requirements.txt
uvicorn app.main:app --reload --port 8001
python -m evals.run
pytest -q
```

Set `ANTHROPIC_API_KEY` to use the model. Set `AISYS_LLM_MODE=offline` to force the fallback.
Set `RAG_ENABLE_ADMIN=1` to expose `POST /admin/shards/{name}/{up|down}` for failover drills.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Ingest `{doc_id, text}`; re-ingest replaces |
| POST | `/ask` | `{question}` → `{answer, citations, provider, attempted, degraded, failed_shards}` |
| GET | `/health` | Per-shard status |
