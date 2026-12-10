# AI systems: five production-style services

Five AI services built the way they would be run in production. Each is a FastAPI service with a state store, failover, validated model output, an eval gate, and a skill registry. They share one core library.

| # | System | What it shows | Port |
|---|---|---|---|
| 01 | [RAG document QA](01-rag-doc-qa) | Sharded BM25 index with consistent hashing, degraded-mode queries when a shard is down, grounded answers with citations | 8001 |
| 02 | [Ticket triage](02-ticket-triage) | Schema-validated LLM output with a rules fallback, idempotent writes via `Idempotency-Key` | 8002 |
| 03 | [Invoice extraction jobs](03-invoice-extraction-jobs) | On-demand batch processing, durable queue with leases, retries with backoff, dead-letter queue | 8003 |
| 04 | [MLOps model serving](04-mlops-model-serving) | Model registry, promotion gate, canary with auto-rollback, drift detection (PSI), audit trail | 8004 |
| 05 | [Agent harness](05-agent-harness) | Tool schemas, permission profiles, step budgets, injection quarantine, traces, skills | 8005 |

## Shared core: `packages/aisys_core`

- `llm.py`: provider failover. Anthropic first, then a deterministic fallback. Retries transient errors only.
- `resilience.py`: circuit breaker (closed, open, half-open) and retry with jittered backoff.
- `sharding.py`: consistent-hash ring. Adding a node moves about 1/N of keys.
- `evals.py`: JSONL datasets, scorers, pass-rate gates, JSON reports.
- `skills.py`: `SKILL.md` registry with frontmatter.
- `telemetry.py`: structured spans as JSON lines.

## Engineering rules across all five

1. **Model output is untrusted.** It must parse and match a schema, or a deterministic path answers instead.
2. **Every system runs without an API key.** The fallback is real behavior, so CI is deterministic.
3. **Writes are idempotent.** Retried submissions return the original result.
4. **Failures are contained.** A down shard, a crashed worker, a failing canary, or a tool crash each has a defined recovery.
5. **Quality is gated.** Each system has labeled evals. CI fails if the gate drops.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e packages/aisys_core
pip install -r 01-rag-doc-qa/requirements.txt   # repeat for each system
cd 01-rag-doc-qa; pytest -q; python -m evals.run
```

Or run all five with Docker:

```powershell
docker compose up --build
```

Set `ANTHROPIC_API_KEY` to use the live model. Without it, each system uses its rules path.

## Limits to know about

- The eval sets are small (10 to 20 cases each). They prove the gates and the fallbacks work. They do not prove accuracy on your real data. Build a larger, representative set before you rely on the numbers.
- The offline rules were tuned against those eval sets, so their scores are optimistic.
- The SQLite stores suit one node. For multiple replicas, move the job queue to Postgres (`SKIP LOCKED`) and the registry to object storage.
- The LLM paths are wired and tested with mocked HTTP. They have not been run against the live API in this environment.
