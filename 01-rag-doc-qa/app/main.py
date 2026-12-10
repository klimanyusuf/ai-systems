import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from aisys_core import build_router

from .chunking import chunk_text
from .index import ShardedIndex
from .qa import QAService, offline_answer

SHARDS = [s for s in os.getenv("RAG_SHARDS", "shard-a,shard-b,shard-c").split(",") if s]

index = ShardedIndex(SHARDS)
service = QAService(index, build_router(offline_answer))

app = FastAPI(title="RAG doc QA", version="0.1.0")


class DocIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=200_000)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.post("/documents", status_code=201)
def ingest(doc: DocIn) -> dict:
    n = index.add_document(doc.doc_id, chunk_text(doc.text))
    return {"doc_id": doc.doc_id, "shard": index.ring.get(doc.doc_id), "chunks": n}


@app.post("/ask")
def ask(q: Question) -> dict:
    return service.ask(q.question)


@app.get("/health")
def health() -> dict:
    shards = index.health()
    status = "ok" if all(s["up"] for s in shards.values()) else "degraded"
    return {"status": status, "shards": shards}


@app.post("/admin/shards/{name}/{state}")
def set_shard_state(name: str, state: str) -> dict:
    """Chaos hook for failover drills. Disabled unless RAG_ENABLE_ADMIN=1."""
    if os.getenv("RAG_ENABLE_ADMIN") != "1" or name not in index.shards or state not in ("up", "down"):
        raise HTTPException(status_code=404)
    index.set_shard_up(name, state == "up")
    return index.health()
