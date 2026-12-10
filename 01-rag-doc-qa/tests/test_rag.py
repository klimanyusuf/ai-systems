import os

from fastapi.testclient import TestClient

from app.chunking import chunk_text
from app.index import ShardedIndex

os.environ.setdefault("AISYS_LLM_MODE", "offline")
os.environ["RAG_ENABLE_ADMIN"] = "1"

from app.main import app  # noqa: E402

client = TestClient(app)


def test_chunking_overlaps_and_covers_all_words():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_text(" ".join(words), size=10, overlap=2)
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w49"
    assert chunks[1].split()[0] == "w8"  # step = size - overlap


def test_same_doc_always_lands_on_same_shard():
    idx = ShardedIndex(["a", "b", "c"])
    shard = idx.ring.get("policy")
    idx.add_document("policy", ["alpha beta gamma"])
    assert idx.shards[shard].chunks


def test_reingest_replaces_instead_of_duplicating():
    idx = ShardedIndex(["a"])
    idx.add_document("d", ["one two", "three four"])
    idx.add_document("d", ["five six"])
    assert len(idx.shards["a"].chunks) == 1


def test_query_survives_shard_outage_and_reports_degraded():
    idx = ShardedIndex(["a", "b"])
    idx.add_document("x", ["the refund window is fourteen days"])
    idx.set_shard_up(idx.ring.get("x"), False)
    res = idx.search("refund window")
    assert res["degraded"] is True
    assert res["hits"] == []


def test_api_ingest_ask_and_failover_drill():
    r = client.post("/documents", json={"doc_id": "refund-policy", "text": "Refunds are issued within 14 days of purchase."})
    assert r.status_code == 201

    ok = client.post("/ask", json={"question": "How many days for a refund?"}).json()
    assert "14 days" in ok["answer"]
    assert ok["citations"][0].startswith("refund-policy#")
    assert ok["degraded"] is False

    shard = client.get("/health").json()["shards"]
    target = next(n for n, s in shard.items() if s["chunks"] > 0)
    client.post(f"/admin/shards/{target}/down")
    degraded = client.post("/ask", json={"question": "How many days for a refund?"}).json()
    assert degraded["degraded"] is True
    assert target in degraded["failed_shards"]
    client.post(f"/admin/shards/{target}/up")


def test_admin_hook_is_gated(monkeypatch):
    monkeypatch.setenv("RAG_ENABLE_ADMIN", "0")
    assert client.post("/admin/shards/shard-a/down").status_code == 404
    monkeypatch.setenv("RAG_ENABLE_ADMIN", "1")
