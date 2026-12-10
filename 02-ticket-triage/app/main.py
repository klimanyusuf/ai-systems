import hashlib
import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from aisys_core import build_router

from .rules import offline_model
from .store import TicketStore
from .triage import TriageService

app = FastAPI(title="Ticket triage", version="0.1.0")
store = TicketStore(os.getenv("TRIAGE_DB", "tickets.db"))
service = TriageService(build_router(offline_model))


class TicketIn(BaseModel):
    text: str = Field(min_length=5, max_length=5000)


@app.post("/tickets", status_code=201)
def create_ticket(body: TicketIn, idempotency_key: str | None = Header(default=None)) -> dict:
    """Safe to retry: the same Idempotency-Key (or, if absent, the same text) returns the stored ticket."""
    key = idempotency_key or hashlib.sha256(body.text.encode("utf-8")).hexdigest()
    existing = store.get_by_key(key)
    if existing:
        return {**existing, "replayed": True}
    result = service.triage(body.text)
    return {**store.insert(key, body.text, result), "replayed": False}


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: int) -> dict:
    row = store.get(ticket_id)
    if row is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return row


@app.get("/stats")
def stats() -> dict:
    return store.stats()
