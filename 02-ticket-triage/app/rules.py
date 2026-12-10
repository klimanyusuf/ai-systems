"""Deterministic triage rules. They are the last failover tier and the reference the LLM is measured against."""
from __future__ import annotations

import json

QUEUE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "billing": ("invoice", "charge", "refund", "payment", "billing", "subscription", "price"),
    "technical": ("error", "crash", "bug", "api", "timeout", "exception", "broken", "500"),
    "account": ("password", "login", "locked", "reset", "2fa", "sign in", "account"),
    "shipping": ("delivery", "package", "shipment", "tracking", "shipped", "courier", "parcel"),
}
P1_KEYWORDS = ("outage", "is down", "breach", "data loss", "production", "all users")
P2_KEYWORDS = ("urgent", "blocked", "cannot", "can't", "failed", "asap")
P4_KEYWORDS = ("question", "how do", "feature request", "suggestion", "wonder", "why ")

QUEUES = [*QUEUE_KEYWORDS.keys(), "other"]
PRIORITIES = ["P1", "P2", "P3", "P4"]


def rule_triage(text: str) -> dict:
    t = text.lower()
    scores = {q: sum(kw in t for kw in kws) for q, kws in QUEUE_KEYWORDS.items()}
    best = max(scores, key=lambda q: scores[q])
    queue = best if scores[best] > 0 else "other"

    if any(k in t for k in P1_KEYWORDS):
        priority = "P1"
    elif any(k in t for k in P2_KEYWORDS):
        priority = "P2"
    elif any(k in t for k in P4_KEYWORDS):
        priority = "P4"
    else:
        priority = "P3"
    return {"queue": queue, "priority": priority, "summary": text.strip()[:120]}


def offline_model(system: str, user: str) -> str:
    """Shape-compatible with an LLM reply: JSON text. The service validates it like any model output."""
    return json.dumps(rule_triage(user))
