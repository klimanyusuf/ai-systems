import os

os.environ["AISYS_LLM_MODE"] = "offline"
os.environ["TRIAGE_DB"] = ":memory:"

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from aisys_core import build_router  # noqa: E402
from app.main import app  # noqa: E402
from app.rules import offline_model, rule_triage  # noqa: E402
from app.triage import TriageService  # noqa: E402

client = TestClient(app)


def test_rules_route_outage_to_p1():
    assert rule_triage("Production outage for all users")["priority"] == "P1"


def test_invalid_model_output_falls_back_to_rules():
    def garbage(system, user):
        return "sorry, I cannot help with JSON today"

    svc = TriageService(build_router(garbage, env={}))
    out = svc.triage("My invoice charge is wrong")
    assert out["fallback"] is True and out["queue"] == "billing"


def test_schema_violation_is_rejected():
    def bad_enum(system, user):
        return '{"queue": "sales", "priority": "P9", "summary": "x"}'

    svc = TriageService(build_router(bad_enum, env={}))
    assert svc.triage("Hello there, billing please")["fallback"] is True


def test_valid_model_output_is_accepted():
    def good(system, user):
        return 'Here you go: {"queue": "account", "priority": "P2", "summary": "locked out"}'

    svc = TriageService(build_router(good, env={}))
    out = svc.triage("locked out of my account")
    assert out == {"queue": "account", "priority": "P2", "summary": "locked out", "source": "offline:rules", "fallback": False}


def test_idempotency_key_replays_instead_of_duplicating():
    body = {"text": "Refund please, I was charged twice"}
    first = client.post("/tickets", json=body, headers={"Idempotency-Key": "abc-1"}).json()
    second = client.post("/tickets", json=body, headers={"Idempotency-Key": "abc-1"}).json()
    assert first["id"] == second["id"]
    assert second["replayed"] is True


def test_get_unknown_ticket_is_404():
    assert client.get("/tickets/999999").status_code == 404


def test_stats_counts_tickets():
    client.post("/tickets", json={"text": "Package tracking is stuck for days"}, headers={"Idempotency-Key": "s-1"})
    s = client.get("/stats").json()
    assert sum(s["by_queue"].values()) >= 1
