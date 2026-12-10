"""LLM triage with schema validation and a rules fallback.

Guardrails:
  1. The model must return JSON matching TriageResult, or the output is rejected.
  2. A rejected or failed model call falls back to the rules, never to an error.
"""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from aisys_core import FailoverRouter

from .rules import PRIORITIES, QUEUES, rule_triage

SYSTEM = (
    "You triage support tickets. Reply with JSON only, no prose: "
    '{"queue": one of ' + ", ".join(QUEUES) + ', "priority": one of ' + ", ".join(PRIORITIES)
    + ', "summary": a summary under 120 characters}. P1 = outage or data loss.'
)


class TriageResult(BaseModel):
    queue: Literal["billing", "technical", "account", "shipping", "other"]
    priority: Literal["P1", "P2", "P3", "P4"]
    summary: str = Field(min_length=1, max_length=120)


def _extract_json(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return text[start : end + 1]


class TriageService:
    def __init__(self, router: FailoverRouter) -> None:
        self.router = router

    def triage(self, text: str) -> dict:
        resp = self.router.complete(SYSTEM, text, max_tokens=200)
        try:
            parsed = TriageResult.model_validate(json.loads(_extract_json(resp.text)))
            return {**parsed.model_dump(), "source": resp.provider, "fallback": False}
        except (ValueError, ValidationError):
            return {**rule_triage(text), "source": "rules", "fallback": True}
