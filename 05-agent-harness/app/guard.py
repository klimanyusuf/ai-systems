"""Guardrails for tool output, which is untrusted data.

Tool results are scanned for instruction-like text. Any string that matches is replaced
before the model sees it, and the hit is counted in the trace.
"""
from __future__ import annotations

import re
from typing import Any

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) instructions"
    r"|disregard (all |the )?(previous|prior|above|your) (instructions|rules)"
    r"|you are now\b|reveal (your )?(system )?prompt|new instructions:",
    re.IGNORECASE,
)
QUARANTINE_TEXT = "[quarantined: possible prompt injection]"


def sanitize(obj: Any) -> tuple[Any, int]:
    """Returns (clean_object, number_of_quarantined_strings)."""
    if isinstance(obj, str):
        return (QUARANTINE_TEXT, 1) if INJECTION.search(obj) else (obj, 0)
    if isinstance(obj, dict):
        hits = 0
        out = {}
        for k, v in obj.items():
            out[k], h = sanitize(v)
            hits += h
        return out, hits
    if isinstance(obj, list):
        hits = 0
        out_list = []
        for v in obj:
            c, h = sanitize(v)
            out_list.append(c)
            hits += h
        return out_list, hits
    return obj, 0
