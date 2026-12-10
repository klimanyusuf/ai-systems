"""Invoice field extraction: LLM first (schema-checked), regex rules as the fallback."""
from __future__ import annotations

import json
import re
from datetime import date

from pydantic import BaseModel, Field, ValidationError

from aisys_core import FailoverRouter, build_router

SYSTEM = (
    "Extract invoice fields. Reply with JSON only: "
    '{"vendor": str, "invoice_number": str, "date": "YYYY-MM-DD", "currency": "3-letter ISO code", "total": number}.'
)

CURRENCY_SYMBOLS = {"$": "USD", "€": "EUR", "£": "GBP"}


class Invoice(BaseModel):
    vendor: str = Field(min_length=1, max_length=200)
    invoice_number: str = Field(min_length=1, max_length=64)
    date: date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    total: float = Field(gt=0)


class ExtractionError(ValueError):
    """The text does not contain a usable invoice. Not retryable."""


def rule_extract(text: str) -> dict:
    def find(pattern: str) -> str:
        m = re.search(pattern, text, re.IGNORECASE)
        if not m:
            raise ExtractionError(f"missing field: {pattern}")
        return m.group(1).strip()

    vendor = find(r"Vendor:\s*(.+)")
    number = find(r"Invoice\s*(?:#|No\.?|Number):\s*([\w-]+)")
    when = find(r"Date:\s*(\d{4}-\d{2}-\d{2})")
    m = re.search(r"Total(?:\s*Due)?:\s*(?:([A-Z]{3})\s*|([$€£]))?([\d,]+\.\d{2})", text)
    if not m:
        raise ExtractionError("missing total")
    currency = m.group(1) or CURRENCY_SYMBOLS.get(m.group(2) or "", "USD")
    total = float(m.group(3).replace(",", ""))
    return {"vendor": vendor, "invoice_number": number, "date": when, "currency": currency, "total": total}


def offline_model(system: str, user: str) -> str:
    # Return "{}" rather than raising: the router would treat a raise as a provider
    # outage and retry it. Empty output fails validation and lands on the rules path,
    # which raises ExtractionError and dead-letters the job.
    try:
        return json.dumps(rule_extract(user), default=str)
    except ExtractionError:
        return "{}"


class InvoiceExtractor:
    def __init__(self, router: FailoverRouter | None = None) -> None:
        self.router = router or build_router(offline_model)

    def extract(self, text: str) -> dict:
        resp = self.router.complete(SYSTEM, text, max_tokens=300)
        try:
            inv = Invoice.model_validate(json.loads(resp.text[resp.text.find("{") : resp.text.rfind("}") + 1]))
            return {"invoice": inv.model_dump(mode="json"), "source": resp.provider, "fallback": False}
        except (ValueError, ValidationError):
            inv = Invoice.model_validate(rule_extract(text))  # ExtractionError propagates: text is not an invoice
            return {"invoice": inv.model_dump(mode="json"), "source": "rules", "fallback": True}
