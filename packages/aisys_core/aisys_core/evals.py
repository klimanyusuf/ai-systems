"""Eval harness: JSONL datasets, pluggable scorers, pass-rate gates.

A case is a dict with at least an `id`. A scorer returns (passed, score, detail).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

Scorer = Callable[[dict, Any], tuple[bool, float, str]]


def load_cases(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(json.loads(line))
    return rows


def run_evals(cases: list[dict], predict: Callable[[dict], Any], scorer: Scorer) -> dict:
    results = []
    for case in cases:
        output: Any = None
        try:
            output = predict(case)
            passed, score, detail = scorer(case, output)
        except Exception as e:  # noqa: BLE001 - a crash is a failed case, not a crashed run
            passed, score, detail = False, 0.0, f"error: {type(e).__name__}: {e}"
        results.append(
            {"id": case.get("id"), "passed": passed, "score": score, "detail": detail, "output": output}
        )
    total = len(results)
    passed_n = sum(1 for r in results if r["passed"])
    return {
        "total": total,
        "passed": passed_n,
        "pass_rate": passed_n / total if total else 0.0,
        "mean_score": sum(r["score"] for r in results) / total if total else 0.0,
        "failures": [r for r in results if not r["passed"]],
    }


def gate(summary: dict, min_pass_rate: float) -> bool:
    """Release gate: True only when the pass rate meets the threshold."""
    return summary["pass_rate"] >= min_pass_rate


def write_report(summary: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
