"""Eval: field-level exact match on labeled invoices. Gate blocks regressions.

Run from this folder:  python -m evals.run
"""
import sys
from pathlib import Path

from aisys_core import build_router, gate, load_cases, run_evals, write_report
from app.extract import InvoiceExtractor, offline_model

HERE = Path(__file__).parent
MIN_FIELD_ACCURACY = 0.95


def main() -> int:
    extractor = InvoiceExtractor(build_router(offline_model, env={"AISYS_LLM_MODE": "offline"}))
    cases = load_cases(HERE / "cases.jsonl")

    def scorer(case: dict, out: dict):
        got = out["invoice"]
        fields = list(case["expect"])
        hits = {f: got.get(f) == case["expect"][f] for f in fields}
        return all(hits.values()), sum(hits.values()) / len(fields), ", ".join(f"{f}={'ok' if ok else 'WRONG'}" for f, ok in hits.items() if not ok) or "all fields ok"

    summary = run_evals(cases, lambda c: extractor.extract(c["text"]), scorer)
    write_report(summary, HERE / "report.json")
    print(f"invoices exact={summary['pass_rate']:.2%}  field_accuracy={summary['mean_score']:.2%}")
    for f in summary["failures"]:
        print(f"  FAIL {f['id']}: {f['detail']}")
    ok = summary["mean_score"] >= MIN_FIELD_ACCURACY
    print("GATE PASSED" if ok else f"GATE FAILED (field accuracy needs >= {MIN_FIELD_ACCURACY:.0%})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
