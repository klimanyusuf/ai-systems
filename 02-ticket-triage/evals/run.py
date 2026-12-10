"""Eval: queue and priority accuracy on labeled tickets. Gate blocks regressions.

Run from this folder:  python -m evals.run
"""
import sys
from pathlib import Path

from aisys_core import build_router, gate, load_cases, run_evals, write_report
from app.rules import offline_model
from app.triage import TriageService

HERE = Path(__file__).parent
MIN_SCORE = 0.85


def main() -> int:
    # Deterministic router so the gate is reproducible; set AISYS_LLM_MODE=auto to eval the live model.
    service = TriageService(build_router(offline_model, env={"AISYS_LLM_MODE": "offline"}))
    cases = load_cases(HERE / "cases.jsonl")

    def scorer(case: dict, out: dict):
        q_ok = out["queue"] == case["queue"]
        p_ok = out["priority"] == case["priority"]
        return q_ok and p_ok, (q_ok + p_ok) / 2, f"queue={out['queue']}/{case['queue']} priority={out['priority']}/{case['priority']}"

    summary = run_evals(cases, lambda c: service.triage(c["text"]), scorer)
    write_report(summary, HERE / "report.json")
    print(f"pass_rate={summary['pass_rate']:.2%} mean_score={summary['mean_score']:.2f} "
          f"({summary['passed']}/{summary['total']} exact)")
    for f in summary["failures"]:
        print(f"  FAIL {f['id']}: {f['detail']}")
    ok = summary["mean_score"] >= MIN_SCORE and gate(summary, 0.0)
    print("GATE PASSED" if ok else f"GATE FAILED (mean_score needs >= {MIN_SCORE})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
