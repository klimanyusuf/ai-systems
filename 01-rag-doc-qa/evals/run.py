"""Offline eval for the RAG system: retrieval recall@k and grounded-citation rate.

Run from this project folder:  python -m evals.run
Exits non-zero when the gate fails, so CI blocks regressions.
"""
import json
import sys
from pathlib import Path

from aisys_core import build_router, gate, load_cases, run_evals, write_report
from app.chunking import chunk_text
from app.index import ShardedIndex
from app.qa import QAService, offline_answer

HERE = Path(__file__).parent
MIN_PASS_RATE = 0.9


def build_service() -> QAService:
    index = ShardedIndex(["shard-a", "shard-b", "shard-c"])
    for doc in json.loads((HERE / "corpus.json").read_text(encoding="utf-8")):
        index.add_document(doc["doc_id"], chunk_text(doc["text"]))
    # Force the deterministic router so evals are reproducible with or without an API key.
    return QAService(index, build_router(offline_answer, env={"AISYS_LLM_MODE": "offline"}))


def main() -> int:
    service = build_service()
    cases = load_cases(HERE / "cases.jsonl")

    def predict(case: dict) -> dict:
        return service.ask(case["question"])

    def scorer(case: dict, out: dict):
        retrieved_right = any(c.split("#")[0] == case["expect_doc"] for c in out["citations"])
        answered = out["answer"] != "I don't know based on the provided documents."
        cited = any(c.startswith(case["expect_doc"] + "#") for c in out["citations"]) and case["expect_doc"] in out["answer"]
        passed = retrieved_right and answered and cited
        score = (retrieved_right + answered + cited) / 3
        return passed, score, f"retrieved={retrieved_right} answered={answered} cited={cited}"

    summary = run_evals(cases, predict, scorer)
    write_report(summary, HERE / "report.json")
    print(f"pass_rate={summary['pass_rate']:.2%} ({summary['passed']}/{summary['total']}) "
          f"mean_score={summary['mean_score']:.2f}")
    for f in summary["failures"]:
        print(f"  FAIL {f['id']}: {f['detail']}")
    ok = gate(summary, MIN_PASS_RATE)
    print("GATE PASSED" if ok else f"GATE FAILED (needs >= {MIN_PASS_RATE:.0%})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
