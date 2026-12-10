"""Retrieve -> build grounded prompt -> generate with failover."""
from __future__ import annotations

import re

from aisys_core import FailoverRouter

from .index import ShardedIndex, tokenize

SYSTEM = (
    "Answer ONLY from the provided context. Cite sources like [doc#chunk]. "
    "If the context does not contain the answer, say you don't know."
)
NO_ANSWER = "I don't know based on the provided documents."


def offline_answer(system: str, user: str) -> str:
    """Deterministic extractive answer: the sentence with the most question-word overlap."""
    q_part, _, ctx = user.partition("\n\nCONTEXT:\n")
    question = q_part.removeprefix("QUESTION: ").strip()
    q_terms = set(tokenize(question))
    best_score, best_sent, best_cid = 0, "", ""
    for line in ctx.splitlines():
        m = re.match(r"\[(.+?)\] (.*)", line)
        if not m:
            continue
        cid, text = m.groups()
        for sent in re.split(r"(?<=[.!?])\s+", text):
            score = len(q_terms & set(tokenize(sent)))
            if score > best_score:
                best_score, best_sent, best_cid = score, sent.strip(), cid
    if best_score == 0:
        return NO_ANSWER
    return f"{best_sent} [{best_cid}]"


class QAService:
    def __init__(self, index: ShardedIndex, router: FailoverRouter, k: int = 3) -> None:
        self.index = index
        self.router = router
        self.k = k

    def ask(self, question: str) -> dict:
        res = self.index.search(question, k=self.k)
        base = {"degraded": res["degraded"], "failed_shards": res["failed_shards"]}
        hits = res["hits"]
        if not hits:
            return {"answer": NO_ANSWER, "citations": [], "provider": "none", "attempted": [], **base}
        context = "\n".join(f"[{c.chunk_id}] {c.text}" for _, c in hits)
        resp = self.router.complete(SYSTEM, f"QUESTION: {question}\n\nCONTEXT:\n{context}", max_tokens=400)
        return {
            "answer": resp.text,
            "citations": [c.chunk_id for _, c in hits],
            "provider": resp.provider,
            "attempted": resp.attempted,
            **base,
        }
