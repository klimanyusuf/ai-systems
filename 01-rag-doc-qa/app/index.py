"""Sharded BM25 index.

Documents are routed to shards with consistent hashing on doc_id, so all chunks
of one document live on one shard. Queries fan out to every shard. If a shard
is down, the query still answers from the healthy shards and reports `degraded`.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from aisys_core import HashRing

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from get have how i in is it me my of on or "
    "the to was what when where which who why will with you your".split()
)


def _stem(t: str) -> str:
    """Crude plural stemmer so 'refunds' matches 'refund'. Applied to index and query alike."""
    return t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t


def tokenize(s: str) -> list[str]:
    return [_stem(t) for t in TOKEN.findall(s.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


class ShardDownError(RuntimeError):
    pass


class BM25Shard:
    def __init__(self, name: str, k1: float = 1.5, b: float = 0.75) -> None:
        self.name = name
        self.k1 = k1
        self.b = b
        self.up = True
        self.chunks: dict[str, Chunk] = {}
        self.tf: dict[str, Counter] = {}
        self.lengths: dict[str, int] = {}
        self.df: Counter = Counter()

    def add(self, chunk: Chunk) -> None:
        toks = tokenize(chunk.text)
        counts = Counter(toks)
        self.chunks[chunk.chunk_id] = chunk
        self.tf[chunk.chunk_id] = counts
        self.lengths[chunk.chunk_id] = len(toks)
        for t in counts:
            self.df[t] += 1

    def remove_doc(self, doc_id: str) -> None:
        for cid in [c for c, ch in self.chunks.items() if ch.doc_id == doc_id]:
            for t in self.tf[cid]:
                self.df[t] -= 1
            del self.chunks[cid], self.tf[cid], self.lengths[cid]

    def search(self, query: str, k: int) -> list[tuple[float, Chunk]]:
        if not self.up:
            raise ShardDownError(self.name)
        n = len(self.chunks)
        if n == 0:
            return []
        avgdl = sum(self.lengths.values()) / n
        q_terms = set(tokenize(query))
        scored: list[tuple[float, Chunk]] = []
        for cid, tf in self.tf.items():
            dl = self.lengths[cid]
            score = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            if score > 0:
                scored.append((score, self.chunks[cid]))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


class ShardedIndex:
    def __init__(self, shard_names: list[str]) -> None:
        if not shard_names:
            raise ValueError("need at least one shard")
        self.shards = {n: BM25Shard(n) for n in shard_names}
        self.ring = HashRing(shard_names)

    def add_document(self, doc_id: str, chunks: list[str]) -> int:
        shard = self.shards[self.ring.get(doc_id)]
        shard.remove_doc(doc_id)  # re-ingesting replaces, never duplicates
        for i, text in enumerate(chunks):
            shard.add(Chunk(f"{doc_id}#{i}", doc_id, text))
        return len(chunks)

    def search(self, query: str, k: int = 3) -> dict:
        hits: list[tuple[float, Chunk]] = []
        failed: list[str] = []
        for name, shard in self.shards.items():
            try:
                hits.extend(shard.search(query, k))
            except ShardDownError:
                failed.append(name)
        hits.sort(key=lambda x: -x[0])
        return {"hits": hits[:k], "degraded": bool(failed), "failed_shards": failed}

    def set_shard_up(self, name: str, up: bool) -> None:
        self.shards[name].up = up

    def health(self) -> dict:
        return {n: {"up": s.up, "chunks": len(s.chunks)} for n, s in self.shards.items()}
