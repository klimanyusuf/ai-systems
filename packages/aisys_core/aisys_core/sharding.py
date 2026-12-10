"""Consistent hashing: route documents, tickets or jobs to shards.

Adding or removing a node only moves ~1/N of the keys, unlike `hash % N`.
"""
from __future__ import annotations

import bisect
import hashlib


class HashRing:
    def __init__(self, nodes: list[str] | None = None, replicas: int = 100) -> None:
        self.replicas = replicas
        self._ring: list[int] = []
        self._owner: dict[int, str] = {}
        self._nodes: set[str] = set()
        for n in nodes or []:
            self.add_node(n)

    @staticmethod
    def _hash(s: str) -> int:
        return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)

    def add_node(self, node: str) -> None:
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            self._owner[h] = node
            bisect.insort(self._ring, h)

    def remove_node(self, node: str) -> None:
        if node not in self._nodes:
            return
        self._nodes.discard(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            self._owner.pop(h, None)
            idx = bisect.bisect_left(self._ring, h)
            if idx < len(self._ring) and self._ring[idx] == h:
                del self._ring[idx]

    def get(self, key: str) -> str:
        if not self._ring:
            raise LookupError("hash ring has no nodes")
        idx = bisect.bisect(self._ring, self._hash(key)) % len(self._ring)
        return self._owner[self._ring[idx]]

    @property
    def nodes(self) -> list[str]:
        return sorted(self._nodes)
