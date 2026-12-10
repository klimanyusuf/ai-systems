"""Dependency-free Gaussian Naive Bayes. Small enough to audit, serializable as JSON."""
from __future__ import annotations

import math


class GaussianNB:
    def __init__(self) -> None:
        self.priors: dict[int, float] = {}
        self.stats: dict[int, list[tuple[float, float]]] = {}

    def fit(self, X: list[list[float]], y: list[int]) -> "GaussianNB":
        n = len(y)
        for c in sorted(set(y)):
            rows = [x for x, t in zip(X, y) if t == c]
            self.priors[c] = math.log(len(rows) / n)
            cols = list(zip(*rows))
            self.stats[c] = []
            for col in cols:
                m = sum(col) / len(col)
                var = sum((v - m) ** 2 for v in col) / len(col)
                self.stats[c].append((m, max(var, 1e-6)))
        return self

    def predict_proba(self, x: list[float]) -> dict[int, float]:
        log_post: dict[int, float] = {}
        for c, prior in self.priors.items():
            lp = prior
            for v, (m, var) in zip(x, self.stats[c]):
                lp += -0.5 * math.log(2 * math.pi * var) - (v - m) ** 2 / (2 * var)
            log_post[c] = lp
        top = max(log_post.values())
        exps = {c: math.exp(v - top) for c, v in log_post.items()}
        total = sum(exps.values())
        return {c: e / total for c, e in exps.items()}

    def predict(self, x: list[float]) -> int:
        p = self.predict_proba(x)
        return max(p, key=p.__getitem__)

    def to_dict(self) -> dict:
        return {
            "priors": {str(k): v for k, v in self.priors.items()},
            "stats": {str(k): v for k, v in self.stats.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GaussianNB":
        m = cls()
        m.priors = {int(k): v for k, v in d["priors"].items()}
        m.stats = {int(k): [tuple(p) for p in v] for k, v in d["stats"].items()}
        return m
