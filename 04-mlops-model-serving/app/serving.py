"""Serving with canary routing, per-version metrics, drift monitoring and automatic canary rollback."""
from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass, field

from .data import FEATURES, featurize
from .drift import drift_status, psi
from .model import GaussianNB
from .registry import ModelRegistry


class ServiceUnavailable(RuntimeError):
    pass


@dataclass
class Loaded:
    version: int
    model: GaussianNB
    reference: dict[str, list[float]]


@dataclass
class ArmStats:
    requests: int = 0
    errors: int = 0
    latency_ms_total: float = 0.0


@dataclass
class Serving:
    prod: Loaded | None = None
    canary: Loaded | None = None
    canary_percent: int = 0
    min_canary_samples: int = 20
    max_canary_error_rate: float = 0.05
    stats: dict[str, ArmStats] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    recent: deque = field(default_factory=lambda: deque(maxlen=500))

    @classmethod
    def from_registry(cls, registry: ModelRegistry, name: str = "fraud", **kw) -> "Serving":
        st = registry.stages(name)["current"]
        s = cls(**kw)
        if "production" in st:
            s.prod = cls._load(registry, name, st["production"])
        if "canary" in st:
            s.canary = cls._load(registry, name, st["canary"])
            s.canary_percent = kw.get("canary_percent", 10)
        return s

    @staticmethod
    def _load(registry: ModelRegistry, name: str, version: int) -> Loaded:
        model_d, meta = registry.load(name, version)
        return Loaded(version, GaussianNB.from_dict(model_d), meta["reference"])

    def _arm_for(self, request_id: str) -> Loaded:
        if self.prod is None:
            raise ServiceUnavailable("no production model is loaded")
        if self.canary and self.canary_percent > 0:
            bucket = int(hashlib.md5(request_id.encode("utf-8")).hexdigest(), 16) % 100
            if bucket < self.canary_percent:
                return self.canary
        return self.prod

    def predict(self, request_id: str, raw: dict) -> dict:
        arm = self._arm_for(request_id)
        st = self.stats.setdefault(f"v{arm.version}", ArmStats())
        st.requests += 1
        t0 = time.perf_counter()
        try:
            x = featurize(raw)
        except (KeyError, ValueError, TypeError) as e:
            st.errors += 1
            self._check_rollback()
            raise ValueError(f"invalid features: {e}") from e
        probs = arm.model.predict_proba(x)
        st.latency_ms_total += (time.perf_counter() - t0) * 1000
        self.recent.append(x)
        self._check_rollback()
        return {"fraud_probability": round(probs[1], 4), "label": int(probs[1] >= 0.5), "model_version": arm.version}

    def _check_rollback(self) -> None:
        if not self.canary:
            return
        st = self.stats.get(f"v{self.canary.version}", ArmStats())
        if st.requests >= self.min_canary_samples and st.errors / st.requests > self.max_canary_error_rate:
            self.events.append({"at": time.time(), "event": "canary_rolled_back", "version": self.canary.version,
                                "error_rate": round(st.errors / st.requests, 4)})
            self.canary = None
            self.canary_percent = 0

    def set_canary(self, loaded: Loaded | None, percent: int) -> None:
        if not 0 <= percent <= 100:
            raise ValueError("percent must be 0-100")
        self.canary, self.canary_percent = loaded, percent if loaded else 0
        self.events.append({"at": time.time(), "event": "canary_set", "version": loaded.version if loaded else None,
                            "percent": self.canary_percent})

    def drift_report(self) -> dict:
        if self.prod is None or len(self.recent) < 30:
            return {"status": "insufficient_data", "live_samples": len(self.recent)}
        out = {}
        for j, f in enumerate(FEATURES):
            live = [x[j] for x in self.recent]
            score = psi(self.prod.reference[f], live)
            out[f] = {"psi": round(score, 4), "status": drift_status(score)}
        worst = max(v["psi"] for v in out.values())
        return {"status": drift_status(worst), "live_samples": len(self.recent), "features": out}
