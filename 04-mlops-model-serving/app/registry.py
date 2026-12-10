"""File-based model registry with versions, stages, a promotion gate and an audit history.

Layout:  <root>/<name>/v<N>/{model.json, meta.json}  and  <root>/<name>/stages.json
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path


class PromotionRejected(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, name: str) -> Path:
        return self.root / name

    def versions(self, name: str) -> list[int]:
        d = self._dir(name)
        if not d.exists():
            return []
        return sorted(int(m.group(1)) for p in d.iterdir() if (m := re.fullmatch(r"v(\d+)", p.name)))

    def register(self, name: str, model: dict, metrics: dict, reference: dict[str, list[float]]) -> int:
        v = max(self.versions(name), default=0) + 1
        d = self._dir(name) / f"v{v}"
        d.mkdir(parents=True)
        (d / "model.json").write_text(json.dumps(model), encoding="utf-8")
        meta = {"version": v, "metrics": metrics, "reference": reference, "registered_at": time.time()}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return v

    def load(self, name: str, version: int) -> tuple[dict, dict]:
        d = self._dir(name) / f"v{version}"
        return json.loads((d / "model.json").read_text("utf-8")), json.loads((d / "meta.json").read_text("utf-8"))

    def stages(self, name: str) -> dict:
        p = self._dir(name) / "stages.json"
        return json.loads(p.read_text("utf-8")) if p.exists() else {"current": {}, "history": []}

    def _write_stages(self, name: str, st: dict) -> None:
        self._dir(name).mkdir(parents=True, exist_ok=True)
        (self._dir(name) / "stages.json").write_text(json.dumps(st, indent=2), encoding="utf-8")

    def set_stage(self, name: str, version: int, stage: str, *, actor: str, reason: str) -> None:
        if version not in self.versions(name):
            raise ValueError(f"{name} v{version} does not exist")
        st = self.stages(name)
        st["current"][stage] = version
        st["history"].append({"at": time.time(), "stage": stage, "version": version, "actor": actor, "reason": reason})
        self._write_stages(name, st)

    def promote_to_production(
        self, name: str, version: int, *, min_accuracy: float = 0.85, max_regression: float = 0.02, actor: str = "ci"
    ) -> None:
        """Gate: candidate must clear an absolute floor and must not regress vs. the current production model."""
        _, cand = self.load(name, version)
        acc = cand["metrics"]["eval_accuracy"]
        if acc < min_accuracy:
            raise PromotionRejected(f"v{version} accuracy {acc:.3f} below floor {min_accuracy}")
        prod_v = self.stages(name)["current"].get("production")
        if prod_v is not None and prod_v != version:
            _, prod = self.load(name, prod_v)
            prod_acc = prod["metrics"]["eval_accuracy"]
            if acc < prod_acc - max_regression:
                raise PromotionRejected(f"v{version} ({acc:.3f}) regresses vs production v{prod_v} ({prod_acc:.3f})")
        self.set_stage(name, version, "production", actor=actor, reason=f"eval_accuracy={acc:.3f}")
