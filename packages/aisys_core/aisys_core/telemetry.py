"""Structured tracing: spans with timing and attributes, emitted as JSON lines."""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from typing import Callable, Iterator

log = logging.getLogger("aisys.trace")


class Tracer:
    def __init__(self, sink: Callable[[dict], None] | None = None) -> None:
        self.spans: list[dict] = []
        self._sink = sink

    @contextmanager
    def span(self, name: str, **attrs) -> Iterator[dict]:
        rec: dict = {"span": name, "id": uuid.uuid4().hex[:8], "attrs": dict(attrs)}
        t0 = time.perf_counter()
        try:
            yield rec
            rec["status"] = "ok"
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            self.spans.append(rec)
            log.info(json.dumps(rec, default=str))
            if self._sink:
                self._sink(rec)
