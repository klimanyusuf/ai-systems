"""LLM providers with retries, circuit breakers and ordered failover.

The router always ends in an OfflineProvider (deterministic rules), so a
provider outage degrades answer quality instead of taking the system down.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol, Sequence

import httpx

from .resilience import CircuitBreaker, retry_call

log = logging.getLogger("aisys.llm")


class TransientLLMError(RuntimeError):
    """Timeout, 429 or 5xx. Safe to retry or fail over."""


class PermanentLLMError(RuntimeError):
    """Bad request or auth. Do not retry; fail over."""


class AllProvidersFailedError(RuntimeError):
    """Every provider failed or was refused by its breaker."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    latency_ms: float
    attempted: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> str: ...


class AnthropicProvider:
    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        api_key: str,
        model: str = "claude-haiku-5-5",
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = f"anthropic:{model}"
        self.model = model
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> str:
        try:
            r = self._client.post(
                self.API_URL,
                headers=self._headers,
                json={
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
            )
        except httpx.TransportError as e:
            raise TransientLLMError(str(e)) from e
        if r.status_code == 429 or r.status_code >= 500:
            raise TransientLLMError(f"HTTP {r.status_code}")
        if r.status_code >= 400:
            raise PermanentLLMError(f"HTTP {r.status_code}: {r.text[:200]}")
        body = r.json()
        return "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")


class OfflineProvider:
    """Deterministic fallback. Needs no network or key."""

    def __init__(self, fn: Callable[[str, str], str], name: str = "offline:rules") -> None:
        self.name = name
        self._fn = fn

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> str:
        return self._fn(system, user)


class FailoverRouter:
    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        attempts: int = 2,
        base_delay: float = 0.2,
        failure_threshold: int = 3,
        reset_timeout: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = list(providers)
        self.breakers = {
            p.name: CircuitBreaker(failure_threshold, reset_timeout) for p in self.providers
        }
        self.attempts = attempts
        self.base_delay = base_delay
        self._sleep = sleep

    def complete(self, system: str, user: str, *, max_tokens: int = 512) -> LLMResponse:
        attempted: list[str] = []
        for p in self.providers:
            breaker = self.breakers[p.name]
            if not breaker.allow():
                attempted.append(f"{p.name}:skipped-open")
                continue
            attempted.append(p.name)
            t0 = time.perf_counter()
            try:
                text = retry_call(
                    lambda: p.complete(system, user, max_tokens=max_tokens),
                    attempts=self.attempts,
                    base_delay=self.base_delay,
                    retry_on=(TransientLLMError,),
                    sleep=self._sleep,
                )
            except Exception as e:  # noqa: BLE001 - any provider error means fail over
                breaker.record_failure()
                attempted[-1] += f":failed({type(e).__name__})"
                log.warning("provider %s failed: %s", p.name, e)
                continue
            breaker.record_success()
            return LLMResponse(
                text=text,
                provider=p.name,
                latency_ms=(time.perf_counter() - t0) * 1000,
                attempted=attempted,
            )
        raise AllProvidersFailedError(f"all providers failed: {attempted}")


def build_router(
    offline_fn: Callable[[str, str], str],
    env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> FailoverRouter:
    """Primary = Anthropic when ANTHROPIC_API_KEY is set (and AISYS_LLM_MODE != offline).
    Final fallback = deterministic rules supplied by the calling system."""
    env = os.environ if env is None else env
    providers: list[LLMProvider] = []
    key = env.get("ANTHROPIC_API_KEY")
    if key and env.get("AISYS_LLM_MODE", "auto") != "offline":
        providers.append(
            AnthropicProvider(key, model=env.get("AISYS_MODEL", "claude-haiku-5-5"), transport=transport)
        )
    providers.append(OfflineProvider(offline_fn))
    return FailoverRouter(providers)
