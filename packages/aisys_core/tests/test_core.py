import httpx
import pytest

from aisys_core import (
    AllProvidersFailedError,
    AnthropicProvider,
    CircuitBreaker,
    FailoverRouter,
    HashRing,
    OfflineProvider,
    SkillRegistry,
    TransientLLMError,
    build_router,
    gate,
    run_evals,
)
from aisys_core.skills import parse_skill


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_breaker_opens_then_half_opens_then_closes():
    clock = FakeClock()
    cb = CircuitBreaker(failure_threshold=2, reset_timeout=10, clock=clock)
    assert cb.allow()
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "open" and not cb.allow()
    clock.t = 10
    assert cb.allow() and cb.state == "half_open"
    cb.record_success()
    assert cb.state == "closed"


def test_failover_uses_next_provider_when_primary_is_down():
    class Down:
        name = "down"

        def complete(self, s, u, *, max_tokens=512):
            raise TransientLLMError("boom")

    router = FailoverRouter(
        [Down(), OfflineProvider(lambda s, u: "fallback")],
        attempts=2,
        base_delay=0,
        sleep=lambda _: None,
    )
    resp = router.complete("sys", "user")
    assert resp.text == "fallback"
    assert resp.provider == "offline:rules"
    assert resp.attempted[0].startswith("down:failed")


def test_all_providers_failing_raises():
    class Down:
        name = "down"

        def complete(self, s, u, *, max_tokens=512):
            raise TransientLLMError("x")

    router = FailoverRouter([Down()], attempts=1, sleep=lambda _: None)
    with pytest.raises(AllProvidersFailedError):
        router.complete("s", "u")


def test_anthropic_provider_maps_http_errors():
    def handler(request):
        return httpx.Response(503, json={"error": "overloaded"})

    p = AnthropicProvider("k", transport=httpx.MockTransport(handler))
    with pytest.raises(TransientLLMError):
        p.complete("s", "u")


def test_build_router_is_offline_without_key():
    router = build_router(lambda s, u: "rules", env={})
    assert [p.name for p in router.providers] == ["offline:rules"]


def test_build_router_prefers_anthropic_with_key():
    router = build_router(lambda s, u: "rules", env={"ANTHROPIC_API_KEY": "k"})
    assert router.providers[0].name.startswith("anthropic:")
    assert router.providers[-1].name == "offline:rules"


def test_hash_ring_is_stable_and_moves_few_keys():
    keys = [f"doc-{i}" for i in range(2000)]
    ring = HashRing(["s1", "s2", "s3"])
    before = {k: ring.get(k) for k in keys}
    ring.add_node("s4")
    moved = sum(1 for k in keys if ring.get(k) != before[k])
    assert moved < len(keys) * 0.35  # ~1/4 expected; modulo hashing would move ~3/4
    assert all(ring.get(k) in ring.nodes for k in keys)


def test_hash_ring_empty_raises():
    with pytest.raises(LookupError):
        HashRing().get("x")


def test_parse_skill_requires_frontmatter():
    with pytest.raises(ValueError):
        parse_skill("no frontmatter", "x")
    s = parse_skill("---\nname: a\ndescription: does things\n---\nbody", "x")
    assert s.name == "a" and s.body == "body"


def test_skill_registry_match(tmp_path):
    d = tmp_path / "invoice"
    d.mkdir()
    (d / "SKILL.md").write_text("---\nname: invoice\ndescription: extract totals from invoices\n---\nDo it", encoding="utf-8")
    reg = SkillRegistry(tmp_path)
    assert reg.names() == ["invoice"]
    assert reg.match("please extract the invoice totals")[0].name == "invoice"


def test_run_evals_and_gate():
    cases = [{"id": 1, "x": 2}, {"id": 2, "x": 3}]
    summary = run_evals(
        cases,
        predict=lambda c: c["x"] * 2,
        scorer=lambda c, out: (out == 4, 1.0 if out == 4 else 0.0, "ok"),
    )
    assert summary["pass_rate"] == 0.5
    assert not gate(summary, 0.9)
    assert gate(summary, 0.5)


def test_run_evals_counts_crashes_as_failures():
    summary = run_evals([{"id": 1}], predict=lambda c: 1 / 0, scorer=lambda c, o: (True, 1.0, ""))
    assert summary["passed"] == 0
