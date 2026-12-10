import pytest

from app.data import featurize, make_dataset
from app.drift import drift_status, psi
from app.model import GaussianNB
from app.registry import ModelRegistry, PromotionRejected
from app.serving import ServiceUnavailable, Serving
from app.train import train_and_register, train_candidate


@pytest.fixture
def reg(tmp_path):
    return ModelRegistry(tmp_path)


def test_naive_bayes_learns_separable_data():
    X = [[0.0], [0.1], [5.0], [5.1]]
    y = [0, 0, 1, 1]
    m = GaussianNB().fit(X, y)
    assert m.predict([0.05]) == 0 and m.predict([4.9]) == 1
    round_trip = GaussianNB.from_dict(m.to_dict())
    assert round_trip.predict([4.9]) == 1


def test_featurize_rejects_bad_input():
    with pytest.raises(ValueError):
        featurize({"amount": -1, "hour": 3, "country_mismatch": 0, "new_device": 0})
    with pytest.raises(ValueError):
        featurize({"amount": 1, "hour": 24, "country_mismatch": 0, "new_device": 0})
    with pytest.raises(KeyError):
        featurize({"amount": 1})


def test_registry_versions_and_gate_floor(reg):
    v = train_and_register(reg, "fraud", seed=1, n=1500)
    assert reg.versions("fraud") == [v]
    with pytest.raises(PromotionRejected):
        reg.promote_to_production("fraud", v, min_accuracy=1.01)


def test_gate_blocks_regression_against_production(reg):
    good = train_and_register(reg, "fraud", seed=1, n=2500)
    reg.promote_to_production("fraud", good, min_accuracy=0.8)
    m, acc, ref = train_candidate(seed=4, n=2500, shuffle_labels=True)
    bad = reg.register("fraud", m.to_dict(), {"eval_accuracy": min(acc, 0.5)}, ref)
    with pytest.raises(PromotionRejected):
        reg.promote_to_production("fraud", bad, min_accuracy=0.0)
    assert reg.stages("fraud")["current"]["production"] == good


def test_promotions_are_audited(reg):
    v = train_and_register(reg, "fraud", seed=1, n=1500)
    reg.promote_to_production("fraud", v, min_accuracy=0.5, actor="alice")
    hist = reg.stages("fraud")["history"]
    assert hist[-1]["actor"] == "alice" and hist[-1]["stage"] == "production"


def test_psi_is_zero_for_identical_and_large_for_shifted():
    ref = [float(i) for i in range(1000)]
    assert psi(ref, ref) < 0.01
    assert drift_status(psi(ref, [v + 500 for v in ref])) == "alert"


def test_canary_routes_a_share_and_rolls_back_on_errors(reg):
    v1 = train_and_register(reg, "fraud", seed=1, n=1500)
    v2 = train_and_register(reg, "fraud", seed=2, n=1500)
    reg.promote_to_production("fraud", v1, min_accuracy=0.5)
    s = Serving.from_registry(reg, "fraud")
    m, meta = reg.load("fraud", v2)
    from app.serving import Loaded

    s.set_canary(Loaded(v2, GaussianNB.from_dict(m), meta["reference"]), 50)
    ok_payload = {"amount": 20.0, "hour": 12, "country_mismatch": 0, "new_device": 0}
    seen = {s.predict(f"req-{i}", ok_payload)["model_version"] for i in range(200)}
    assert seen == {v1, v2}

    # Canary starts failing: enough bad requests routed there trigger automatic rollback.
    for i in range(400):
        try:
            s.predict(f"bad-{i}", {"amount": -5, "hour": 1, "country_mismatch": 0, "new_device": 0})
        except ValueError:
            pass
    assert s.canary is None
    assert any(e["event"] == "canary_rolled_back" for e in s.events)


def test_no_production_means_unavailable(reg):
    s = Serving.from_registry(reg, "fraud")
    with pytest.raises(ServiceUnavailable):
        s.predict("x", {"amount": 1, "hour": 1, "country_mismatch": 0, "new_device": 0})


def test_drift_report_flags_shift(reg):
    v = train_and_register(reg, "fraud", seed=1, n=1500)
    reg.promote_to_production("fraud", v, min_accuracy=0.5)
    s = Serving.from_registry(reg, "fraud")
    for r, _ in make_dataset(5, 200, shift=2.0):
        s.predict("d", r)
    assert s.drift_report()["features"]["log_amount"]["status"] == "alert"
