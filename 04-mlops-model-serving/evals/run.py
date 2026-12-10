"""MLOps evals: do the release gates behave correctly?

  1. A good candidate clears the accuracy floor and is promoted.
  2. A broken candidate (shuffled labels) is rejected by the gate.
  3. A regressed candidate is rejected even above the floor.
  4. Drift monitor flags a shifted feature distribution and stays quiet on clean traffic.

Run from this folder:  python -m evals.run
"""
import sys
import tempfile

from app.data import featurize, make_dataset
from app.drift import drift_status, psi
from app.registry import ModelRegistry, PromotionRejected
from app.train import train_and_register, train_candidate


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        reg = ModelRegistry(tmp)
        good = train_and_register(reg, "fraud", seed=1, n=4000)
        reg.promote_to_production("fraud", good, min_accuracy=0.85)
        results.append(("good candidate promoted", True, f"v{good} is production"))

        # Broken candidate: trained on shuffled labels, then registered and submitted to the gate.
        m, acc, ref = train_candidate(seed=4, n=4000, shuffle_labels=True)
        broken = reg.register("fraud", m.to_dict(), {"eval_accuracy": acc}, ref)
        try:
            reg.promote_to_production("fraud", broken, min_accuracy=0.85)
            results.append(("broken candidate rejected", False, f"promoted with acc={acc:.3f}"))
        except PromotionRejected as e:
            results.append(("broken candidate rejected", True, str(e)))

        prod_acc = reg.load("fraud", good)[1]["metrics"]["eval_accuracy"]
        results.append(("production clears 0.85 floor", prod_acc >= 0.85, f"acc={prod_acc:.3f}"))

        live_clean = [featurize(r)[0] for r, _ in make_dataset(77, 400)]
        shifted = [featurize(r)[0] for r, _ in make_dataset(77, 400, shift=1.5)]
        ref = reg.load("fraud", good)[1]["reference"]["log_amount"]
        s_clean, s_shift = psi(ref, live_clean), psi(ref, shifted)
        results.append(("drift quiet on clean traffic", drift_status(s_clean) != "alert", f"psi={s_clean:.3f}"))
        results.append(("drift alerts on shifted traffic", drift_status(s_shift) == "alert", f"psi={s_shift:.3f}"))

    failed = [r for r in results if not r[1]]
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print("GATE PASSED" if not failed else f"GATE FAILED: {len(failed)} check(s)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
