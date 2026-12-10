"""Train a candidate, score it on a FIXED evaluation set, and register it.

Run:  python -m app.train --registry registry --name fraud
"""
from __future__ import annotations

import argparse
import random

from .data import FEATURES, featurize, make_dataset
from .model import GaussianNB
from .registry import ModelRegistry

EVAL_SEED, EVAL_N = 999, 1000  # same holdout for every candidate, so promotion comparisons are fair


def accuracy(model: GaussianNB, rows) -> float:
    ok = sum(model.predict(featurize(r)) == y for r, y in rows)
    return ok / len(rows)


def train_candidate(seed: int, n: int, *, shift: float = 0.0, shuffle_labels: bool = False):
    train_rows = make_dataset(seed, n, shift)
    X = [featurize(r) for r, _ in train_rows]
    y = [t for _, t in train_rows]
    if shuffle_labels:  # deliberately broken candidate, used by evals to prove the gate works
        random.Random(seed).shuffle(y)
    model = GaussianNB().fit(X, y)
    eval_acc = accuracy(model, make_dataset(EVAL_SEED, EVAL_N))
    reference = {f: [x[j] for x in X] for j, f in enumerate(FEATURES)}
    return model, eval_acc, reference


def train_and_register(registry: ModelRegistry, name: str, **kw) -> int:
    model, acc, reference = train_candidate(**kw)
    return registry.register(name, model.to_dict(), {"eval_accuracy": acc, "train_seed": kw["seed"], "n": kw["n"]}, reference)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="registry")
    ap.add_argument("--name", default="fraud")
    args = ap.parse_args()
    reg = ModelRegistry(args.registry)
    v1 = train_and_register(reg, args.name, seed=1, n=4000)
    reg.promote_to_production(args.name, v1, actor="train-cli", min_accuracy=0.85)
    v2 = train_and_register(reg, args.name, seed=2, n=6000)
    print(f"registered v{v1} (production) and v{v2} (candidate)")
    try:
        reg.promote_to_production(args.name, v2, actor="train-cli", min_accuracy=0.85)
        print(f"promoted v{v2} to production")
    except Exception as e:  # noqa: BLE001 - report the gate decision, do not crash the pipeline
        print(f"v{v2} not promoted: {e}")


if __name__ == "__main__":
    main()
