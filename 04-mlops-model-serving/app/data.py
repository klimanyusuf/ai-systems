"""Synthetic card-transaction data and feature engineering.

`shift` moves the amount distribution, which is how the drift check is exercised.
"""
from __future__ import annotations

import math
import random

FEATURES = ["log_amount", "hour", "country_mismatch", "new_device"]


def make_dataset(seed: int, n: int, shift: float = 0.0) -> list[tuple[dict, int]]:
    rng = random.Random(seed)
    rows: list[tuple[dict, int]] = []
    for _ in range(n):
        fraud = rng.random() < 0.2
        if fraud:
            amount = rng.lognormvariate(6.0 + shift, 0.8)
            hour = rng.choice([0, 1, 2, 3, 4, 22, 23]) if rng.random() < 0.7 else rng.randint(0, 23)
            cm = 1 if rng.random() < 0.7 else 0
            nd = 1 if rng.random() < 0.75 else 0
        else:
            amount = rng.lognormvariate(3.5 + shift, 0.9)
            hour = rng.randint(7, 21) if rng.random() < 0.8 else rng.randint(0, 23)
            cm = 1 if rng.random() < 0.08 else 0
            nd = 1 if rng.random() < 0.15 else 0
        rows.append(({"amount": round(amount, 2), "hour": hour, "country_mismatch": cm, "new_device": nd}, int(fraud)))
    return rows


def featurize(d: dict) -> list[float]:
    """Raises KeyError / ValueError / TypeError on bad input. The serving layer counts these as errors."""
    amount = float(d["amount"])
    hour = int(d["hour"])
    if amount < 0:
        raise ValueError("amount must be >= 0")
    if not 0 <= hour <= 23:
        raise ValueError("hour must be 0-23")
    return [math.log1p(amount), float(hour), float(int(d["country_mismatch"])), float(int(d["new_device"]))]
