"""
Sampling helpers for benchmarks.

`stratified_sample` returns target_n samples with per-type counts proportional
to the full pool (deterministic given seed).

`select_samples` is the unified entry point used by all benchmark runners.
Each benchmark passes a `mode` literal ("stratified" | "sequential") which it
defines at the top of its file as `SAMPLING_MODE`. Edit that constant in the
benchmark file to switch sampling strategy.
"""
from collections import Counter
from typing import Callable, List
import random


def stratified_sample(samples: list, get_type: Callable, target_n: int, seed: int = 42) -> List:
    if not samples or target_n <= 0:
        return []

    counts = Counter(get_type(s) for s in samples)
    total = sum(counts.values())

    # Proportional quotas (rounded)
    quotas = {t: round(c / total * target_n) for t, c in counts.items()}

    # Fix rounding drift so sum(quotas) == target_n
    drift = target_n - sum(quotas.values())
    if drift > 0:
        # add remainder to the largest bucket(s)
        for t in sorted(counts, key=lambda x: (-counts[x], x)):
            if drift == 0:
                break
            quotas[t] += 1
            drift -= 1
    elif drift < 0:
        # remove excess from the largest bucket(s)
        for t in sorted(counts, key=lambda x: (-counts[x], x)):
            if drift == 0:
                break
            if quotas[t] > 0:
                quotas[t] -= 1
                drift += 1

    rng = random.Random(seed)

    # Group by type
    groups: dict = {}
    for s in samples:
        groups.setdefault(get_type(s), []).append(s)

    selected = []
    for t, pool in groups.items():
        q = quotas.get(t, 0)
        if q <= 0:
            continue
        rng.shuffle(pool)
        selected.extend(pool[:q])

    # Final shuffle so different types are interleaved
    rng.shuffle(selected)
    return selected


def select_samples(
    samples: list,
    get_type: Callable,
    target_n: int,
    *,
    mode: str = "stratified",
    seed: int = 42,
) -> List:
    """Pick samples by mode literal.

    - "stratified": balanced per question type (paper runs).
    - "sequential": first target_n in dataset order (fast debug runs).
    """
    if mode == "sequential":
        return samples[:target_n]
    if mode == "stratified":
        return stratified_sample(samples, get_type, target_n, seed=seed)
    raise ValueError(
        f"mode must be 'stratified' or 'sequential', got {mode!r}"
    )
