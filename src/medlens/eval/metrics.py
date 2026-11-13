"""Evaluation metrics with proper statistics (bootstrap CIs, paired McNemar test).

Retrieval metrics are document-level: chunks are collapsed to their parent article in rank
order, because the unit a clinician cares about (and PubMedQA's gold label) is the article.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np


# ------------------------------------------------------------------------- retrieval
def dedupe_docs(doc_ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(doc_ids))


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return len(set(ranked[:k]) & gold) / len(gold) if gold else 0.0


def reciprocal_rank(ranked: Sequence[str], gold: set[str], k: int | None = None) -> float:
    for i, d in enumerate(ranked[:k] if k else ranked, start=1):
        if d in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in gold)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------------- classification
LABELS = ("yes", "no", "maybe")


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(np.mean([t == p for t, p in zip(y_true, y_pred)])) if y_true else 0.0


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> float:
    f1s = []
    for lab in labels:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str] = LABELS) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t]][idx[p]] += 1
    return m


# ----------------------------------------------------------------------------- stats
def bootstrap_ci(
    values: Sequence[float] | Sequence[tuple],
    stat: Callable[[Sequence], float] = lambda v: float(np.mean(v)),
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap: returns (point estimate, lower, upper)."""
    vals = list(values)
    if not vals:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    n = len(vals)
    boots = [stat([vals[i] for i in rng.integers(0, n, n)]) for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return stat(vals), float(lo), float(hi)


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, float]:
    """Exact (binomial) McNemar test for paired classifiers on the same items."""
    b = sum(a and not c for a, c in zip(correct_a, correct_b))  # A right, B wrong
    c = sum(c and not a for a, c in zip(correct_a, correct_b))  # B right, A wrong
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "p_value": 1.0}
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return {"b": b, "c": c, "p_value": min(1.0, p)}


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0
