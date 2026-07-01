"""Pure retrieval-metric functions.

All functions are side-effect-free and operate on plain Python types so they
can be unit-tested without a database.

Conventions
-----------
- ``retrieved`` — ordered list of document identifiers as returned by the
  retrieval pipeline (position 0 = highest-ranked).
- ``relevant`` — set of identifiers that are judged relevant for the query.
- Identifiers are arbitrary strings; callers decide what to use (source_url,
  chunk_id, URL path fragment, …).
- ``k`` must be >= 1; functions clip to ``len(retrieved)`` silently.
"""

from __future__ import annotations

import math
from typing import Sequence


def recall_at_k(retrieved: Sequence[str], relevant: frozenset[str], k: int) -> float:
    """Fraction of relevant documents found in the top-*k* retrieved results.

    Returns 0.0 when ``relevant`` is empty (vacuous case).
    """
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    hits = len(top_k & relevant)
    return hits / len(relevant)


def mrr(retrieved: Sequence[str], relevant: frozenset[str]) -> float:
    """Mean Reciprocal Rank — reciprocal of the rank of the first relevant hit.

    Returns 0.0 when no relevant document is found or ``relevant`` is empty.
    """
    if not relevant:
        return 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _dcg(gains: Sequence[float]) -> float:
    """Discounted Cumulative Gain for an ordered list of graded relevance scores."""
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: frozenset[str],
    k: int,
    *,
    binary: bool = True,
) -> float:
    """Normalised Discounted Cumulative Gain at position *k*.

    With ``binary=True`` (default) each retrieved item scores 1 if relevant,
    0 otherwise.  ``binary=False`` is reserved for future graded relevance but
    not yet implemented.

    Returns 0.0 when ``relevant`` is empty.
    """
    if not relevant:
        return 0.0
    top_k = list(retrieved[:k])
    gains = [1.0 if doc_id in relevant else 0.0 for doc_id in top_k]
    dcg_val = _dcg(gains)
    # Ideal DCG: all relevant docs ranked first (up to min(|relevant|, k) hits)
    ideal_hits = min(len(relevant), k)
    ideal_gains = [1.0] * ideal_hits + [0.0] * (k - ideal_hits)
    idcg_val = _dcg(ideal_gains)
    if idcg_val == 0.0:
        return 0.0
    return dcg_val / idcg_val


def aggregate_retrieval_metrics(
    results: list[dict],
) -> dict[str, float]:
    """Average recall@5, MRR, and nDCG@5 across a list of per-query metric dicts.

    Each dict must have keys ``recall_at_5``, ``mrr``, ``ndcg_at_5``.
    Returns a dict with the same keys prefixed with ``avg_``.
    """
    if not results:
        return {"avg_recall_at_5": 0.0, "avg_mrr": 0.0, "avg_ndcg_at_5": 0.0}
    n = len(results)
    return {
        "avg_recall_at_5": sum(r["recall_at_5"] for r in results) / n,
        "avg_mrr": sum(r["mrr"] for r in results) / n,
        "avg_ndcg_at_5": sum(r["ndcg_at_5"] for r in results) / n,
    }
