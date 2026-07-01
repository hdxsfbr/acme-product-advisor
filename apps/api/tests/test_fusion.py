"""Unit tests for the Reciprocal Rank Fusion core and confidence calibration.

These exercise the scale-free fusion math and the confidence thresholds directly with synthetic
inputs, independent of the database, so the retrieval contract stays pinned even if the upstream
signal scorers change.
"""

from dataclasses import dataclass

from app.services.retrieval import (
    CONFIDENCE_HIGH_MIN,
    CONFIDENCE_LOW_MAX,
    HIGH_EXACT_MODEL_SCORE,
    RRF_EXACT_K,
    RRF_K,
    RRF_WEIGHTS,
    RetrievalResult,
    _ranked_ids,
    fuse_rrf,
    retrieval_confidence,
)


@dataclass
class _Chunk:
    """Minimal stand-in for ``DocumentChunk`` so we can build ``RetrievalResult`` without a DB."""

    id: int
    source_title: str = "t"
    source_url: str = "u"


def _result(score: float, *, exact: float = 0.0, cid: int = 1) -> RetrievalResult:
    return RetrievalResult(_Chunk(cid), score, 0.0, 0.0, exact, 0.0)


def test_ranked_ids_orders_by_descending_score_and_drops_non_positive():
    ranked = _ranked_ids([("a", 0.2), ("b", 0.9), ("c", 0.0), ("d", 0.5)])
    assert ranked == ["b", "d", "a"]  # zero-score "c" is dropped


def test_ranked_ids_tie_break_is_deterministic_via_secondary():
    ranked = _ranked_ids([("z", 0.5), ("a", 0.5), ("m", 0.5)], secondary=lambda cid: cid)
    assert ranked == ["a", "m", "z"]


def test_rrf_contribution_matches_weight_over_k_plus_rank():
    # Single signal, single id at rank 0: contribution == weight / (RRF_K + 0).
    fused = fuse_rrf({"text": ["x"]})
    assert fused["x"] == RRF_WEIGHTS["text"] / RRF_K


def test_rrf_rewards_agreement_across_signals():
    # A chunk ranked highly by two signals beats one ranked top by a single signal.
    fused = fuse_rrf({"text": ["shared", "solo"], "vector": ["shared", "other"]})
    assert fused["shared"] > fused["solo"]
    assert fused["shared"] > fused["other"]


def test_rrf_is_scale_free_across_signals():
    # Fusion depends only on rank order, not on the raw magnitudes that produced it. Two signals with
    # wildly different magnitude scales but identical orderings must yield identical fused scores.
    order = ["a", "b", "c"]
    small = _ranked_ids([(cid, 0.001 * (len(order) - i)) for i, cid in enumerate(order)])
    large = _ranked_ids([(cid, 1000.0 * (len(order) - i)) for i, cid in enumerate(order)])
    assert small == large == order
    assert fuse_rrf({"text": small}) == fuse_rrf({"text": large})


def test_exact_model_signal_dominates_via_weight_and_tighter_k():
    # An exact-model top hit must outrank a chunk that tops every other signal, encoding the prior
    # that a clean model-number match on the canonical page is the strongest evidence.
    fused = fuse_rrf(
        {
            "exact_model": ["page"],
            "text": ["noise", "page"],
            "vector": ["noise", "page"],
            "metadata": ["noise"],
        }
    )
    assert fused["page"] > fused["noise"]
    # The exact contribution alone (weight 3.0 / RRF_EXACT_K) outweighs every other signal at rank 0.
    exact_only = RRF_WEIGHTS["exact_model"] / RRF_EXACT_K
    rest = (
        RRF_WEIGHTS["text"] / RRF_K
        + RRF_WEIGHTS["vector"] / RRF_K
        + RRF_WEIGHTS["metadata"] / RRF_K
    )
    assert exact_only > rest


def test_confidence_low_when_top_score_below_floor():
    assert retrieval_confidence([_result(CONFIDENCE_LOW_MAX - 1e-6)]) == "low"
    assert retrieval_confidence([]) == "low"


def test_confidence_medium_in_the_grounded_band():
    midpoint = (CONFIDENCE_LOW_MAX + CONFIDENCE_HIGH_MIN) / 2
    assert retrieval_confidence([_result(midpoint)]) == "medium"


def test_confidence_high_via_fused_score_or_exact_model():
    assert retrieval_confidence([_result(CONFIDENCE_HIGH_MIN)]) == "high"
    # Even a modest fused score reads high when it is carried by a clean exact-model match.
    assert retrieval_confidence([_result(CONFIDENCE_LOW_MAX + 1e-3, exact=HIGH_EXACT_MODEL_SCORE)]) == "high"


def test_confidence_uses_only_the_top_result():
    results = [_result(CONFIDENCE_LOW_MAX - 1e-6), _result(CONFIDENCE_HIGH_MIN + 1.0)]
    assert retrieval_confidence(results) == "low"
