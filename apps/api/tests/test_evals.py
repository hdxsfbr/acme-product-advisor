"""Unit tests for eval harness components.

Covers:
- metrics.py  — known-input/output assertions for recall_at_k, mrr, ndcg_at_k
- judge.py    — smoke test that functions return the expected shape under MOCK_LLM
- run.py      — integration smoke test against a seeded SQLite DB (MOCK_LLM=true)
"""

from __future__ import annotations

import os

os.environ["DATABASE_URL"] = "sqlite:///./test.db"
os.environ["MOCK_LLM"] = "true"

from app.evals.metrics import mrr, ndcg_at_k, recall_at_k

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

RELEVANT = frozenset(["a", "b", "c"])


# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------


class TestRecallAtK:
    def test_perfect_recall(self) -> None:
        assert recall_at_k(["a", "b", "c", "d", "e"], RELEVANT, k=5) == 1.0

    def test_zero_recall(self) -> None:
        assert recall_at_k(["x", "y", "z"], RELEVANT, k=3) == 0.0

    def test_partial_recall(self) -> None:
        result = recall_at_k(["a", "x", "y"], RELEVANT, k=3)
        assert abs(result - 1 / 3) < 1e-9

    def test_k_clips_to_list_length(self) -> None:
        # k larger than list — should not error
        result = recall_at_k(["a"], RELEVANT, k=10)
        assert abs(result - 1 / 3) < 1e-9

    def test_empty_relevant_returns_zero(self) -> None:
        assert recall_at_k(["a", "b"], frozenset(), k=5) == 0.0

    def test_empty_retrieved_returns_zero(self) -> None:
        assert recall_at_k([], RELEVANT, k=5) == 0.0

    def test_recall_capped_by_k(self) -> None:
        # Only first 2 items inspected even though 'c' is at position 3
        result = recall_at_k(["a", "b", "c"], RELEVANT, k=2)
        assert abs(result - 2 / 3) < 1e-9


# ---------------------------------------------------------------------------
# mrr
# ---------------------------------------------------------------------------


class TestMRR:
    def test_first_result_relevant(self) -> None:
        assert mrr(["a", "x", "y"], RELEVANT) == 1.0

    def test_second_result_relevant(self) -> None:
        assert abs(mrr(["x", "a", "y"], RELEVANT) - 0.5) < 1e-9

    def test_third_result_relevant(self) -> None:
        assert abs(mrr(["x", "y", "a"], RELEVANT) - 1 / 3) < 1e-9

    def test_no_relevant(self) -> None:
        assert mrr(["x", "y", "z"], RELEVANT) == 0.0

    def test_empty_retrieved(self) -> None:
        assert mrr([], RELEVANT) == 0.0

    def test_empty_relevant(self) -> None:
        assert mrr(["a", "b"], frozenset()) == 0.0


# ---------------------------------------------------------------------------
# ndcg_at_k
# ---------------------------------------------------------------------------


class TestNDCGAtK:
    def test_perfect_ranking(self) -> None:
        # All relevant items at top
        assert abs(ndcg_at_k(["a", "b", "c", "x", "y"], RELEVANT, k=5) - 1.0) < 1e-9

    def test_zero_recall(self) -> None:
        assert ndcg_at_k(["x", "y", "z"], RELEVANT, k=3) == 0.0

    def test_empty_relevant(self) -> None:
        assert ndcg_at_k(["a", "b"], frozenset(), k=5) == 0.0

    def test_single_relevant_at_rank_1(self) -> None:
        # ideal DCG = 1/log2(2) = 1.0, actual DCG = 1/log2(2) = 1.0
        rel = frozenset(["a"])
        assert abs(ndcg_at_k(["a", "x"], rel, k=2) - 1.0) < 1e-9

    def test_single_relevant_at_rank_2(self) -> None:
        import math

        rel = frozenset(["a"])
        # actual DCG = 1/log2(3), ideal DCG = 1/log2(2)
        expected = (1 / math.log2(3)) / (1 / math.log2(2))
        assert abs(ndcg_at_k(["x", "a"], rel, k=2) - expected) < 1e-9

    def test_k_clips_correctly(self) -> None:
        # k=1 — only the first doc counts
        assert ndcg_at_k(["a", "b", "c"], RELEVANT, k=1) == 1.0
        assert ndcg_at_k(["x", "a", "b"], RELEVANT, k=1) == 0.0


# ---------------------------------------------------------------------------
# judge.py smoke tests
# ---------------------------------------------------------------------------


class TestJudge:
    def test_faithfulness_returns_expected_shape(self) -> None:
        from app.evals.judge import faithfulness

        result = faithfulness(
            answer="The AX-940 is a handheld radiation isotope identifier.",
            contexts=["The AX-940 is a portable handheld radiation isotope identifier."],
        )
        assert "score" in result
        assert "verdict" in result
        assert "raw" in result
        assert isinstance(result["score"], float)
        assert 0.0 <= result["score"] <= 1.0
        assert result["verdict"] in ("YES", "NO")

    def test_faithfulness_empty_answer(self) -> None:
        from app.evals.judge import faithfulness

        result = faithfulness(answer="", contexts=["some context"])
        assert result["score"] == 0.0
        assert result["verdict"] == "NO"

    def test_faithfulness_empty_contexts(self) -> None:
        from app.evals.judge import faithfulness

        result = faithfulness(answer="some answer", contexts=[])
        assert result["score"] == 0.0
        assert result["verdict"] == "NO"

    def test_answer_relevance_returns_expected_shape(self) -> None:
        from app.evals.judge import answer_relevance

        result = answer_relevance(
            question="What is the AX-940 used for?",
            answer="The AX-940 is used for field isotope identification in HAZMAT response.",
        )
        assert "score" in result
        assert "verdict" in result
        assert "raw" in result
        assert isinstance(result["score"], float)
        assert 0.0 <= result["score"] <= 1.0
        assert result["verdict"] in ("YES", "NO")

    def test_answer_relevance_empty_answer(self) -> None:
        from app.evals.judge import answer_relevance

        result = answer_relevance(question="What is the AX-940?", answer="")
        assert result["score"] == 0.0
        assert result["verdict"] == "NO"

    def test_answer_relevance_empty_question(self) -> None:
        from app.evals.judge import answer_relevance

        result = answer_relevance(question="", answer="Some answer.")
        assert result["score"] == 0.0
        assert result["verdict"] == "NO"


# ---------------------------------------------------------------------------
# run.py smoke test
# ---------------------------------------------------------------------------


class TestRunSmoke:
    """Integration test: runs the full eval pipeline against the seeded test DB."""

    def test_run_completes_and_persists_results(self, client) -> None:  # noqa: ANN001
        """run() should complete without error and write EvalRun + EvalResults."""
        from sqlalchemy import select

        from app.core.database import SessionLocal
        from app.evals.run import run
        from app.models import EvalResult, EvalRun

        run()

        with SessionLocal() as db:
            runs = db.scalars(select(EvalRun).where(EvalRun.status == "completed")).all()
            assert len(runs) >= 1, "Expected at least one completed EvalRun"

            latest_run = max(runs, key=lambda r: r.started_at)
            results = db.scalars(
                select(EvalResult).where(EvalResult.run_id == latest_run.id)
            ).all()
            assert len(results) > 0, "Expected EvalResults to be persisted"
            # Every result should have a known outcome
            for res in results:
                assert res.result in ("pass", "fail")

    def test_dataset_has_expected_coverage(self) -> None:
        from app.evals.dataset import EVAL_DATASET, answerable_items, refusal_items

        assert len(EVAL_DATASET) >= 20, "Dataset should have at least 20 items"
        assert len(answerable_items()) >= 14, "Should have at least 14 answerable items"
        assert len(refusal_items()) >= 5, "Should have at least 5 refusal cases"

        categories = {item.category for item in EVAL_DATASET}
        assert "refusal" in categories
        assert "model_lookup" in categories
        assert "recommendation" in categories
        assert "factual" in categories
