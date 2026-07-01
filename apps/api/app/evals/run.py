"""Eval harness orchestrator.

Run with::

    MOCK_LLM=true DATABASE_URL="sqlite:////tmp/evalB.db" python -m app.evals.run

The script:
1. Seeds the DB with the minimal Acme catalog + model-page fixtures.
2. Iterates over every item in ``EVAL_DATASET``.
3. For each item: runs ``retrieve``, generates an answer, computes retrieval
   metrics (recall@5, MRR, nDCG@5) and generation metrics (faithfulness,
   answer-relevance, refusal-correctness).
4. Persists results to ``EvalRun`` / ``EvalResult``.
5. Prints an aggregate report.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.core.database import SessionLocal, create_tables
from app.evals.dataset import EVAL_DATASET, EvalItem
from app.evals.judge import answer_relevance, faithfulness
from app.evals.metrics import aggregate_retrieval_metrics, mrr, ndcg_at_k, recall_at_k
from app.ingest.seed_minimal_catalog import seed
from app.models import ChunkType, Document, DocumentChunk, DocumentType, EvalResult, EvalRun, Product
from app.services.embeddings import DeterministicEmbeddingClient
from app.services.generation import get_llm_client
from app.services.retrieval import retrieve, retrieval_confidence

# ---------------------------------------------------------------------------
# Model-page fixtures (mirrors test_retrieval.py so the seeded DB has them)
# ---------------------------------------------------------------------------

_MODEL_CONTEXT = [
    (
        "https://www.acme-instruments.example/ax-940/",
        "AX-940",
        "Radiation Detection and Isotope Identification",
        "ax-940",
        "The AX-940 is a portable handheld radiation isotope identifier for HAZMAT "
        "response and demanding field environments. Detection Type: Gamma and Neutron Detector "
        "Size: 2x2 GPS and CF Card",
    ),
    (
        "https://www.acme-instruments.example/sm-907/",
        "SM-907",
        "Radiation Detection and Isotope Identification",
        "sm-907",
        "The SM-907 is a handheld radiation survey meter for contamination detection and "
        "surveying. Detector Type: Geiger-Muller Detection type: Alpha, Beta, Gamma, X-Ray "
        "Weight: 350 grams Size: compact Applications field",
    ),
    (
        "https://www.acme-instruments.example/sg-1000/",
        "SG-1000 Series",
        "RF/Microwave Signal Generators",
        "sg-1000",
        "The SG-1000 Series is a compact RF signal generator for automated testing and microwave "
        "assemblies. Wide Frequency Coverage: 0.1 GHz to 42 GHz Adjustment Level: +15 dBm Low "
        "Phase Noise",
    ),
]


def _seed_model_pages(db: Session) -> None:
    """Insert model-page documents if not already present."""
    embedding = DeterministicEmbeddingClient()
    for url, name, category, slug, text in _MODEL_CONTEXT:
        product = db.query(Product).filter(Product.slug == slug).first()
        if not product:
            product = Product(
                slug=slug,
                name=name,
                model_number=None,
                category=category,
                short_description=text[:200],
                long_description=text,
                applications=[],
                key_specs={},
                source_url=url,
            )
            db.add(product)
            db.flush()
        content_hash = hashlib.sha256(url.encode()).hexdigest()
        if not db.query(Document).filter(Document.content_hash == content_hash).first():
            doc = Document(
                product_id=product.id,
                title=name,
                source_url=url,
                document_type=DocumentType.product_page,
                content_hash=content_hash,
            )
            db.add(doc)
            db.flush()
            db.add(
                DocumentChunk(
                    product_id=product.id,
                    document_id=doc.id,
                    chunk_text=text,
                    chunk_type=ChunkType.product_overview,
                    chunk_metadata={"seeded": True},
                    embedding=embedding.embed(text),
                    source_title=name,
                    source_url=url,
                )
            )
    db.commit()


# ---------------------------------------------------------------------------
# Per-item identifier resolution
# ---------------------------------------------------------------------------


def _retrieval_ids(results: list) -> list[str]:
    """Map retrieval results to unique source_url identifiers in rank order.

    Multiple chunks may share the same source_url (document-level URL).
    Deduplication keeps the highest-scored occurrence (i.e. first appearance)
    so that nDCG and MRR operate on the document level, not the chunk level,
    which prevents nDCG > 1.0 when many chunks from one URL are retrieved.
    """
    seen: set[str] = set()
    unique: list[str] = []
    for r in results:
        url = r.chunk.source_url
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def _relevant_ids(item: EvalItem, all_retrieved_urls: list[str]) -> frozenset[str]:
    """Expand URL fragments in ``item.relevant_urls`` to full URLs found in the DB.

    We match each fragment against the actual URLs that came back (or could
    come back) so metrics work on concrete identifiers rather than fragments.
    """
    expanded: set[str] = set()
    for url in all_retrieved_urls:
        for fragment in item.relevant_urls:
            if fragment in url:
                expanded.add(url)
    # If retrieval returned nothing but the item expects relevant docs, we
    # still need some ground truth — keep the fragments themselves so recall
    # stays 0 (miss) rather than vacuously 1.
    if not expanded:
        expanded = set(item.relevant_urls)
    return frozenset(expanded)


# ---------------------------------------------------------------------------
# Core evaluation loop
# ---------------------------------------------------------------------------


def _evaluate_item(db: Session, item: EvalItem) -> dict:
    """Run retrieval + generation + judging for one dataset item."""
    results = retrieve(db, item.query, limit=5)
    confidence = retrieval_confidence(results)
    retrieved_ids = _retrieval_ids(results)
    relevant_ids = _relevant_ids(item, retrieved_ids)

    # Retrieval metrics
    rec5 = recall_at_k(retrieved_ids, relevant_ids, k=5)
    mrr_score = mrr(retrieved_ids, relevant_ids)
    ndcg5 = ndcg_at_k(retrieved_ids, relevant_ids, k=5)

    # Generate answer
    contexts = [r.chunk.chunk_text for r in results]
    if contexts and confidence != "low":
        answer = get_llm_client().answer(item.query, contexts)
    else:
        answer = (
            "I do not have enough grounded Acme product information to answer that confidently. "
            "Please contact a Acme sales or application engineer."
        )

    # Generation metrics
    faith = faithfulness(answer, contexts) if contexts else {"score": 0.0, "verdict": "NO", "raw": "no context"}
    relevance = answer_relevance(item.query, answer)

    # Refusal correctness
    is_refusal_case = item.category == "refusal"
    gave_no_context = not contexts or confidence == "low"
    if is_refusal_case:
        # Good: system produced no/low context (true refusal)
        refusal_correct = gave_no_context
    else:
        # Good: system produced context (not a spurious refusal)
        refusal_correct = not gave_no_context

    # Overall pass/fail heuristic
    if is_refusal_case:
        passed = refusal_correct
    else:
        passed = rec5 > 0 and faith["score"] >= 0.3 and relevance["score"] >= 0.3

    return {
        "query": item.query,
        "category": item.category,
        "expected_behavior": item.expected_behavior,
        "answer": answer,
        "retrieved_sources": [
            {"source_url": r.chunk.source_url, "source_title": r.chunk.source_title, "score": r.score}
            for r in results
        ],
        "retrieval": {
            "recall_at_5": rec5,
            "mrr": mrr_score,
            "ndcg_at_5": ndcg5,
            "confidence": confidence,
        },
        "generation": {
            "faithfulness_score": faith["score"],
            "faithfulness_verdict": faith["verdict"],
            "relevance_score": relevance["score"],
            "relevance_verdict": relevance["verdict"],
        },
        "refusal_correct": refusal_correct,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------


def _print_report(run_results: list[dict]) -> None:
    total = len(run_results)
    passed = sum(1 for r in run_results if r["passed"])

    answerable = [r for r in run_results if r["category"] != "refusal"]
    refusals = [r for r in run_results if r["category"] == "refusal"]
    refusal_correct = sum(1 for r in refusals if r["refusal_correct"])

    agg_ret = aggregate_retrieval_metrics([r["retrieval"] for r in answerable]) if answerable else {}
    avg_faith = (
        sum(r["generation"]["faithfulness_score"] for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )
    avg_rel = (
        sum(r["generation"]["relevance_score"] for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )

    print("\n" + "=" * 60)
    print("Acme RAG Eval Report")
    print("=" * 60)
    print(f"Total items evaluated : {total}")
    print(f"Overall pass rate     : {passed}/{total} ({100*passed//total}%)")
    print()
    print("-- Retrieval (answerable queries) --")
    print(f"  avg recall@5  : {agg_ret.get('avg_recall_at_5', 0.0):.3f}")
    print(f"  avg MRR       : {agg_ret.get('avg_mrr', 0.0):.3f}")
    print(f"  avg nDCG@5    : {agg_ret.get('avg_ndcg_at_5', 0.0):.3f}")
    print()
    print("-- Generation (answerable queries) --")
    print(f"  avg faithfulness  : {avg_faith:.3f}")
    print(f"  avg relevance     : {avg_rel:.3f}")
    print()
    print("-- Refusal correctness --")
    print(f"  {refusal_correct}/{len(refusals)} refusal cases handled correctly")
    print("=" * 60)

    # Per-category breakdown
    categories = sorted({r["category"] for r in run_results})
    print("\nPer-category breakdown:")
    for cat in categories:
        cat_items = [r for r in run_results if r["category"] == cat]
        cat_passed = sum(1 for r in cat_items if r["passed"])
        print(f"  {cat:20s}: {cat_passed}/{len(cat_items)} passed")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run() -> None:
    create_tables()
    seed()
    with SessionLocal() as db:
        _seed_model_pages(db)

    run_record_id: str
    with SessionLocal() as db:
        run_record = EvalRun(status="running", started_at=datetime.now(timezone.utc))
        db.add(run_record)
        db.flush()
        run_record_id = run_record.id

        run_results: list[dict] = []
        for item in EVAL_DATASET:
            result = _evaluate_item(db, item)
            run_results.append(result)
            db.add(
                EvalResult(
                    run_id=run_record_id,
                    question=item.query,
                    expected_behavior=item.expected_behavior,
                    actual_answer=result["answer"],
                    retrieved_sources=result["retrieved_sources"],
                    result="pass" if result["passed"] else "fail",
                    notes=(
                        f"category={result['category']} "
                        f"recall@5={result['retrieval']['recall_at_5']:.3f} "
                        f"mrr={result['retrieval']['mrr']:.3f} "
                        f"ndcg@5={result['retrieval']['ndcg_at_5']:.3f} "
                        f"faith={result['generation']['faithfulness_score']:.3f} "
                        f"rel={result['generation']['relevance_score']:.3f} "
                        f"refusal_correct={result['refusal_correct']}"
                    ),
                )
            )

        run_record.status = "completed"
        run_record.completed_at = datetime.now(timezone.utc)
        db.commit()

    _print_report(run_results)


if __name__ == "__main__":
    run()
