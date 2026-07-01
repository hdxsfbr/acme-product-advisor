import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import Float, Text, case, cast, func, literal, or_, select, union
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models import DocumentChunk, Product
from app.services.embeddings import DeterministicEmbeddingClient
from app.services.reranking import RerankItem, get_reranker

# --- Reciprocal Rank Fusion (RRF) -------------------------------------------------------------
#
# Each retrieval signal (full-text, vector, exact-model, metadata) produces an independent ranking
# of candidate chunks. Raw signal scores live on incomparable scales (ts_rank_cd vs. cosine vs. a
# hand-built exact-match score), so summing them with fixed weights lets whichever signal happens
# to have the widest numeric range dominate. RRF instead fuses *ranks*: a chunk's contribution from
# a signal is ``weight / (RRF_K + rank)``, which is scale-free and bounded. Signals are weighted to
# encode product priors: an exact model-number hit on the canonical product page is the strongest
# evidence we have, so it carries the most weight and the smallest rank discount, which keeps the
# authoritative page first even when a noisier page mentions the same model in passing.
RRF_K = 60.0
RRF_WEIGHTS = {
    "exact_model": 3.0,
    "text": 1.0,
    "vector": 0.8,
    "metadata": 0.5,
}
# The exact-model signal additionally gets a smaller rank discount so a clean URL/title match pulls
# decisively ahead of incidental in-body mentions.
RRF_EXACT_K = 10.0
# Lexical signals (full-text, metadata) only enter fusion once a chunk shares at least this many
# query terms with the candidate. A single incidental token overlap ("world" in an off-domain query)
# is noise: gating it keeps ungrounded queries from ghost-matching a product chunk and reading as
# grounded. The vector signal is ungated so semantic-only recall still surfaces candidates.
MIN_LEXICAL_OVERLAP = 2

STOP_WORDS = {
    "about", "could", "have", "help", "need", "please", "should", "tell", "what", "which",
    "with", "would",
}
CATALOG_INTENT_PHRASES = (
    "catalog", "help me choose", "product families", "products do you offer", "what do you sell",
    "what instruments",
)
MODEL_PATTERN = re.compile(
    r"\bmodel\s+\d+[a-z+]*\b|\b(?:ax|sg|sm|pcx|pvx|pco)\s*[- ]?\s*\d+[a-z+]*\b",
    re.IGNORECASE,
)
UNSUPPORTED_CRITICAL_TERMS = (
    "guaranteed calibration",
    "calibration interval",
    "export control",
    "export restriction",
    "regulatory compliance",
    "certification",
    # Commercial terms: the product must never answer these from catalog context and must direct
    # them to sales (mirrors the generation system prompt). Gate them at retrieval so the answer is
    # the grounded "contact sales" refusal rather than a confident product claim.
    "price",
    "pricing",
    "quote",
    "lead time",
    "minimum order",
)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    text_score: float
    vector_score: float
    exact_model_score: float
    metadata_score: float
    rerank_score: float = 0.0

    def diagnostics(self) -> dict:
        return {
            "chunk_id": self.chunk.id,
            "source_title": self.chunk.source_title,
            "source_url": self.chunk.source_url,
            "score": round(self.score, 4),
            "text_score": round(self.text_score, 4),
            "vector_score": round(self.vector_score, 4),
            "exact_model_score": round(self.exact_model_score, 4),
            "metadata_score": round(self.metadata_score, 4),
            "rerank_score": round(self.rerank_score, 4),
        }


def _rank_contribution(ranked_ids: list, *, weight: float, k: float = RRF_K) -> dict:
    """Map id -> RRF contribution ``weight / (k + rank)`` for one signal's ranking (rank starts 0).

    Ties are broken by the order ``ranked_ids`` was built in, which the callers seed deterministically
    (descending raw score, then a stable secondary key) so fusion is reproducible.
    """
    return {cid: weight / (k + rank) for rank, cid in enumerate(ranked_ids)}


def _ranked_ids(scored: Iterable[tuple], *, secondary=None) -> list:
    """Return ids ordered by descending score, dropping non-positive scores.

    ``scored`` yields ``(id, score)`` pairs. ``secondary`` is an optional callable id -> sort key used
    as a deterministic tie-breaker (e.g. id) so equal scores rank stably across runs.
    """
    positives = [(cid, score) for cid, score in scored if score > 0]
    if secondary is None:
        positives.sort(key=lambda pair: pair[1], reverse=True)
    else:
        positives.sort(key=lambda pair: (-pair[1], secondary(pair[0])))
    return [cid for cid, _ in positives]


def fuse_rrf(signals: dict) -> dict:
    """Fuse per-signal rankings into a single id -> fused score map via weighted RRF.

    ``signals`` maps a signal name to its ranked list of ids (best first). Unknown signal names use
    weight 1.0; the ``exact_model`` signal uses the tighter ``RRF_EXACT_K`` rank discount.
    """
    fused: dict = {}
    for name, ranked_ids in signals.items():
        weight = RRF_WEIGHTS.get(name, 1.0)
        k = RRF_EXACT_K if name == "exact_model" else RRF_K
        for cid, contribution in _rank_contribution(ranked_ids, weight=weight, k=k).items():
            fused[cid] = fused.get(cid, 0.0) + contribution
    return fused


def _apply_reranker(query: str, results: list["RetrievalResult"]) -> list["RetrievalResult"]:
    """Rerank fused candidates with the configured reranker and write ``rerank_score``.

    Under the mock/NoOp path the reranker preserves incoming order, so the fused RRF ranking is
    unchanged; the real Vertex reranker reorders by cross-encoder relevance. The blended ``score``
    keeps RRF as the backbone and nudges by the (bounded) rerank signal so RRF still governs the
    overall scale that ``retrieval_confidence`` is calibrated against.
    """
    if not results:
        return results
    reranker = get_reranker()
    items = [RerankItem(id=str(index), text=result.chunk.chunk_text) for index, result in enumerate(results)]
    scores = {score.id: score.score for score in reranker.rerank(query, items)}
    for index, result in enumerate(results):
        result.rerank_score = float(scores.get(str(index), 0.0))
        result.score = result.score * (1.0 + 0.25 * result.rerank_score)
    results.sort(key=lambda item: (item.score, item.rerank_score), reverse=True)
    return results


def normalized_terms(text: str) -> set[str]:
    terms = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in STOP_WORDS or len(token) < 2:
            continue
        terms.add(token)
        if token.endswith("ies") and len(token) > 4:
            terms.add(f"{token[:-3]}y")
        elif token.endswith("s") and len(token) > 3:
            terms.add(token[:-1])
    return terms


def model_identifiers(text: str) -> set[str]:
    return {" ".join(match.split()).replace("-", " ") for match in MODEL_PATTERN.findall(text.lower())}


def is_catalog_intent(query: str) -> bool:
    return any(phrase in query.lower() for phrase in CATALOG_INTENT_PHRASES)


def is_unsupported_critical_query(query: str) -> bool:
    return any(term in query.lower() for term in UNSUPPORTED_CRITICAL_TERMS)


def exact_model_python(chunk: DocumentChunk, identifiers: set[str]) -> float:
    title = chunk.source_title.lower().replace("-", " ")
    url = chunk.source_url.lower().replace("-", " ")
    text = chunk.chunk_text.lower().replace("-", " ")
    return max(
        (
            (1.0 if identifier in url else 0.0)
            + (0.6 if identifier in title else 0.0)
            + min(text.count(identifier) * 0.1, 0.4)
            for identifier in identifiers
        ),
        default=0.0,
    )


def retrieve_sqlite(db: Session, query: str, limit: int) -> list[RetrievalResult]:
    terms = normalized_terms(query)
    identifiers = model_identifiers(query)
    embedding = DeterministicEmbeddingClient().embed(query)
    chunks = db.scalars(select(DocumentChunk).limit(200)).all()

    raw: dict = {}
    for chunk in chunks:
        chunk_terms = normalized_terms(chunk.chunk_text)
        overlap = len(terms & chunk_terms)
        text_score = overlap / max(len(terms), 1)
        chunk_embedding = list(chunk.embedding)
        vector_score = sum(left * right for left, right in zip(embedding, chunk_embedding))
        exact_score = exact_model_python(chunk, identifiers)
        metadata_score = 0.15 if chunk.product_id and overlap else 0.0
        gated = overlap >= MIN_LEXICAL_OVERLAP
        raw[chunk.id] = {
            "chunk": chunk,
            "text": float(text_score),
            "vector": float(vector_score),
            "exact_model": float(exact_score),
            "metadata": float(metadata_score),
            # Gated views used only for ranking inclusion (the raw scores above stay truthful for
            # diagnostics): a lone incidental term overlap is dropped from the lexical signals.
            "text_rank": float(text_score) if gated else 0.0,
            "metadata_rank": float(metadata_score) if gated else 0.0,
        }

    # Per-signal rankings (best first). The chunk id is a stable, deterministic tie-breaker so chunks
    # that draw on an identical raw score fuse reproducibly across runs.
    signal_sources = {
        "text": "text_rank",
        "vector": "vector",
        "exact_model": "exact_model",
        "metadata": "metadata_rank",
    }
    signals = {
        name: _ranked_ids(
            ((cid, data[source]) for cid, data in raw.items()),
            secondary=lambda cid: cid,
        )
        for name, source in signal_sources.items()
    }
    fused = fuse_rrf(signals)

    results = [
        RetrievalResult(
            raw[cid]["chunk"],
            float(fused_score),
            raw[cid]["text"],
            raw[cid]["vector"],
            raw[cid]["exact_model"],
            raw[cid]["metadata"],
        )
        for cid, fused_score in fused.items()
    ]
    # When the query names a specific model, only chunks that actually match it are admissible; this
    # mirrors the postgres exact-match gate and stops incidental mentions from outranking the page.
    if identifiers:
        results = [result for result in results if result.exact_model_score > 0]
    results.sort(key=lambda item: (item.score, item.chunk.id), reverse=True)
    results = _apply_reranker(query, results[: max(limit * 4, 20)])
    return results[:limit]


def retrieve_postgres(db: Session, query: str, limit: int) -> list[RetrievalResult]:
    terms = normalized_terms(query)
    identifiers = model_identifiers(query)
    query_embedding = DeterministicEmbeddingClient().embed(query)
    ts_query_text = " | ".join(sorted(terms)) or query
    ts_query = func.to_tsquery("english", ts_query_text)
    text_score = func.ts_rank_cd(func.to_tsvector("english", DocumentChunk.chunk_text), ts_query)
    vector_score = cast(1 - DocumentChunk.embedding.cosine_distance(query_embedding), Float)

    exact_conditions = []
    for identifier in identifiers:
        pattern = f"%{identifier}%"
        normalized_url = func.replace(func.lower(DocumentChunk.source_url), "-", " ")
        normalized_title = func.replace(func.lower(DocumentChunk.source_title), "-", " ")
        exact_conditions.append(
            case(
                (normalized_url.like(pattern), 1.0),
                (normalized_title.like(pattern), 0.6),
                else_=0.0,
            )
        )
    exact_score = func.greatest(*exact_conditions) if exact_conditions else literal(0.0)

    metadata_matches = []
    metadata_conditions = []
    for term in terms:
        pattern = f"%{term}%"
        condition = or_(
            func.lower(Product.name).like(pattern),
            func.lower(Product.category).like(pattern),
            func.lower(func.coalesce(Product.model_number, "")).like(pattern),
            func.lower(cast(Product.applications, Text)).like(pattern),
            func.lower(cast(Product.key_specs, Text)).like(pattern),
        )
        metadata_conditions.append(condition)
        metadata_matches.append(
            case(
                (condition, 0.08),
                else_=0.0,
            )
        )
    metadata_score = sum(metadata_matches, literal(0.0))
    candidate_limit = max(limit * 8, 30)
    text_candidates = (
        select(DocumentChunk.id.label("id"))
        .where(func.to_tsvector("english", DocumentChunk.chunk_text).op("@@")(ts_query))
        .order_by(text_score.desc())
        .limit(candidate_limit)
    )
    vector_candidates = (
        select(DocumentChunk.id.label("id"))
        .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
        .limit(candidate_limit)
    )
    metadata_candidates = (
        select(DocumentChunk.id.label("id"))
        .join(Product, Product.id == DocumentChunk.product_id)
        .where(or_(*metadata_conditions))
        .limit(candidate_limit)
        if metadata_conditions
        else select(DocumentChunk.id.label("id")).where(literal(False))
    )
    candidate_ids = union(text_candidates, vector_candidates, metadata_candidates).subquery()

    # Pull the raw per-signal scores for the candidate set and fuse with RRF in Python. We keep the
    # candidate set bounded by ``candidate_limit`` so this stays cheap; SQL still does the heavy
    # lifting (ranking/limiting each signal) but final fusion is the same scale-free RRF as sqlite.
    statement = (
        select(
            DocumentChunk,
            text_score.label("text_score"),
            vector_score.label("vector_score"),
            exact_score.label("exact_model_score"),
            metadata_score.label("metadata_score"),
        )
        .outerjoin(Product, Product.id == DocumentChunk.product_id)
        .where(DocumentChunk.id.in_(select(candidate_ids.c.id)))
        .where(exact_score > 0 if identifiers else or_(text_score > 0, vector_score > 0.18, metadata_score > 0))
    )
    raw: dict = {}
    for chunk, text, vector, exact, metadata in db.execute(statement).all():
        raw[chunk.id] = {
            "chunk": chunk,
            "text": float(text),
            "vector": float(vector),
            "exact_model": float(exact),
            "metadata": float(metadata),
        }

    signals = {
        name: _ranked_ids(
            ((cid, data[name]) for cid, data in raw.items()),
            secondary=lambda cid: cid,
        )
        for name in ("text", "vector", "exact_model", "metadata")
    }
    fused = fuse_rrf(signals)
    results = [
        RetrievalResult(
            raw[cid]["chunk"],
            float(fused_score),
            raw[cid]["text"],
            raw[cid]["vector"],
            raw[cid]["exact_model"],
            raw[cid]["metadata"],
        )
        for cid, fused_score in fused.items()
    ]
    results.sort(key=lambda item: (item.score, item.chunk.id), reverse=True)

    # Structured (catalog metadata) intent: if a strongly-matching structured chunk leads, restrict to
    # structured chunks so the product catalog answers rather than incidental prose.
    if results and results[0].metadata_score >= 0.24:
        structured_results = [result for result in results if result.metadata_score > 0]
        if structured_results:
            return _apply_reranker(query, structured_results[:limit])
    results = _apply_reranker(query, results[: max(limit * 4, 20)])
    return results[:limit]


def retrieve(db: Session, query: str, limit: int = 5) -> list[RetrievalResult]:
    if is_unsupported_critical_query(query):
        return []
    if db.bind and db.bind.dialect.name == "postgresql":
        results = retrieve_postgres(db, query, limit)
    else:
        results = retrieve_sqlite(db, query, limit)
    if results and retrieval_confidence(results) != "low":
        return results
    if is_catalog_intent(query):
        chunks = db.scalars(select(DocumentChunk).order_by(DocumentChunk.product_id.desc()).limit(limit)).all()
        return [RetrievalResult(chunk, 0.5, 0.0, 0.0, 0.0, 0.5) for chunk in chunks]
    return results


# Confidence thresholds on the RRF (fused) score scale. RRF contributions are bounded:
# ``weight / (k + rank)``. A query that lexically grounds (text and/or metadata signals fire) lands
# its top hit around ~0.04-0.05; a query that only ghost-matches the vector signal (greetings,
# off-domain questions) tops out near a single vector contribution ~0.017. ``CONFIDENCE_LOW_MAX``
# sits between those bands so ungrounded queries read ``low`` (and, if they are catalog intent, fall
# back to the seeded catalog in ``retrieve``). An exact model-number match on the canonical page adds
# a large ~0.3 (weight 3.0 / RRF_EXACT_K 10.0) contribution, so a clean model hit reads ``high``.
CONFIDENCE_LOW_MAX = 0.02
CONFIDENCE_HIGH_MIN = 0.12
HIGH_EXACT_MODEL_SCORE = 0.6


def retrieval_confidence(results: list[RetrievalResult]) -> Literal["low", "medium", "high"]:
    if not results or results[0].score < CONFIDENCE_LOW_MAX:
        return "low"
    if results[0].score >= CONFIDENCE_HIGH_MIN or results[0].exact_model_score >= HIGH_EXACT_MODEL_SCORE:
        return "high"
    return "medium"


# Cross-encoder relevance floor for what we cite and feed to the LLM. The Vertex reranker score is a
# calibrated 0-1 relevance: a genuinely on-topic chunk scores ~0.8 while incidental lexical matches
# score <0.1, whereas the fused RRF score barely separates them. So once the reranker is active we
# trust it to prune the long tail — keeping the top hit plus any other clearly-relevant chunk.
CITATION_RERANK_FLOOR = 0.3


def relevant_results(results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Narrow results to the genuinely relevant set for citation + context.

    Only applies when a real reranker is active (its ``rerank_score`` is a true relevance signal);
    under the mock/NoOp path ``rerank_score`` is synthetic, so results pass through unchanged and
    existing behavior/tests are preserved.
    """
    settings = get_settings()
    if not results or settings.mock_llm or not settings.enable_reranker:
        return results
    return [results[0]] + [r for r in results[1:] if r.rerank_score >= CITATION_RERANK_FLOOR]
