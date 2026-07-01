import hashlib

from app.core.database import SessionLocal
from app.ingest.structured_products import extract_structured_product, upsert_structured_product
from app.models import ChunkType, Document, DocumentChunk, DocumentType
from app.services.embeddings import DeterministicEmbeddingClient
from app.services.retrieval import retrieve, retrieval_confidence

MODEL_CONTEXT = [
    (
        "https://www.acme-instruments.example/ax-940/",
        "The AX-940 is a portable handheld radiation isotope identifier for HAZMAT "
        "response and demanding field environments. Detection Type: Gamma and Neutron Detector "
        "Size: 2x2 GPS and CF Card",
    ),
    (
        "https://www.acme-instruments.example/sm-907/",
        "The SM-907 is a handheld radiation survey meter for contamination detection and "
        "surveying. Detector Type: Geiger-Muller Detection type: Alpha, Beta, Gamma, X-Ray "
        "Weight: 350 grams Size: compact Applications field",
    ),
    (
        "https://www.acme-instruments.example/sg-1000/",
        "The SG-1000 Series is a compact RF signal generator for automated testing and microwave "
        "assemblies. Wide Frequency Coverage: 0.1 GHz to 42 GHz Adjustment Level: +15 dBm Low "
        "Phase Noise",
    ),
]


def seed_model_context() -> None:
    embedding = DeterministicEmbeddingClient()
    with SessionLocal() as db:
        for index, (url, text) in enumerate(MODEL_CONTEXT):
            data = extract_structured_product(url, text)
            assert data
            product = upsert_structured_product(db, data)
            document = Document(
                product_id=product.id,
                title=product.name,
                source_url=url,
                document_type=DocumentType.product_page,
                content_hash=hashlib.sha256(url.encode()).hexdigest(),
            )
            db.add(document)
            db.flush()
            db.add(
                DocumentChunk(
                    product_id=product.id,
                    document_id=document.id,
                    chunk_text=text,
                    chunk_type=ChunkType.product_overview,
                    chunk_metadata={"chunk_index": index},
                    embedding=embedding.embed(text),
                    source_title=product.name,
                    source_url=url,
                )
            )
        db.commit()


def test_model_queries_retrieve_authoritative_page_first(client):
    seed_model_context()
    cases = [
        ("Tell me about the AX-940 RIID", "/ax-940/"),
        ("What is the Model SM-907 used for?", "/sm-907/"),
        ("Tell me about the SG-1000 signal generator", "/sg-1000/"),
    ]
    with SessionLocal() as db:
        for query, expected_path in cases:
            results = retrieve(db, query)
            assert results[0].chunk.source_url.endswith(expected_path)
            assert results[0].exact_model_score > 0
            assert retrieval_confidence(results) == "high"


def test_recommendation_queries_retrieve_relevant_model_in_top_three(client):
    seed_model_context()
    cases = [
        ("Recommend a compact RF signal generator up to 42 GHz for automated testing", "SG-1000"),
        ("I need a portable handheld isotope identifier for HAZMAT response", "AX-940"),
    ]
    with SessionLocal() as db:
        for query, expected_model in cases:
            results = retrieve(db, query)
            assert any(expected_model in result.chunk.source_title for result in results[:3])


def test_unsupported_and_unrelated_queries_are_low_confidence(client):
    seed_model_context()
    for query in ["What is the guaranteed calibration interval?", "Who won the World Cup?"]:
        response = client.post("/api/retrieval/debug", json={"query": query})
        assert response.status_code == 200
        body = response.json()
        assert body["confidence"] == "low"
        chat = client.post("/api/chat", json={"conversation_id": None, "message": query}).json()
        assert chat["confidence"] == "low"
        assert not chat["citations"]
        assert "do not have enough grounded Acme product information" in chat["answer"]


def test_debug_endpoint_returns_transparent_scores(client):
    seed_model_context()
    body = client.post(
        "/api/retrieval/debug", json={"query": "Tell me about the AX-940 RIID"}
    ).json()
    assert body["confidence"] == "high"
    assert body["results"][0]["exact_model_score"] > 0
    assert {"text_score", "vector_score", "metadata_score", "score"} <= body["results"][0].keys()


def test_noop_reranker_populates_rerank_score_and_preserves_rrf_order(client):
    # Under the mock path the reranker is a NoOp, so it must not reorder the fused ranking but must
    # still populate ``rerank_score`` (and surface it in diagnostics) for downstream transparency.
    seed_model_context()
    with SessionLocal() as db:
        results = retrieve(db, "Tell me about the AX-940 RIID")
        assert results[0].chunk.source_url.endswith("/ax-940/")
        assert results[0].rerank_score >= results[-1].rerank_score
        assert "rerank_score" in results[0].diagnostics()
        # Fused score still ranks the authoritative exact-model page first.
        assert results[0].exact_model_score > 0
        assert results == sorted(results, key=lambda r: r.score, reverse=True)
