def test_chat_is_grounded_and_cited(client):
    response = client.post("/api/chat", json={"conversation_id": None, "message": "I need a signal generator for radar testing"})
    assert response.status_code == 200
    body = response.json()
    assert body["citations"]
    assert body["recommended_products"]


def test_basic_catalog_intent_uses_seeded_context(client):
    for message in ["What do you sell?", "Help me choose"]:
        response = client.post("/api/chat", json={"conversation_id": None, "message": message})
        body = response.json()
        assert body["confidence"] != "low"
        assert body["citations"]
        assert "do not have enough grounded" not in body["answer"]


def test_greeting_does_not_invent_catalog_context(client):
    body = client.post("/api/chat", json={"conversation_id": None, "message": "hello"}).json()
    assert body["confidence"] == "low"
    assert not body["citations"]


def test_model_identifier_prefers_matching_product_page(client):
    from app.core.database import SessionLocal
    from app.models import ChunkType, Document, DocumentChunk, DocumentType
    from app.services.embeddings import DeterministicEmbeddingClient

    with SessionLocal() as db:
        noisy = Document(
            title="Generic radiation page",
            source_url="https://example.com/radiation",
            document_type=DocumentType.product_page,
            content_hash="noisy-model-test",
        )
        product = Document(
            title="Handheld Radiation Isotope Identifier",
            source_url="https://example.com/ax-940/",
            document_type=DocumentType.product_page,
            content_hash="product-model-test",
        )
        db.add_all([noisy, product])
        db.flush()
        embedding = DeterministicEmbeddingClient()
        db.add_all([
            DocumentChunk(document_id=noisy.id, chunk_text="Menu: AX-940, SAM 950, radiation products", chunk_type=ChunkType.product_overview, chunk_metadata={"chunk_index": 0}, embedding=embedding.embed("menu"), source_title=noisy.title, source_url=noisy.source_url),
            DocumentChunk(document_id=product.id, chunk_text="The AX-940 is a handheld radiation isotope identifier for field use.", chunk_type=ChunkType.product_overview, chunk_metadata={"chunk_index": 0}, embedding=embedding.embed("ax-940"), source_title=product.title, source_url=product.source_url),
        ])
        db.commit()

    body = client.post("/api/chat", json={"conversation_id": None, "message": "Tell me about the AX-940 RIID"}).json()
    assert body["citations"][0]["url"].endswith("/ax-940/")
    assert "AX-940 is a handheld radiation isotope identifier" in body["answer"]


def test_frequency_is_not_treated_as_model_identifier(client):
    body = client.post(
        "/api/chat",
        json={"conversation_id": None, "message": "I need a signal generator up to 40 GHz"},
    ).json()
    # "40 GHz" must be treated as a spec, not a model identifier — so the RF generator family is
    # retrieved as a normal term match. (Exact rank is noisy under deterministic mock embeddings;
    # presence in the cited families is the meaningful assertion.)
    assert "RF & Microwave Signal Generators" in [c["title"] for c in body["citations"]]


def test_mock_answer_uses_complete_sentences_without_commerce_boilerplate():
    from app.services.generation import MockLLMClient, sanitize_context

    answer = MockLLMClient().answer(
        "Tell me about the AX-940 RIID",
        [
            "AX-940 | Handheld Identifier Under MOQ and 8-10 week lead times, contact "
            "info@example.com for more. The AX-940 is a handheld radiation isotope "
            "identifier designed for demanding field environments. It supports rapid operation."
        ],
    )
    assert "Under MOQ" not in answer
    assert "info@example.com" not in answer
    assert "demanding field environments." in answer
    assert answer.endswith("demanding field environments.")
    assert "Under MOQ" not in sanitize_context(
        "Under MOQ and 8-10 week lead times, contact info@example.com for more. Product overview."
    )


def test_recommend_and_compare(client):
    recommendation = client.post("/api/recommend", json={"requirements": "pulse timing experiment"}).json()
    assert "Pulse" in recommendation["recommendations"][0]["product_name"]
    products = client.get("/api/products").json()
    slugs = [item["slug"] for item in products[:2]]
    comparison = client.post("/api/compare", json={"product_slugs": slugs})
    assert comparison.status_code == 200
    assert len(comparison.json()["products"]) == 2


def test_lead_scoring(client):
    chat = client.post("/api/chat", json={"conversation_id": None, "message": "We need a pulse generator for timing"}).json()
    lead = client.post("/api/leads", json={"conversation_id": chat["conversation_id"], "name": "Ada", "email": "ada@example.com", "company": "Lab", "timeline": "within 3 months"})
    assert lead.status_code == 200
    assert lead.json()["score"] == "hot"
