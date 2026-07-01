"""Stream C tests: history replay, query-rewrite passthrough (mock), and SSE streaming."""


def test_mock_answer_supports_history_and_stream_flags():
    from app.services.generation import MockLLMClient

    client = MockLLMClient()
    context = ["The AX-940 is a handheld radiation isotope identifier for field use."]
    history = [
        {"role": "user", "content": "What detectors do you sell?"},
        {"role": "assistant", "content": "We offer several radiation detectors."},
    ]
    # History is accepted and does not alter the deterministic grounded answer.
    plain = client.answer("Tell me about the AX-940", context, history=history)
    assert "AX-940 is a handheld radiation isotope identifier" in plain

    # stream=True yields the same text as chunks.
    streamed = "".join(client.answer("Tell me about the AX-940", context, stream=True))
    assert streamed == client.answer("Tell me about the AX-940", context)


def test_query_rewrite_passthrough_under_mock():
    from app.services.generation import condense_query

    history = [
        {"role": "user", "content": "I need a signal generator"},
        {"role": "assistant", "content": "What frequency range do you need?"},
    ]
    # MOCK_LLM=true (conftest) → query passes through unchanged, preserving retrieval contract.
    assert condense_query("up to 40 GHz", history) == "up to 40 GHz"
    assert condense_query("hello", None) == "hello"


def test_chat_replays_prior_turns(client):
    first = client.post(
        "/api/chat",
        json={"conversation_id": None, "message": "I need a signal generator for radar testing"},
    ).json()
    conversation_id = first["conversation_id"]
    # Second turn in the same conversation still answers and cites, with history loaded.
    second = client.post(
        "/api/chat",
        json={"conversation_id": conversation_id, "message": "What about low phase noise options?"},
    ).json()
    assert second["conversation_id"] == conversation_id
    assert second["answer"]

    # Prior turns are persisted and retrievable as history (2 user + 2 assistant).
    from app.core.database import SessionLocal
    from app.services.rag import _load_history

    with SessionLocal() as db:
        history = _load_history(db, conversation_id)
    assert [turn["role"] for turn in history] == ["user", "assistant", "user", "assistant"]


def test_chat_stream_returns_streamed_body(client):
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"conversation_id": None, "message": "I need a signal generator for radar testing"},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    assert "event: meta" in body
    assert "event: token" in body
    assert "event: done" in body


def test_chat_stream_persists_assistant_message(client):
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"conversation_id": None, "message": "I need a signal generator for radar testing"},
    ) as response:
        body = "".join(response.iter_text())

    import json

    conversation_id = None
    for frame in body.split("\n\n"):
        if "event: meta" in frame:
            data = frame.split("data:", 1)[1].strip()
            conversation_id = json.loads(data)["conversation_id"]
    assert conversation_id

    from app.core.database import SessionLocal
    from app.services.rag import _load_history

    with SessionLocal() as db:
        history = _load_history(db, conversation_id)
    assert [turn["role"] for turn in history] == ["user", "assistant"]
    assert history[1]["content"]
