from collections.abc import Iterator

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Conversation, Message
from app.schemas import ChatResponse, Citation
from app.services.generation import condense_query, get_llm_client
from app.services.recommendation import recommend
from app.services.retrieval import relevant_results, retrieve, retrieval_confidence

NO_CONTEXT_ANSWER = (
    "I do not have enough grounded Acme product information to answer that confidently. "
    "Please provide the product family, model, application, and required specifications, "
    "or contact a Acme sales/application engineer."
)


def _load_conversation(db: Session, conversation_id: str | None) -> Conversation:
    conversation = db.get(Conversation, conversation_id) if conversation_id else None
    if not conversation:
        conversation = Conversation()
        db.add(conversation)
        db.flush()
    return conversation


def _load_history(db: Session, conversation_id: str) -> list[dict]:
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.created_at)
    ).all()
    return [{"role": message.role, "content": message.content} for message in messages]


def _prepare(db: Session, conversation: Conversation, message: str):
    """Shared retrieval + gating: history-aware query rewrite, retrieve, build citations.

    Returns ``(history, chunks, citations, confidence)``. History reflects prior turns only —
    it is read before the current user message is stored by the caller.
    """
    history = _load_history(db, conversation.id)
    db.add(Message(conversation_id=conversation.id, role="user", content=message, citations=[]))
    query = condense_query(message, history)
    results = retrieve(db, query)
    confidence = retrieval_confidence(results)
    if confidence == "low":
        results = []
    # Prune weakly-relevant chunks (when the reranker is active) so we only cite and ground on what
    # actually matches the query, rather than every retrieved family.
    results = relevant_results(results)
    chunks = [result.chunk for result in results]
    citations = list(
        {
            f"{chunk.source_title}:{chunk.source_url}": Citation(
                title=chunk.source_title, url=chunk.source_url
            )
            for chunk in chunks
        }.values()
    )
    return history, chunks, citations, confidence


def _persist_assistant(
    db: Session, conversation: Conversation, answer: str, citations: list[Citation]
) -> None:
    db.add(
        Message(
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
            citations=[citation.model_dump() for citation in citations],
        )
    )
    db.commit()


def chat(db: Session, conversation_id: str | None, message: str) -> ChatResponse:
    conversation = _load_conversation(db, conversation_id)
    history, chunks, citations, confidence = _prepare(db, conversation, message)
    answer = (
        get_llm_client().answer(message, [chunk.chunk_text for chunk in chunks], history=history)
        if chunks
        else NO_CONTEXT_ANSWER
    )
    recommendations, _ = recommend(db, message, limit=2)
    recommendations = [item for item in recommendations if item.confidence != "low"]
    if confidence == "low":
        recommendations = []
    _persist_assistant(db, conversation, answer, citations)
    return ChatResponse(
        conversation_id=conversation.id,
        answer=answer,
        citations=citations,
        recommended_products=recommendations,
        lead_capture_suggested=confidence != "low",
        confidence=confidence,
    )


def chat_stream(
    db: Session, conversation_id: str | None, message: str
) -> tuple[str, list[Citation], Iterator[str]]:
    """Prepare a streaming chat turn.

    Returns ``(conversation_id, citations, token_iterator)``. The iterator yields answer tokens
    and persists the final assistant message + citations once the stream is exhausted.
    """
    conversation = _load_conversation(db, conversation_id)
    history, chunks, citations, _ = _prepare(db, conversation, message)

    def generate() -> Iterator[str]:
        collected: list[str] = []
        if chunks:
            stream = get_llm_client().answer(
                message, [chunk.chunk_text for chunk in chunks], history=history, stream=True
            )
            for token in stream:
                collected.append(token)
                yield token
        else:
            collected.append(NO_CONTEXT_ANSWER)
            yield NO_CONTEXT_ANSWER
        _persist_assistant(db, conversation, "".join(collected), citations)

    return conversation.id, citations, generate()
