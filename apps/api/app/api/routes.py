import json
from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models import Conversation, EvalRun, IngestionRun, Lead, LeadEvent, Message, Product
from app.schemas import (
    ChatRequest,
    ChatResponse,
    CompareRequest,
    LeadRequest,
    RecommendRequest,
    RecommendResponse,
    RetrievalDebugRequest,
)
from app.services.rag import chat, chat_stream
from app.services.recommendation import recommend
from app.services.retrieval import retrieve, retrieval_confidence

router = APIRouter(prefix="/api")


def product_dict(product: Product) -> dict:
    return {
        "id": product.id,
        "slug": product.slug,
        "name": product.name,
        "model_number": product.model_number,
        "category": product.category,
        "short_description": product.short_description,
        "long_description": product.long_description,
        "applications": product.applications,
        "key_specs": product.key_specs,
        "source_url": product.source_url,
    }


@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, db: Session = Depends(get_db)):
    return chat(db, request.conversation_id, request.message)


@router.post("/chat/stream")
def chat_stream_endpoint(request: ChatRequest, db: Session = Depends(get_db)):
    conversation_id, citations, tokens = chat_stream(db, request.conversation_id, request.message)

    def event_stream():
        meta = {
            "conversation_id": conversation_id,
            "citations": [citation.model_dump() for citation in citations],
        }
        yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
        for token in tokens:
            yield f"event: token\ndata: {json.dumps({'text': token})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/recommend", response_model=RecommendResponse)
def recommend_endpoint(request: RecommendRequest, db: Session = Depends(get_db)):
    recommendations, questions = recommend(db, request.requirements)
    return RecommendResponse(recommendations=recommendations, clarifying_questions=questions)


@router.post("/retrieval/debug")
def retrieval_debug(request: RetrievalDebugRequest, db: Session = Depends(get_db)):
    results = retrieve(db, request.query, min(max(request.limit, 1), 20))
    return {
        "query": request.query,
        "confidence": retrieval_confidence(results),
        "results": [result.diagnostics() for result in results],
    }


@router.get("/products")
def products(db: Session = Depends(get_db)):
    return [product_dict(product) for product in db.scalars(select(Product).order_by(Product.category)).all()]


@router.get("/products/{slug}")
def product(slug: str, db: Session = Depends(get_db)):
    item = db.scalar(select(Product).where(Product.slug == slug))
    if not item:
        raise HTTPException(404, "Product not found")
    return product_dict(item)


@router.post("/compare")
def compare(request: CompareRequest, db: Session = Depends(get_db)):
    items = db.scalars(select(Product).where(Product.slug.in_(request.product_slugs))).all()
    if len(items) < 2:
        raise HTTPException(400, "At least two valid product slugs are required")
    keys = sorted({key for item in items for key in item.key_specs})
    categories = {item.category for item in items}
    return {
        "products": [product_dict(item) for item in items],
        "shared_category": categories.pop() if len(categories) == 1 else None,
        "spec_comparison": {key: {item.name: str(item.key_specs.get(key, "Not documented")) for item in items} for key in keys},
        "best_fit_by_use_case": [
            {"use_case": app, "best_product": item.name, "reason": f"Listed application for {item.name}"}
            for item in items for app in item.applications[:1]
        ],
        "caveats": ["Confirm purchasing-critical specifications and configuration options with Acme."],
        "citations": [{"title": item.name, "url": item.source_url} for item in items],
    }


@router.post("/leads")
def create_lead(request: LeadRequest, db: Session = Depends(get_db)):
    messages = db.scalars(select(Message).where(Message.conversation_id == request.conversation_id)).all()
    transcript = " ".join(message.content for message in messages)
    recommendations, _ = recommend(db, transcript, limit=3)
    clear_interest = any(rec.confidence != "low" for rec in recommendations)
    fast_timeline = bool(request.timeline and any(x in request.timeline.lower() for x in ["immediate", "month", "3 month", "90 day"]))
    score = "hot" if request.company and clear_interest and fast_timeline else "warm" if clear_interest else "cold"
    summary = {
        "product_interests": [rec.product_name for rec in recommendations if rec.confidence != "low"],
        "application": request.notes or "See conversation transcript",
        "required_specs": sorted({x for rec in recommendations for x in rec.matched_requirements}),
        "urgency": request.timeline or "Unknown",
        "missing_information": sorted({x for rec in recommendations for x in rec.missing_requirements}),
        "suggested_follow_up": f"Hi {request.name}, thanks for discussing your requirements with Acme. An application engineer can help validate the configuration and next steps.",
    }
    lead = Lead(**request.model_dump(), score=score, sales_summary=summary)
    db.add(lead)
    db.flush()
    db.add(LeadEvent(lead_id=lead.id, event_type="created", event_data={"score": score}))
    db.commit()
    return {"id": lead.id, "score": score, "sales_summary": summary}


@router.get("/admin/summary")
def admin_summary(db: Session = Depends(get_db)):
    leads = db.scalars(select(Lead).order_by(desc(Lead.created_at)).limit(10)).all()
    product_interests = Counter(x for lead in leads for x in lead.sales_summary.get("product_interests", []))
    ingestion = db.scalar(select(IngestionRun).order_by(desc(IngestionRun.started_at)))
    eval_run = db.scalar(select(EvalRun).order_by(desc(EvalRun.started_at)))
    return {
        "total_conversations": db.scalar(select(func.count()).select_from(Conversation)) or 0,
        "total_leads": db.scalar(select(func.count()).select_from(Lead)) or 0,
        "lead_counts": dict(Counter(lead.score for lead in db.scalars(select(Lead)).all())),
        "recent_leads": [{"id": lead.id, "name": lead.name, "company": lead.company, "score": lead.score, "created_at": lead.created_at} for lead in leads],
        "recent_conversations": [{"id": row.id, "created_at": row.created_at} for row in db.scalars(select(Conversation).order_by(desc(Conversation.created_at)).limit(10)).all()],
        "common_unanswered_questions": [row.content for row in db.scalars(select(Message).where(Message.role == "user").order_by(desc(Message.created_at)).limit(5)).all()],
        "top_product_interests": product_interests.most_common(5),
        "ingestion_status": {"status": ingestion.status, "pages_processed": ingestion.pages_processed} if ingestion else None,
        "eval_status": {"status": eval_run.status, "started_at": eval_run.started_at} if eval_run else None,
    }


@router.get("/admin/leads/{lead_id}")
def lead_detail(lead_id: str, db: Session = Depends(get_db)):
    lead = db.get(Lead, lead_id)
    if not lead:
        raise HTTPException(404, "Lead not found")
    messages = db.scalars(select(Message).where(Message.conversation_id == lead.conversation_id).order_by(Message.created_at)).all()
    return {
        "id": lead.id, "name": lead.name, "email": lead.email, "company": lead.company,
        "phone": lead.phone, "timeline": lead.timeline, "budget": lead.budget, "score": lead.score,
        "sales_summary": lead.sales_summary,
        "messages": [{"role": message.role, "content": message.content, "citations": message.citations} for message in messages],
    }
