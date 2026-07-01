from typing import Literal

from pydantic import BaseModel, EmailStr


class Citation(BaseModel):
    title: str
    url: str


class ProductRecommendation(BaseModel):
    product_id: str
    product_name: str
    reason: str
    matched_requirements: list[str] = []
    missing_requirements: list[str] = []
    confidence: Literal["low", "medium", "high"] = "medium"
    citations: list[Citation] = []


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: list[Citation]
    recommended_products: list[ProductRecommendation]
    lead_capture_suggested: bool
    confidence: Literal["low", "medium", "high"]


class RecommendRequest(BaseModel):
    requirements: str


class RetrievalDebugRequest(BaseModel):
    query: str
    limit: int = 5


class RecommendResponse(BaseModel):
    recommendations: list[ProductRecommendation]
    clarifying_questions: list[str] = []


class CompareRequest(BaseModel):
    product_slugs: list[str]


class LeadRequest(BaseModel):
    conversation_id: str
    name: str
    email: EmailStr
    company: str | None = None
    phone: str | None = None
    timeline: str | None = None
    budget: str | None = None
    notes: str | None = None
