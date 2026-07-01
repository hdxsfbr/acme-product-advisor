from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    company_name: str = "Acme Instruments"
    company_short_name: str = "Acme"
    app_name: str = "Acme Product Advisor"
    sales_email: str = "sales@example.com"
    database_url: str = "postgresql+psycopg://acme:acme@postgres:5432/acme"
    redis_url: str = "redis://redis:6379/0"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    mock_llm: bool = True

    # Active embedding dimension. Drives both the pgvector column width and the deterministic
    # mock client. Stays 64 while MOCK_LLM=true; set to `vertex_embedding_dimensions` (e.g. 1536)
    # when enabling Vertex, then run the widen migration + re-embed (Phase 3).
    embedding_dimensions: int = 64

    # --- GCP / Vertex AI (real clients; gated by MOCK_LLM / feature flags below) ---
    gcp_project: str | None = None
    gcp_location: str = "us-central1"
    # Embeddings (Stream A: VertexEmbeddingClient)
    vertex_embedding_model: str = "gemini-embedding-001"
    vertex_embedding_dimensions: int = 1536
    # Cross-encoder reranker (Stream A: VertexRerankerClient, Vertex AI Ranking API)
    vertex_reranker_model: str = "semantic-ranker-default-004"
    enable_reranker: bool = False
    # Generation provider when not mock: "gemini" | "claude" | "openai". Default is gemini because
    # Claude-on-Vertex MaaS quota requires a cold-start grant (new billing accounts are denied for ~48h);
    # Gemini has standing quota and works immediately. Swapping to Claude later is just this flip.
    generation_provider: str = "gemini"

    # Gemini on Vertex (GeminiVertexLLMClient via google-genai). Latest models are global-endpoint.
    gemini_model: str = "gemini-2.5-flash"
    gemini_location: str = "global"
    # gemini-2.5-flash is a reasoning model whose "thinking" tokens count against max_output_tokens;
    # GeminiVertexLLMClient disables thinking (thinking_budget=0) for grounded answers, and this cap
    # is headroom for the visible answer only.
    gemini_max_tokens: int = 2048

    # Claude on Vertex (ClaudeVertexLLMClient via AnthropicVertex). Verified against fretboard-423808:
    # latest Claude models are served from the `global` location; first use needs a base-model quota
    # grant (global_online_prediction_requests_per_base_model).
    claude_model: str = "claude-sonnet-4-6"
    claude_location: str = "global"
    claude_max_tokens: int = 1024
    # History-aware query rewriting before retrieval (Stream C)
    enable_query_rewrite: bool = False

    ingestion_seed_urls: str = "https://www.acme-instruments.example/"
    ingestion_sitemap_url: str = "https://www.acme-instruments.example/sitemap.xml"
    ingestion_max_pages: int = 100
    ingestion_request_delay_seconds: float = 0.5
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"


@lru_cache
def get_settings() -> Settings:
    return Settings()
