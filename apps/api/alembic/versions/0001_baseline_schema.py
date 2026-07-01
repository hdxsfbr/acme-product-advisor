"""Baseline schema (model-first).

Materializes the current ORM models as the Alembic baseline for an existing, model-first project
that previously bootstrapped via ``create_all``. Includes the additive
``document_chunks.embedding_model`` / ``embedding_version`` provenance columns and mirrors the
Postgres extension + FTS/HNSW indexes from ``app.core.database.create_tables``.

The embedding column is created at the currently configured dimension (64 under MOCK_LLM). Widening
to the Vertex dimension is a separate, intentional migration applied during the re-embed (Phase 3),
because it invalidates every stored vector.

Revision ID: 0001
Revises:
Create Date: 2026-06-29
"""
from typing import Sequence, Union

from alembic import op

from app.core.database import Base
from app import models  # noqa: F401  (populate Base.metadata)

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    Base.metadata.create_all(bind=bind)
    if bind.dialect.name == "postgresql":
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_fts "
            "ON document_chunks USING gin (to_tsvector('english', chunk_text))"
        )
        op.execute(
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")
        op.execute("DROP INDEX IF EXISTS ix_document_chunks_fts")
    Base.metadata.drop_all(bind=bind)
