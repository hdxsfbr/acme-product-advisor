"""Widen document_chunks.embedding to the configured dimension.

Switching from the deterministic mock (64-dim) to real Vertex embeddings (e.g. 1536-dim) changes the
pgvector column width, which invalidates every stored vector. This migration is **self-guarding and
idempotent**: it reads the live column dimension and compares it to ``settings.embedding_dimensions``,
and does nothing when they already match. That keeps it safe inside ``alembic upgrade head``:

- mock default (64) → target 64 → no-op
- fresh deploy with EMBEDDING_DIMENSIONS=1536 → baseline already built it at 1536 → no-op
- existing 64-dim DB after setting EMBEDDING_DIMENSIONS=1536 → recreates the column at 1536

It preserves ``chunk_text`` (only the embedding column is rebuilt), so immediately afterwards run
``python -m app.ingest.reembed`` to repopulate vectors with the new model. SQLite (tests) is a no-op.

Revision ID: 0002
Revises: 0001
Create Date: 2026-06-29
"""
from typing import Sequence, Union

from alembic import op
from sqlalchemy import text

from app.core.config import get_settings

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_HNSW = (
    "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw "
    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
)


def _current_dim(bind) -> int | None:
    """pgvector encodes the column's dimension directly in atttypmod."""
    return bind.execute(
        text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
        )
    ).scalar()


def _resize(target: int) -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return  # SQLite test path: no pgvector typmod, nothing to do.
    if _current_dim(bind) == target:
        return  # Already the desired width — no-op (safe under the mock default).
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_embedding_hnsw")
    # Stale vectors are dimension-incompatible; drop+re-add the column (chunk_text is preserved)
    # and repopulate with `python -m app.ingest.reembed` right after this migration.
    op.execute("ALTER TABLE document_chunks DROP COLUMN embedding")
    op.execute(f"ALTER TABLE document_chunks ADD COLUMN embedding vector({target})")
    op.execute(_HNSW)


def upgrade() -> None:
    _resize(get_settings().embedding_dimensions)


def downgrade() -> None:
    # Reverts to the baseline mock width; vectors must be rebuilt with reembed regardless.
    _resize(64)
