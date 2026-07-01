"""Re-embed all DocumentChunks with the current embedding client.

Usage::

    python -m app.ingest.reembed

Reads every DocumentChunk from the database, re-embeds the text in batches using
``get_embedding_client().embed_batch()``, then writes back ``embedding``,
``embedding_model``, and ``embedding_version``.

The operation is idempotent: running it twice with the same model leaves all rows
with identical ``embedding_model`` / ``embedding_version`` values and effectively
the same vectors.

Exit codes
----------
0  All chunks processed successfully.
1  An error occurred (exception message is printed to stderr).
"""

from __future__ import annotations

import sys

from sqlalchemy import select

from app.core.database import SessionLocal, create_tables
from app.models import DocumentChunk
from app.services.embeddings import get_embedding_client

# Number of chunks to embed and persist in a single DB transaction.
# Keeps memory bounded while amortising commit overhead.
_BATCH_SIZE = 64


def reembed(batch_size: int = _BATCH_SIZE) -> dict[str, int]:
    """Re-embed all chunks; return counts: ``{"total": N, "updated": N}``."""
    create_tables()
    client = get_embedding_client()
    model_id = client.model_id

    total = 0
    updated = 0

    with SessionLocal() as db:
        # Fetch all chunk IDs up-front so we can iterate in deterministic order
        # without holding a long-lived cursor.
        all_ids: list[str] = list(db.scalars(select(DocumentChunk.id).order_by(DocumentChunk.id)))
        total = len(all_ids)

        for batch_start in range(0, total, batch_size):
            batch_ids = all_ids[batch_start : batch_start + batch_size]
            chunks: list[DocumentChunk] = list(
                db.scalars(select(DocumentChunk).where(DocumentChunk.id.in_(batch_ids)))
            )

            texts = [c.chunk_text for c in chunks]
            vectors = client.embed_batch(texts)

            for chunk, vector in zip(chunks, vectors):
                chunk.embedding = vector
                chunk.embedding_model = model_id
                chunk.embedding_version = model_id

            db.commit()
            updated += len(chunks)
            print(
                f"  [{updated}/{total}] embedded with model={model_id!r}",
                flush=True,
            )

    return {"total": total, "updated": updated}


def main() -> None:
    print("Re-embedding DocumentChunks …")
    try:
        counts = reembed()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print(
        f"Done. total={counts['total']}  updated={counts['updated']}"
    )


if __name__ == "__main__":
    main()
