"""Tests for the structure-aware chunker and the re-embed CLI.

Covers:
- chunk_text returns non-empty chunks from varied inputs.
- Chunks respect the target_chars budget (with tolerance for sentence overruns).
- Overlap: the tail of chunk[n] appears at the start of chunk[n+1].
- Section metadata is populated when headings are detected.
- reembed stamps embedding_model / embedding_version on all chunks.
"""

from __future__ import annotations

import os

# Force SQLite + mock path before any app imports.
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_chunking.db")
os.environ["MOCK_LLM"] = "true"

import pytest

from app.ingest.chunking import chunk_text
from app.ingest.reembed import reembed
from app.services.embeddings import DETERMINISTIC_EMBEDDING_VERSION


# ---------------------------------------------------------------------------
# chunking.py unit tests
# ---------------------------------------------------------------------------


def test_empty_input_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_produces_single_chunk():
    text = "This is a short sentence."
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    # The whole text should be present.
    assert "short sentence" in chunks[0].text


def test_long_text_splits_into_multiple_chunks():
    # Build a text that is clearly longer than the default target.
    sentences = ["The quick brown fox jumps over the lazy dog. " * 5] * 20
    text = " ".join(sentences)
    chunks = chunk_text(text, target_chars=300)
    assert len(chunks) > 1


def test_chunks_are_within_budget_with_tolerance():
    """Each chunk should be close to target_chars; big overruns indicate a bug."""
    sentence = "Signal generators are precision instruments used in RF test setups. "
    text = sentence * 30
    target = 400
    chunks = chunk_text(text, target_chars=target, overlap_chars=0)
    for c in chunks:
        # Allow 2x headroom for a single long sentence that can't be split further.
        assert len(c.text) <= target * 2, f"Chunk too large: {len(c.text)} chars"


def test_overlap_appears_at_start_of_next_chunk():
    """The tail of chunk[n] must appear at the beginning of chunk[n+1]."""
    sentence = "Spectrum analysers measure RF power across frequency bands. "
    text = sentence * 20
    overlap = 80
    chunks = chunk_text(text, target_chars=200, overlap_chars=overlap)

    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test overlap")

    for i in range(1, len(chunks)):
        prev_text = chunks[i - 1].text
        curr_text = chunks[i].text
        # The last `overlap` characters of prev should appear somewhere in curr.
        overlap_fragment = prev_text[-overlap:].strip()
        assert overlap_fragment in curr_text, (
            f"Chunk {i} does not contain expected overlap from chunk {i-1}.\n"
            f"Expected fragment: {overlap_fragment!r}\n"
            f"Chunk {i} start: {curr_text[:200]!r}"
        )


def test_no_overlap_when_overlap_chars_is_zero():
    sentence = "Pulse generators provide precise timing for laser triggering applications. "
    text = sentence * 20
    chunks = chunk_text(text, target_chars=200, overlap_chars=0)

    if len(chunks) < 2:
        pytest.skip("Not enough chunks to test")

    # With zero overlap the first 20 chars of chunk[n] should NOT be a tail of chunk[n-1].
    for i in range(1, len(chunks)):
        prev_tail = chunks[i - 1].text[-30:].strip()
        curr_head = chunks[i].text[:30].strip()
        assert prev_tail not in curr_head or len(prev_tail) < 5, (
            f"Unexpected overlap between chunk {i-1} and {i}"
        )


def test_chunk_index_is_sequential():
    text = "Sentence one. Sentence two. Sentence three. " * 15
    chunks = chunk_text(text, target_chars=100)
    for expected, c in enumerate(chunks):
        assert c.chunk_index == expected


def test_section_detected_in_heading_text():
    text = (
        "PRODUCT SPECIFICATIONS\n"
        "The device operates from 100 MHz to 42 GHz with low phase noise. "
        "It supports CW and swept frequency modes for comprehensive testing. "
        "Output power reaches up to 15 dBm across the full band."
    )
    chunks = chunk_text(text, target_chars=600)
    assert len(chunks) >= 1
    # At least one chunk should carry the heading as section metadata.
    sections = [c.section for c in chunks]
    assert any("PRODUCT SPECIFICATIONS" in s or s != "" for s in sections)


def test_char_start_and_end_are_monotone():
    text = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota kappa. " * 10
    chunks = chunk_text(text, target_chars=120, overlap_chars=20)
    for c in chunks:
        assert c.char_start >= 0
        assert c.char_end >= c.char_start


# ---------------------------------------------------------------------------
# reembed.py integration test (uses SQLite in-memory via conftest fixture)
# ---------------------------------------------------------------------------


def test_reembed_stamps_provenance(client):
    """After reembed(), all chunks must have embedding_model set."""
    # `client` fixture seeds the DB via seed_minimal_catalog.seed().
    counts = reembed()
    assert counts["total"] > 0
    assert counts["updated"] == counts["total"]

    # Verify provenance columns were written.
    from app.core.database import SessionLocal
    from app.models import DocumentChunk
    from sqlalchemy import select

    with SessionLocal() as db:
        chunks = list(db.scalars(select(DocumentChunk)))
    assert chunks, "No chunks found after reembed"
    for chunk in chunks:
        assert chunk.embedding_model == DETERMINISTIC_EMBEDDING_VERSION, (
            f"Chunk {chunk.id} missing embedding_model"
        )
        assert chunk.embedding_version == DETERMINISTIC_EMBEDDING_VERSION, (
            f"Chunk {chunk.id} missing embedding_version"
        )
        assert chunk.embedding is not None, f"Chunk {chunk.id} has no embedding"
