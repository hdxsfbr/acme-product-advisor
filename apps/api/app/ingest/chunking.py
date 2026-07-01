"""Structure-aware overlapping text chunker.

Splits text on heading / sentence boundaries so chunks are semantically coherent.
Consecutive chunks overlap by ``overlap_chars`` characters to preserve context at
boundaries.  The output is a list of :class:`Chunk` named-tuples; callers that only
need the raw strings can access ``.text``.

Design decisions
----------------
- Sentence splitting uses a lightweight regex (no NLTK dependency).  False-positive
  boundaries after common abbreviations (Mr., Dr., Prof., etc.) are filtered by
  checking whether the matched period is immediately preceded by a known abbreviation
  suffix — done as a plain string look-up to stay within Python re's fixed-width
  lookbehind restriction.
- Section / heading boundaries are detected by a heuristic: a short ALL-CAPS or
  Title-Case line (optionally prefixed by Markdown ``#``).  After the HTML-to-text
  step these appear as short all-uppercase or title-cased runs.
- Target size is expressed in characters (``target_chars``).  A simple character
  count avoids any tokeniser dependency; rule of thumb: 1 token ≈ 4 English chars.
- Overlap is applied by prepending the tail of the previous chunk so retrieval can
  still surface passages that span a boundary.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


class Chunk(NamedTuple):
    """A single text chunk with positional metadata."""

    text: str
    chunk_index: int
    section: str  # heading of the section this chunk belongs to, or ""
    char_start: int  # byte offset of this chunk's content in the original doc
    char_end: int


# ---------------------------------------------------------------------------
# Module-level constants / compiled patterns
# ---------------------------------------------------------------------------

# Suffixes that precede a period but do NOT end a sentence.
_ABBREV_SUFFIXES: frozenset[str] = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "i.e", "e.g"}
)

# Rough sentence boundary: [.!?] followed by whitespace or end-of-string.
_SENTENCE_BREAK = re.compile(r"[.!?](?:\s+|\Z)")

# Heading heuristic: ALL-CAPS or Title-Case short line, optional Markdown prefix.
_HEADING = re.compile(
    r"(?:^|\n)"
    r"(?:#{1,6}\s+)?"
    r"([A-Z][A-Z0-9 /&,\-]{2,79})"
    r"(?=\n|$)",
    re.MULTILINE,
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_abbrev_boundary(text: str, match_start: int) -> bool:
    """Return True if the period at *match_start* follows a known abbreviation."""
    prefix = text[:match_start].lower().rsplit(None, 1)
    last_word = prefix[-1].rstrip(".") if prefix else ""
    return last_word in _ABBREV_SUFFIXES


def _split_sentences(text: str) -> list[str]:
    """Split *text* at sentence boundaries, skipping abbreviation periods."""
    pieces: list[str] = []
    last = 0
    for m in _SENTENCE_BREAK.finditer(text):
        if _is_abbrev_boundary(text, m.start()):
            continue
        pieces.append(text[last : m.end()])
        last = m.end()
    if last < len(text):
        pieces.append(text[last:])
    return [p for p in pieces if p.strip()]


def _find_sections(text: str) -> list[tuple[int, str]]:
    """Return ``[(char_offset, heading_text), ...]`` sorted by offset."""
    sections: list[tuple[int, str]] = [(0, "")]
    for m in _HEADING.finditer(text):
        heading = m.group(1).strip()
        words = heading.split()
        if len(words) < 2:
            continue
        if not (heading.isupper() or all(w[0].isupper() for w in words if w)):
            continue
        sections.append((m.start(), heading))
    return sections


def _section_at(offset: int, sections: list[tuple[int, str]]) -> str:
    """Return the heading label active at *offset* (latest boundary ≤ offset)."""
    label = ""
    for sec_offset, sec_label in sections:
        if sec_offset <= offset:
            label = sec_label
        else:
            break
    return label


# ---------------------------------------------------------------------------
# Accumulator (reduces local-variable count in chunk_text)
# ---------------------------------------------------------------------------


class _Acc:
    """Mutable accumulator for the current in-progress chunk."""

    __slots__ = ("sentences", "length", "start", "overlap_tail")

    def __init__(self) -> None:
        self.sentences: list[str] = []
        self.length: int = 0
        self.start: int = 0
        self.overlap_tail: str = ""

    def reset(self) -> None:
        self.sentences = []
        self.length = 0

    @property
    def empty(self) -> bool:
        return not self.sentences


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    target_chars: int = 1200,
    overlap_chars: int = 200,
    min_chars: int = 50,
) -> list[Chunk]:
    """Split *text* into overlapping, structure-aware chunks.

    Parameters
    ----------
    text:
        Plain text to chunk (strip HTML before calling).
    target_chars:
        Approximate per-chunk character budget.  A single sentence that exceeds
        the budget is kept intact rather than cut mid-sentence.
    overlap_chars:
        Characters from the tail of chunk *n* prepended to chunk *n+1*.
        Pass 0 to disable overlap.
    min_chars:
        Chunks shorter than this are merged into the preceding chunk.

    Returns
    -------
    list[Chunk]
        0-indexed :class:`Chunk` objects in document order.
    """
    if not text or not text.strip():
        return []

    sections = _find_sections(text)
    sentences = _split_sentences(text)

    # Map each sentence to its byte offset in the original text.
    offsets: list[int] = []
    cursor = 0
    for sent in sentences:
        idx = text.find(sent.strip(), cursor)
        if idx == -1:
            idx = cursor
        offsets.append(idx)
        cursor = idx + len(sent.strip())

    chunks: list[Chunk] = []
    acc = _Acc()

    def _flush(next_sent_idx: int) -> None:
        if acc.empty:
            return

        body = " ".join(s.strip() for s in acc.sentences)
        full_text = (acc.overlap_tail + " " + body).strip() if acc.overlap_tail else body

        last_idx = next_sent_idx - 1
        end_off = (
            offsets[last_idx] + len(acc.sentences[-1].strip())
            if 0 <= last_idx < len(offsets)
            else acc.start + len(full_text)
        )

        if len(full_text.strip()) < min_chars and chunks:
            prev = chunks[-1]
            chunks[-1] = Chunk(
                text=(prev.text + " " + full_text).strip(),
                chunk_index=prev.chunk_index,
                section=prev.section,
                char_start=prev.char_start,
                char_end=end_off,
            )
        else:
            chunks.append(
                Chunk(
                    text=full_text,
                    chunk_index=len(chunks),
                    section=_section_at(acc.start, sections),
                    char_start=acc.start,
                    char_end=end_off,
                )
            )
            # Overlap from *body* only — never from a previously prepended tail —
            # to prevent exponential growth across many chunks.
            acc.overlap_tail = body[-overlap_chars:] if overlap_chars > 0 else ""

        acc.reset()

    for s_idx, sentence in enumerate(sentences):
        s_len = len(sentence.strip())
        s_off = offsets[s_idx] if s_idx < len(offsets) else 0

        if acc.empty:
            acc.start = s_off

        if acc.length + s_len > target_chars and not acc.empty:
            _flush(s_idx)
            acc.start = s_off

        acc.sentences.append(sentence)
        acc.length += s_len

    _flush(len(sentences))

    # Re-number so chunk_index is always 0-based sequential after any merges.
    return [Chunk(c.text, i, c.section, c.char_start, c.char_end) for i, c in enumerate(chunks)]
