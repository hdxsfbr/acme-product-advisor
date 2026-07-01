"""LLM-as-judge helpers for faithfulness and answer-relevance.

Both functions call ``get_llm_client().answer(...)`` with a strict judge
prompt that elicits a parseable YES/NO verdict plus a numeric score 0-1.

Graceful mock degradation
--------------------------
``MockLLMClient`` returns a short natural-language summary, not a structured
score.  When the real parser cannot find a numeric score in the response we
fall back to a lightweight heuristic so CI stays green without GCP:

- faithfulness fallback: check whether the answer text overlaps with content
  from the provided contexts (simple token-overlap ratio).
- answer_relevance fallback: check whether key question words appear in the
  answer.

Both fallbacks return a float in [0, 1] and a verdict string so callers see
a consistent shape regardless of client type.
"""

from __future__ import annotations

import re

from app.services.generation import get_llm_client

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_FAITHFULNESS_PROMPT = """You are an expert grader assessing whether an AI answer is faithful to the source contexts provided.

CONTEXTS:
{contexts}

ANSWER:
{answer}

Instructions:
1. Determine if every factual claim in the ANSWER is directly supported by the CONTEXTS.
2. Ignore information that is in the ANSWER but NOT in the CONTEXTS — that is a faithfulness violation.
3. Respond ONLY with:
   VERDICT: YES or NO
   SCORE: a number between 0.0 and 1.0 (1.0 = fully faithful, 0.0 = hallucinated)
   REASON: one sentence.

Do not add any other text."""

_ANSWER_RELEVANCE_PROMPT = """You are an expert grader assessing whether an AI answer is relevant to a user question.

QUESTION:
{question}

ANSWER:
{answer}

Instructions:
1. Determine whether the ANSWER directly addresses the QUESTION.
2. A fully on-topic answer scores 1.0; a completely off-topic or empty answer scores 0.0.
3. Respond ONLY with:
   VERDICT: YES or NO
   SCORE: a number between 0.0 and 1.0
   REASON: one sentence.

Do not add any other text."""


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_SCORE_RE = re.compile(r"SCORE:\s*([0-9]+(?:\.[0-9]+)?)")
_VERDICT_RE = re.compile(r"VERDICT:\s*(YES|NO)", re.IGNORECASE)


def _parse_score(text: str) -> float | None:
    m = _SCORE_RE.search(text)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _parse_verdict(text: str) -> str | None:
    m = _VERDICT_RE.search(text)
    return m.group(1).upper() if m else None


# ---------------------------------------------------------------------------
# Heuristic fallbacks (used when mock client produces unstructured output)
# ---------------------------------------------------------------------------


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _faithfulness_heuristic(answer: str, contexts: list[str]) -> tuple[float, str]:
    """Estimate faithfulness by token-overlap of answer against concatenated contexts."""
    if not contexts:
        return 0.0, "NO"
    all_context_tokens = _token_set(" ".join(contexts))
    answer_tokens = _token_set(answer)
    stop = {"the", "a", "an", "is", "it", "in", "of", "to", "and", "or", "for", "be", "i"}
    content_tokens = answer_tokens - stop
    if not content_tokens:
        return 0.5, "YES"  # short non-informative answers treated as neutral
    overlap = len(content_tokens & all_context_tokens) / len(content_tokens)
    return round(overlap, 3), "YES" if overlap >= 0.4 else "NO"


def _relevance_heuristic(question: str, answer: str) -> tuple[float, str]:
    """Estimate relevance by overlap between question keywords and answer."""
    stop = {"what", "which", "how", "is", "the", "a", "an", "do", "does", "you", "i", "me"}
    q_tokens = _token_set(question) - stop
    a_tokens = _token_set(answer)
    if not q_tokens:
        return 0.5, "YES"
    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    return round(overlap, 3), "YES" if overlap >= 0.3 else "NO"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def faithfulness(answer: str, contexts: list[str]) -> dict:
    """Judge whether *answer* is grounded in *contexts*.

    Returns::

        {
          "score": float,       # 0-1, higher = more faithful
          "verdict": "YES"|"NO",
          "raw": str,           # raw LLM output (or "heuristic" under mock)
        }
    """
    if not answer or not contexts:
        return {"score": 0.0, "verdict": "NO", "raw": "no answer or context provided"}

    prompt = _FAITHFULNESS_PROMPT.format(
        contexts="\n---\n".join(contexts[:5]),
        answer=answer,
    )
    client = get_llm_client()
    raw = client.answer(
        question=prompt,
        context=[],  # judge prompt embeds context itself
    )
    score = _parse_score(raw)
    verdict = _parse_verdict(raw)
    if score is None or verdict is None:
        # Graceful fallback for mock client
        score, verdict = _faithfulness_heuristic(answer, contexts)
        return {"score": score, "verdict": verdict, "raw": "heuristic"}
    return {"score": min(max(score, 0.0), 1.0), "verdict": verdict, "raw": raw}


def answer_relevance(question: str, answer: str) -> dict:
    """Judge whether *answer* is relevant to *question*.

    Returns::

        {
          "score": float,       # 0-1, higher = more relevant
          "verdict": "YES"|"NO",
          "raw": str,
        }
    """
    if not answer or not question:
        return {"score": 0.0, "verdict": "NO", "raw": "no answer or question provided"}

    prompt = _ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)
    client = get_llm_client()
    raw = client.answer(
        question=prompt,
        context=[],
    )
    score = _parse_score(raw)
    verdict = _parse_verdict(raw)
    if score is None or verdict is None:
        score, verdict = _relevance_heuristic(question, answer)
        return {"score": score, "verdict": verdict, "raw": "heuristic"}
    return {"score": min(max(score, 0.0), 1.0), "verdict": verdict, "raw": raw}
