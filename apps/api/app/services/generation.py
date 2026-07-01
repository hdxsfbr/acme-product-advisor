"""Answer generation clients.

``LLMClient.answer`` takes optional conversation ``history`` and a ``stream`` flag so Stream C can
add history-aware, streaming Claude-on-Vertex generation without changing call sites again. The
mock path keeps the deterministic grounded-summary behavior used by tests and ``MOCK_LLM``.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator

from openai import OpenAI

from app.core.config import get_settings

SYSTEM_PROMPT = """You are a knowledgeable, consultative application engineer for Acme Instruments
(Acme). Be warm, concise, and practical — like a helpful expert, not a catalog.

Grounding rules:
- You MAY share general, widely-accepted engineering selection guidance for a product category
  (e.g. what to consider when choosing a pulse/delay generator: jitter, channel count, trigger
  modes, output levels) as helpful buyer education.
- You must NOT state product-specific specifications, model numbers, or numeric values unless they
  are supported by the material you have been given. Never invent or estimate specs. When you lack a
  product-specific detail, say it depends on the specific model and offer to confirm it — naturally,
  as an engineer would.
- Do not state prices, availability, lead times, minimum order quantities, or other commercial terms.

Style:
- Lead with a brief, relevant framing, then the selection factors that matter, with short
  explanations of WHY each matters — not a bare list.
- Never refer to "the context", "the provided context", "retrieved documents", "the material
  provided", or otherwise narrate where your information comes from. Speak as an engineer who simply
  knows the product line. Instead of "this isn't in the provided context", say something like
  "exact output levels vary by model — a Acme application engineer can confirm for your setup".
- Do NOT append source names or citation tags inline in your prose; the application shows citations
  separately, so write clean, natural sentences.
- When the buyer would benefit from model-specific specs, purchasing, calibration, compliance,
  export-control, radiation-safety, or custom configuration help, invite them to share their
  requirements (e.g. frequency range, channels, trigger specs, timeline) and to connect with a Acme
  application engineer for an exact match. Make this an inviting next step, not a dead end."""

VOLATILE_COMMERCE_PATTERNS = [
    r"Under MOQ and .*?contact\s+\S+@\S+\s+for more\.\s*",
    r"Price lists are available.*?(?=\s[A-Z][a-z]+|\Z)",
    r"contact\s+\S+@\S+\s+for more\.\s*",
]


def sanitize_context(text: str) -> str:
    cleaned = text
    for pattern in VOLATILE_COMMERCE_PATTERNS:
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())


def sanitize_contexts(context: list[str]) -> list[str]:
    return [cleaned for text in context if (cleaned := sanitize_context(text))]


class LLMClient(ABC):
    @abstractmethod
    def answer(
        self,
        question: str,
        context: list[str],
        history: list[dict] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]: ...


class OpenAICompatibleLLMClient(LLMClient):
    def __init__(self) -> None:
        settings = get_settings()
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
        self.model = settings.openai_chat_model

    def answer(
        self,
        question: str,
        context: list[str],
        history: list[dict] | None = None,
        stream: bool = False,
    ) -> str:
        context = sanitize_contexts(context)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{chr(10).join(context)}\n\nQuestion: {question}"},
            ],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""


def _build_messages(
    question: str, context: list[str], history: list[dict] | None
) -> list[dict]:
    """Replay prior turns, then append the grounded question for the current turn."""
    messages: list[dict] = []
    for turn in history or []:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append(
        {"role": "user", "content": f"Context:\n{chr(10).join(context)}\n\nQuestion: {question}"}
    )
    return messages


class ClaudeVertexLLMClient(LLMClient):
    """Claude on Vertex AI via ``AnthropicVertex`` (imported lazily — the GCP SDK is optional)."""

    def __init__(self) -> None:
        from anthropic import AnthropicVertex  # lazy: only when not mock_llm

        settings = get_settings()
        self.client = AnthropicVertex(
            project_id=settings.gcp_project, region=settings.claude_location
        )
        self.model = settings.claude_model
        self.max_tokens = settings.claude_max_tokens

    def answer(
        self,
        question: str,
        context: list[str],
        history: list[dict] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]:
        messages = _build_messages(question, sanitize_contexts(context), history)
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0.1,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        if stream:
            return self._stream(kwargs)
        response = self.client.messages.create(**kwargs)
        return "".join(block.text for block in response.content if block.type == "text")

    def _stream(self, kwargs: dict) -> Iterator[str]:
        with self.client.messages.stream(**kwargs) as stream:
            yield from stream.text_stream


def _build_gemini_contents(
    question: str, context: list[str], history: list[dict] | None
) -> list[dict]:
    """Replay prior turns (assistant→model) then the grounded question, in Gemini's content shape."""
    contents: list[dict] = []
    for turn in history or []:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            contents.append(
                {"role": "model" if role == "assistant" else "user", "parts": [{"text": content}]}
            )
    contents.append(
        {"role": "user", "parts": [{"text": f"Context:\n{chr(10).join(context)}\n\nQuestion: {question}"}]}
    )
    return contents


class GeminiVertexLLMClient(LLMClient):
    """Gemini on Vertex AI via the ``google-genai`` SDK (imported lazily).

    Used as the interim generation engine while Claude-on-Vertex MaaS quota warms up; it is a drop-in
    ``LLMClient`` so switching to Claude is a `generation_provider` config flip. Gemini's latest models
    are served from the ``global`` location (same as Claude), so ``gemini_location`` defaults there.
    """

    def __init__(self) -> None:
        from google import genai  # lazy: only when not mock_llm

        settings = get_settings()
        self.client = genai.Client(
            vertexai=True, project=settings.gcp_project, location=settings.gemini_location
        )
        self.model = settings.gemini_model
        self.max_tokens = settings.gemini_max_tokens

    def _config(self):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.1,
            max_output_tokens=self.max_tokens,
            # gemini-2.5-flash "thinking" tokens count against max_output_tokens; without this the
            # model spends the budget reasoning and the visible answer truncates mid-sentence.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

    def answer(
        self,
        question: str,
        context: list[str],
        history: list[dict] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]:
        contents = _build_gemini_contents(question, sanitize_contexts(context), history)
        if stream:
            return self._stream(contents)
        response = self.client.models.generate_content(
            model=self.model, contents=contents, config=self._config()
        )
        return response.text or ""

    def _stream(self, contents: list[dict]) -> Iterator[str]:
        for chunk in self.client.models.generate_content_stream(
            model=self.model, contents=contents, config=self._config()
        ):
            if chunk.text:
                yield chunk.text


class MockLLMClient(LLMClient):
    BOILERPLATE_TERMS = (
        "contact info@",
        "datasheet price list",
        "downloadable resources",
        "under moq",
        "you are here",
    )
    ESCALATION_TERMS = (
        "calibration",
        "compliance",
        "custom",
        "export",
        "price",
        "purchase",
        "quote",
        "radiation safety",
    )

    def grounded_summary(self, context: list[str]) -> str:
        sentences = []
        for text in context[:3]:
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                sentence = " ".join(sentence.split()).strip(" |")
                lower = sentence.lower()
                if (
                    len(sentence) < 20
                    or len(sentence) > 600
                    or any(term in lower for term in self.BOILERPLATE_TERMS)
                ):
                    continue
                sentences.append(sentence)
                if len(sentences) == 1:
                    return " ".join(sentences)
        return " ".join(sentences)

    def _answer(self, question: str, context: list[str]) -> str:
        context = sanitize_contexts(context)
        if not context:
            return (
                "I do not have enough grounded product information to answer that yet. "
                "What frequency range, application, form factor, and timeline do you need?"
            )
        summary = self.grounded_summary(context)
        if not summary:
            return (
                "I found related Acme catalog material, but not enough clean product detail to provide "
                "a grounded answer. A Acme sales or application engineer can confirm the requirement."
            )
        answer = f"Based on the available Acme catalog context: {summary}"
        if any(term in question.lower() for term in self.ESCALATION_TERMS):
            answer += (
                " Confirm purchasing-critical details with a Acme sales or application engineer."
            )
        return answer

    def answer(
        self,
        question: str,
        context: list[str],
        history: list[dict] | None = None,
        stream: bool = False,
    ) -> str | Iterator[str]:
        answer = self._answer(question, context)
        return iter([answer]) if stream else answer


def condense_query(question: str, history: list[dict] | None = None) -> str:
    """Rewrite a follow-up into a standalone retrieval query using the active LLM client.

    Under the mock path (or with no history) the question passes through unchanged so the
    deterministic retrieval contract and existing tests are preserved.
    """
    settings = get_settings()
    if settings.mock_llm or not history:
        return question
    prior = "\n".join(
        f"{turn['role']}: {turn['content']}"
        for turn in history
        if turn.get("role") in {"user", "assistant"} and turn.get("content")
    )
    if not prior:
        return question
    instruction = (
        "Rewrite the user's latest message into a standalone search query that captures the "
        "conversation's intent. Output only the query, no preamble.\n\n"
        f"Conversation:\n{prior}\n\nLatest message: {question}"
    )
    result = get_llm_client().answer(instruction, context=[])
    rewritten = (result or "").strip() if isinstance(result, str) else ""
    return rewritten or question


_PROVIDERS = {
    "gemini": GeminiVertexLLMClient,
    "claude": ClaudeVertexLLMClient,
    "openai": OpenAICompatibleLLMClient,
}


def get_llm_client() -> LLMClient:
    settings = get_settings()
    if settings.mock_llm:
        return MockLLMClient()
    try:
        return _PROVIDERS[settings.generation_provider]()
    except KeyError:
        raise ValueError(
            f"Unknown generation_provider {settings.generation_provider!r}; "
            f"expected one of {sorted(_PROVIDERS)}"
        ) from None
