"""Embedding clients.

The embedding model is the semantic backbone of retrieval. ``DeterministicEmbeddingClient``
is a credential-free deterministic stand-in used by tests and the ``MOCK_LLM`` path; the real
Vertex AI client (Stream A) is selected by ``get_embedding_client`` when ``MOCK_LLM`` is false.
"""

import hashlib
import math
from abc import ABC, abstractmethod

from app.core.config import get_settings

# Bumped on any change to deterministic embedding semantics so stored vectors can be detected
# as stale and re-embedded. Real clients report their own model id/version (see Stream A/D).
DETERMINISTIC_EMBEDDING_VERSION = "deterministic-v1"


class EmbeddingClient(ABC):
    #: Identifier persisted on each chunk (``DocumentChunk.embedding_model``) so a corpus can be
    #: matched against the model that produced its vectors and re-embedded when they diverge.
    model_id: str = "unknown"

    @abstractmethod
    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class DeterministicEmbeddingClient(EmbeddingClient):
    model_id = DETERMINISTIC_EMBEDDING_VERSION

    def __init__(self, dimensions: int | None = None) -> None:
        self.dimensions = dimensions or get_settings().embedding_dimensions

    def embed(self, text: str) -> list[float]:
        values = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            values[int.from_bytes(digest[:2], "big") % self.dimensions] += 1
        norm = math.sqrt(sum(v * v for v in values)) or 1
        return [v / norm for v in values]


class VertexEmbeddingClient(EmbeddingClient):
    """Vertex AI text embeddings (e.g. ``gemini-embedding-001``).

    gemini-embedding supports Matryoshka representation learning, so we request
    ``settings.embedding_dimensions`` as the output dimensionality and re-normalise to unit length
    (Vertex only L2-normalises the full-width vector, not truncated Matryoshka slices).

    All ``google.cloud.aiplatform`` / ``vertexai`` imports are lazy so the test venv (which lacks
    the ``[gcp]`` extra) can import this module under ``MOCK_LLM=true`` without the dependency.
    """

    #: Vertex caps a single embedding request at 250 instances; we stay under it.
    MAX_BATCH = 250

    def __init__(self, settings=None) -> None:
        settings = settings or get_settings()
        self.model_name = settings.vertex_embedding_model
        self.dimensions = settings.embedding_dimensions
        self.model_id = f"{self.model_name}@{self.dimensions}"
        self._project = settings.gcp_project
        self._location = settings.gcp_location
        self._model = None

    def _get_model(self):
        if self._model is None:
            import vertexai
            from vertexai.language_models import TextEmbeddingModel

            vertexai.init(project=self._project, location=self._location)
            self._model = TextEmbeddingModel.from_pretrained(self.model_name)
        return self._model

    @staticmethod
    def _normalize(values: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        from vertexai.language_models import TextEmbeddingInput

        model = self._get_model()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.MAX_BATCH):
            window = texts[start : start + self.MAX_BATCH]
            inputs = [TextEmbeddingInput(text=text, task_type="RETRIEVAL_DOCUMENT") for text in window]
            embeddings = model.get_embeddings(inputs, output_dimensionality=self.dimensions)
            vectors.extend(self._normalize(list(embedding.values)) for embedding in embeddings)
        return vectors


def get_embedding_client() -> EmbeddingClient:
    settings = get_settings()
    if settings.mock_llm:
        return DeterministicEmbeddingClient()
    return VertexEmbeddingClient(settings)
