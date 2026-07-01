"""Cross-encoder reranking.

The final precision stage of retrieval: re-score the fused candidate set with a cross-encoder that
sees the query and each chunk together. ``NoOpReranker`` preserves the incoming order (and scores)
so tests and the ``MOCK_LLM`` path are deterministic; Stream A adds ``VertexRerankerClient`` against
the Vertex AI Ranking API.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.core.config import get_settings


@dataclass
class RerankItem:
    """A candidate to rerank. ``id`` lets callers map results back to their objects."""

    id: str
    text: str


@dataclass
class RerankScore:
    id: str
    score: float


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, items: list[RerankItem]) -> list[RerankScore]:
        """Return items rescored and sorted by descending relevance to ``query``."""


class NoOpReranker(Reranker):
    """Identity reranker: keeps input order with a neutral, monotonically decreasing score."""

    def rerank(self, query: str, items: list[RerankItem]) -> list[RerankScore]:
        return [RerankScore(item.id, 1.0 - index / max(len(items), 1)) for index, item in enumerate(items)]


class VertexRerankerClient(Reranker):
    """Cross-encoder reranking via the Vertex AI Ranking API (``discoveryengine`` RankService).

    Imports of ``google.cloud.discoveryengine_v1`` are lazy so the test venv (without the ``[gcp]``
    extra) can import this module under the mock path.
    """

    #: The Ranking API accepts up to 200 records per request.
    MAX_RECORDS = 200

    def __init__(self, settings=None) -> None:
        settings = settings or get_settings()
        self.model = settings.vertex_reranker_model
        self._project = settings.gcp_project
        self._location = settings.gcp_location
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google.cloud import discoveryengine_v1

            self._client = discoveryengine_v1.RankServiceClient()
        return self._client

    def rerank(self, query: str, items: list[RerankItem]) -> list[RerankScore]:
        if not items:
            return []
        from google.cloud import discoveryengine_v1

        client = self._get_client()
        # The default ranking config lives under the global location collection.
        ranking_config = client.ranking_config_path(
            project=self._project,
            location="global",
            ranking_config="default_ranking_config",
        )
        scores: dict[str, float] = {}
        for start in range(0, len(items), self.MAX_RECORDS):
            window = items[start : start + self.MAX_RECORDS]
            records = [
                discoveryengine_v1.RankingRecord(id=item.id, content=item.text) for item in window
            ]
            request = discoveryengine_v1.RankRequest(
                ranking_config=ranking_config,
                model=self.model,
                query=query,
                records=records,
            )
            response = client.rank(request=request)
            for record in response.records:
                scores[record.id] = float(record.score)
        ranked = [RerankScore(item.id, scores.get(item.id, 0.0)) for item in items]
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked


def get_reranker() -> Reranker:
    settings = get_settings()
    if settings.mock_llm or not settings.enable_reranker:
        return NoOpReranker()
    return VertexRerankerClient(settings)
