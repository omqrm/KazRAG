"""Optional cross-encoder reranking stage."""

from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import get_settings


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        self._model = CrossEncoder(model_name)

    def rerank(self, query: str, passages: list[str], top_n: int) -> list[int]:
        """Return indices of the top_n passages, ordered by relevance (descending)."""
        pairs = [(query, passage) for passage in passages]
        scores = self._model.predict(pairs)
        ranked = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
        return ranked[:top_n]


@lru_cache
def get_reranker() -> CrossEncoderReranker | None:
    settings = get_settings()
    if not settings.use_reranker:
        return None
    return CrossEncoderReranker(settings.reranker_model)
