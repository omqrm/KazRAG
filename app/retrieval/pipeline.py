"""Retrieval pipeline: embed query -> Qdrant search -> optional rerank."""

from dataclasses import dataclass
from typing import Protocol

from app.config import get_settings
from app.embeddings.bge_m3 import get_embedder
from app.retrieval.qdrant_store import get_qdrant_store
from app.retrieval.reranker import get_reranker

# Number of extra candidates fetched from Qdrant per item kept after reranking.
RERANK_CANDIDATE_MULTIPLIER = 4


@dataclass
class RetrievedChunk:
    source: str
    chunk_index: int
    page: int | None
    text: str
    score: float


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    async def search(self, vector: list[float], limit: int) -> list: ...


class Reranker(Protocol):
    def rerank(self, query: str, passages: list[str], top_n: int) -> list[int]: ...


async def retrieve(
    question: str,
    top_k: int | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    reranker: Reranker | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    effective_top_k = top_k or settings.top_k

    embedder = embedder or get_embedder()
    store = store or get_qdrant_store()
    reranker = reranker or get_reranker()

    candidate_limit = effective_top_k
    if reranker is not None:
        candidate_limit = max(effective_top_k, settings.rerank_top_n) * RERANK_CANDIDATE_MULTIPLIER

    query_vector = embedder.embed_query(question)
    points = await store.search(query_vector, limit=candidate_limit)
    chunks = [_to_chunk(point) for point in points]

    if reranker is not None and chunks:
        texts = [chunk.text for chunk in chunks]
        top_indices = reranker.rerank(question, texts, top_n=settings.rerank_top_n)
        chunks = [chunks[i] for i in top_indices]
    else:
        chunks = chunks[:effective_top_k]

    return chunks


def _to_chunk(point) -> RetrievedChunk:
    payload = point.payload or {}
    return RetrievedChunk(
        source=payload.get("source", "unknown"),
        chunk_index=payload.get("chunk_index", -1),
        page=payload.get("page"),
        text=payload.get("text", ""),
        score=point.score,
    )
