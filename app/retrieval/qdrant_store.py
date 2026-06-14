"""Qdrant collection management and vector search."""

import logging
from functools import lru_cache

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, ScoredPoint, VectorParams

from app.config import get_settings
from app.embeddings.bge_m3 import get_embedder

logger = logging.getLogger(__name__)


class QdrantStore:
    def __init__(self, url: str, collection: str, vector_size: int) -> None:
        self._client = AsyncQdrantClient(url=url)
        self._collection = collection
        self._vector_size = vector_size

    async def ensure_collection(self) -> None:
        if not await self._client.collection_exists(self._collection):
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(size=self._vector_size, distance=Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s'", self._collection)

    async def upsert(self, points: list[PointStruct]) -> None:
        await self._client.upsert(collection_name=self._collection, points=points)

    async def search(self, vector: list[float], limit: int) -> list[ScoredPoint]:
        result = await self._client.query_points(
            collection_name=self._collection,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        return result.points

    async def health(self) -> bool:
        try:
            await self._client.get_collections()
            return True
        except Exception:
            logger.exception("Qdrant health check failed")
            return False


@lru_cache
def get_qdrant_store() -> QdrantStore:
    settings = get_settings()
    embedder = get_embedder()
    return QdrantStore(settings.qdrant_url, settings.qdrant_collection, embedder.dimension)
