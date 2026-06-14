"""Ingestion pipeline: load -> chunk -> embed -> upsert into Qdrant."""

import logging
import uuid
from pathlib import Path

from qdrant_client.models import PointStruct

from app.config import get_settings
from app.embeddings.bge_m3 import get_embedder
from app.ingestion.chunking import split_documents
from app.ingestion.loaders import load_document
from app.retrieval.qdrant_store import get_qdrant_store

logger = logging.getLogger(__name__)


async def ingest_file(file_path: Path, source_name: str) -> int:
    settings = get_settings()

    documents = load_document(file_path)
    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)

    if not chunks:
        logger.warning("No chunks produced for %s", source_name)
        return 0

    embedder = get_embedder()
    vectors = embedder.embed_documents([chunk.page_content for chunk in chunks])

    store = get_qdrant_store()
    await store.ensure_collection()

    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_name}::{i}")),
            vector=vector,
            payload={
                "source": source_name,
                "chunk_index": i,
                "page": chunk.metadata.get("page"),
                "text": chunk.page_content,
            },
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    await store.upsert(points)
    logger.info("Indexed %d chunks from %s", len(points), source_name)
    return len(points)
