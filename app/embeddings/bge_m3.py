"""bge-m3 dense embedding model wrapper."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import get_settings


class BgeM3Embedder:
    """Thin wrapper around sentence-transformers for BAAI/bge-m3 dense embeddings."""

    def __init__(self, model_name: str, device: str) -> None:
        self._model = SentenceTransformer(model_name, device=device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()


@lru_cache
def get_embedder() -> BgeM3Embedder:
    settings = get_settings()
    return BgeM3Embedder(settings.embedding_model, settings.embedding_device)
