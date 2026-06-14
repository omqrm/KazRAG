"""Application configuration, loaded from environment variables / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_name: str = "KazRAG"
    log_level: str = "INFO"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "kazrag_documents"

    # Embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"

    # Ingestion / chunking
    chunk_size: int = 512
    chunk_overlap: int = 64
    upload_dir: str = "./data/uploads"

    # Retrieval
    top_k: int = 5
    use_reranker: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = 3

    # LLM backend: "ollama" or "vllm"
    llm_backend: str = "ollama"
    llm_model: str = "qwen2.5"
    ollama_base_url: str = "http://localhost:11434"
    vllm_base_url: str = "http://localhost:8001/v1"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024
    llm_request_timeout: float = 120.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
