"""Select the configured LLM backend."""

from functools import lru_cache

from app.config import get_settings
from app.llm.base import LLMClient
from app.llm.ollama_client import OllamaClient
from app.llm.vllm_client import VLLMClient


@lru_cache
def get_llm_client() -> LLMClient:
    settings = get_settings()

    if settings.llm_backend == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_request_timeout,
        )

    if settings.llm_backend == "vllm":
        return VLLMClient(
            base_url=settings.vllm_base_url,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_request_timeout,
        )

    raise ValueError(f"Unknown LLM_BACKEND: {settings.llm_backend!r}")
