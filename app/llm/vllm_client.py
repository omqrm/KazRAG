"""LLM backend talking to an OpenAI-compatible vLLM server (/v1/chat/completions)."""

import logging

import httpx

from app.llm.base import LLMClient

logger = logging.getLogger(__name__)


class VLLMClient(LLMClient):
    def __init__(self, base_url: str, model: str, temperature: float, max_tokens: int, timeout: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout = timeout

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(f"{self._base_url}/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
        return data["choices"][0]["message"]["content"]

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{self._base_url}/models")
                response.raise_for_status()
            return True
        except Exception:
            logger.exception("vLLM health check failed")
            return False
