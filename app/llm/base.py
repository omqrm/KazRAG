"""Common interface for pluggable LLM backends."""

from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given a system and user prompt."""

    @abstractmethod
    async def health(self) -> bool:
        """Return True if the backend is reachable and ready."""
