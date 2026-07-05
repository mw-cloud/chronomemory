"""LLM client used by the replay / drift engines.

Defaults to an offline heuristic; switches to an OpenAI-compatible
backend when ``llm_api_key`` is configured.
"""
from chronomemory.llm.client import (
    BaseLLMClient,
    LLMMessage,
    OfflineHeuristicClient,
    OpenAICompatibleClient,
    build_llm_client,
)

__all__ = [
    "BaseLLMClient",
    "LLMMessage",
    "OfflineHeuristicClient",
    "OpenAICompatibleClient",
    "build_llm_client",
]
