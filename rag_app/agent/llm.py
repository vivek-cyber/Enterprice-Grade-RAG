"""Chat model factory for the agent graph.

Centralizes the Groq (dev, free tier) / Anthropic (production) swap the
project has planned: nodes call `get_chat_model()` and never import a
provider SDK directly, so flipping `LLM_PROVIDER` in `.env` is the only
change needed to move a node from dev to production.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5"


class LLMProviderError(RuntimeError):
    """Raised when LLM_PROVIDER names a provider this project doesn't support."""


def get_chat_model(*, temperature: float = 0.0) -> BaseChatModel:
    """Build the chat model selected by the LLM_PROVIDER environment variable.

    Defaults to Groq (free tier, used during development). Set
    LLM_PROVIDER=anthropic once the project moves to production.
    """

    provider = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            temperature=temperature,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
            temperature=temperature,
        )

    raise LLMProviderError(
        f"Unknown LLM_PROVIDER={provider!r}; expected 'groq' or 'anthropic'."
    )
