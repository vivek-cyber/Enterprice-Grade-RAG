"""Chat model factory for the agent graph and the guardrail layer.

Centralizes the Groq (dev, free tier) / Anthropic (production) swap the
project has planned: nodes call `get_chat_model()` and never import a
provider SDK directly, so flipping `LLM_PROVIDER` in `.env` is the only
change needed to move a node from dev to production.

`provider` and `model` can also be passed explicitly, which is how
`rag_app.guardrails` runs its rails on a *different* model from the agent
without a second copy of this logic. That is a deliberate exception to
"one provider setting", not a loophole -- see that package's README for why
an independent judge is wanted.
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5"
# Pinned rather than an alias like `gemini-flash-lite-latest`: this is used
# for guardrail decisions, where a model silently changing under you changes
# what the assistant refuses.
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class LLMProviderError(RuntimeError):
    """Raised when a provider name isn't one this project supports."""


def get_chat_model(
    *,
    temperature: float = 0.0,
    provider: str | None = None,
    model: str | None = None,
) -> BaseChatModel:
    """Build a chat model, defaulting to the one LLM_PROVIDER selects.

    Defaults to Groq (free tier, used during development). Set
    LLM_PROVIDER=anthropic once the project moves to production. Pass
    `provider`/`model` to override both for one caller.
    """

    provider = (provider or os.getenv("LLM_PROVIDER", "groq")).lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            temperature=temperature,
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model or os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
            temperature=temperature,
        )

    if provider in {"gemini", "google"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        # This project's .env names the key GEMINI_API_KEY; the library looks
        # for GOOGLE_API_KEY. Read ours first so one key name works for both.
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMProviderError(
                "provider 'gemini' needs GEMINI_API_KEY (or GOOGLE_API_KEY) set."
            )

        return ChatGoogleGenerativeAI(
            model=model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            temperature=temperature,
            google_api_key=api_key,
        )

    raise LLMProviderError(
        f"Unknown provider {provider!r}; expected 'groq', 'anthropic' or 'gemini'."
    )
