"""Environment-driven configuration for the guardrail layer.

Follows the same pattern as `rag_app/api/config.py`: every knob reads from a
`RAG_GUARDRAILS_*` environment variable so the rails can be tuned per
deployment without a code change, and so a developer can switch an
individual rail off while debugging without losing the others.

Each rail costs one extra LLM call per turn, which is the main reason these
switches exist -- see `rag_app/guardrails/README.md` for the latency and
cost trade-off.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class GuardrailSettings(BaseSettings):
    """Which guardrails run for this process."""

    model_config = SettingsConfigDict(env_prefix="RAG_GUARDRAILS_", extra="ignore")

    # Master switch. When off, no rails config is loaded and no NeMo
    # Guardrails LLM call is ever made -- the individual switches below are
    # ignored entirely rather than merely evaluating to "allow".
    enabled: bool = True

    # Screens the incoming message for jailbreak attempts, prompt-injection,
    # abuse, and attempts to extract the system prompt.
    check_input: bool = True

    # Screens the finished reply for unsafe content and prompt leakage.
    check_output: bool = True

    # Checks the reply is actually supported by the chunks that were
    # retrieved for it -- a hallucination guard. Only ever runs on the
    # retrieval path, where such evidence exists.
    check_facts: bool = True

    # What to do when the guardrail call itself fails -- the LLM provider is
    # down, rate-limited, or returns something unreadable. This is a posture
    # choice, not a tuning knob, which is why it is spelled out rather than
    # left implicit in a try/except somewhere. False (the default) lets the
    # turn through and logs the failure, matching how the rest of this
    # project treats dependency hiccups: `AgentRunner.warm_up` likewise
    # refuses to keep the server down over a Qdrant blip. True refuses the
    # turn instead -- the right choice if an unscreened answer is worse for
    # you than no answer at all.
    fail_closed: bool = False

    # Which model judges the rails. Unset (the default) means "whatever the
    # agent uses", i.e. LLM_PROVIDER -- no second setting to keep in sync.
    #
    # Setting this is nonetheless the recommended configuration, for three
    # measured reasons documented in the README: it stops guardrail calls
    # competing with the agent's for the same rate-limit budget, it decouples
    # rail behaviour from a change of agent model, and a judge that is not the
    # same model being judged is harder to talk past with one prompt. Accepts
    # "groq", "anthropic" or "gemini".
    llm_provider: str | None = None

    # Model name within that provider. Unset uses the provider's default
    # (rag_app.agent.llm.DEFAULT_*_MODEL).
    llm_model: str | None = None
