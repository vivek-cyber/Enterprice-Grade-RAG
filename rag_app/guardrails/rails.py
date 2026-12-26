"""Builds the NeMo Guardrails engine that `gate.py` runs its checks through.

Two decisions are worth knowing about before editing this module.

**The chat model is injected, not configured.** `nemo_config/config.yml`
declares no models at all; the LLM is passed in here. By default that is the
same `get_chat_model()` the agent's nodes use, so there is no second vendor
setting to drift out of sync. `RAG_GUARDRAILS_LLM_PROVIDER` can point the
rails at a different model on purpose -- an independent judge, on a separate
rate-limit budget -- and that override is the only thing that decouples them.
Naming a provider in the YAML instead would have made the divergence
invisible and unintentional, which is the case worth preventing.

**Which rails exist is decided here, at load time, not per call.** NeMo's
per-call `GenerationOptions.rails` accepts a list of flow names, but in
0.24.0 that list does not actually filter which flows run -- ask for only
`self check facts` and the output safety rail still fires. Only the boolean
on/off is honoured per call. So the rails a process runs are selected once,
by trimming the flow lists on the loaded config to match `GuardrailSettings`
before the engine is constructed. That is exact, and it also means a
disabled rail costs nothing at request time.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

from rag_app.agent.llm import get_chat_model
from rag_app.guardrails.config import GuardrailSettings

NEMO_CONFIG_DIR = Path(__file__).resolve().parent / "nemo_config"

# Flow names as they are spelled in nemo_config/config.yml. NeMo matches
# flows by these exact strings, so they are constants rather than literals
# scattered across the trimming logic below and the gate's rail reporting.
SELF_CHECK_INPUT = "self check input"
SELF_CHECK_OUTPUT = "self check output"
SELF_CHECK_FACTS = "self check facts"

# Providers whose API rejects the parameter name NeMo sends. See the adapter
# below; kept as a set so a second offender is one entry, not another branch.
_NEEDS_TOKEN_PARAM_RENAME = {"gemini", "google"}


class _GeminiCompatAdapter(LangChainLLMAdapter):
    """Rename `max_tokens` to the spelling Google's API accepts.

    NeMo's self-check actions always bind a `max_tokens` cap onto the call.
    Google's client validates its request config strictly and knows the
    parameter as `max_output_tokens`, so the unrenamed call is rejected
    outright with a pydantic `extra_forbidden` error.

    That failure is worth understanding, because it does not look like a
    failure: every rail raises, `NeMoGuardrailGate` treats a raised check as
    a guardrail outage rather than a verdict, and the default fail-open
    behaviour then lets every turn through. The symptom is an assistant that
    appears to be running guardrails and is in fact screening nothing --
    which is precisely what happened the first time Gemini was wired up here.
    `tests/guardrails/test_rails.py` pins the rename so a NeMo upgrade that
    moves this seam fails loudly instead of silently reopening the hole.
    """

    def _prepare_call_params(
        self, stop: list[str] | None, kwargs: dict[str, object]
    ) -> dict[str, object]:
        """Translate the token-cap parameter on its way to the Google client."""

        params = super()._prepare_call_params(stop, kwargs)
        if "max_tokens" in params:
            params["max_output_tokens"] = params.pop("max_tokens")
        return params


def build_rails(settings: GuardrailSettings | None = None) -> LLMRails:
    """Load the rails config, trim it to `settings`, and bind the chat model.

    Constructing this is not free (it parses the config directory and builds
    an LLM client), so callers should build it once per process -- the gate
    does exactly that, lazily, on its first check.
    """

    settings = settings or GuardrailSettings()
    config = RailsConfig.from_path(str(NEMO_CONFIG_DIR))

    enabled_input = {SELF_CHECK_INPUT} if settings.check_input else set()
    enabled_output = set()
    if settings.check_output:
        enabled_output.add(SELF_CHECK_OUTPUT)
    if settings.check_facts:
        enabled_output.add(SELF_CHECK_FACTS)

    config.rails.input.flows = [
        flow for flow in config.rails.input.flows if flow in enabled_input
    ]
    config.rails.output.flows = [
        flow for flow in config.rails.output.flows if flow in enabled_output
    ]

    # A guardrail decision is a classification, so temperature is pinned at 0
    # here as well as in config.yml's lowest_temperature.
    judge = get_chat_model(provider=settings.llm_provider, model=settings.llm_model)

    provider = (settings.llm_provider or os.getenv("LLM_PROVIDER", "groq")).lower()
    adapter = (
        _GeminiCompatAdapter
        if provider in _NEEDS_TOKEN_PARAM_RENAME
        else LangChainLLMAdapter
    )
    return LLMRails(config=config, llm=adapter(judge))


@lru_cache(maxsize=1)
def get_rails() -> LLMRails:
    """Return the process-wide rails engine, building it on first use.

    Cached because the engine is stateless between calls and rebuilding it
    per turn would re-parse the config directory every time. Tests that
    change `RAG_GUARDRAILS_*` between cases must call
    `get_rails.cache_clear()`.
    """

    return build_rails()
