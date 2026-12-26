"""Tests for rails assembly: the real YAML config is parsed, no LLM is built."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from rag_app.guardrails.config import GuardrailSettings
from nemoguardrails.integrations.langchain.llm_adapter import LangChainLLMAdapter

from rag_app.guardrails.rails import (
    SELF_CHECK_FACTS,
    SELF_CHECK_INPUT,
    SELF_CHECK_OUTPUT,
    _GeminiCompatAdapter,
    build_rails,
)


def _config_for(**overrides: object):
    """Build rails with the real config directory and return the trimmed config.

    `LLMRails` and the chat model are stubbed: this exercises config parsing
    and flow trimming without constructing a provider client.
    """

    with (
        patch("rag_app.guardrails.rails.get_chat_model", return_value=MagicMock()),
        patch("rag_app.guardrails.rails.LangChainLLMAdapter", MagicMock()),
        patch("rag_app.guardrails.rails.LLMRails") as fake_rails,
    ):
        build_rails(GuardrailSettings(**overrides))

    return fake_rails.call_args.kwargs["config"]


def _judge_call(**overrides: object):
    """Build rails and return the kwargs used to construct the judging model."""

    with (
        patch("rag_app.guardrails.rails.get_chat_model") as fake_model,
        patch("rag_app.guardrails.rails.LangChainLLMAdapter", MagicMock()),
        patch("rag_app.guardrails.rails.LLMRails", MagicMock()),
    ):
        build_rails(GuardrailSettings(**overrides))

    return fake_model.call_args.kwargs


class ShippedConfigTests(unittest.TestCase):
    """Guard the YAML itself: a renamed flow would silently disable a rail."""

    def test_all_three_rails_are_declared_in_the_config_directory(self) -> None:
        config = _config_for()

        self.assertEqual([SELF_CHECK_INPUT], config.rails.input.flows)
        self.assertEqual(
            [SELF_CHECK_OUTPUT, SELF_CHECK_FACTS], config.rails.output.flows
        )

    def test_blocks_are_reported_as_structured_exceptions(self) -> None:
        """The gate reads the rail name off an exception message.

        With this off, NeMo substitutes a canned refusal sentence instead and
        the gate would have no way to tell which rail fired.
        """

        self.assertTrue(_config_for().enable_rails_exceptions)

    def test_no_model_is_declared_in_yaml(self) -> None:
        """The provider comes from LLM_PROVIDER via get_chat_model, not the YAML.

        A model named here would be a second, independently-drifting answer to
        "which vendor does this project talk to".
        """

        self.assertEqual([], _config_for().models)


class FlowTrimmingTests(unittest.TestCase):
    """Which rails run is decided here, at load time.

    NeMo 0.24's per-call flow-name list does not actually filter which flows
    execute -- asking for only `self check facts` still fires the output
    safety rail. Trimming the loaded config is what makes the environment
    switches real, so these tests pin that behaviour down.
    """

    def test_input_rail_switched_off_is_removed(self) -> None:
        config = _config_for(check_input=False)

        self.assertEqual([], config.rails.input.flows)
        self.assertIn(SELF_CHECK_OUTPUT, config.rails.output.flows)

    def test_output_safety_rail_switched_off_leaves_the_fact_rail(self) -> None:
        config = _config_for(check_output=False)

        self.assertEqual([SELF_CHECK_FACTS], config.rails.output.flows)

    def test_fact_rail_switched_off_leaves_the_safety_rail(self) -> None:
        config = _config_for(check_facts=False)

        self.assertEqual([SELF_CHECK_OUTPUT], config.rails.output.flows)

    def test_all_rails_switched_off_leaves_nothing_configured(self) -> None:
        config = _config_for(check_input=False, check_output=False, check_facts=False)

        self.assertEqual([], config.rails.input.flows)
        self.assertEqual([], config.rails.output.flows)


class PromptTests(unittest.TestCase):
    """Every rail's prompt task must exist, or the rail fails when it runs."""

    def test_each_self_check_task_has_a_prompt(self) -> None:
        tasks = {prompt.task for prompt in _config_for().prompts or []}

        self.assertIn("self_check_input", tasks)
        self.assertIn("self_check_output", tasks)
        self.assertIn("self_check_facts", tasks)

    def test_prompts_demand_a_bare_one_word_answer(self) -> None:
        """The answer parser only reads the first two words of the reply.

        A prompt that lets the model open with "Based on the policy..." does
        not merely lose the verdict -- unparseable output blocks on the input
        and output rails, so the assistant would start refusing everything.
        """

        for prompt in _config_for().prompts or []:
            with self.subTest(task=prompt.task):
                self.assertIn("exactly one word", prompt.content)


def _adapter_for(**overrides: object):
    """Build rails and return the adapter class wrapping the judging model."""

    with (
        patch("rag_app.guardrails.rails.get_chat_model", return_value=MagicMock()),
        patch("rag_app.guardrails.rails.LLMRails") as fake_rails,
    ):
        build_rails(GuardrailSettings(**overrides))

    return type(fake_rails.call_args.kwargs["llm"])


class GeminiCompatibilityTests(unittest.TestCase):
    """Google's API rejects the token-cap parameter NeMo sends.

    This is not a cosmetic incompatibility. Every rail raises, the gate reads
    a raised check as a guardrail outage rather than a verdict, and fail-open
    then admits every turn -- an assistant that looks guarded and screens
    nothing. These tests exist so a NeMo upgrade that moves this seam fails
    here instead of in production.
    """

    def _params(self, **kwargs: object) -> dict[str, object]:
        adapter = _GeminiCompatAdapter.__new__(_GeminiCompatAdapter)
        adapter._llm = MagicMock()
        return adapter._prepare_call_params(None, kwargs)

    def test_max_tokens_is_renamed_to_the_google_spelling(self) -> None:
        params = self._params(max_tokens=1024)

        self.assertEqual(1024, params["max_output_tokens"])
        self.assertNotIn("max_tokens", params)

    def test_other_parameters_are_left_alone(self) -> None:
        params = self._params(max_tokens=512, temperature=0.0)

        self.assertEqual(0.0, params["temperature"])

    def test_a_call_without_a_token_cap_is_untouched(self) -> None:
        params = self._params(temperature=0.0)

        self.assertNotIn("max_output_tokens", params)

    def test_gemini_gets_the_compatibility_adapter(self) -> None:
        self.assertIs(_GeminiCompatAdapter, _adapter_for(llm_provider="gemini"))

    def test_google_alias_gets_it_too(self) -> None:
        self.assertIs(_GeminiCompatAdapter, _adapter_for(llm_provider="google"))

    def test_other_providers_use_the_stock_adapter(self) -> None:
        self.assertIs(LangChainLLMAdapter, _adapter_for(llm_provider="groq"))


class JudgeModelTests(unittest.TestCase):
    """The rails can be judged by a different model from the agent's."""

    def test_defaults_to_the_agents_model(self) -> None:
        """Unset means "whatever LLM_PROVIDER says" -- no second setting to sync."""

        kwargs = _judge_call()

        self.assertIsNone(kwargs["provider"])
        self.assertIsNone(kwargs["model"])

    def test_provider_override_is_passed_through(self) -> None:
        kwargs = _judge_call(llm_provider="gemini")

        self.assertEqual("gemini", kwargs["provider"])

    def test_model_override_is_passed_through(self) -> None:
        kwargs = _judge_call(
            llm_provider="gemini", llm_model="gemini-flash-lite-latest"
        )

        self.assertEqual("gemini-flash-lite-latest", kwargs["model"])


if __name__ == "__main__":
    unittest.main()
