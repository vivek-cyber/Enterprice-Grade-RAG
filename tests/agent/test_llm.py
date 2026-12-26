"""Tests for provider selection in the chat-model factory (no client is built)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from rag_app.agent.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    LLMProviderError,
    get_chat_model,
)


class ProviderSelectionTests(unittest.TestCase):
    def test_defaults_to_groq_when_nothing_is_set(self) -> None:
        fake = MagicMock()
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("langchain_groq.ChatGroq", fake),
        ):
            get_chat_model()

        self.assertEqual(DEFAULT_GROQ_MODEL, fake.call_args.kwargs["model"])

    def test_env_variable_selects_the_provider(self) -> None:
        fake = MagicMock()
        with (
            patch.dict("os.environ", {"LLM_PROVIDER": "anthropic"}, clear=True),
            patch("langchain_anthropic.ChatAnthropic", fake),
        ):
            get_chat_model()

        self.assertEqual(1, fake.call_count)

    def test_explicit_provider_argument_overrides_the_environment(self) -> None:
        """This is what lets the guardrails judge on a different model."""

        fake = MagicMock()
        with (
            patch.dict("os.environ", {"LLM_PROVIDER": "groq"}, clear=True),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", fake),
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
        ):
            get_chat_model(provider="gemini")

        self.assertEqual(DEFAULT_GEMINI_MODEL, fake.call_args.kwargs["model"])

    def test_explicit_model_argument_overrides_the_default(self) -> None:
        fake = MagicMock()
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", fake),
        ):
            get_chat_model(provider="gemini", model="gemini-flash-lite-latest")

        self.assertEqual("gemini-flash-lite-latest", fake.call_args.kwargs["model"])

    def test_google_is_accepted_as_an_alias_for_gemini(self) -> None:
        fake = MagicMock()
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", fake),
        ):
            get_chat_model(provider="google")

        self.assertEqual(1, fake.call_count)

    def test_unknown_provider_is_rejected_by_name(self) -> None:
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaises(LLMProviderError) as caught,
        ):
            get_chat_model(provider="llamafile")

        self.assertIn("llamafile", str(caught.exception))


class GeminiCredentialTests(unittest.TestCase):
    def test_this_projects_key_name_is_used(self) -> None:
        """The .env here names it GEMINI_API_KEY; the library wants GOOGLE_API_KEY."""

        fake = MagicMock()
        with (
            patch.dict("os.environ", {"GEMINI_API_KEY": "from-gemini"}, clear=True),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", fake),
        ):
            get_chat_model(provider="gemini")

        self.assertEqual("from-gemini", fake.call_args.kwargs["google_api_key"])

    def test_falls_back_to_the_libraries_key_name(self) -> None:
        fake = MagicMock()
        with (
            patch.dict("os.environ", {"GOOGLE_API_KEY": "from-google"}, clear=True),
            patch("langchain_google_genai.ChatGoogleGenerativeAI", fake),
        ):
            get_chat_model(provider="gemini")

        self.assertEqual("from-google", fake.call_args.kwargs["google_api_key"])

    def test_missing_key_fails_with_an_actionable_message(self) -> None:
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaises(LLMProviderError) as caught,
        ):
            get_chat_model(provider="gemini")

        self.assertIn("GEMINI_API_KEY", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
