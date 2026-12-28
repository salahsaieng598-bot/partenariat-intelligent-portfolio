"""Unit tests for the provider-agnostic Dialogue LLM client."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "llm_client.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_llm_client",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue LLM client module from {MODULE_PATH}")
dialogue_llm_client = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_llm_client
MODULE_SPEC.loader.exec_module(dialogue_llm_client)

DialogueLLMClient = dialogue_llm_client.DialogueLLMClient


class FakeHTTPResponse:
    """Small fake HTTP response used to simulate remote chat providers."""

    def __init__(self, status_code: int, payload: Any) -> None:
        """Store an HTTP status code and the JSON payload returned by `json()`."""
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self) -> Any:
        """Return the fake JSON payload."""
        return self._payload


class FakeHTTPClient:
    """Small fake HTTP client that records POST requests for assertions."""

    def __init__(self, response: FakeHTTPResponse) -> None:
        """Store the fake response returned for every request."""
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        json: Any,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> FakeHTTPResponse:
        """Record the request parameters and return the configured response."""
        self.calls.append(
            {
                "url": url,
                "json": json,
                "headers": headers,
                "timeout": timeout,
            }
        )
        return self.response


class TestDialogueLLMClient(unittest.TestCase):
    """Validate local and API-key backed LLM request normalization."""

    def test_ollama_provider_posts_to_api_chat(self) -> None:
        """Local Ollama mode should keep the existing `/api/chat` request shape."""
        fake_http = FakeHTTPClient(
            FakeHTTPResponse(
                200,
                {"message": {"content": "Bonjour"}},
            )
        )
        client = DialogueLLMClient(
            provider="ollama",
            base_url="http://localhost:11434",
            http_client=fake_http,
            timeout_seconds=12.5,
        )

        response = client.chat(
            model="llama3.1:8b",
            messages=[{"role": "user", "content": "Bonjour"}],
        )

        self.assertEqual(response["message"]["content"], "Bonjour")
        self.assertEqual(len(fake_http.calls), 1)
        self.assertEqual(fake_http.calls[0]["url"], "http://localhost:11434/api/chat")
        self.assertEqual(fake_http.calls[0]["json"]["model"], "llama3.1:8b")
        self.assertFalse(fake_http.calls[0]["json"]["stream"])
        self.assertIsNone(fake_http.calls[0]["headers"])
        self.assertEqual(fake_http.calls[0]["timeout"], 12.5)

    def test_openai_compatible_provider_normalizes_chat_completions(self) -> None:
        """Remote chat-completions payloads should be normalized to the shared shape."""
        fake_http = FakeHTTPClient(
            FakeHTTPResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "content": "R\u00e9ponse distante."
                            }
                        }
                    ]
                },
            )
        )
        client = DialogueLLMClient(
            provider="openai_compatible",
            base_url="https://example.test/v1",
            api_key="test-key",
            http_client=fake_http,
        )

        response = client.chat(
            model="gpt-test",
            messages=[{"role": "user", "content": "Question"}],
        )

        self.assertEqual(response, {"message": {"content": "R\u00e9ponse distante."}})
        self.assertEqual(len(fake_http.calls), 1)
        self.assertEqual(
            fake_http.calls[0]["url"],
            "https://example.test/v1/chat/completions",
        )
        self.assertEqual(
            fake_http.calls[0]["headers"]["Authorization"],
            "Bearer test-key",
        )
        self.assertEqual(fake_http.calls[0]["json"]["temperature"], 0)

    def test_remote_provider_requires_api_key(self) -> None:
        """API-key backed providers should fail fast when credentials are missing."""
        client = DialogueLLMClient(
            provider="openai_compatible",
            base_url="https://example.test/v1",
            api_key="",
            http_client=FakeHTTPClient(FakeHTTPResponse(200, {})),
        )

        with self.assertRaisesRegex(ValueError, "DIALOGUE_LLM_API_KEY"):
            client.chat(
                model="gpt-test",
                messages=[{"role": "user", "content": "Question"}],
            )

    def test_named_remote_provider_uses_its_default_base_url(self) -> None:
        """Named provider shortcuts should resolve their default API root automatically."""
        fake_http = FakeHTTPClient(
            FakeHTTPResponse(
                200,
                {
                    "choices": [
                        {"message": {"content": "Bonjour depuis Groq."}}
                    ]
                },
            )
        )
        client = DialogueLLMClient(
            provider="groq",
            api_key="groq-key",
            http_client=fake_http,
        )

        response = client.chat(
            model="llama-test",
            messages=[{"role": "user", "content": "Salut"}],
        )

        self.assertEqual(response["message"]["content"], "Bonjour depuis Groq.")
        self.assertEqual(
            fake_http.calls[0]["url"],
            "https://api.groq.com/openai/v1/chat/completions",
        )

    def test_vertexai_alias_uses_gemini_openai_compatibility_endpoint(self) -> None:
        """The `vertexai` test alias should route through Gemini's OpenAI-compatible API."""
        fake_http = FakeHTTPClient(
            FakeHTTPResponse(
                200,
                {
                    "choices": [
                        {"message": {"content": "Bonjour depuis Gemini."}}
                    ]
                },
            )
        )
        client = DialogueLLMClient(
            provider="vertexai",
            api_key="google-key",
            http_client=fake_http,
        )

        response = client.chat(
            model="gemini-2.5-flash",
            messages=[{"role": "user", "content": "Salut"}],
        )

        self.assertEqual(response["message"]["content"], "Bonjour depuis Gemini.")
        self.assertEqual(
            fake_http.calls[0]["url"],
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_environment_aliases_are_resolved_at_import_time(self) -> None:
        """Legacy generic env names should map to the shared dialogue defaults."""
        env_names = [
            "DIALOGUE_LLM_PROVIDER",
            "DIALOGUE_LLM_API_KEY",
            "DIALOGUE_LLM_BASE_URL",
            "DIALOGUE_LLM_TIMEOUT_SECONDS",
            "LLM_PROVIDER",
            "LLM_MODEL",
            "GOOGLE_API_KEY",
        ]
        original_values = {name: os.environ.get(name) for name in env_names}

        try:
            os.environ.pop("DIALOGUE_LLM_PROVIDER", None)
            os.environ.pop("DIALOGUE_LLM_API_KEY", None)
            os.environ.pop("DIALOGUE_LLM_BASE_URL", None)
            os.environ.pop("DIALOGUE_LLM_TIMEOUT_SECONDS", None)
            os.environ["LLM_PROVIDER"] = "vertexai"
            os.environ["GOOGLE_API_KEY"] = "google-key"
            os.environ["LLM_MODEL"] = "gemini-2.5-flash"

            alias_spec = importlib.util.spec_from_file_location(
                "dialogue_llm_client_alias_env",
                MODULE_PATH,
            )
            if alias_spec is None or alias_spec.loader is None:
                raise ImportError(f"Unable to load Dialogue LLM client module from {MODULE_PATH}")

            alias_module = importlib.util.module_from_spec(alias_spec)
            alias_spec.loader.exec_module(alias_module)

            self.assertEqual(alias_module.DEFAULT_DIALOGUE_LLM_PROVIDER, "vertexai")
            self.assertEqual(alias_module.DEFAULT_DIALOGUE_LLM_API_KEY, "google-key")
        finally:
            for name, value in original_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_client_reads_environment_at_instantiation_time(self) -> None:
        """The default client should honor env vars present when the service starts."""
        env_names = [
            "DIALOGUE_LLM_PROVIDER",
            "DIALOGUE_LLM_API_KEY",
            "DIALOGUE_LLM_BASE_URL",
            "DIALOGUE_LLM_TIMEOUT_SECONDS",
            "LLM_PROVIDER",
            "LLM_API_KEY",
            "LLM_BASE_URL",
        ]
        original_values = {name: os.environ.get(name) for name in env_names}

        try:
            os.environ.pop("DIALOGUE_LLM_PROVIDER", None)
            os.environ.pop("DIALOGUE_LLM_API_KEY", None)
            os.environ.pop("DIALOGUE_LLM_BASE_URL", None)
            os.environ.pop("DIALOGUE_LLM_TIMEOUT_SECONDS", None)
            os.environ["LLM_PROVIDER"] = "openai_compatible"
            os.environ["LLM_API_KEY"] = "runtime-key"
            os.environ["LLM_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

            client = DialogueLLMClient()

            self.assertEqual(client.provider, "openai_compatible")
            self.assertEqual(client.api_key, "runtime-key")
            self.assertEqual(client.base_url, "https://integrate.api.nvidia.com/v1")
        finally:
            for name, value in original_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_remote_base_url_and_api_key_infer_openai_compatible_provider(self) -> None:
        """NVIDIA/OpenAI-style env vars should not require an extra provider flag."""
        env_names = [
            "DIALOGUE_LLM_PROVIDER",
            "DIALOGUE_LLM_API_KEY",
            "DIALOGUE_LLM_BASE_URL",
            "LLM_PROVIDER",
            "LLM_API_KEY",
            "LLM_BASE_URL",
        ]
        original_values = {name: os.environ.get(name) for name in env_names}

        try:
            os.environ.pop("DIALOGUE_LLM_PROVIDER", None)
            os.environ.pop("DIALOGUE_LLM_API_KEY", None)
            os.environ.pop("DIALOGUE_LLM_BASE_URL", None)
            os.environ.pop("LLM_PROVIDER", None)
            os.environ["LLM_API_KEY"] = "runtime-key"
            os.environ["LLM_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

            client = DialogueLLMClient()

            self.assertEqual(client.provider, "openai_compatible")
            self.assertEqual(client.api_key, "runtime-key")
            self.assertEqual(client.base_url, "https://integrate.api.nvidia.com/v1")
        finally:
            for name, value in original_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


if __name__ == "__main__":
    unittest.main()
