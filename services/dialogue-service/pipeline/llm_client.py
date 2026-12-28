"""Provider-agnostic chat client for Dialogue LLM calls.

This module keeps the dialogue architecture local-first while making the
transport pluggable. The same `chat(model, messages)` interface can target:

- local Ollama (`provider=ollama`)
- any OpenAI-compatible chat-completions API (`provider=openai_compatible`)
- Google Gemini's OpenAI-compatible endpoint (`provider=vertexai`, `gemini`, or `google`)
- named shortcuts such as `openai` or `groq`

The rest of the dialogue pipeline should not care which provider is active.
That lets us test with a remote API key today while preserving the existing
local architecture for later.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Mapping, Protocol
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def _get_first_env(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable value from the given names."""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return default


def _is_local_ollama_base_url(base_url: str) -> bool:
    """Return True when the URL clearly targets the local Ollama default endpoint."""
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return False

    parsed = urlparse(normalized if "://" in normalized else f"http://{normalized}")
    hostname = (parsed.hostname or "").strip().lower()
    port = parsed.port
    return hostname in {"localhost", "127.0.0.1", "::1"} and port in {None, 11434}


def get_default_dialogue_llm_base_url() -> str:
    """Read the configured dialogue base URL from the current environment."""
    return _get_first_env(
        "DIALOGUE_LLM_BASE_URL",
        "LLM_BASE_URL",
    ).rstrip("/")


def get_default_dialogue_llm_api_key() -> str:
    """Read the configured dialogue API key from the current environment."""
    return _get_first_env(
        "DIALOGUE_LLM_API_KEY",
        "LLM_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
    )


def get_default_dialogue_llm_provider(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Resolve the effective dialogue provider from the current environment.

    When no provider is explicitly declared, a configured remote base URL plus an
    API key implies an OpenAI-compatible provider. This keeps NVIDIA/OpenAI-style
    launches working even if the shell only exports `LLM_BASE_URL`,
    `LLM_API_KEY`, and `LLM_MODEL`.
    """
    explicit_provider = _get_first_env(
        "DIALOGUE_LLM_PROVIDER",
        "LLM_PROVIDER",
    ).lower()
    if explicit_provider:
        return explicit_provider

    resolved_base_url = (base_url or get_default_dialogue_llm_base_url()).strip().rstrip("/")
    resolved_api_key = (api_key or get_default_dialogue_llm_api_key()).strip()
    if resolved_base_url and resolved_api_key and not _is_local_ollama_base_url(resolved_base_url):
        return "openai_compatible"

    return "ollama"


def get_default_dialogue_llm_timeout_seconds() -> float:
    """Read the configured dialogue timeout from the current environment."""
    return float(
        _get_first_env("DIALOGUE_LLM_TIMEOUT_SECONDS", "LLM_TIMEOUT_SECONDS", default="60"),
    )


def get_default_ollama_base_url() -> str:
    """Read the configured local Ollama base URL from the current environment."""
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")


DEFAULT_DIALOGUE_LLM_PROVIDER = get_default_dialogue_llm_provider()
DEFAULT_DIALOGUE_LLM_BASE_URL = get_default_dialogue_llm_base_url()
DEFAULT_DIALOGUE_LLM_API_KEY = get_default_dialogue_llm_api_key()
DEFAULT_DIALOGUE_LLM_TIMEOUT_SECONDS = get_default_dialogue_llm_timeout_seconds()
DEFAULT_OLLAMA_BASE_URL = get_default_ollama_base_url()

OPENAI_COMPATIBLE_PROVIDERS: set[str] = {
    "openai_compatible",
    "openai",
    "groq",
    "vertexai",
    "gemini",
    "google",
}


class SupportsHTTPResponse(Protocol):
    """Protocol for the tiny subset of HTTP response behavior used here."""

    status_code: int
    text: str

    def json(self) -> Any:
        """Return the decoded JSON body."""


class SupportsHTTPClient(Protocol):
    """Protocol for the tiny subset of HTTP client behavior used here."""

    def post(
        self,
        url: str,
        *,
        json: Any,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> SupportsHTTPResponse:
        """Send a JSON POST request."""


class DialogueLLMClient:
    """Small provider-aware chat client used by the dialogue pipeline."""

    def __init__(
        self,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        http_client: SupportsHTTPClient | None = None,
    ) -> None:
        """Store provider settings and an optional injected HTTP client."""
        resolved_base_url = (base_url or get_default_dialogue_llm_base_url()).strip().rstrip("/")
        resolved_api_key = (api_key or get_default_dialogue_llm_api_key()).strip()
        resolved_provider = (provider or "").strip().lower() or get_default_dialogue_llm_provider(
            base_url=resolved_base_url,
            api_key=resolved_api_key,
        )
        self.provider = resolved_provider
        self.base_url = resolved_base_url
        self.api_key = resolved_api_key
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else get_default_dialogue_llm_timeout_seconds()
        )
        self._http_client = http_client

    def chat(self, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Send one chat-completions style request and normalize the response shape."""
        if self.provider == "ollama":
            return self._chat_ollama(model=model, messages=messages)

        if self.provider in OPENAI_COMPATIBLE_PROVIDERS:
            return self._chat_openai_compatible(model=model, messages=messages)

        raise ValueError(
            "Unsupported dialogue LLM provider. Use `ollama`, `openai_compatible`, `openai`, `groq`, `vertexai`, `gemini`, or `google`."
        )

    def _chat_ollama(self, model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Call the local Ollama `/api/chat` endpoint and return its JSON body."""
        response = self._get_http_client().post(
            f"{self._resolve_base_url()}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
            },
            timeout=self.timeout_seconds,
        )
        return self._read_json_response(response)

    def _chat_openai_compatible(
        self,
        model: str,
        messages: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Call an OpenAI-compatible `/chat/completions` endpoint."""
        if not self.api_key:
            raise ValueError("`DIALOGUE_LLM_API_KEY` is required for remote API-based LLM calls.")

        response = self._get_http_client().post(
            f"{self._resolve_base_url()}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "temperature": 0,
            },
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout_seconds,
        )
        payload = self._read_json_response(response)

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("The remote dialogue LLM returned no chat choices.")

        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            raise RuntimeError("The remote dialogue LLM returned an invalid choice payload.")

        message = first_choice.get("message")
        if not isinstance(message, Mapping):
            raise RuntimeError("The remote dialogue LLM returned no message payload.")

        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("The remote dialogue LLM returned no textual message content.")

        return {"message": {"content": content}}

    def _resolve_base_url(self) -> str:
        """Resolve the provider base URL, including sensible named shortcuts."""
        if self.base_url:
            return self.base_url

        if self.provider == "ollama":
            return get_default_ollama_base_url()
        if self.provider == "openai":
            return "https://api.openai.com/v1"
        if self.provider == "groq":
            return "https://api.groq.com/openai/v1"
        if self.provider in {"vertexai", "gemini", "google"}:
            return GEMINI_OPENAI_BASE_URL

        raise ValueError("`DIALOGUE_LLM_BASE_URL` is required for `openai_compatible` provider mode.")

    def _get_http_client(self) -> SupportsHTTPClient:
        """Resolve the HTTP client lazily so tests can inject a fake one."""
        if self._http_client is not None:
            return self._http_client

        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise RuntimeError("The `httpx` package is required for Dialogue LLM HTTP calls.") from exc

        self._http_client = httpx
        return self._http_client

    def _read_json_response(self, response: SupportsHTTPResponse) -> dict[str, Any]:
        """Validate an HTTP response and return its JSON object."""
        if response.status_code >= 400:
            raise RuntimeError(
                f"Dialogue LLM call failed with status {response.status_code}: {response.text}"
            )

        try:
            payload = response.json()
        except Exception as exc:
            raise RuntimeError("The dialogue LLM provider returned a non-JSON response.") from exc

        if not isinstance(payload, dict):
            raise RuntimeError("The dialogue LLM provider returned an unexpected JSON payload.")
        return payload


def build_default_llm_client() -> DialogueLLMClient:
    """Create the default provider-aware chat client from environment variables."""
    return DialogueLLMClient()
