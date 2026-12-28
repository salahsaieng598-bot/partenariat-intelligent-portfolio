"""Unit tests for the RAG generator."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from typing import Any

# Allow direct execution with `python tests/.../test_generator.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.rag.generator import DEFAULT_NVIDIA_BASE_URL
from services.rag.generator import OpenAICompatibleAdapter
from services.rag.generator import RAGGenerator


class FakeLLM:
    """Very small LLM stub used to avoid real Ollama calls in unit tests."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.last_prompt: str | None = None

    def invoke(self, prompt: str) -> str:
        """Store the prompt and return a deterministic fake response."""
        self.last_prompt = prompt
        return self.response


class FakeHTTPResponse:
    """Tiny fake HTTP response used for OpenAI-compatible adapter tests."""

    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        """Store one JSON payload and HTTP status."""
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        """Return the stored JSON payload."""
        return dict(self._payload)


class FakeHTTPClient:
    """Tiny fake HTTP client that records one chat-completions request."""

    def __init__(self, payload: dict[str, Any]) -> None:
        """Store the response payload and record outgoing calls."""
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    def post(
        self,
        url: str,
        *,
        json: Any,
        headers: dict[str, str] | None = None,
        timeout: float,
    ) -> FakeHTTPResponse:
        """Record one POST request and return the fixed response payload."""
        self.calls.append(
            {
                "url": url,
                "json": dict(json),
                "headers": dict(headers or {}),
                "timeout": timeout,
            }
        )
        return FakeHTTPResponse(self.payload)


class TestRAGGenerator(unittest.TestCase):
    """Validate prompt selection, alias handling, and generation flow."""

    def setUp(self) -> None:
        """Create one reusable generator instance for each test."""
        self.generator = RAGGenerator(
            llm_provider="ollama",
            llm_model="mistral",
            ollama_base_url="http://localhost:11434",
        )
        self.context = {
            "entreprise_a": "Alpha Industrie",
            "entreprise_b": "Beta Services",
            "date_generation": "2026-04-03",
        }
        self.retrieved_clauses = [
            {
                "text": "Clause de confidentialite stricte entre les parties.",
                "source": "nda_modele.pdf",
                "chunk_id": "nda_chunk_0001",
            }
        ]

    def test_build_prompt_selects_the_expected_template(self) -> None:
        """The prompt should include NDA-specific structure and legal rules."""
        prompt = self.generator.build_prompt(
            doc_type="nda",
            context=self.context,
            retrieved_clauses=self.retrieved_clauses,
        )

        # We only check key markers so the test stays stable and easy to read.
        self.assertIn("NDA - Accord de Confidentialite", prompt)
        self.assertIn("Identification parties", prompt)
        self.assertIn("Tribunal competent : Tribunal de Commerce.", prompt)
        self.assertIn("Clause de confidentialite stricte", prompt)

    def test_build_prompt_accepts_document_type_aliases(self) -> None:
        """Friendly aliases should resolve to the correct internal prompt family."""
        prompt = self.generator.build_prompt(
            doc_type="joint venture",
            context=self.context,
            retrieved_clauses=self.retrieved_clauses,
        )

        self.assertIn("Contrat de Joint Venture", prompt)
        self.assertIn("Structure juridique", prompt)

    def test_generate_document_returns_document_prompt_and_metadata(self) -> None:
        """Generation should return a structured payload using the fake LLM output."""
        fake_llm = FakeLLM("Document genere de test.")
        self.generator._llm = fake_llm

        result = self.generator.generate_document(
            doc_type="distribution",
            context=self.context,
            retrieved_clauses=self.retrieved_clauses,
        )

        self.assertEqual(result.doc_type, "contrat_dist")
        self.assertEqual(result.document, "Document genere de test.")
        self.assertEqual(result.metadata["llm_provider"], "ollama")
        self.assertEqual(result.metadata["llm_model"], "mistral")
        self.assertEqual(result.metadata["clause_count"], 1)
        self.assertIsNotNone(fake_llm.last_prompt)
        self.assertIn("Contrat de Distribution", result.prompt)

    def test_build_prompt_rejects_unsupported_document_types(self) -> None:
        """Unknown document types should fail fast with a clear error."""
        with self.assertRaisesRegex(ValueError, "Unsupported document type"):
            self.generator.build_prompt(
                doc_type="document_inconnu",
                context=self.context,
                retrieved_clauses=self.retrieved_clauses,
            )

    def test_openai_compatible_adapter_normalizes_chat_completion_content(self) -> None:
        """The OpenAI-compatible adapter should return the first textual choice content."""
        http_client = FakeHTTPClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Document genere via endpoint compatible.",
                        }
                    }
                ]
            }
        )
        adapter = OpenAICompatibleAdapter(
            model="meta/llama-3.1-8b-instruct",
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="demo-key",
            timeout_seconds=45.0,
            temperature=0.1,
            max_tokens=700,
            http_client=http_client,
        )

        content = adapter.invoke("Redige un court document de test.")

        self.assertEqual(content, "Document genere via endpoint compatible.")
        self.assertEqual(len(http_client.calls), 1)
        recorded_call = http_client.calls[0]
        self.assertEqual(
            recorded_call["url"],
            "https://integrate.api.nvidia.com/v1/chat/completions",
        )
        self.assertEqual(
            recorded_call["json"]["model"],
            "meta/llama-3.1-8b-instruct",
        )
        self.assertEqual(recorded_call["json"]["max_tokens"], 700)

    def test_nvidia_provider_uses_default_openai_compatible_base_url(self) -> None:
        """The `nvidia` provider shortcut should resolve to the NVIDIA chat-completions base URL."""
        original_api_key = os.environ.get("LLM_API_KEY")
        original_base_url = os.environ.get("LLM_BASE_URL")
        try:
            os.environ["LLM_API_KEY"] = "demo-key"
            os.environ.pop("LLM_BASE_URL", None)

            generator = RAGGenerator(
                llm_provider="nvidia",
                llm_model="meta/llama-3.1-8b-instruct",
            )

            adapter = generator._build_openai_compatible_llm()

            self.assertIsInstance(adapter, OpenAICompatibleAdapter)
            self.assertEqual(adapter.base_url, DEFAULT_NVIDIA_BASE_URL)
            self.assertEqual(adapter.max_tokens, generator.max_tokens)
        finally:
            if original_api_key is None:
                os.environ.pop("LLM_API_KEY", None)
            else:
                os.environ["LLM_API_KEY"] = original_api_key

            if original_base_url is None:
                os.environ.pop("LLM_BASE_URL", None)
            else:
                os.environ["LLM_BASE_URL"] = original_base_url

    def test_remote_base_url_and_api_key_infer_openai_compatible_provider(self) -> None:
        """Remote API settings alone should switch DocGen away from local Ollama."""
        original_provider = os.environ.get("LLM_PROVIDER")
        original_api_key = os.environ.get("LLM_API_KEY")
        original_base_url = os.environ.get("LLM_BASE_URL")
        try:
            os.environ.pop("LLM_PROVIDER", None)
            os.environ["LLM_API_KEY"] = "demo-key"
            os.environ["LLM_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

            generator = RAGGenerator(
                llm_model="meta/llama-3.1-8b-instruct",
            )

            self.assertEqual(generator.llm_provider, "openai_compatible")
            adapter = generator._build_openai_compatible_llm()
            self.assertIsInstance(adapter, OpenAICompatibleAdapter)
            self.assertEqual(adapter.base_url, "https://integrate.api.nvidia.com/v1")
        finally:
            if original_provider is None:
                os.environ.pop("LLM_PROVIDER", None)
            else:
                os.environ["LLM_PROVIDER"] = original_provider

            if original_api_key is None:
                os.environ.pop("LLM_API_KEY", None)
            else:
                os.environ["LLM_API_KEY"] = original_api_key

            if original_base_url is None:
                os.environ.pop("LLM_BASE_URL", None)
            else:
                os.environ["LLM_BASE_URL"] = original_base_url


if __name__ == "__main__":
    unittest.main()
