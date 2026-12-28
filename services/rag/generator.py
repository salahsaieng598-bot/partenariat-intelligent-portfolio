"""Document generation with prompt templates and configurable LLM providers."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date
from dataclasses import dataclass
from typing import Any, Callable, Final, Mapping, Protocol, Sequence
from urllib.parse import urlparse

from services.rag.prompts import contrat_dist
from services.rag.prompts import contrat_franchise
from services.rag.prompts import contrat_jv
from services.rag.prompts import contrat_st
from services.rag.prompts import ebf
from services.rag.prompts import grille_evaluation
from services.rag.prompts import loi
from services.rag.prompts import nda
from services.rag.prompts import rapport_matching
from services.rag.prompts import rfp

logger = logging.getLogger(__name__)

# We keep the generator focused on the local setup you are actually using:
# Ollama + a configurable local model name (for now, typically `mistral`).
DEFAULT_LLM_PROVIDER: Final[str] = "ollama"
DEFAULT_LLM_MODEL: Final[str] = "mistral"
DEFAULT_OLLAMA_BASE_URL: Final[str] = "http://localhost:11434"
DEFAULT_OPENAI_BASE_URL: Final[str] = "https://api.openai.com/v1"
DEFAULT_GROQ_BASE_URL: Final[str] = "https://api.groq.com/openai/v1"
DEFAULT_NVIDIA_BASE_URL: Final[str] = "https://integrate.api.nvidia.com/v1"
DEFAULT_TEMPERATURE: Final[float] = 0.1
DEFAULT_OLLAMA_KEEP_ALIVE: Final[str] = "30m"
DEFAULT_OLLAMA_TIMEOUT_SECONDS: Final[float] = 360.0
DEFAULT_OLLAMA_NUM_PREDICT: Final[int] = 900
DEFAULT_OPENAI_COMPATIBLE_MAX_TOKENS: Final[int] = 900
DEFAULT_VERTEX_LOCATION: Final[str] = "global"
OPENAI_COMPATIBLE_PROVIDERS: Final[set[str]] = {
    "openai_compatible",
    "openai",
    "groq",
    "nvidia",
}


def _is_local_ollama_base_url(base_url: str) -> bool:
    """Return True when a configured base URL still points to local Ollama."""
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return False

    parsed = urlparse(normalized if "://" in normalized else f"http://{normalized}")
    hostname = (parsed.hostname or "").strip().lower()
    port = parsed.port
    return hostname in {"localhost", "127.0.0.1", "::1"} and port in {None, 11434}


def _resolve_default_llm_provider(*, explicit_provider: str, base_url: str, api_key: str) -> str:
    """Infer the RAG provider from environment when only remote API settings are exported.

    This mirrors the Dialogue service behavior so a shell exporting only
    `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` can transparently switch the
    DocGen service away from local Ollama.
    """
    if explicit_provider:
        return explicit_provider
    if base_url and api_key and not _is_local_ollama_base_url(base_url):
        return "openai_compatible"
    return DEFAULT_LLM_PROVIDER

PromptBuilder = Callable[[Mapping[str, Any], Sequence[Mapping[str, Any] | str]], str]

# Each normalized document type points to one prompt builder function.
# The generator does not know the legal wording itself: it delegates that
# responsibility to the prompt modules created in the previous step.
PROMPT_BUILDERS: Final[dict[str, PromptBuilder]] = {
    "ebf": ebf.build_prompt,
    "rfp": rfp.build_prompt,
    "nda": nda.build_prompt,
    "loi": loi.build_prompt,
    "contrat_st": contrat_st.build_prompt,
    "contrat_dist": contrat_dist.build_prompt,
    "contrat_jv": contrat_jv.build_prompt,
    "contrat_franchise": contrat_franchise.build_prompt,
    "rapport_matching": rapport_matching.build_prompt,
    "grille_evaluation": grille_evaluation.build_prompt,
}

# These aliases make the generator easier to use later in the API layer.
# Example: "jv", "joint_venture", and "contrat_jv" will all resolve to the
# same internal prompt family.
DOC_TYPE_ALIASES: Final[dict[str, str]] = {
    "expression_besoin": "ebf",
    "ebf": "ebf",
    "rfp": "rfp",
    "appel_candidatures": "rfp",
    "nda": "nda",
    "accord_confidentialite": "nda",
    "loi": "loi",
    "lettre_intention": "loi",
    "contrat_st": "contrat_st",
    "st": "contrat_st",
    "sous_traitance": "contrat_st",
    "contrat_dist": "contrat_dist",
    "dist": "contrat_dist",
    "distribution": "contrat_dist",
    "contrat_jv": "contrat_jv",
    "jv": "contrat_jv",
    "joint_venture": "contrat_jv",
    "contrat_franchise": "contrat_franchise",
    "franchise": "contrat_franchise",
    "rapport_matching": "rapport_matching",
    "matching": "rapport_matching",
    "grille_evaluation": "grille_evaluation",
    "evaluation": "grille_evaluation",
}


@dataclass(slots=True)
class GenerationResult:
    """Structured output returned by the generator before validation."""

    doc_type: str
    document: str
    prompt: str
    metadata: dict[str, Any]


class SupportsHTTPResponse(Protocol):
    """Protocol for the small subset of HTTP response behavior used here."""

    status_code: int
    text: str

    def json(self) -> Any:
        """Return the decoded JSON body."""


class SupportsHTTPClient(Protocol):
    """Protocol for the small subset of HTTP client behavior used here."""

    def post(
        self,
        url: str,
        *,
        json: Any,
        headers: Mapping[str, str] | None = None,
        timeout: float,
    ) -> SupportsHTTPResponse:
        """Send one JSON POST request."""


class VertexAIExpressAdapter:
    """Small adapter that exposes an Ollama-like `invoke` method for Vertex AI."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        project: str | None,
        location: str,
    ) -> None:
        """Create a Vertex AI client in API key express mode or ADC mode."""
        try:
            from google import genai
        except ImportError as exc:
            logger.exception("google-genai is required for Vertex AI generation")
            raise ImportError(
                "google-genai is required for Vertex AI generation. "
                "Install it with: pip install google-genai"
            ) from exc

        self.model = model
        self._genai = genai

        if api_key:
            self._client = genai.Client(vertexai=True, api_key=api_key)
            self._auth_mode = "api_key"
            return

        if not project:
            raise ValueError(
                "Vertex AI generation requires either GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT "
                "with Application Default Credentials."
            )

        self._client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
        )
        self._auth_mode = "adc"

    @property
    def auth_mode(self) -> str:
        """Expose the auth mode for logging/debugging."""
        return self._auth_mode

    def invoke(self, prompt: str) -> str:
        """Generate plain text content from the prompt."""
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
        )
        return getattr(response, "text", "") or str(response)


class OpenAICompatibleAdapter:
    """Small adapter exposing an Ollama-like `invoke` method over chat completions."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        timeout_seconds: float,
        temperature: float,
        max_tokens: int,
        http_client: SupportsHTTPClient | None = None,
    ) -> None:
        """Store OpenAI-compatible transport settings."""
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http_client = http_client

    def invoke(self, prompt: str) -> str:
        """Generate plain text content from a prompt using chat completions."""
        response = self._get_http_client().post(
            f"{self.base_url}/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout_seconds,
        )

        if response.status_code >= 400:
            raise RuntimeError(
                f"OpenAI-compatible generation failed with status {response.status_code}: {response.text}"
            )

        try:
            payload = response.json()
        except Exception as exc:
            raise RuntimeError("The OpenAI-compatible provider returned a non-JSON response.") from exc

        if not isinstance(payload, Mapping):
            raise RuntimeError("The OpenAI-compatible provider returned an unexpected JSON payload.")

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("The OpenAI-compatible provider returned no completion choices.")

        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            raise RuntimeError("The OpenAI-compatible provider returned an invalid choice payload.")

        message = first_choice.get("message")
        if not isinstance(message, Mapping):
            raise RuntimeError("The OpenAI-compatible provider returned no message payload.")

        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("The OpenAI-compatible provider returned no textual message content.")
        return content.strip()

    def _get_http_client(self) -> SupportsHTTPClient:
        """Resolve the HTTP client lazily so tests can inject a fake one."""
        if self._http_client is not None:
            return self._http_client

        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The `httpx` package is required for OpenAI-compatible RAG generation."
            ) from exc

        self._http_client = httpx
        return self._http_client


class RAGGenerator:
    """Build prompts from retrieved clauses and call the configured LLM."""

    def __init__(
        self,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        ollama_base_url: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        """Read LLM configuration from constructor arguments or environment."""
        # If a .env file exists and python-dotenv is installed, load it first.
        # This lets you configure the generator without hardcoding values.
        self._load_dotenv_if_available()

        explicit_provider = (llm_provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
        self.llm_model = (llm_model or os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
        self.ollama_base_url = (
            ollama_base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        ).strip()
        self.base_url = (os.getenv("LLM_BASE_URL") or "").strip().rstrip("/")
        self.api_key = (os.getenv("LLM_API_KEY") or "").strip()
        self.llm_provider = _resolve_default_llm_provider(
            explicit_provider=explicit_provider,
            base_url=self.base_url,
            api_key=self.api_key,
        )
        self.temperature = temperature
        self.keep_alive = (os.getenv("OLLAMA_KEEP_ALIVE") or DEFAULT_OLLAMA_KEEP_ALIVE).strip()
        self.timeout_seconds = float(os.getenv("OLLAMA_TIMEOUT_SECONDS") or DEFAULT_OLLAMA_TIMEOUT_SECONDS)
        self.num_predict = int(os.getenv("OLLAMA_NUM_PREDICT") or DEFAULT_OLLAMA_NUM_PREDICT)
        self.max_tokens = int(
            os.getenv("LLM_MAX_TOKENS")
            or os.getenv("OPENAI_COMPATIBLE_MAX_TOKENS")
            or self.num_predict
            or DEFAULT_OPENAI_COMPATIBLE_MAX_TOKENS
        )
        self.google_api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
        self.google_cloud_project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip()
        self.google_cloud_location = (
            os.getenv("GOOGLE_CLOUD_LOCATION") or DEFAULT_VERTEX_LOCATION
        ).strip()

        # The actual LangChain LLM object is created only when the first generation
        # request happens. This keeps object creation lightweight during import.
        self._llm: Any | None = None

    def generate_document(
        self,
        doc_type: str,
        context: Mapping[str, Any],
        retrieved_clauses: Sequence[Mapping[str, Any] | str],
    ) -> GenerationResult:
        """Generate one business document from context plus retrieved clauses."""
        normalized_doc_type = self._normalize_doc_type(doc_type)
        enriched_context = self._enrich_context(context)

        # The generation flow stays simple:
        # 1. choose the right prompt builder,
        # 2. create the final prompt text,
        # 3. send it to the configured LLM,
        # 4. return both the document and useful metadata.
        prompt = self.build_prompt(
            doc_type=normalized_doc_type,
            context=enriched_context,
            retrieved_clauses=retrieved_clauses,
        )
        document = self._invoke_llm(prompt)

        # We return metadata now because later layers (validator, API, tracing)
        # will need to know which model and prompt family produced the text.
        metadata = {
            "doc_type": normalized_doc_type,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "clause_count": len(retrieved_clauses),
        }

        return GenerationResult(
            doc_type=normalized_doc_type,
            document=document,
            prompt=prompt,
            metadata=metadata,
        )

    def build_prompt(
        self,
        doc_type: str,
        context: Mapping[str, Any],
        retrieved_clauses: Sequence[Mapping[str, Any] | str],
    ) -> str:
        """Build the prompt text for the requested document type."""
        # Step 1: normalize the user-facing name into the internal prompt key.
        normalized_doc_type = self._normalize_doc_type(doc_type)
        enriched_context = self._enrich_context(context)

        # Step 2: find the exact prompt builder for that document family.
        prompt_builder = PROMPT_BUILDERS.get(normalized_doc_type)
        if prompt_builder is None:
            raise ValueError(f"Unsupported document type: {doc_type}")

        # Step 3: hand over the business context and retrieved clauses to the
        # prompt module so it can assemble the final LLM instruction.
        return prompt_builder(enriched_context, retrieved_clauses)

    def _invoke_llm(self, prompt: str) -> str:
        """Call the configured LangChain LLM and normalize the response shape."""
        llm = self._get_llm()
        logger.info(
            "Invoking model %s with prompt length %s characters",
            self.llm_model,
            len(prompt),
        )
        started_at = time.perf_counter()
        response = llm.invoke(prompt)
        elapsed = time.perf_counter() - started_at
        logger.info("LLM invocation completed in %.2f seconds with model %s", elapsed, self.llm_model)

        # LangChain LLMs are not all identical:
        # - some return a plain string
        # - some return an AIMessage-like object with a `content` field
        if isinstance(response, str):
            return response.strip()

        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content.strip()

        return str(response).strip()

    def _get_llm(self) -> Any:
        """Create the configured LangChain model lazily."""
        if self._llm is not None:
            return self._llm

        provider = self.llm_provider.lower()
        if provider == "ollama":
            self._llm = self._build_ollama_llm()
            return self._llm
        if provider in OPENAI_COMPATIBLE_PROVIDERS:
            self._llm = self._build_openai_compatible_llm()
            return self._llm
        if provider in {"vertexai", "vertex"}:
            self._llm = self._build_vertexai_llm()
            return self._llm

        raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")

    def _build_ollama_llm(self) -> Any:
        """Create the Ollama LangChain client for the configured local model."""
        try:
            from langchain_ollama import OllamaLLM
        except ImportError as exc:
            logger.exception("langchain_ollama is required for Ollama generation")
            raise ImportError(
                "langchain_ollama is required for Ollama generation. "
                "Install it with: pip install langchain-ollama"
            ) from exc

        logger.info(
            "Initializing Ollama LLM with model %s (keep_alive=%s, timeout=%.0fs, num_predict=%s)",
            self.llm_model,
            self.keep_alive,
            self.timeout_seconds,
            self.num_predict,
        )
        return OllamaLLM(
            model=self.llm_model,
            base_url=self.ollama_base_url,
            temperature=self.temperature,
            num_predict=self.num_predict,
            keep_alive=self.keep_alive,
            sync_client_kwargs={"timeout": self.timeout_seconds},
        )

    def _build_openai_compatible_llm(self) -> OpenAICompatibleAdapter:
        """Create the adapter for OpenAI-compatible chat-completions APIs."""
        if not self.api_key:
            raise ValueError("`LLM_API_KEY` is required for `openai_compatible` RAG generation.")

        provider = self.llm_provider.lower()
        base_url = self.base_url
        if not base_url:
            if provider == "openai":
                base_url = DEFAULT_OPENAI_BASE_URL
            elif provider == "groq":
                base_url = DEFAULT_GROQ_BASE_URL
            elif provider == "nvidia":
                base_url = DEFAULT_NVIDIA_BASE_URL
            else:
                raise ValueError("`LLM_BASE_URL` is required for `openai_compatible` RAG generation.")

        logger.info(
            "Initializing OpenAI-compatible model %s via %s (timeout=%.0fs, max_tokens=%s)",
            self.llm_model,
            base_url,
            self.timeout_seconds,
            self.max_tokens,
        )
        return OpenAICompatibleAdapter(
            model=self.llm_model,
            base_url=base_url,
            api_key=self.api_key,
            timeout_seconds=self.timeout_seconds,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def _build_vertexai_llm(self) -> VertexAIExpressAdapter:
        """Create the Vertex AI adapter for Gemini models."""
        logger.info(
            "Initializing Vertex AI model %s (auth=%s, location=%s)",
            self.llm_model,
            "api_key" if self.google_api_key else "adc",
            self.google_cloud_location,
        )
        adapter = VertexAIExpressAdapter(
            model=self.llm_model,
            api_key=self.google_api_key or None,
            project=self.google_cloud_project or None,
            location=self.google_cloud_location,
        )
        logger.info("Vertex AI client ready for model %s using %s auth", self.llm_model, adapter.auth_mode)
        return adapter

    def warm_up(self) -> None:
        """Warm the Ollama model once so the first visible request is faster."""
        llm = self._get_llm()
        try:
            started_at = time.perf_counter()
            llm.invoke("Reponds uniquement par OK.")
            elapsed = time.perf_counter() - started_at
            logger.info("LLM warm-up completed in %.2f seconds with model %s", elapsed, self.llm_model)
        except Exception:
            logger.exception("LLM warm-up failed for model %s", self.llm_model)

    def _normalize_doc_type(self, doc_type: str) -> str:
        """Normalize input doc types so the generator accepts friendly aliases."""
        # We lowercase and normalize separators first so input like
        # "Joint-Venture", "joint venture", or "JV" can map consistently.
        normalized = re.sub(r"[^a-z0-9]+", "_", doc_type.strip().lower()).strip("_")
        resolved = DOC_TYPE_ALIASES.get(normalized)
        if resolved is None:
            raise ValueError(f"Unsupported document type: {doc_type}")
        return resolved

    def _enrich_context(self, context: Mapping[str, Any]) -> dict[str, Any]:
        """Add stable traceability fields before building the final prompt.

        The prompt rules require `date_generation` and `model_version` to appear
        in the generated footer. Adding them here keeps every prompt template
        consistent without repeating the same logic in each prompt file.
        """
        enriched_context = dict(context)

        # If the caller already provided a generation date, we preserve it.
        # Otherwise we inject today's ISO date for traceability.
        enriched_context.setdefault("date_generation", date.today().isoformat())

        # The model version is derived from the currently configured local model.
        # This helps the LLM include the correct runtime information in its footer.
        enriched_context.setdefault("model_version", self.llm_model)

        return enriched_context

    def _load_dotenv_if_available(self) -> None:
        """Load .env values if python-dotenv is installed in the environment."""
        try:
            from dotenv import load_dotenv
        except ImportError:
            # The generator still works without python-dotenv; environment variables
            # can come directly from the shell or the OS instead.
            return

        load_dotenv()
