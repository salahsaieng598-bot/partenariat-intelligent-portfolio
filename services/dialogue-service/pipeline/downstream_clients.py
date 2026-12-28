"""Small local clients for downstream Dialogue pipeline handoffs.

This module keeps the Dialogue service aligned with the existing microservice
contracts without pulling orchestration logic out of LangGraph.

The clients are intentionally simple:
- synchronous
- local-network friendly
- easy to replace in tests
- focused on the exact HTTP contracts already exposed by the other services

The default runtime path uses local HTTP endpoints configured through
environment variables. Tests can inject a FastAPI `TestClient` transport to
exercise the real route paths without running separate background servers.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

logger = logging.getLogger(__name__)

DEFAULT_NER_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_MATCHING_BASE_URL = "http://127.0.0.1:8002"
DEFAULT_DOCGEN_BASE_URL = "http://127.0.0.1:8003"
DEFAULT_SCORING_BASE_URL = "http://127.0.0.1:8004"
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_DOCGEN_TIMEOUT_SECONDS = 300.0
DEFAULT_BASS_TIMEOUT_SECONDS = 5.0
DEFAULT_DOCGEN_TOP_K = 1
DEFAULT_DOCGEN_VALIDATE = False

NER_ENDPOINT_PATH = "/api/nlp/ner"
MATCHING_ENDPOINT_PATH = "/api/matching"
DOCGEN_ENDPOINT_PATH = "/api/docgen/generate"
BASS_SHADOW_ENDPOINT_PATH = "/api/scoring/bass/shadow"


class SupportsJSONResponse(Protocol):
    """Protocol for HTTP-like responses used by the small downstream clients."""

    status_code: int
    text: str

    def json(self) -> Any:
        """Return the decoded JSON body for the current response."""


class SupportsPost(Protocol):
    """Protocol for sync transports exposing a minimal `post` method."""

    def post(self, url: str, *, json: Any) -> SupportsJSONResponse:
        """Send a JSON request and return a response-like object."""


@dataclass(slots=True)
class DialogueDownstreamSettings:
    """Resolve the local downstream endpoint settings for the Dialogue service."""

    ner_base_url: str = DEFAULT_NER_BASE_URL
    matching_base_url: str = DEFAULT_MATCHING_BASE_URL
    docgen_base_url: str = DEFAULT_DOCGEN_BASE_URL
    scoring_base_url: str = DEFAULT_SCORING_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    docgen_timeout_seconds: float = DEFAULT_DOCGEN_TIMEOUT_SECONDS
    bass_timeout_seconds: float = DEFAULT_BASS_TIMEOUT_SECONDS
    bass_shadow_enabled: bool = True
    docgen_top_k: int = DEFAULT_DOCGEN_TOP_K
    docgen_validate: bool = DEFAULT_DOCGEN_VALIDATE

    @classmethod
    def from_environment(cls) -> "DialogueDownstreamSettings":
        """Build settings from environment variables with local defaults."""
        timeout_value = os.getenv("DIALOGUE_DOWNSTREAM_TIMEOUT_SECONDS", "").strip()
        docgen_timeout_value = os.getenv("DIALOGUE_DOCGEN_TIMEOUT_SECONDS", "").strip()
        bass_timeout_value = os.getenv("DIALOGUE_BASS_TIMEOUT_SECONDS", "").strip()
        bass_enabled_value = os.getenv("DIALOGUE_BASS_SHADOW_ENABLED", "").strip().lower()
        docgen_top_k_value = os.getenv("DIALOGUE_DOCGEN_TOP_K", "").strip()
        docgen_validate_value = os.getenv("DIALOGUE_DOCGEN_VALIDATE", "").strip().lower()
        timeout_seconds = DEFAULT_TIMEOUT_SECONDS
        docgen_timeout_seconds = DEFAULT_DOCGEN_TIMEOUT_SECONDS
        bass_timeout_seconds = DEFAULT_BASS_TIMEOUT_SECONDS
        bass_shadow_enabled = True
        docgen_top_k = DEFAULT_DOCGEN_TOP_K
        docgen_validate = DEFAULT_DOCGEN_VALIDATE
        if timeout_value:
            timeout_seconds = float(timeout_value)
        if docgen_timeout_value:
            docgen_timeout_seconds = float(docgen_timeout_value)
        if bass_timeout_value:
            bass_timeout_seconds = float(bass_timeout_value)
        if bass_enabled_value:
            bass_shadow_enabled = bass_enabled_value in {"1", "true", "yes", "on"}
        if docgen_top_k_value:
            docgen_top_k = int(docgen_top_k_value)
        if docgen_validate_value:
            docgen_validate = docgen_validate_value in {"1", "true", "yes", "on"}

        return cls(
            ner_base_url=os.getenv("DIALOGUE_NER_BASE_URL", DEFAULT_NER_BASE_URL).strip()
            or DEFAULT_NER_BASE_URL,
            matching_base_url=os.getenv(
                "DIALOGUE_MATCHING_BASE_URL",
                DEFAULT_MATCHING_BASE_URL,
            ).strip()
            or DEFAULT_MATCHING_BASE_URL,
            docgen_base_url=os.getenv("DIALOGUE_DOCGEN_BASE_URL", DEFAULT_DOCGEN_BASE_URL).strip()
            or DEFAULT_DOCGEN_BASE_URL,
            scoring_base_url=os.getenv(
                "DIALOGUE_SCORING_BASE_URL",
                DEFAULT_SCORING_BASE_URL,
            ).strip()
            or DEFAULT_SCORING_BASE_URL,
            timeout_seconds=timeout_seconds,
            docgen_timeout_seconds=docgen_timeout_seconds,
            bass_timeout_seconds=bass_timeout_seconds,
            bass_shadow_enabled=bass_shadow_enabled,
            docgen_top_k=docgen_top_k,
            docgen_validate=docgen_validate,
        )


class JSONEndpointCaller:
    """Post JSON payloads to one endpoint using either HTTP or an injected transport."""

    def __init__(
        self,
        endpoint_path: str,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: SupportsPost | None = None,
    ) -> None:
        """Store the endpoint configuration and optional test transport."""
        self.endpoint_path = endpoint_path
        self.base_url = (base_url or "").rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def post_json(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Send one JSON payload and return the decoded response body."""
        response = self._send_request(payload)
        return _parse_json_response(response)

    def _send_request(self, payload: Mapping[str, Any]) -> SupportsJSONResponse:
        """Dispatch one request through the configured runtime transport."""
        if self.transport is not None:
            return self.transport.post(self.endpoint_path, json=dict(payload))

        try:
            import httpx  # type: ignore
        except ImportError as exc:  # pragma: no cover - dependency error path
            raise RuntimeError(
                "The `httpx` package is required for Dialogue downstream HTTP calls."
            ) from exc

        url = f"{self.base_url}{self.endpoint_path}"
        try:
            return httpx.post(url, json=dict(payload), timeout=self.timeout_seconds)
        except Exception as exc:
            raise RuntimeError(
                f"Local request failed for Dialogue downstream endpoint '{url}'."
            ) from exc


class NERServiceClient:
    """Call the local NER endpoint using the canonical request contract."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: SupportsPost | None = None,
    ) -> None:
        """Create the NER client with either HTTP settings or a test transport."""
        self._caller = JSONEndpointCaller(
            endpoint_path=NER_ENDPOINT_PATH,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
        """Extract canonical NER entities from one assembled offer description."""
        payload = {
            "offre_id": offre_id,
            "texte": description,
            "source_type": "offre",
        }
        return self._caller.post_json(payload)


class MatchingServiceClient:
    """Call the local Matching endpoint using the agreed NER-shaped payload."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: SupportsPost | None = None,
    ) -> None:
        """Create the Matching client with either HTTP settings or a test transport."""
        self._caller = JSONEndpointCaller(
            endpoint_path=MATCHING_ENDPOINT_PATH,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run Matching for one canonical NER payload."""
        return self._caller.post_json(payload)


class DocgenServiceClient:
    """Call the local DocGen generation endpoint for NDA-ready contexts."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: SupportsPost | None = None,
        top_k: int = 5,
        validate: bool = True,
    ) -> None:
        """Create the DocGen client with lightweight request defaults."""
        self._caller = JSONEndpointCaller(
            endpoint_path=DOCGEN_ENDPOINT_PATH,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )
        self.top_k = top_k
        self.validate = validate

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Generate one downstream document from the prepared dialogue context."""
        doc_type = str(payload.get("doc_type", "")).strip()
        if not doc_type:
            raise ValueError("DocGen payload must include a non-empty `doc_type`.")

        context = dict(payload.get("context") or _strip_doc_type(payload))
        request_payload = {
            "doc_type": doc_type,
            "context": context,
            "top_k": self.top_k,
            "validate": self.validate,
        }
        return self._caller.post_json(request_payload)


class BassServiceClient:
    """Call the isolated BASS shadow endpoint without changing Matching output order."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: SupportsPost | None = None,
    ) -> None:
        """Create the scoring client with either HTTP or an injected transport."""
        self._caller = JSONEndpointCaller(
            endpoint_path=BASS_SHADOW_ENDPOINT_PATH,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            transport=transport,
        )

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Request one shadow score using the canonical scoring-service body."""
        return self._caller.post_json(payload)


def build_default_downstream_clients() -> tuple[NERServiceClient, MatchingServiceClient, DocgenServiceClient]:
    """Create the default local runtime clients used by `DialogueService`."""
    settings = DialogueDownstreamSettings.from_environment()
    logger.debug(
        (
            "Dialogue downstream settings resolved: ner=%s matching=%s docgen=%s "
            "timeout=%s docgen_timeout=%s docgen_top_k=%s docgen_validate=%s"
        ),
        settings.ner_base_url,
        settings.matching_base_url,
        settings.docgen_base_url,
        settings.timeout_seconds,
        settings.docgen_timeout_seconds,
        settings.docgen_top_k,
        settings.docgen_validate,
    )
    return (
        NERServiceClient(
            base_url=settings.ner_base_url,
            timeout_seconds=settings.timeout_seconds,
        ),
        MatchingServiceClient(
            base_url=settings.matching_base_url,
            timeout_seconds=settings.timeout_seconds,
        ),
        DocgenServiceClient(
            base_url=settings.docgen_base_url,
            timeout_seconds=settings.docgen_timeout_seconds,
            top_k=settings.docgen_top_k,
            validate=settings.docgen_validate,
        ),
    )


def build_default_bass_client() -> BassServiceClient:
    """Create the optional local BASS shadow client used after Matching."""
    settings = DialogueDownstreamSettings.from_environment()
    if not settings.bass_shadow_enabled:
        raise RuntimeError("BASS shadow integration is disabled by configuration.")
    return BassServiceClient(
        base_url=settings.scoring_base_url,
        timeout_seconds=settings.bass_timeout_seconds,
    )


def _parse_json_response(response: SupportsJSONResponse) -> dict[str, Any]:
    """Validate one response object and return a JSON dictionary."""
    if response.status_code >= 400:
        raise RuntimeError(_build_http_error_message(response))

    try:
        payload = response.json()
    except Exception as exc:
        raise RuntimeError("Downstream service returned a non-JSON response.") from exc

    if not isinstance(payload, dict):
        raise RuntimeError(
            "Downstream service returned an unexpected JSON payload shape."
        )
    return payload


def _build_http_error_message(response: SupportsJSONResponse) -> str:
    """Extract a readable error message from one non-successful response."""
    try:
        payload = response.json()
    except Exception:
        payload = None

    if isinstance(payload, Mapping):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, Mapping):
            message = detail.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        message = payload.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()

    return (
        f"Downstream service call failed with status {response.status_code}: "
        f"{_truncate_text(response.text)}"
    )


def _strip_doc_type(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Copy one context payload while removing the top-level `doc_type` key."""
    return {
        str(key): value
        for key, value in dict(payload).items()
        if str(key) != "doc_type"
    }


def _truncate_text(value: str, max_chars: int = 240) -> str:
    """Return a short one-line version of an error payload."""
    compact = " ".join(value.strip().split())
    if len(compact) <= max_chars:
        return compact
    return f"{compact[: max_chars - 3]}..."
