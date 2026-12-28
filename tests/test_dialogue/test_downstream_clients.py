"""Tests for the small downstream clients used by the Dialogue service."""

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
    / "downstream_clients.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_downstream_clients",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue downstream client module from {MODULE_PATH}")
dialogue_downstream_clients = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_downstream_clients
MODULE_SPEC.loader.exec_module(dialogue_downstream_clients)

DocgenServiceClient = dialogue_downstream_clients.DocgenServiceClient
BassServiceClient = dialogue_downstream_clients.BassServiceClient
MatchingServiceClient = dialogue_downstream_clients.MatchingServiceClient
NERServiceClient = dialogue_downstream_clients.NERServiceClient
DialogueDownstreamSettings = dialogue_downstream_clients.DialogueDownstreamSettings


class RecordedResponse:
    """Minimal response object used by the transport doubles."""

    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        """Store the response body returned by the fake transport."""
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self) -> dict[str, Any]:
        """Return the recorded JSON body."""
        return dict(self._payload)


class RecordedTransport:
    """Small transport double that records one JSON POST request."""

    def __init__(self, response_payload: dict[str, Any]) -> None:
        """Initialize the transport with one fixed response body."""
        self.response_payload = response_payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, url: str, *, json: Any) -> RecordedResponse:
        """Record the endpoint path and JSON body for one request."""
        self.calls.append((url, dict(json)))
        return RecordedResponse(self.response_payload)


class TestDialogueDownstreamClients(unittest.TestCase):
    """Validate the request shaping used by the Dialogue downstream clients."""

    def test_default_settings_target_docgen_on_port_8003(self) -> None:
        """The default local DocGen client should target the dedicated RAG service port."""
        settings = DialogueDownstreamSettings.from_environment()

        self.assertEqual(settings.docgen_base_url, "http://127.0.0.1:8003")
        self.assertEqual(settings.scoring_base_url, "http://127.0.0.1:8004")
        self.assertEqual(settings.bass_timeout_seconds, 5.0)
        self.assertTrue(settings.bass_shadow_enabled)
        self.assertEqual(settings.docgen_timeout_seconds, 300.0)
        self.assertEqual(settings.docgen_top_k, 1)
        self.assertFalse(settings.docgen_validate)

    def test_environment_can_override_docgen_dialogue_runtime_profile(self) -> None:
        """DocGen dialogue defaults should stay configurable through environment variables."""
        original_values = {
            "DIALOGUE_DOCGEN_TIMEOUT_SECONDS": os.environ.get("DIALOGUE_DOCGEN_TIMEOUT_SECONDS"),
            "DIALOGUE_DOCGEN_TOP_K": os.environ.get("DIALOGUE_DOCGEN_TOP_K"),
            "DIALOGUE_DOCGEN_VALIDATE": os.environ.get("DIALOGUE_DOCGEN_VALIDATE"),
        }
        try:
            os.environ["DIALOGUE_DOCGEN_TIMEOUT_SECONDS"] = "240"
            os.environ["DIALOGUE_DOCGEN_TOP_K"] = "3"
            os.environ["DIALOGUE_DOCGEN_VALIDATE"] = "true"

            settings = DialogueDownstreamSettings.from_environment()

            self.assertEqual(settings.docgen_timeout_seconds, 240.0)
            self.assertEqual(settings.docgen_top_k, 3)
            self.assertTrue(settings.docgen_validate)
        finally:
            for key, value in original_values.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_ner_client_posts_the_canonical_request_shape(self) -> None:
        """The NER client should target the local NER route with the expected body."""
        transport = RecordedTransport({"statut": "ok", "entites": {}})
        client = NERServiceClient(transport=transport)

        response = client(
            offre_id="offre-1",
            description="Description assemblee de l'offre de partenariat.",
        )

        self.assertEqual(response["statut"], "ok")
        self.assertEqual(
            transport.calls,
            [
                (
                    "/api/nlp/ner",
                    {
                        "offre_id": "offre-1",
                        "texte": "Description assemblee de l'offre de partenariat.",
                        "source_type": "offre",
                    },
                )
            ],
        )

    def test_matching_client_posts_the_existing_ner_shaped_payload(self) -> None:
        """The Matching client should forward the canonical payload untouched."""
        transport = RecordedTransport({"nb_final": 2})
        client = MatchingServiceClient(transport=transport)
        payload = {
            "offre_id": "offre-2",
            "entites": {
                "secteur": [{"valeur": "logistique industrielle", "score": 0.91}],
                "zone": [{"valeur": "Tanger", "score": 0.93}],
                "partenaire": [{"valeur": "distributeur", "score": 0.88}],
            },
        }

        response = client(payload)

        self.assertEqual(response["nb_final"], 2)
        self.assertEqual(transport.calls, [("/api/matching", payload)])

    def test_docgen_client_targets_the_generate_route_with_context_payload(self) -> None:
        """The DocGen client should wrap the dialogue context into the API contract."""
        transport = RecordedTransport({"doc_type": "NDA"})
        client = DocgenServiceClient(transport=transport, top_k=3, validate=False)
        payload = {
            "doc_type": "NDA",
            "offre_id": "offre-3",
            "description_brute": "Informations confidentielles a couvrir.",
            "entreprise_a": "Atlas SARL",
        }

        response = client(payload)

        self.assertEqual(response["doc_type"], "NDA")
        self.assertEqual(
            transport.calls,
            [
                (
                    "/api/docgen/generate",
                    {
                        "doc_type": "NDA",
                        "context": {
                            "offre_id": "offre-3",
                            "description_brute": "Informations confidentielles a couvrir.",
                            "entreprise_a": "Atlas SARL",
                        },
                        "top_k": 3,
                        "validate": False,
                    },
                )
            ],
        )

    def test_bass_client_posts_shadow_payload_unchanged(self) -> None:
        """BASS is a post-ranking informational handoff with its own endpoint."""
        transport = RecordedTransport(
            {"status": "scored", "shadow_mode": True, "ranking_affected": False}
        )
        client = BassServiceClient(transport=transport)
        payload = {
            "feature_request": {
                "offer": {"offer_id": "offre-4"},
                "requester": {"enterprise_id": "enterprise-a"},
                "candidate": {"enterprise_id": "enterprise-b"},
            }
        }

        response = client(payload)

        self.assertTrue(response["shadow_mode"])
        self.assertEqual(
            transport.calls,
            [("/api/scoring/bass/shadow", payload)],
        )


if __name__ == "__main__":
    unittest.main()
