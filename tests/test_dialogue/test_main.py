"""Unit tests for the Dialogue Step 9 FastAPI application layer."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "main.py"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_main",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue main module from {MODULE_PATH}")
dialogue_main = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_main
MODULE_SPEC.loader.exec_module(dialogue_main)

create_app = dialogue_main.create_app


class FakeNLIValidator:
    """Small fake NLI validator used by the health endpoint test."""

    model_name = "fake-nli-model"


class FakeDialogueService:
    """Small fake dialogue service injected into the FastAPI app during tests."""

    def __init__(self) -> None:
        """Track endpoint calls for assertions."""
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.nli_validator = FakeNLIValidator()

    def process_turn(
        self,
        session_id: str,
        message: str | None = None,
        form_payload: dict[str, Any] | None = None,
        offre_id: str | None = None,
    ) -> dict[str, Any]:
        """Return a simple successful dialogue response."""
        self.calls.append(
            (
                "process_turn",
                {
                    "session_id": session_id,
                    "message": message,
                    "form_payload": form_payload,
                    "offre_id": offre_id,
                },
            )
        )
        return {
            "session_id": session_id,
            "offre_id": offre_id or "offre-demo",
            "reply": "Quel est votre secteur d'activité principal ?",
            "state": "collecting",
            "champs_manquants": ["secteur"],
            "offre_json": None,
            "matching_payload": None,
            "docgen_context": None,
            "alerts": [],
            "validation_nli": None,
            "signaux_contractuels": {},
            "should_call_ner": False,
            "should_call_matching": False,
            "should_propose_nda": False,
            "should_call_docgen": False,
            "matching_result": None,
            "docgen_result": None,
        }

    def reset_session(self, session_id: str, offre_id: str | None = None) -> dict[str, Any]:
        """Return a simple reset payload."""
        self.calls.append(
            (
                "reset_session",
                {
                    "session_id": session_id,
                    "offre_id": offre_id,
                },
            )
        )
        return {
            "session_id": session_id,
            "offre_id": offre_id or "offre-reset",
            "state": "init",
        }

    def list_offers(self) -> list[dict[str, Any]]:
        """Return one simple persisted-offer registry item."""
        self.calls.append(("list_offers", {}))
        return [
            {
                "offre_id": "offre-1",
                "session_id": "session-1",
                "title": "distributeur - Casablanca",
                "summary": "Recherche d'un partenaire B2B sur Casablanca.",
                "status": "ready",
                "updated_at": "2026-06-18T19:00:00+00:00",
                "has_matching": True,
                "has_documents": False,
                "state": "offer_review",
                "conversation_turns": 3,
            }
        ]


class FailingDialogueService(FakeDialogueService):
    """Fake service that raises user-facing validation errors."""

    def process_turn(
        self,
        session_id: str,
        message: str | None = None,
        form_payload: dict[str, Any] | None = None,
        offre_id: str | None = None,
    ) -> dict[str, Any]:
        """Raise a validation error to exercise HTTP 400 mapping."""
        raise ValueError("Invalid dialogue turn.")


class FakeAdvisoryService:
    """Small fake advisory service injected into the FastAPI app during tests."""

    def __init__(self) -> None:
        """Track advisory endpoint calls for assertions."""
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.warm_calls = 0

    def process_turn(self, session_id: str, message: str | None = None) -> dict[str, Any]:
        """Return a simple advisory payload."""
        self.calls.append(
            (
                "process_turn",
                {
                    "session_id": session_id,
                    "message": message,
                },
            )
        )
        return {
            "session_id": session_id,
            "reply": "Je recommande de clarifier votre territoire avant de publier l'offre.",
            "mode": "advising",
            "source_mode": "local_rag",
            "retrieval_confidence": 4.2,
            "sources": [
                {
                    "title": "Avant de publier une offre",
                    "excerpt": "Clarifier le type de partenaire, la zone et la deadline.",
                    "source": "advisory_seed_offer_publication",
                    "topic": "offer_publication",
                }
            ],
            "recommended_next_step": "Basculez vers l'Assistant Offre pour executer.",
            "llm_diagnostics": {"provider": "fake"},
        }

    def warm_index(self, *, force_rebuild: bool = False) -> int:
        """Pretend to preload a small advisory cache during startup."""
        self.warm_calls += 1
        return 3


class FailingAdvisoryService(FakeAdvisoryService):
    """Fake service that raises validation errors for the advisory endpoint."""

    def process_turn(self, session_id: str, message: str | None = None) -> dict[str, Any]:
        """Raise a validation error to exercise HTTP 400 mapping."""
        raise ValueError("Invalid advisory turn.")


class FakeAuthStore:
    """Small fake auth store used to protect only the operational endpoints."""

    valid_token = "fake-token"

    def __init__(self) -> None:
        self.register_calls: list[dict[str, Any]] = []
        self.login_calls: list[dict[str, Any]] = []

    def register_user(
        self,
        *,
        email: str,
        password: str,
        company_name: str,
        full_name: str | None = None,
        legal_form: str | None = None,
        country: str | None = None,
        city_region: str | None = None,
        primary_sector: str | None = None,
        short_activity_description: str | None = None,
        representative_name: str | None = None,
    ) -> dict[str, Any]:
        self.register_calls.append(
            {
                "email": email,
                "password": password,
                "company_name": company_name,
                "full_name": full_name,
                "legal_form": legal_form,
                "country": country,
                "city_region": city_region,
                "primary_sector": primary_sector,
                "short_activity_description": short_activity_description,
                "representative_name": representative_name,
            }
        )
        return {
            "access_token": self.valid_token,
            "token_type": "bearer",
            "user": {
                "user_id": "user-1",
                "email": email,
                "full_name": full_name,
                "company_name": company_name,
                "enterprise_id": "account:user-1",
            },
        }

    def login_user(self, *, email: str, password: str) -> dict[str, Any]:
        self.login_calls.append({"email": email, "password": password})
        if password != "secret123":
            raise ValueError("Email ou mot de passe invalide.")
        return {
            "access_token": self.valid_token,
            "token_type": "bearer",
            "user": {
                "user_id": "user-1",
                "email": email,
                "full_name": "Demo User",
                "company_name": "Smart Automation Technology",
                "enterprise_id": "account:user-1",
            },
        }

    def get_user_from_token(self, token: str) -> dict[str, Any] | None:
        if token != self.valid_token:
            return None
        return {
            "user_id": "user-1",
            "email": "demo.user@example.com",
            "full_name": "Demo User",
            "company_name": "Smart Automation Technology",
            "enterprise_id": "account:user-1",
        }


class TestDialogueMain(unittest.TestCase):
    """Validate the FastAPI transport layer for the Dialogue service."""

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": "Bearer fake-token"}

    def test_post_message_forwards_payload_to_dialogue_service(self) -> None:
        """The message endpoint should pass request data to `DialogueService`."""
        fake_service = FakeDialogueService()
        client = TestClient(create_app(fake_service, FakeAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/dialogue/message",
            json={
                "session_id": "session-1",
                "message": "Nous cherchons un distributeur.",
                "offre_id": "offre-1",
            },
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["state"], "collecting")
        self.assertEqual(fake_service.calls[0][0], "process_turn")
        self.assertEqual(fake_service.calls[0][1]["session_id"], "session-1")

    def test_post_message_accepts_form_only_input(self) -> None:
        """The message endpoint should support form-driven turns without chat text."""
        fake_service = FakeDialogueService()
        client = TestClient(create_app(fake_service, FakeAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/dialogue/message",
            json={
                "session_id": "session-form",
                "form_payload": {"secteur": "agroalimentaire"},
            },
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_service.calls[0][1]["form_payload"], {"secteur": "agroalimentaire"})

    def test_post_message_rejects_empty_turns(self) -> None:
        """The request model should reject turns with neither message nor form data."""
        fake_service = FakeDialogueService()
        client = TestClient(create_app(fake_service, FakeAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/dialogue/message",
            json={"session_id": "session-empty"},
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("message or form_payload", response.text)

    def test_post_message_maps_service_validation_errors_to_http_400(self) -> None:
        """Dialogue validation errors should surface as HTTP 400 responses."""
        client = TestClient(create_app(FailingDialogueService(), FakeAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/dialogue/message",
            json={
                "session_id": "session-bad",
                "message": "Message invalide",
            },
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid dialogue turn.")

    def test_post_reset_returns_the_reset_payload(self) -> None:
        """The reset endpoint should forward the session reset call."""
        fake_service = FakeDialogueService()
        client = TestClient(create_app(fake_service, FakeAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/dialogue/reset",
            json={"session_id": "session-reset"},
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["state"], "init")
        self.assertEqual(fake_service.calls[0][0], "reset_session")

    def test_health_reports_status_and_nli_model(self) -> None:
        """The health endpoint should expose a lightweight service status."""
        client = TestClient(create_app(FakeDialogueService(), FakeAdvisoryService(), FakeAuthStore()))

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "ok", "model": "fake-nli-model"},
        )

    def test_get_offers_returns_the_persisted_registry(self) -> None:
        """The offers endpoint should expose the persisted server-side registry."""
        fake_service = FakeDialogueService()
        client = TestClient(create_app(fake_service, FakeAdvisoryService(), FakeAuthStore()))

        response = client.get("/api/dialogue/offers", headers=self._auth_headers())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()), 1)
        self.assertEqual(response.json()[0]["offre_id"], "offre-1")
        self.assertEqual(fake_service.calls[-1][0], "list_offers")

    def test_post_advisory_message_forwards_payload_to_advisory_service(self) -> None:
        """The advisory endpoint should pass request data to the read-only service."""
        fake_dialogue_service = FakeDialogueService()
        fake_advisory_service = FakeAdvisoryService()
        client = TestClient(create_app(fake_dialogue_service, fake_advisory_service, FakeAuthStore()))

        response = client.post(
            "/api/advisory/message",
            json={
                "session_id": "advisory-1",
                "message": "Faut-il un NDA avant une LOI ?",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["mode"], "advising")
        self.assertEqual(response.json()["source_mode"], "local_rag")
        self.assertEqual(fake_advisory_service.calls[0][0], "process_turn")
        self.assertEqual(fake_advisory_service.calls[0][1]["session_id"], "advisory-1")

    def test_post_advisory_message_maps_validation_errors_to_http_400(self) -> None:
        """Advisory validation errors should surface as HTTP 400 responses."""
        client = TestClient(create_app(FakeDialogueService(), FailingAdvisoryService(), FakeAuthStore()))

        response = client.post(
            "/api/advisory/message",
            json={
                "session_id": "advisory-bad",
                "message": "Message invalide",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "Invalid advisory turn.")

    def test_post_document_pdf_exports_a_downloadable_pdf(self) -> None:
        """The document export endpoint should return PDF bytes with a filename."""
        def fake_pdf_renderer(
            doc_type: str,
            document: str,
            metadata: dict[str, Any],
            context: dict[str, Any],
        ) -> tuple[bytes, str]:
            self.assertEqual(doc_type, "NDA")
            self.assertIn("CONFIDENTIEL", document)
            self.assertEqual(metadata["llm_model"], "meta/llama-3.1-8b-instruct")
            self.assertEqual(context["entreprise_a"], "Smart Automation Technology")
            return (b"%PDF-1.4 fake", "nda_smart_automation_technology.pdf")

        client = TestClient(
            create_app(
                FakeDialogueService(),
                FakeAdvisoryService(),
                FakeAuthStore(),
                document_pdf_renderer=fake_pdf_renderer,
            )
        )

        response = client.post(
            "/api/dialogue/documents/pdf",
            json={
                "doc_type": "NDA",
                "document": "CONFIDENTIEL - Usage restreint",
                "metadata": {"llm_model": "meta/llama-3.1-8b-instruct"},
                "context": {"entreprise_a": "Smart Automation Technology"},
            },
            headers=self._auth_headers(),
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertIn(
            'attachment; filename="nda_smart_automation_technology.pdf"',
            response.headers["content-disposition"],
        )

    def test_operational_routes_require_authentication(self) -> None:
        """The operational endpoints should reject missing bearer tokens."""
        client = TestClient(create_app(FakeDialogueService(), FakeAdvisoryService(), FakeAuthStore()))

        message_response = client.post(
            "/api/dialogue/message",
            json={"session_id": "session-1", "message": "bonjour"},
        )
        offers_response = client.get("/api/dialogue/offers")

        self.assertEqual(message_response.status_code, 401)
        self.assertEqual(offers_response.status_code, 401)

    def test_auth_endpoints_register_login_and_me(self) -> None:
        """The auth endpoints should expose a complete register/login/me flow."""
        auth_store = FakeAuthStore()
        client = TestClient(create_app(FakeDialogueService(), FakeAdvisoryService(), auth_store))

        register_response = client.post(
            "/api/auth/register",
            json={
                "email": "demo.user@example.com",
                "password": "secret123",
                "company_name": "Smart Automation Technology",
                "full_name": "Demo User",
                "legal_form": "SARL",
                "country": "Maroc",
                "city_region": "Casablanca",
                "primary_sector": "informatique et IT",
                "representative_name": "Demo User",
            },
        )
        login_response = client.post(
            "/api/auth/login",
            json={
                "email": "demo.user@example.com",
                "password": "secret123",
            },
        )
        me_response = client.get("/api/auth/me", headers=self._auth_headers())

        self.assertEqual(register_response.status_code, 200)
        self.assertEqual(login_response.status_code, 200)
        self.assertEqual(me_response.status_code, 200)
        self.assertEqual(register_response.json()["user"]["company_name"], "Smart Automation Technology")
        self.assertEqual(login_response.json()["access_token"], "fake-token")
        self.assertEqual(me_response.json()["enterprise_id"], "account:user-1")

    def test_cors_preflight_allows_localhost_dev_origin_on_dynamic_port(self) -> None:
        """Vite may move from 5173 to 5174, so localhost dev preflights should still pass."""
        with patch.dict(
            os.environ,
            {
                "DIALOGUE_CORS_ALLOW_ORIGINS": "",
                "DIALOGUE_CORS_ALLOW_ORIGIN_REGEX": "",
            },
            clear=False,
        ):
            client = TestClient(create_app(FakeDialogueService(), FakeAdvisoryService(), FakeAuthStore()))

            response = client.options(
                "/api/advisory/message",
                headers={
                    "Origin": "http://localhost:5174",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], "http://localhost:5174")

    def test_cors_preflight_rejects_non_local_origin_by_default(self) -> None:
        """Only explicit config should allow non-local browser origins in development."""
        with patch.dict(
            os.environ,
            {
                "DIALOGUE_CORS_ALLOW_ORIGINS": "",
                "DIALOGUE_CORS_ALLOW_ORIGIN_REGEX": "",
            },
            clear=False,
        ):
            client = TestClient(create_app(FakeDialogueService(), FakeAdvisoryService(), FakeAuthStore()))

            response = client.options(
                "/api/advisory/message",
                headers={
                    "Origin": "http://evil.example.com",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )

        self.assertEqual(response.status_code, 400)

    def test_startup_warms_the_advisory_index_when_supported(self) -> None:
        """App startup should preload the advisory index before the first request."""
        fake_advisory_service = FakeAdvisoryService()
        with TestClient(create_app(FakeDialogueService(), fake_advisory_service, FakeAuthStore())) as client:
            response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake_advisory_service.warm_calls, 1)


if __name__ == "__main__":
    unittest.main()
