"""End-to-end tests for the persistent publish + partner submission workflow.

These tests exercise the real SQLite persistence layer and the FastAPI
endpoints without loading the heavy LLM / NLI dialogue stack. Offers are seeded
directly through the state manager (mirroring what a completed operational
dialogue turn would persist), then published and applied to as another company.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load_module(module_name: str, source_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load_module(
    "dialogue_state_manager_workflow", PIPELINE_DIR / "state_manager.py"
)
auth_store_module = _load_module(
    "dialogue_auth_store_workflow", PIPELINE_DIR / "auth_store.py"
)
screening_module = _load_module(
    "dialogue_submission_screening_workflow", PIPELINE_DIR / "submission_screening.py"
)
main_module = _load_module(
    "dialogue_main_workflow",
    PROJECT_ROOT / "services" / "dialogue-service" / "main.py",
)

SQLiteStateManager = state_manager_module.SQLiteStateManager
SQLiteAuthStore = auth_store_module.SQLiteAuthStore
screen_submission = screening_module.screen_submission
create_app = main_module.create_app


def _seed_started_offer(
    manager: Any,
    *,
    session_id: str,
    offre_id: str,
    owner_user_id: str,
    owner_enterprise_id: str,
    title_sector: str = "logistique industrielle",
    budget: str = "12000000 MAD",
) -> None:
    """Persist a minimal 'started' offer the way a completed dialogue turn would."""
    manager.create_session(
        session_id=session_id,
        offre_id=offre_id,
        owner_user_id=owner_user_id,
        owner_enterprise_id=owner_enterprise_id,
        owner_company_name="Owner Co",
        owner_email="owner@example.com",
    )
    manager.update_session(
        session_id,
        {
            "conversation_turns": 2,
            "state": "offer_review",
            "description_brute": "Recherche d'un distributeur agroalimentaire.",
            "dialogue_state": {
                "org_name": {"value": "TransAtlas Logistics SARL"},
                "secteur_activite": {"value": title_sector},
                "type_partenaire_recherche": {"value": "distributeur"},
                "zone_cible": {"value": "Casablanca"},
                "budget_partenariat_mad": {"value": budget},
                "certifications_requises_partenaire": {"value": ["ISO 22000"]},
            },
        },
    )


class StateManagerWorkflow(unittest.TestCase):
    """Validate the SQLite persistence for publish + submission directly."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "workflow.sqlite3"
        self.manager = SQLiteStateManager(db_path=db_path)

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def test_publish_persists_status_deadline(self) -> None:
        _seed_started_offer(
            self.manager,
            session_id="s1",
            offre_id="offer-1",
            owner_user_id="owner-1",
            owner_enterprise_id="account:owner-1",
        )

        published = self.manager.publish_offer(
            offre_id="offer-1",
            owner_user_id="owner-1",
            submission_deadline="2026-09-30",
        )

        self.assertEqual(published["publication_status"], "published")
        self.assertEqual(published["submission_deadline"], "2026-09-30")
        self.assertTrue(published["published_at"])

        # Persisted: a re-read keeps the publication fields.
        reloaded = self.manager.get_business_offer("offer-1", owner_user_id="owner-1")
        self.assertEqual(reloaded["publication_status"], "published")

    def test_publish_rejects_foreign_owner(self) -> None:
        _seed_started_offer(
            self.manager,
            session_id="s2",
            offre_id="offer-2",
            owner_user_id="owner-2",
            owner_enterprise_id="account:owner-2",
        )
        with self.assertRaises(PermissionError):
            self.manager.publish_offer(offre_id="offer-2", owner_user_id="intruder")

    def test_marketplace_excludes_own_offers(self) -> None:
        _seed_started_offer(
            self.manager,
            session_id="s3",
            offre_id="offer-3",
            owner_user_id="owner-3",
            owner_enterprise_id="account:owner-3",
        )
        self.manager.publish_offer(offre_id="offer-3", owner_user_id="owner-3")

        # The owner does not see their own offer in the marketplace.
        own_view = self.manager.list_marketplace_offers(exclude_owner_user_id="owner-3")
        self.assertEqual(own_view, [])

        # Another company sees it.
        other_view = self.manager.list_marketplace_offers(exclude_owner_user_id="applicant-9")
        self.assertEqual(len(other_view), 1)
        self.assertEqual(other_view[0]["offre_id"], "offer-3")

    def test_submission_persists_with_screening_fields(self) -> None:
        _seed_started_offer(
            self.manager,
            session_id="s4",
            offre_id="offer-4",
            owner_user_id="owner-4",
            owner_enterprise_id="account:owner-4",
        )
        offer = self.manager.get_business_offer("offer-4", owner_user_id="owner-4")
        self.manager.publish_offer(offre_id="offer-4", owner_user_id="owner-4")

        screening = screen_submission(
            applicant_name="Applicant SARL",
            motivation=(
                "Nous sommes un distributeur agroalimentaire etabli a Casablanca "
                "avec une vraie capacite de couverture regionale."
            ),
            proposed_budget_text="11000000 MAD",
            proposed_budget_amount=11000000.0,
            declared_items=["ISO 22000"],
            offer=offer,
            contact_email="contact@applicant.ma",
        ).to_dict()

        stored = self.manager.create_submission(
            offre_id="offer-4",
            applicant_enterprise_id="account:applicant-4",
            applicant_name="Applicant SARL",
            motivation="Nous sommes un distributeur agroalimentaire etabli a Casablanca.",
            proposed_budget_text="11000000 MAD",
            proposed_budget_amount=11000000.0,
            completeness_status=screening["completeness_status"],
            risk_level=screening["risk_level"],
            risk_score=screening["risk_score"],
            payload={"risk_flags": screening["risk_flags"]},
        )

        self.assertEqual(stored["completeness_status"], "complete")
        self.assertEqual(stored["risk_level"], "low")
        self.assertEqual(stored["status"], "received")

        listed = self.manager.list_submissions("offer-4")
        self.assertEqual(len(listed), 1)
        fetched = self.manager.get_submission(stored["submission_id"])
        self.assertEqual(fetched["submission_id"], stored["submission_id"])

    def test_submission_requires_published_offer(self) -> None:
        _seed_started_offer(
            self.manager,
            session_id="s5",
            offre_id="offer-5",
            owner_user_id="owner-5",
            owner_enterprise_id="account:owner-5",
        )
        with self.assertRaises(ValueError):
            self.manager.create_submission(
                offre_id="offer-5",
                applicant_enterprise_id="account:applicant-5",
                applicant_name="Applicant",
                motivation="Une candidature serieuse et bien argumentee pour ce besoin.",
                proposed_budget_text=None,
                proposed_budget_amount=None,
                completeness_status="partial",
                risk_level="low",
                risk_score=0.0,
            )


class ScreeningLogic(unittest.TestCase):
    """Validate the deterministic completeness + risk screening."""

    def test_incomplete_when_identity_missing(self) -> None:
        result = screen_submission(
            applicant_name="",
            motivation="x",
            proposed_budget_text=None,
            proposed_budget_amount=None,
            declared_items=[],
            offer={},
        )
        self.assertEqual(result.completeness_status, "incomplete")
        self.assertIn("applicant_identity", result.completeness_missing)
        self.assertEqual(result.risk_level, "high")
        self.assertIn("missing_identity", result.risk_flags)

    def test_suspicious_language_raises_risk(self) -> None:
        result = screen_submission(
            applicant_name="Acme SARL",
            motivation="100% garanti argent rapide via western union, cliquez ici http://scam.example",
            proposed_budget_text=None,
            proposed_budget_amount=None,
            declared_items=[],
            offer={},
        )
        self.assertIn("suspicious_language", result.risk_flags)
        self.assertIn(result.risk_level, {"medium", "high"})

    def test_budget_inconsistency_flag(self) -> None:
        result = screen_submission(
            applicant_name="Acme SARL",
            motivation="Nous proposons une collaboration serieuse et structuree sur la duree.",
            proposed_budget_text="100 MAD",
            proposed_budget_amount=100.0,
            declared_items=[],
            offer={"budget_amount": 12000000.0, "budget_text": "12000000 MAD"},
        )
        self.assertIn("budget_inconsistency", result.risk_flags)

    def test_contact_channel_required_for_completeness(self) -> None:
        without_contact = screen_submission(
            applicant_name="Acme SARL",
            motivation="Nous proposons une collaboration serieuse et structuree sur la duree.",
            proposed_budget_text=None,
            proposed_budget_amount=None,
            declared_items=[],
            offer={},
        )
        self.assertIn("contact_channel", without_contact.completeness_missing)
        self.assertEqual(without_contact.completeness_status, "partial")

        with_contact = screen_submission(
            applicant_name="Acme SARL",
            motivation="Nous proposons une collaboration serieuse et structuree sur la duree.",
            proposed_budget_text=None,
            proposed_budget_amount=None,
            declared_items=[],
            offer={},
            contact_phone="+212600000000",
        )
        self.assertNotIn("contact_channel", with_contact.completeness_missing)
        self.assertEqual(with_contact.completeness_status, "complete")

    def test_supporting_documents_expected_when_offer_has_rfp(self) -> None:
        base_kwargs = dict(
            applicant_name="Acme SARL",
            motivation="Nous proposons une collaboration serieuse et structuree sur la duree.",
            proposed_budget_text=None,
            proposed_budget_amount=None,
            declared_items=[],
            offer={"has_public_rfp": True},
            contact_email="contact@acme.ma",
        )
        without_docs = screen_submission(**base_kwargs)
        self.assertIn("supporting_documents", without_docs.completeness_missing)

        with_docs = screen_submission(
            **base_kwargs,
            attachments=[{"category": "presentation", "name": "acme.pdf"}],
        )
        self.assertNotIn("supporting_documents", with_docs.completeness_missing)


class WorkflowApi(unittest.TestCase):
    """Validate the FastAPI publish + submission endpoints end-to-end."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "api.sqlite3"
        self._previous_attachment_root = os.environ.get("DIALOGUE_SUBMISSION_ATTACHMENT_ROOT")
        os.environ["DIALOGUE_SUBMISSION_ATTACHMENT_ROOT"] = str(
            Path(self._tmp.name) / "submission_attachments"
        )
        self.manager = SQLiteStateManager(db_path=db_path)
        self.auth = SQLiteAuthStore(
            db_path=db_path,
            token_secret="test-secret",
            token_ttl_seconds=3600,
        )

        # A minimal dialogue-service stand-in that only exposes the state manager
        # plus the nli_validator attribute used by the /health endpoint.
        self.service = type(
            "FakeDialogueService",
            (),
            {
                "state_manager": self.manager,
                "nli_validator": type("V", (), {"model_name": "fake"})(),
            },
        )()
        self.advisory = type(
            "FakeAdvisory",
            (),
            {"process_turn": staticmethod(lambda **_: {}), "warm_index": staticmethod(lambda: 0)},
        )()
        self.client = TestClient(
            create_app(self.service, self.advisory, self.auth)
        )

    def tearDown(self) -> None:
        self.manager.close()
        self.auth.close()
        if self._previous_attachment_root is None:
            os.environ.pop("DIALOGUE_SUBMISSION_ATTACHMENT_ROOT", None)
        else:
            os.environ["DIALOGUE_SUBMISSION_ATTACHMENT_ROOT"] = self._previous_attachment_root
        self._tmp.cleanup()

    def _register(self, email: str, company: str) -> dict[str, Any]:
        response = self.client.post(
            "/api/auth/register",
            json={
                "email": email,
                "password": "password123",
                "company_name": company,
                "legal_form": "SARL",
                "country": "Maroc",
                "city_region": "Casablanca",
                "primary_sector": "logistique industrielle",
                "representative_name": "Test Rep",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _auth_header(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_full_publish_and_submission_flow(self) -> None:
        owner = self._register("owner@example.com", "Owner Co")
        applicant = self._register("applicant@example.com", "Applicant Co")
        owner_id = owner["user"]["user_id"]
        owner_enterprise = owner["user"]["enterprise_id"]

        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner_id,
            owner_enterprise_id=owner_enterprise,
        )

        # Owner publishes the offer.
        publish = self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={"submission_deadline": "2026-12-01"},
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(publish.status_code, 200, publish.text)
        self.assertEqual(publish.json()["publication_status"], "published")
        self.assertEqual(publish.json()["submission_deadline"], "2026-12-01")

        # Applicant sees it in the marketplace.
        marketplace = self.client.get(
            "/api/dialogue/marketplace/offers",
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(marketplace.status_code, 200)
        self.assertEqual([item["offre_id"] for item in marketplace.json()], [offre_id])

        # Applicant submits a candidature.
        submit = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={
                "motivation": (
                    "Nous sommes un distributeur agroalimentaire base a Casablanca, "
                    "avec une couverture regionale et des references solides."
                ),
                "proposed_budget_text": "11000000 MAD",
                "declared_items": ["ISO 22000"],
            },
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(submit.status_code, 200, submit.text)
        submission = submit.json()
        self.assertEqual(submission["completeness_status"], "complete")
        self.assertEqual(submission["risk_level"], "low")
        self.assertEqual(submission["applicant_name"], "Applicant Co")

        # Owner lists submissions for the offer.
        listing = self.client.get(
            f"/api/dialogue/offers/{offre_id}/submissions",
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(len(listing.json()), 1)

        # Applicant cannot list the owner's submissions (not the owner).
        forbidden = self.client.get(
            f"/api/dialogue/offers/{offre_id}/submissions",
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(forbidden.status_code, 403)

        # Both owner and applicant can read the submission detail.
        submission_id = submission["submission_id"]
        owner_view = self.client.get(
            f"/api/dialogue/submissions/{submission_id}",
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(owner_view.status_code, 200)
        applicant_view = self.client.get(
            f"/api/dialogue/submissions/{submission_id}",
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(applicant_view.status_code, 200)

    def test_structured_submission_captures_fields_and_attachments(self) -> None:
        owner = self._register("owner-struct@example.com", "Owner Struct")
        applicant = self._register("applicant-struct@example.com", "Applicant Struct")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(owner["access_token"]),
        )

        submit = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={
                "motivation": (
                    "Notre societe dispose d'une experience concrete et documentee "
                    "sur des besoins comparables a cette offre de partenariat."
                ),
                "proposed_budget_text": "11000000 MAD",
                "certifications": ["ISO 22000", "HACCP"],
                "references_text": "Deploiement reussi pour trois distributeurs regionaux.",
                "contact_name": "Sara Bennani",
                "contact_email": "sara@applicant-struct.ma",
                "contact_phone": "+212611223344",
                "attachments": [
                    {
                        "category": "presentation",
                        "name": "presentation.pdf",
                        "size": 20480,
                        "content_type": "application/pdf",
                    },
                    {"category": "references", "name": "references.pdf"},
                ],
            },
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(submit.status_code, 200, submit.text)
        submission = submit.json()

        # The structured fields survive round-trip in the persisted payload.
        payload = submission["payload"]
        self.assertEqual(payload["contact_name"], "Sara Bennani")
        self.assertEqual(payload["contact_email"], "sara@applicant-struct.ma")
        self.assertEqual(payload["contact_phone"], "+212611223344")
        self.assertIn("ISO 22000", payload["certifications"])
        self.assertEqual(len(payload["attachments"]), 2)
        self.assertEqual(payload["attachments"][0]["category"], "presentation")
        self.assertEqual(submission["completeness_status"], "complete")
        self.assertEqual(submission["applicant_name"], "Applicant Struct")

    def test_submission_attachment_can_be_downloaded_by_offer_owner(self) -> None:
        owner = self._register("owner-download@example.com", "Owner Download")
        applicant = self._register("applicant-download@example.com", "Applicant Download")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(owner["access_token"]),
        )

        pdf_bytes = b"%PDF-1.4\n% demo candidature\n"
        submit = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={
                "motivation": (
                    "Notre candidature est structuree et contient une piece jointe "
                    "telechargeable pour verification."
                ),
                "contact_email": "contact@applicant-download.ma",
                "attachments": [
                    {
                        "category": "Presentation de l'entreprise",
                        "name": "presentation.pdf",
                        "size": len(pdf_bytes),
                        "content_type": "application/pdf",
                        "content_base64": base64.b64encode(pdf_bytes).decode("ascii"),
                    }
                ],
            },
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(submit.status_code, 200, submit.text)
        submission = submit.json()
        attachment = submission["payload"]["attachments"][0]
        self.assertIn("attachment_id", attachment)
        self.assertNotIn("content_base64", attachment)

        download = self.client.get(
            "/api/dialogue/submissions/"
            f"{submission['submission_id']}/attachments/{attachment['attachment_id']}",
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(download.status_code, 200, download.text)
        self.assertEqual(download.content, pdf_bytes)
        self.assertEqual(download.headers["content-type"], "application/pdf")

    def test_submission_without_contact_falls_back_to_account_email(self) -> None:
        owner = self._register("owner-fallback@example.com", "Owner Fallback")
        applicant = self._register("applicant-fallback@example.com", "Applicant Fallback")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(owner["access_token"]),
        )
        submit = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={
                "motivation": (
                    "Une candidature structuree et argumentee sans contact explicite, "
                    "afin de verifier le repli sur l'email du compte connecte."
                ),
                "declared_items": ["ISO 22000"],
            },
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(submit.status_code, 200, submit.text)
        payload = submit.json()["payload"]
        # Contact email auto-filled from the connected account keeps the dossier reachable.
        self.assertEqual(payload["contact_email"], "applicant-fallback@example.com")

    def test_sent_submissions_and_status_lifecycle(self) -> None:
        """Candidate sees sent submissions; owner decides; roles are enforced."""
        owner = self._register("owner-sent@example.com", "Owner Sent Co")
        applicant = self._register("applicant-sent@example.com", "Applicant Sent Co")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={"submission_deadline": "2026-11-15"},
            headers=self._auth_header(owner["access_token"]),
        )
        submitted = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={
                "motivation": (
                    "Candidature structuree du distributeur agroalimentaire "
                    "avec references regionales verifiables."
                ),
                "declared_items": ["ISO 22000"],
            },
            headers=self._auth_header(applicant["access_token"]),
        ).json()
        submission_id = submitted["submission_id"]

        # Candidate perspective: the sent listing carries the offer identity.
        sent = self.client.get(
            "/api/dialogue/submissions/sent",
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(sent.status_code, 200, sent.text)
        entries = sent.json()
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["submission_id"], submission_id)
        self.assertEqual(entry["offer_title"], "distributeur - Casablanca")
        self.assertEqual(entry["offer_owner_name"], "Owner Sent Co")
        self.assertEqual(entry["offer_deadline"], "2026-11-15")
        self.assertEqual(entry["offer_publication_status"], "published")
        # The owner has no sent submissions.
        owner_sent = self.client.get(
            "/api/dialogue/submissions/sent",
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(owner_sent.json(), [])

        # The applicant cannot accept their own submission.
        forbidden = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "acceptee"},
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(forbidden.status_code, 403)
        # The owner cannot withdraw on behalf of the applicant.
        forbidden_withdraw = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "retiree"},
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(forbidden_withdraw.status_code, 403)

        # Owner review then acceptance.
        review = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "en_revue"},
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(review.status_code, 200, review.text)
        self.assertEqual(review.json()["status"], "en_revue")
        accepted = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "acceptee"},
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(accepted.json()["status"], "acceptee")

        # Final states are terminal: no late withdrawal, no re-decision.
        late_withdraw = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "retiree"},
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(late_withdraw.status_code, 400)

    def test_applicant_can_withdraw_before_decision(self) -> None:
        owner = self._register("owner-wd@example.com", "Owner WD")
        applicant = self._register("applicant-wd@example.com", "Applicant WD")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(owner["access_token"]),
        )
        submission_id = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={"motivation": "Nous souhaitons retirer cette candidature ensuite pour test."},
            headers=self._auth_header(applicant["access_token"]),
        ).json()["submission_id"]

        withdrawn = self.client.patch(
            f"/api/dialogue/submissions/{submission_id}/status",
            json={"status": "retiree"},
            headers=self._auth_header(applicant["access_token"]),
        )
        self.assertEqual(withdrawn.status_code, 200, withdrawn.text)
        self.assertEqual(withdrawn.json()["status"], "retiree")

    def test_cannot_publish_foreign_offer_via_api(self) -> None:
        owner = self._register("owner2@example.com", "Owner Two")
        intruder = self._register("intruder@example.com", "Intruder Co")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        response = self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(intruder["access_token"]),
        )
        self.assertEqual(response.status_code, 403)

    def test_submission_requires_authentication(self) -> None:
        response = self.client.post(
            "/api/dialogue/offers/anything/submissions",
            json={"motivation": "..."},
        )
        self.assertEqual(response.status_code, 401)

    def test_owner_cannot_apply_to_own_offer(self) -> None:
        owner = self._register("owner3@example.com", "Owner Three")
        offre_id = str(uuid4())
        _seed_started_offer(
            self.manager,
            session_id=str(uuid4()),
            offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish",
            json={},
            headers=self._auth_header(owner["access_token"]),
        )
        response = self.client.post(
            f"/api/dialogue/offers/{offre_id}/submissions",
            json={"motivation": "Une candidature sur ma propre offre, ce qui ne doit pas etre permis."},
            headers=self._auth_header(owner["access_token"]),
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
