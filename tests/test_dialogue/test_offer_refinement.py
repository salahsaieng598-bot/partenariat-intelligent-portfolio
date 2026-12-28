"""Tests for natural-language refinement of an already-active offer.

Covers the product-layer behavior: free-form refinements ("oriente vers...",
"ajoute une priorite...", "precise que le partenaire doit...") must be preserved
as internal offer memory, must visibly update the returned synthesis, must reach
the docgen context, and must NOT leak into the public marketplace summary.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "dialogue_service.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("refinement_dialogue_service", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue service module from {MODULE_PATH}")
dialogue_service_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_service_module
MODULE_SPEC.loader.exec_module(dialogue_service_module)

DialogueService = dialogue_service_module.DialogueService
_build_docgen_context = dialogue_service_module._build_docgen_context

_SM_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "state_manager.py"
_SM_SPEC = importlib.util.spec_from_file_location("refinement_state_manager", _SM_PATH)
state_manager_module = importlib.util.module_from_spec(_SM_SPEC)  # type: ignore[arg-type]
sys.modules[_SM_SPEC.name] = state_manager_module  # type: ignore[union-attr]
_SM_SPEC.loader.exec_module(state_manager_module)  # type: ignore[union-attr]
SQLiteStateManager = state_manager_module.SQLiteStateManager


class _FakeNLIValidator:
    model_name = "fake-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        return {"coherent": True, "entailment_score": 0.84, "alerte": None, "model_name": self.model_name}


class _FakeResponseGenerator:
    """Offline generator; review_summary is built by the graph, not here."""

    def generate_response(self, mode: str, **_: Any) -> str:
        return f"[{mode}]"


class _FakeNERClient:
    def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
        return {
            "offre_id": offre_id,
            "entites": {
                "secteur": [{"valeur": "informatique", "score": 0.9}],
                "zone": [{"valeur": "Fes", "score": 0.9}],
                "partenaire": [{"valeur": "revendeur", "score": 0.9}],
            },
        }


class _FakeMatchingClient:
    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {"offre_id": payload["offre_id"], "nb_final": 1}


FULL_OFFER_FORM = {
    "org": "NexaFlow Technologies",
    "secteur": "informatique",
    "zone": "Fes",
    "partenaire": "revendeur",
    "certifications_entreprise": "ISO 9001",
    "exigences_sectorielles_partenaire": "informatique",
    "certifications_requises_partenaire": "Aucune certification requise",
    "duree_partenariat": "18 mois",
    "budget_partenariat_mad": "1100000 MAD",
}

REFINEMENTS = (
    "Je veux orienter cette offre vers des revendeurs deja implantes a Fes, "
    "avec une vraie presence commerciale aupres d'industriels locaux.",
    "Ajoute une priorite pour les partenaires capables d'assurer la formation "
    "initiale et le support fonctionnel chez les clients.",
    "Precise que le partenaire recherche doit deja avoir un portefeuille clients "
    "B2B dans l'industrie et une capacite d'avant-vente.",
)


class OfferRefinementTests(unittest.TestCase):
    def _service(self) -> Any:
        return DialogueService(
            nli_validator=_FakeNLIValidator(),
            response_generator=_FakeResponseGenerator(),
        )

    def _build_active_offer(self, service: Any, session_id: str) -> dict[str, Any]:
        result = service.process_turn(session_id=session_id, form_payload=FULL_OFFER_FORM)
        self.assertEqual(result["state"], "offer_review", result.get("reply"))
        return result

    def test_refinements_visibly_update_the_returned_summary(self) -> None:
        service = self._service()
        baseline = self._build_active_offer(service, "s-vis")
        baseline_summary = baseline["review_summary"]

        r1 = service.process_turn(session_id="s-vis", message=REFINEMENTS[0])
        r2 = service.process_turn(session_id="s-vis", message=REFINEMENTS[1])
        r3 = service.process_turn(session_id="s-vis", message=REFINEMENTS[2])

        for result in (r1, r2, r3):
            self.assertEqual(result["state"], "offer_review")
            self.assertTrue(result["review_summary"])

        # The synthesis must change and accumulate the refinement content.
        self.assertNotEqual(r1["review_summary"], baseline_summary)
        self.assertIn("implantes", r1["review_summary"].lower())
        self.assertIn("formation", r2["review_summary"].lower())
        self.assertIn("portefeuille", r3["review_summary"].lower())
        self.assertIn("attentes specifiques", r3["review_summary"].lower())
        # All three refinements survive in the final synthesis.
        self.assertIn("implantes", r3["review_summary"].lower())
        self.assertIn("avant-vente", r3["review_summary"].lower())

    def test_refinements_are_preserved_in_active_offer_state(self) -> None:
        service = self._service()
        self._build_active_offer(service, "s-state")
        for message in REFINEMENTS:
            service.process_turn(session_id="s-state", message=message)

        snapshot = service.state_manager.read_session("s-state")
        notes = snapshot["dialogue_state"]["partner_expectations"]["value"]
        self.assertEqual(len(notes), 3)
        self.assertTrue(any("formation" in note.lower() for note in notes))

    def test_refinements_do_not_leak_into_public_marketplace_summary(self) -> None:
        service = self._service()
        self._build_active_offer(service, "s-pub")
        for message in REFINEMENTS:
            service.process_turn(session_id="s-pub", message=message)

        offers = service.state_manager.list_offers()
        public_summary = offers[0]["summary"].lower()
        # Internal strategy notes must NOT be auto-exposed publicly.
        for forbidden in ("formation", "portefeuille", "avant-vente", "presence commerciale"):
            self.assertNotIn(forbidden, public_summary)
        # The public summary still carries the candidate-facing essentials.
        self.assertIn("revendeur", public_summary)

    def test_refinements_reach_docgen_context_for_reuse(self) -> None:
        service = self._service()
        self._build_active_offer(service, "s-doc")
        for message in REFINEMENTS:
            service.process_turn(session_id="s-doc", message=message)

        snapshot = service.state_manager.read_session("s-doc")
        draft_offre_json = {
            "offre_id": snapshot["offre_id"],
            "entites_validees": snapshot.get("entites_validees", {}),
            "dialogue_state": snapshot["dialogue_state"],
        }
        # An RFP document context must be able to reuse the refinement notes.
        context = _build_docgen_context(
            draft_offre_json=draft_offre_json,
            description_brute=str(snapshot.get("description_brute", "")),
            signaux_contractuels={},
            requested_doc_type="RFP",
            requested_doc_mode="OFFER_BASED",
        )
        expectations = context["context"]["partnership_requirements"]["partner_expectations"]
        self.assertEqual(len(expectations), 3)
        self.assertTrue(any("formation" in note.lower() for note in expectations))

    def test_refinements_enrich_matching_context(self) -> None:
        service = DialogueService(
            nli_validator=_FakeNLIValidator(),
            response_generator=_FakeResponseGenerator(),
            ner_client=_FakeNERClient(),
            matching_client=_FakeMatchingClient(),
        )
        service.state_manager.ensure_session_owner(
            session_id="s-match",
            owner_user_id="user-nexaflow",
            owner_enterprise_id="account:nexaflow",
        )
        self._build_active_offer(service, "s-match")
        for message in REFINEMENTS:
            service.process_turn(session_id="s-match", message=message)

        launched = service.process_turn(session_id="s-match", message="lancer la recherche")
        payload = launched.get("matching_payload")
        self.assertIsNotNone(payload)
        # Refinements ride along as matching context, NOT as hard-filter entites.
        self.assertEqual(len(payload.get("partner_expectations", [])), 3)
        self.assertNotIn("partner_expectations", payload.get("entites", {}))
        self.assertEqual(payload.get("requester_enterprise_id"), "account:nexaflow")

    def test_new_offer_does_not_inherit_previous_refinements(self) -> None:
        service = self._service()
        self._build_active_offer(service, "s-old")
        for message in REFINEMENTS:
            service.process_turn(session_id="s-old", message=message)

        # A brand-new offer session must start clean (new-offer safety).
        fresh = self._build_active_offer(service, "s-new")
        fresh_summary = fresh["review_summary"].lower()
        self.assertNotIn("formation", fresh_summary)
        self.assertNotIn("portefeuille", fresh_summary)
        snapshot = service.state_manager.read_session("s-new")
        notes = snapshot["dialogue_state"]["partner_expectations"]["value"]
        self.assertEqual(notes, [])


class MarketplaceProjectionTests(unittest.TestCase):
    """The published marketplace projection must never expose the internal synthesis."""

    def test_marketplace_strips_internal_synthesis_owner_keeps_it(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        manager = SQLiteStateManager(db_path=Path(tmp.name) / "market.sqlite3")
        self.addCleanup(manager.close)

        manager.create_session(
            session_id="sess",
            offre_id="off",
            owner_user_id="u1",
            owner_enterprise_id="e1",
            owner_company_name="NexaFlow Technologies",
            owner_email="owner@example.com",
        )
        manager.update_session(
            "sess",
            {
                "state": "offer_review",
                "conversation_turns": 1,
                "review_summary": (
                    "Synthese interne\n"
                    "Priorites et attentes specifiques :\n"
                    "- priorite formation initiale et portefeuille B2B confidentiel"
                ),
                "dialogue_state": {
                    "org_name": {"value": "NexaFlow Technologies"},
                    "type_partenaire_recherche": {"value": "revendeur"},
                    "zone_cible": {"value": "Fes"},
                    "secteur_activite": {"value": "informatique"},
                    "partner_expectations": {
                        "value": ["doit assurer la formation initiale", "portefeuille B2B"]
                    },
                },
            },
        )
        manager.publish_offer("off", owner_user_id="u1")

        market = manager.list_marketplace_offers(exclude_owner_user_id="u2")
        self.assertEqual(len(market), 1)
        # Public marketplace projection: internal synthesis stripped, safe summary kept.
        self.assertIsNone(market[0]["review_summary"])
        self.assertNotIn("formation", str(market[0]["summary"]).lower())
        self.assertIn("revendeur", str(market[0]["summary"]).lower())

        # Owner-facing full offer still carries the internal synthesis.
        owned = manager.get_business_offer("off", owner_user_id="u1")
        self.assertIsNotNone(owned)
        self.assertIn("formation", str(owned["review_summary"]).lower())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
