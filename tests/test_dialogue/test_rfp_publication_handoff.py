"""Tests for the Publier-avec-RFP handoff.

When the publication modal already collected the RFP publication fields, seeding
them into the dialogue state must let the RFP doc-gen run in one shot, without the
flow re-asking the deadline or looping on the same questions.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "dialogue_service.py"
)
SPEC = importlib.util.spec_from_file_location("rfp_dialogue_service", MODULE_PATH)
dialogue_service_module = importlib.util.module_from_spec(SPEC)  # type: ignore[arg-type]
sys.modules[SPEC.name] = dialogue_service_module  # type: ignore[union-attr]
SPEC.loader.exec_module(dialogue_service_module)  # type: ignore[union-attr]
DialogueService = dialogue_service_module.DialogueService


class _FakeNLIValidator:
    model_name = "fake-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        return {"coherent": True, "entailment_score": 0.8, "alerte": None, "model_name": self.model_name}


class _FakeResponseGenerator:
    def generate_response(self, mode: str, **_: Any) -> str:
        return f"[{mode}]"


class _FakeDocgenClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        return {
            "offre_id": payload.get("offre_id"),
            "doc_type": payload.get("doc_type"),
            "document": "RFP genere pour cette offre.",
            "clauses_used": 3,
        }


OFFER_FORM = {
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

# Canonical dialogue field keys the publication modal seeds for an RFP.
RFP_SEED = {
    "submission_deadline": "2026-07-15",
    "submission_channel": "Plateforme Partenariat Intelligent",
    "contact_email_or_point": "owner@nexaflow.ma",
    "required_candidate_documents": ["RC", "statuts", "references"],
    "eligibility_criteria_required": ["portefeuille B2B industriel"],
    "evaluation_criteria": ["presence commerciale locale", "capacite d'avant-vente"],
    "public_opportunity_summary": "Recherche d'un revendeur implante a Fes.",
}


class RfpPublicationHandoffTests(unittest.TestCase):
    def _service(self) -> tuple[Any, _FakeDocgenClient]:
        docgen = _FakeDocgenClient()
        service = DialogueService(
            nli_validator=_FakeNLIValidator(),
            response_generator=_FakeResponseGenerator(),
            docgen_client=docgen,
        )
        return service, docgen

    def test_seeded_fields_let_rfp_generate_in_one_shot(self) -> None:
        service, docgen = self._service()
        self.assertEqual(
            service.process_turn(session_id="s", form_payload=OFFER_FORM)["state"],
            "offer_review",
        )
        # The modal seeds the publication fields into the dialogue state.
        service.process_turn(session_id="s", form_payload=RFP_SEED)
        # Triggering the RFP must run docgen immediately (no missing fields left).
        result = service.process_turn(session_id="s", message="Generer un RFP a partir de l'offre")

        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        self.assertEqual(len(docgen.calls), 1)
        self.assertEqual(docgen.calls[0]["doc_type"], "RFP")
        # The deadline already provided must NOT be re-asked.
        self.assertNotIn("limite de soumission", (result["reply"] or "").lower())

    def test_without_seed_the_flow_asks_instead_of_generating(self) -> None:
        # Negative control: without seeding, the RFP flow legitimately asks for the
        # missing publication fields (it does not silently generate). The seed is
        # exactly what removes the re-asking / loop in the publication handoff.
        service, docgen = self._service()
        service.process_turn(session_id="s2", form_payload=OFFER_FORM)
        result = service.process_turn(session_id="s2", message="Generer un RFP a partir de l'offre")

        self.assertFalse(result["should_call_docgen"])
        self.assertIsNone(result["docgen_result"])
        self.assertEqual(len(docgen.calls), 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
