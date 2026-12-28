"""Tests for DocGen context hygiene (spec 3.2 / P1).

The owner enterprise profile must be sourced from the authoritative owner record,
kept strictly separate from the offer requirements, and the offer target zone must
never be reused as the owner's implantation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "dialogue_service.py"
_SPEC = importlib.util.spec_from_file_location("docgen_hygiene_dialogue_service", _PATH)
_MOD = importlib.util.module_from_spec(_SPEC)  # type: ignore[arg-type]
sys.modules[_SPEC.name] = _MOD  # type: ignore[union-attr]
_SPEC.loader.exec_module(_MOD)  # type: ignore[union-attr]
_build_docgen_context = _MOD._build_docgen_context


def _slot(value: Any) -> dict[str, Any]:
    return {"value": value, "score": 0.95, "source": "chat", "question": None}


DRAFT = {
    "offre_id": "o1",
    "entites_validees": {
        "org": [{"valeur": "Texte Chat NexaFlow", "score": 0.9}],
        "zone": [{"valeur": "Fes", "score": 0.9}],
        "partenaire": [{"valeur": "revendeur", "score": 0.9}],
    },
    "dialogue_state": {
        "type_partenaire_recherche": _slot("revendeur"),
        "zone_cible": _slot("Fes"),
        "zone_implantation": _slot("Casablanca"),
        "public_opportunity_summary": _slot("Recherche d'un revendeur a Fes."),
        "evaluation_criteria": {"value": ["presence locale"], "score": 0.9, "source": "form"},
    },
}

OWNER = {
    "display_name": "Atlas Bridge Distribution",
    "location": "Casablanca",
    "legal_form": "SARL",
    "sector": "distribution",
    "email_contact": "owner@atlas.ma",
}


class DocgenContextHygieneTests(unittest.TestCase):
    def test_owner_profile_is_authoritative_over_chat_text(self) -> None:
        ctx = _build_docgen_context(
            DRAFT, "desc", {}, requested_doc_type="RFP", requested_doc_mode="OFFER_BASED",
            owner_profile=OWNER,
        )["context"]
        owner = ctx["owner_enterprise_profile"]
        self.assertEqual(owner["org_name"], "Atlas Bridge Distribution")
        self.assertEqual(ctx["entreprise_a"], "Atlas Bridge Distribution")
        self.assertEqual(owner["email_contact"], "owner@atlas.ma")

    def test_target_zone_is_never_the_owner_implantation(self) -> None:
        ctx = _build_docgen_context(
            DRAFT, "desc", {}, requested_doc_type="RFP", requested_doc_mode="OFFER_BASED",
            owner_profile=OWNER,
        )["context"]
        self.assertEqual(ctx["owner_enterprise_profile"]["zone_implantation"], "Casablanca")
        self.assertEqual(ctx["zone_a"], "Casablanca")
        self.assertEqual(ctx["offer_requirements"]["zone_cible"], "Fes")
        self.assertNotIn("fes", ctx["owner_enterprise_profile"]["zone_implantation"].lower())

    def test_offer_requirements_do_not_leak_owner_private_notes(self) -> None:
        ctx = _build_docgen_context(
            DRAFT, "desc", {}, requested_doc_type="RFP", requested_doc_mode="OFFER_BASED",
            owner_profile=OWNER,
        )["context"]
        # The publication-safe offer_requirements block carries no partner_expectations.
        self.assertNotIn("partner_expectations", ctx["offer_requirements"])

    def test_falls_back_to_chat_name_without_owner_profile(self) -> None:
        ctx = _build_docgen_context(
            DRAFT, "desc", {}, requested_doc_type="RFP", requested_doc_mode="OFFER_BASED",
        )["context"]
        # Legacy / anonymous path keeps the chat-derived company name.
        self.assertEqual(ctx["entreprise_a"], "Texte Chat NexaFlow")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
