"""Regression coverage for the dialogue offer-building workflow."""

from __future__ import annotations

import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from pipeline.dialogue_service import (  # type: ignore
    DialogueService,
    _extract_requested_doc_mode,
    _extract_structured_dialogue_field_updates,
    _resolve_doc_mode,
)


class _OfferIntentRouter:
    """Keep the test on the offer-building path without external routing."""

    def classify_intent(self, **_: object) -> dict[str, object]:
        return {
            "intent": "offer_building",
            "confidence": 0.99,
            "source": "test",
            "reason": "forced offer-building path for regression coverage",
        }


class _StubNLIValidator:
    """Short-circuit heavy model loading for deterministic dialogue tests."""

    model_name = "stub-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, object]:
        return {
            "coherent": True,
            "entailment_score": 0.99,
            "alerte": None,
            "model_name": self.model_name,
            "secteur": secteur,
            "description": description,
        }


def _build_dialogue_service() -> DialogueService:
    """Create one fast dialogue service instance with stubbed downstreams."""
    return DialogueService(
        intent_router=_OfferIntentRouter(),
        nli_validator=_StubNLIValidator(),
        ner_client=lambda offre_id, description: {"offre_id": offre_id, "entites": {}},
        matching_client=lambda payload: {"top_N": [], "nb_final": 0, "echo": payload},
        docgen_client=lambda payload: {"echo": payload},
    )


def test_extract_structured_dialogue_field_updates_reads_label_value_brief() -> None:
    """A compact `Champ : valeur` brief should populate the expected slots."""
    message = (
        "Je veux preparer une nouvelle offre de partenariat. "
        "Nom entreprise : Smart Automation Technology "
        "Secteur : solutions logicielles B2B "
        "Partenaire recherche : distributeur "
        "Zone cible : Casablanca "
        "Duree : 24 mois "
        "Budget : 800000 MAD "
        "Certifications requises : aucune"
    )

    updates = _extract_structured_dialogue_field_updates(message)

    assert updates == {
        "org_name": "Smart Automation Technology",
        "secteur_activite": "solutions logicielles B2B",
        "type_partenaire_recherche": "distributeur",
        "zone_cible": "Casablanca",
        "duree_partenariat": "24 mois",
        "budget_partenariat_mad": "800000 MAD",
        "certifications_requises_partenaire": "Aucune certification requise",
    }


def test_process_turn_prefills_structured_offer_brief_in_one_message() -> None:
    """The operational chat should not re-ask for the company name once it is provided."""
    service = _build_dialogue_service()
    message = (
        "Je veux preparer une nouvelle offre de partenariat. "
        "Nom entreprise : Smart Automation Technology "
        "Secteur : solutions logicielles B2B "
        "Partenaire recherche : distributeur "
        "Zone cible : Casablanca "
        "Duree : 24 mois "
        "Budget : 800000 MAD "
        "Certifications requises : aucune"
    )

    result = service.process_turn(session_id="test-structured-offer-brief", message=message)

    assert result["state"] == "offer_review"
    assert result["champs_manquants"] == []
    assert "Quel est le nom de votre entreprise ?" not in result["reply"]
    assert "Smart Automation Technology" in result["reply"]
    assert "distributeur" in result["reply"]
    assert "Casablanca" in result["reply"]


def test_doc_mode_detection_handles_accented_template_phrase_before_generic_avec() -> None:
    """`modèle à compléter` must stay TEMPLATE even when the sentence also contains `avec`."""
    message = (
        "Je veux aussi generer un NDA mutuel en modele a completer "
        "avec un budget de 800000 MAD."
    )
    accented_message = (
        "Je veux aussi générer un NDA mutuel en modèle à compléter "
        "avec un budget de 800000 MAD."
    )

    assert _extract_requested_doc_mode(message) == "TEMPLATE"
    assert _extract_requested_doc_mode(accented_message) == "TEMPLATE"
    assert _resolve_doc_mode("NDA", None, accented_message, None) == "TEMPLATE"


def test_process_turn_prefills_structured_offer_and_doc_brief() -> None:
    """A mixed offer+doc brief should carry current offer fields into the doc path."""
    service = _build_dialogue_service()
    message = (
        "Nom entreprise : NexaFlow Technologies "
        "Secteur : solutions logicielles B2B "
        "Partenaire recherche : distributeur "
        "Zone cible : Casablanca "
        "Duree : 24 mois "
        "Budget : 800000 MAD "
        "Je veux generer un NDA mutuel en modele a completer."
    )

    result = service.process_turn(session_id="test-structured-offer-doc-brief", message=message)

    assert result["state"] == "clarifying"
    assert "Quel est le nom de votre entreprise ?" not in result["reply"]
    assert "ce NDA sous forme de modele" in result["reply"]
    assert "NDA unilateral ou mutuel" not in result["reply"]
    assert "Dans quel but les informations confidentielles seront-elles partagees ?" in result["reply"]
