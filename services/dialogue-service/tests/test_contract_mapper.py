"""Regression coverage for dialogue-to-matching mapping helpers."""

from __future__ import annotations

import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[1]
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from pipeline.contract_mapper import build_matching_entites_from_dialogue_state  # type: ignore
from pipeline.dialogue_schema import build_empty_dialogue_state  # type: ignore


def test_matching_uses_company_sector_for_relative_sector_requirement() -> None:
    """`Meme secteur` should query on the real company sector, not the placeholder text."""
    dialogue_state = build_empty_dialogue_state()
    dialogue_state["secteur_activite"]["value"] = "solutions logicielles B2B"
    dialogue_state["exigences_sectorielles_partenaire"]["value"] = "Meme secteur ou secteur proche"
    dialogue_state["type_partenaire_recherche"]["value"] = "distributeur"
    dialogue_state["zone_cible"]["value"] = "Casablanca"

    payload = build_matching_entites_from_dialogue_state(dialogue_state)

    assert payload["secteur"] == [
        {
            "valeur": "solutions logicielles B2B",
            "score": 0.95,
            "source": "partner_requirement_relative_to_company_sector",
        }
    ]
    assert payload["partenaire"][0]["valeur"] == "distributeur"
    assert payload["zone"][0]["valeur"] == "Casablanca"


def test_matching_keeps_explicit_partner_sector_when_it_is_concrete() -> None:
    """A concrete partner sector must stay authoritative."""
    dialogue_state = build_empty_dialogue_state()
    dialogue_state["secteur_activite"]["value"] = "solutions logicielles B2B"
    dialogue_state["exigences_sectorielles_partenaire"]["value"] = "distribution pharmaceutique"

    payload = build_matching_entites_from_dialogue_state(dialogue_state)

    assert payload["secteur"] == [
        {
            "valeur": "distribution pharmaceutique",
            "score": 0.95,
            "source": "partner_requirement",
        }
    ]
