"""Unit tests for dialogue rich-state to contract mapping helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "contract_mapper.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_contract_mapper",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load contract mapper module from {MODULE_PATH}")
dialogue_contract_mapper = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_contract_mapper
MODULE_SPEC.loader.exec_module(dialogue_contract_mapper)

build_dialogue_state_snapshot = dialogue_contract_mapper.build_dialogue_state_snapshot
build_matching_contract_from_dialogue_state = (
    dialogue_contract_mapper.build_matching_contract_from_dialogue_state
)


class TestContractMapper(unittest.TestCase):
    """Validate separation between the richer state and the unchanged handoff contract."""

    def test_dialogue_state_snapshot_separates_company_zone_and_target_zone(self) -> None:
        """Raw form fields should stay separated even when downstream uses a smaller contract."""
        dialogue_state, priority_status = build_dialogue_state_snapshot(
            current_state=None,
            entites_validees={
                "partenaire": [{"valeur": "distributeur", "score": 0.82, "source": "chat"}],
                "zone": [{"valeur": "Tanger", "score": 0.82, "source": "chat"}],
                "secteur": [{"valeur": "industrie generale", "score": 0.82, "source": "chat"}],
            },
            raw_form_payload={
                "nom_entreprise": "Atlas Industrie SARL",
                "ville_siege": "Casablanca",
            },
        )

        self.assertEqual(dialogue_state["org_name"]["value"], "Atlas Industrie SARL")
        self.assertEqual(dialogue_state["zone_implantation"]["value"], "Casablanca")
        self.assertEqual(dialogue_state["zone_cible"]["value"], "Tanger")
        self.assertTrue(priority_status["layer_1"]["is_complete"])

    def test_matching_contract_keeps_the_existing_ner_shaped_payload(self) -> None:
        """The richer state must still map back to the unchanged Matching contract."""
        dialogue_state, _ = build_dialogue_state_snapshot(
            current_state=None,
            entites_validees={
                "secteur": [{"valeur": "industrie generale", "score": 0.82, "source": "chat"}],
                "zone": [{"valeur": "Tanger", "score": 0.82, "source": "chat"}],
                "partenaire": [{"valeur": "distributeur", "score": 0.82, "source": "chat"}],
            },
            raw_form_payload={
                "nom_entreprise": "Atlas Industrie SARL",
                "certifications_requises": ["ISO 9001"],
            },
        )

        contract = build_matching_contract_from_dialogue_state(
            offre_id="offer-123",
            dialogue_state=dialogue_state,
            fallback_entities={},
        )

        self.assertEqual(contract["offre_id"], "offer-123")
        self.assertIn("entites", contract)
        self.assertEqual(contract["entites"]["secteur"][0]["valeur"], "industrie generale")
        self.assertEqual(contract["entites"]["zone"][0]["valeur"], "Tanger")
        self.assertEqual(contract["entites"]["partenaire"][0]["valeur"], "distributeur")
        self.assertEqual(contract["entites"]["org"][0]["valeur"], "Atlas Industrie SARL")
        self.assertEqual(contract["entites"]["certif"][0]["valeur"], "ISO 9001")


if __name__ == "__main__":
    unittest.main()
