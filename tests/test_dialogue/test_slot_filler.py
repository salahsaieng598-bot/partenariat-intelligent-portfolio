"""Unit tests for the Dialogue Step 4 slot filler."""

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
    / "slot_filler.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_slot_filler",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue slot filler module from {MODULE_PATH}")
dialogue_slot_filler = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_slot_filler
MODULE_SPEC.loader.exec_module(dialogue_slot_filler)

SlotFiller = dialogue_slot_filler.SlotFiller
merge_entity_payloads = dialogue_slot_filler.merge_entity_payloads
normalize_form_input = dialogue_slot_filler.normalize_form_input


class TestDialogueSlotFiller(unittest.TestCase):
    """Validate local extraction and normalization for dialogue inputs."""

    def setUp(self) -> None:
        """Create one filler instance reused across the tests."""
        self.slot_filler = SlotFiller()

    def test_extract_from_message_finds_core_matching_and_contract_signals(self) -> None:
        """A rich free-text message should populate several internal slots."""
        message = (
            "Nous sommes une PME du secteur logistique industrielle a Tanger. "
            "Nous cherchons un distributeur exclusif, avec ISO 9001, "
            "un budget de 500 000 MAD sur 24 mois et un NDA requis."
        )

        result = self.slot_filler.fill_slots(message=message)
        entities = result["entites_validees"]

        self.assertEqual(result["normalized_input"]["source"], "chat")
        self.assertEqual(entities["secteur"][0]["valeur"], "logistique industrielle")
        self.assertEqual(entities["zone"][0]["valeur"], "Tanger")
        self.assertEqual(entities["partenaire"][0]["valeur"], "distributeur")
        self.assertEqual(entities["certif"][0]["valeur"], "ISO 9001")
        self.assertEqual(entities["exclusivite"][0]["valeur"], "exclusif")
        self.assertEqual(entities["confidentialite"][0]["valeur"], "NDA requis")
        self.assertEqual(entities["montant"][0]["valeur"], "500 000 MAD")
        self.assertEqual(entities["duree"][0]["valeur"], "24 mois")
        self.assertTrue(result["description_brute"].startswith("Nous sommes"))

    def test_extract_from_message_supports_euro_budget_amounts(self) -> None:
        """Free-text budget extraction should also accept euro amounts."""
        message = (
            "Nous cherchons un distributeur en Europe avec un budget de "
            "800 000 EUR sur 24 mois."
        )

        result = self.slot_filler.fill_slots(message=message)
        entities = result["entites_validees"]

        self.assertEqual(entities["montant"][0]["valeur"], "800 000 EUR")
        self.assertEqual(entities["duree"][0]["valeur"], "24 mois")

    def test_extract_from_message_supports_europe_as_target_zone(self) -> None:
        """Broad regional targets such as Europe should be recognized as valid zones."""
        message = "Je cherche un distributeur en Europe pour mon entreprise."

        result = self.slot_filler.fill_slots(message=message)
        entities = result["entites_validees"]

        self.assertEqual(entities["zone"][0]["valeur"], "Europe")
        self.assertEqual(entities["partenaire"][0]["valeur"], "distributeur")

    def test_extract_from_message_detects_company_name_after_je_suis(self) -> None:
        """Operational turns like `Je suis Smart Automation Technology` should populate the org slot."""
        message = (
            "Je suis Smart Automation Technology, entreprise marocaine basee a Tanger. "
            "Nous recherchons un distributeur a Casablanca."
        )

        result = self.slot_filler.fill_slots(message=message)
        entities = result["entites_validees"]

        self.assertEqual(entities["org"][0]["valeur"], "Smart Automation Technology")
        self.assertEqual(entities["partenaire"][0]["valeur"], "distributeur")

    def test_fill_slots_normalizes_form_payload_into_the_same_entity_shape(self) -> None:
        """Website form input should produce the same `entites_validees` structure."""
        form_payload = {
            "nom_entreprise": "SARL Atlas Maroc",
            "secteur": "agroalimentaire",
            "zone_geographique": "Agadir",
            "type_partenaire": "fournisseur",
            "certifications": ["ISO 22000", "Bureau Veritas"],
            "budget": "300000 MAD",
            "confidentialite": True,
        }

        result = self.slot_filler.fill_slots(form_payload=form_payload)
        entities = result["entites_validees"]

        self.assertEqual(result["normalized_input"]["source"], "form")
        self.assertEqual(result["normalized_input"]["form_payload"]["org"], "SARL Atlas Maroc")
        self.assertEqual(entities["org"][0]["valeur"], "SARL Atlas Maroc")
        self.assertEqual(entities["secteur"][0]["score"], 0.95)
        self.assertEqual(entities["zone"][0]["valeur"], "Agadir")
        self.assertEqual(entities["partenaire"][0]["valeur"], "fournisseur")
        self.assertEqual(len(entities["certif"]), 2)
        self.assertEqual(entities["confidentialite"][0]["valeur"], "NDA requis")
        self.assertIn("Entreprise: SARL Atlas Maroc.", result["description_brute"])

    def test_fill_slots_combines_chat_and_form_inputs_and_deduplicates_values(self) -> None:
        """Chat and form input should merge cleanly into one normalized payload."""
        message = "Nous cherchons un distributeur a Casablanca."
        form_payload = {
            "zone": "Casablanca",
            "type_partenaire": "distributeur",
            "secteur": "informatique et IT",
        }

        result = self.slot_filler.fill_slots(message=message, form_payload=form_payload)
        entities = result["entites_validees"]

        self.assertEqual(result["normalized_input"]["source"], "chat_and_form")
        self.assertEqual(len(entities["zone"]), 1)
        self.assertEqual(entities["zone"][0]["valeur"], "Casablanca")
        self.assertEqual(entities["zone"][0]["score"], 0.95)
        self.assertEqual(len(entities["partenaire"]), 1)
        self.assertEqual(entities["secteur"][0]["valeur"], "informatique et IT")

    def test_advisory_question_stays_neutral_for_slot_extraction(self) -> None:
        """A general NDA question should not create contract slots by itself."""
        result = self.slot_filler.fill_slots(message="Qu'est-ce qu'un NDA ?")

        self.assertEqual(result["entites_validees"]["certif"], [])
        self.assertEqual(result["entites_validees"]["confidentialite"], [])

    def test_short_keywords_do_not_match_inside_unrelated_words(self) -> None:
        """Very short sector keywords such as `IT` should respect token boundaries."""
        result = self.slot_filler.fill_slots(
            message="Expliquez-moi un NDA et ensuite aidez-moi a trouver un distributeur a Tanger."
        )

        self.assertEqual(result["entites_validees"]["secteur"], [])
        self.assertEqual(result["entites_validees"]["zone"][0]["valeur"], "Tanger")
        self.assertEqual(result["entites_validees"]["partenaire"][0]["valeur"], "distributeur")

    def test_english_greeting_does_not_fake_the_it_sector(self) -> None:
        """An English greeting containing the word `it` must not become an IT-sector offer."""
        result = self.slot_filler.fill_slots(message="Hy how is it going today?")

        self.assertEqual(result["entites_validees"]["secteur"], [])
        self.assertEqual(result["entites_validees"]["partenaire"], [])
        self.assertEqual(result["entites_validees"]["zone"], [])

    def test_normalize_form_input_maps_aliases_and_ignores_unknown_fields(self) -> None:
        """Raw form keys should be canonicalized before slot extraction."""
        raw_form = {
            "zone géographique": "Rabat",
            "partner-type": "joint venture",
            "unknown_field": "ignore me",
        }

        normalized = normalize_form_input(raw_form)

        self.assertEqual(normalized, {"zone": "Rabat", "partenaire": "joint venture"})

    def test_merge_entity_payloads_keeps_the_highest_score_for_duplicates(self) -> None:
        """Merging should preserve one value per field and keep the best score."""
        merged = merge_entity_payloads(
            {
                "zone": [{"valeur": "Tanger", "score": 0.82, "source": "chat"}],
                "secteur": [],
                "nace": [],
                "certif": [],
                "taille": [],
                "partenaire": [],
                "org": [],
                "montant": [],
                "duree": [],
                "obligation": [],
                "exclusivite": [],
                "confidentialite": [],
            },
            {
                "zone": [{"valeur": "Tanger", "score": 0.95, "source": "form"}],
                "secteur": [],
                "nace": [],
                "certif": [],
                "taille": [],
                "partenaire": [],
                "org": [],
                "montant": [],
                "duree": [],
                "obligation": [],
                "exclusivite": [],
                "confidentialite": [],
            },
        )

        self.assertEqual(merged["zone"], [{"valeur": "Tanger", "score": 0.95, "source": "form"}])

    def test_short_sector_reply_accepts_industrial_variants(self) -> None:
        """Short follow-up answers like `industriel` should fill the sector slot."""
        for reply in ("industriel", "Industruelle", "industrual", "indusruel"):
            with self.subTest(reply=reply):
                result = self.slot_filler.fill_slots(message=reply)
                self.assertEqual(result["entites_validees"]["secteur"][0]["valeur"], "industrie generale")

    def test_partner_extraction_accepts_franchisseur_variant(self) -> None:
        """Common franchise-related variants should fill the partner slot."""
        result = self.slot_filler.fill_slots(message="Je cherche un franchisseur a Tanger.")

        self.assertEqual(result["entites_validees"]["partenaire"][0]["valeur"], "franchise")
        self.assertEqual(result["entites_validees"]["zone"][0]["valeur"], "Tanger")

    def test_fill_slots_requires_at_least_one_non_empty_input(self) -> None:
        """Completely empty turns should fail fast instead of creating noise."""
        with self.assertRaisesRegex(ValueError, "At least one non-empty message or form payload"):
            self.slot_filler.fill_slots(message="   ", form_payload={})


if __name__ == "__main__":
    unittest.main()
