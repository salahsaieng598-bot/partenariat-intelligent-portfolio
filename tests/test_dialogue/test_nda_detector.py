"""Unit tests for the Dialogue Step 6 contractual signal detector."""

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
    / "nda_detector.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_nda_detector",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue NDA detector module from {MODULE_PATH}")
dialogue_nda_detector = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_nda_detector
MODULE_SPEC.loader.exec_module(dialogue_nda_detector)

detecter_signaux_contractuels = dialogue_nda_detector.detecter_signaux_contractuels


class TestDialogueNDADetector(unittest.TestCase):
    """Validate confidentiality and exclusivity detection rules."""

    def test_detector_flags_both_signals_from_text_only(self) -> None:
        """Free-text wording alone should be enough to trigger both flags."""
        result = detecter_signaux_contractuels(
            "Nous partagerons des projections financières confidentielles "
            "dans le cadre d'une exclusivité territoriale sur le Maghreb."
        )

        self.assertTrue(result["nda_required"])
        self.assertTrue(result["exclusivity_detected"])
        self.assertIn("NDA", result["message_nda"])
        self.assertIn("exclusivité", result["message_exclusivite"])

    def test_detector_uses_entity_payload_when_text_is_neutral(self) -> None:
        """Entity memory should still trigger the correct signals without keywords."""
        payload = {
            "entites_validees": {
                "confidentialite": [{"valeur": "NDA requis", "score": 0.93}],
                "exclusivite": [{"valeur": "exclusif", "score": 0.88}],
            }
        }

        result = detecter_signaux_contractuels("Texte neutre sans mot-cle particulier.", payload)

        self.assertTrue(result["nda_required"])
        self.assertTrue(result["exclusivity_detected"])

    def test_detector_accepts_ner_shaped_entities_payload(self) -> None:
        """The detector should work with the canonical `entites` contract too."""
        payload = {
            "entites": {
                "confidentialite": [{"valeur": "confidentialite", "score": 0.74}],
                "exclusivite": [],
            }
        }

        result = detecter_signaux_contractuels("", payload)

        self.assertTrue(result["nda_required"])
        self.assertFalse(result["exclusivity_detected"])
        self.assertIsNotNone(result["message_nda"])
        self.assertIsNone(result["message_exclusivite"])

    def test_detector_ignores_bare_advisory_nda_question(self) -> None:
        """A question about NDA meaning should not be treated as a real NDA signal."""
        result = detecter_signaux_contractuels("Expliquez-moi un NDA avant de parler du dossier.")

        self.assertFalse(result["nda_required"])
        self.assertFalse(result["exclusivity_detected"])
        self.assertIsNone(result["message_nda"])

    def test_detector_returns_clean_false_flags_when_nothing_is_detected(self) -> None:
        """The absence of text or entity signals should keep both flags off."""
        result = detecter_signaux_contractuels(
            "Nous recherchons un distributeur dans la region de Tanger."
        )

        self.assertFalse(result["nda_required"])
        self.assertFalse(result["exclusivity_detected"])
        self.assertIsNone(result["message_nda"])
        self.assertIsNone(result["message_exclusivite"])


if __name__ == "__main__":
    unittest.main()
