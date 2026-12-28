"""Unit tests for the Dialogue Step 2 completeness validator."""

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
    / "completude_validator.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_completude_validator",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue validator module from {MODULE_PATH}")
dialogue_completude_validator = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_completude_validator
MODULE_SPEC.loader.exec_module(dialogue_completude_validator)

CONFIDENCE_THRESHOLD = dialogue_completude_validator.CONFIDENCE_THRESHOLD
FIELDS_BASS = dialogue_completude_validator.FIELDS_BASS
FIELDS_DOCGEN = dialogue_completude_validator.FIELDS_DOCGEN
FIELDS_MATCHING = dialogue_completude_validator.FIELDS_MATCHING
champs_manquants = dialogue_completude_validator.champs_manquants
est_pret_pour_pipeline = dialogue_completude_validator.est_pret_pour_pipeline
get_required_fields = dialogue_completude_validator.get_required_fields


class TestDialogueCompletudeValidator(unittest.TestCase):
    """Validate required-field rules for dialogue downstream readiness."""

    def test_required_field_sets_match_the_spec(self) -> None:
        """The exported field lists should stay aligned with the specification."""
        self.assertEqual(FIELDS_MATCHING, ("secteur", "zone", "partenaire"))
        self.assertEqual(
            FIELDS_BASS,
            ("secteur", "zone", "taille", "certif", "partenaire"),
        )
        self.assertEqual(FIELDS_DOCGEN, ("org", "zone", "duree", "montant"))

    def test_matching_missing_fields_follow_the_ner_payload_contract(self) -> None:
        """Low-confidence or absent fields should be reported as missing."""
        payload = {
            "offre_id": "offre-1",
            "entites": {
                "secteur": [{"valeur": "logistique", "score": 0.91}],
                "zone": [{"valeur": "Tanger", "score": 0.68}],
                "partenaire": [],
            },
        }

        missing = champs_manquants(payload, pipeline="matching")

        self.assertEqual(missing, ["zone", "partenaire"])

    def test_validator_accepts_dialogue_internal_validated_entities_shape(self) -> None:
        """Dialogue slot memory should be reusable before the final NER handoff."""
        payload = {
            "entites_validees": {
                "org": [{"valeur": "Atlas Maroc", "score": 0.92}],
                "zone": [{"valeur": "Casablanca", "score": 0.90}],
                "duree": [{"valeur": "12 mois", "score": 0.77}],
                "montant": [{"valeur": "300000 MAD", "score": 0.81}],
            }
        }

        self.assertEqual(champs_manquants(payload, pipeline="docgen"), [])
        self.assertTrue(est_pret_pour_pipeline(payload, pipeline="docgen"))

    def test_validator_accepts_a_direct_entities_mapping(self) -> None:
        """Callers may pass the nested entity container directly."""
        entities = {
            "secteur": [{"valeur": "industrie metallique", "score": 0.88}],
            "zone": [{"valeur": "Fes", "score": 0.85}],
            "taille": [{"valeur": "80 employes", "score": 0.72}],
            "certif": [{"valeur": "ISO 9001", "score": 0.95}],
            "partenaire": [{"valeur": "sous-traitant", "score": 0.81}],
        }

        self.assertEqual(champs_manquants(entities, pipeline="bass"), [])

    def test_unsupported_pipeline_raises_a_clear_error(self) -> None:
        """Unknown pipeline names should fail loudly during integration."""
        with self.assertRaisesRegex(ValueError, "Unsupported pipeline"):
            get_required_fields("score_explanation")

    def test_invalid_payload_shape_raises_a_clear_error(self) -> None:
        """Invalid payloads should not silently pretend to be complete."""
        with self.assertRaisesRegex(ValueError, "Payload must contain"):
            champs_manquants({"offre_id": "offre-2"}, pipeline="matching")

    def test_threshold_can_be_overridden_for_targeted_tests(self) -> None:
        """The helper should allow explicit threshold overrides when needed."""
        payload = {
            "entites": {
                "secteur": [{"valeur": "agroalimentaire", "score": 0.69}],
                "zone": [{"valeur": "Agadir", "score": 0.71}],
                "partenaire": [{"valeur": "distributeur", "score": 0.90}],
            }
        }

        default_missing = champs_manquants(payload, pipeline="matching")
        relaxed_missing = champs_manquants(
            payload,
            pipeline="matching",
            confidence_threshold=0.65,
        )

        self.assertEqual(default_missing, ["secteur"])
        self.assertEqual(relaxed_missing, [])
        self.assertEqual(CONFIDENCE_THRESHOLD, 0.70)


if __name__ == "__main__":
    unittest.main()
