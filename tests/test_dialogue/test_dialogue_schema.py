"""Unit tests for the richer dialogue-state schema and priority layers."""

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
    / "dialogue_schema.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_schema_module",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load dialogue schema module from {MODULE_PATH}")
dialogue_schema_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_schema_module
MODULE_SPEC.loader.exec_module(dialogue_schema_module)

PRIORITY_GROUPS = dialogue_schema_module.PRIORITY_GROUPS
COMPANY_PROFILE_FIELDS = dialogue_schema_module.COMPANY_PROFILE_FIELDS
COUNTERPARTY_PROFILE_FIELDS = dialogue_schema_module.COUNTERPARTY_PROFILE_FIELDS
DOCUMENT_CONTEXT_FIELDS = dialogue_schema_module.DOCUMENT_CONTEXT_FIELDS
PARTNERSHIP_REQUIREMENT_FIELDS = dialogue_schema_module.PARTNERSHIP_REQUIREMENT_FIELDS
MATCHING_REQUIREMENT_FIELDS = dialogue_schema_module.MATCHING_REQUIREMENT_FIELDS
DUAL_PERSPECTIVE_FIELD_FAMILIES = dialogue_schema_module.DUAL_PERSPECTIVE_FIELD_FAMILIES
build_empty_dialogue_state = dialogue_schema_module.build_empty_dialogue_state
build_priority_status = dialogue_schema_module.build_priority_status
get_fields_for_bucket = dialogue_schema_module.get_fields_for_bucket
get_dialogue_field_definition = dialogue_schema_module.get_dialogue_field_definition
split_dialogue_state_by_bucket = dialogue_schema_module.split_dialogue_state_by_bucket


class TestDialogueSchema(unittest.TestCase):
    """Validate the richer 22-field dialogue schema foundations."""

    def test_empty_dialogue_state_contains_the_expected_layer_one_fields(self) -> None:
        """ORG plus the matching trio should appear in layer 1."""
        dialogue_state = build_empty_dialogue_state()

        self.assertIn("org_name", dialogue_state)
        self.assertIn("secteur_activite", dialogue_state)
        self.assertIn("type_partenaire_recherche", dialogue_state)
        self.assertIn("zone_cible", dialogue_state)
        self.assertEqual(
            PRIORITY_GROUPS["layer_1"]["fields"],
            (
                "org_name",
                "secteur_activite",
                "type_partenaire_recherche",
                "zone_cible",
            ),
        )

    def test_priority_status_tracks_completion_per_layer(self) -> None:
        """Layer completion should be computed independently from the richer state."""
        dialogue_state = build_empty_dialogue_state()
        dialogue_state["org_name"]["value"] = "Atlas Industrie"
        dialogue_state["secteur_activite"]["value"] = "industrie generale"
        dialogue_state["type_partenaire_recherche"]["value"] = "distributeur"
        dialogue_state["zone_cible"]["value"] = "Tanger"

        status = build_priority_status(dialogue_state)

        self.assertTrue(status["layer_1"]["is_complete"])
        self.assertEqual(status["layer_1"]["missing_fields"], [])
        self.assertFalse(status["layer_2"]["is_complete"])
        self.assertIn("description_activite", status["layer_2"]["missing_fields"])

    def test_bucket_groups_keep_company_and_partner_perspectives_separate(self) -> None:
        """Requester fields and partner requirements should not share one bucket."""
        self.assertIn("secteur_activite", COMPANY_PROFILE_FIELDS)
        self.assertIn("type_partenaire_recherche", PARTNERSHIP_REQUIREMENT_FIELDS)
        self.assertIn("exigences_sectorielles_partenaire", MATCHING_REQUIREMENT_FIELDS)
        self.assertNotIn("taille_effectif", MATCHING_REQUIREMENT_FIELDS)
        self.assertEqual(
            DUAL_PERSPECTIVE_FIELD_FAMILIES["taille"],
            ("taille_effectif", "preference_taille_partenaire"),
        )

    def test_questions_make_the_perspective_explicit(self) -> None:
        """Questions should say whether they refer to the company or the partner."""
        secteur_question = get_dialogue_field_definition("secteur_activite").question
        certif_question = get_dialogue_field_definition(
            "certifications_requises_partenaire"
        ).question

        self.assertIn("votre entreprise", secteur_question.lower())
        self.assertIn("partenaire", certif_question.lower())

    def test_split_dialogue_state_by_bucket_returns_all_clean_sections(self) -> None:
        """Bucket snapshots should isolate requester, partner, and document contexts."""
        dialogue_state = build_empty_dialogue_state()
        dialogue_state["org_name"]["value"] = "Atlas Industrie"
        dialogue_state["zone_cible"]["value"] = "Tanger"
        dialogue_state["counterparty_name"]["value"] = "EuroFrost Distribution"
        dialogue_state["submission_deadline"]["value"] = "31 juillet 2026"

        bucketed_state = split_dialogue_state_by_bucket(dialogue_state)

        self.assertEqual(
            tuple(bucketed_state.keys()),
            (
                "company_profile",
                "partnership_requirements",
                "counterparty_profile",
                "document_context",
            ),
        )
        self.assertIn("org_name", bucketed_state["company_profile"])
        self.assertIn("zone_cible", bucketed_state["partnership_requirements"])
        self.assertIn("counterparty_name", bucketed_state["counterparty_profile"])
        self.assertIn("submission_deadline", bucketed_state["document_context"])
        self.assertEqual(
            get_fields_for_bucket("company_profile"),
            COMPANY_PROFILE_FIELDS,
        )
        self.assertEqual(
            get_fields_for_bucket("counterparty_profile"),
            COUNTERPARTY_PROFILE_FIELDS,
        )
        self.assertEqual(
            get_fields_for_bucket("document_context"),
            DOCUMENT_CONTEXT_FIELDS,
        )


if __name__ == "__main__":
    unittest.main()
