"""Unit tests for the Matching C3 business-rule elimination layer."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "c3_rules.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_c3_rules", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching C3 module from {MODULE_PATH}")
matching_c3_rules = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_c3_rules
MODULE_SPEC.loader.exec_module(matching_c3_rules)

C3Decision = matching_c3_rules.C3Decision
MatchingBusinessRules = matching_c3_rules.MatchingBusinessRules
PARTNERSHIP_SIZE_THRESHOLDS = matching_c3_rules.PARTNERSHIP_SIZE_THRESHOLDS


class TestMatchingBusinessRules(unittest.TestCase):
    """Validate the hard-elimination rules of the C3 layer."""

    def setUp(self) -> None:
        """Create one reusable base profile for the rule tests."""
        self.rules = MatchingBusinessRules()
        self.base_profile = {
            "profil_id": "id_1",
            "org": "Atlas Flux Exemple",
            "statut": "actif",
            "zones": ["Tanger", "Casablanca"],
            "taille": {
                "effectif": 100,
                "ca_mad": 20_000_000,
                "categorie": "PME",
            },
            "types_partenariat": ["sous-traitant", "distributeur"],
            "certifications": ["ISO 9001", "HACCP"],
        }

    def test_inactive_status_eliminates_the_profile(self) -> None:
        """An inactive company should always fail the C3 layer immediately."""
        profile = dict(self.base_profile)
        profile["statut"] = "radié"

        decision = self.rules.evaluate_profile(profile, {})

        self.assertIsInstance(decision, C3Decision)
        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "statut_inactif")

    def test_maghreb_zone_acts_as_broad_compatibility(self) -> None:
        """A profile covering Maghreb should pass a narrower offer-zone request."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Casablanca", "Maghreb"]
        entites = {
            "zone": [{"valeur": "Tanger", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertTrue(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "ok")

    def test_incompatible_zone_eliminates_the_profile(self) -> None:
        """A profile with no direct or compatible geographic overlap should fail."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Oujda"]
        entites = {
            "zone": [{"valeur": "Tanger", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "zone_incompatible")

    def test_composite_offer_zone_is_evaluated_as_multiple_locations(self) -> None:
        """`Marrakech et Agadir` must not be treated as one unknown city label."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Marrakech"]
        entites = {
            "zone": [{"valeur": "Marrakech et Agadir", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertTrue(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "ok")

    def test_composite_local_zone_still_excludes_known_foreign_profile(self) -> None:
        """Splitting a local multi-zone request must preserve the country guard."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Marrakech", "Maghreb"]
        profile["pays"] = "Portugal"
        entites = {
            "zone": [{"valeur": "Marrakech et Agadir", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "zone_incompatible")

    def test_known_foreign_profile_is_eliminated_for_local_moroccan_offer(self) -> None:
        """A foreign profile should not pass a city-level Moroccan search by default."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Casablanca", "Maghreb"]
        profile["country"] = "Côte d'Ivoire"
        entites = {
            "zone": [{"valeur": "Casablanca", "score": 0.95}],
            "partenaire": [{"valeur": "distributeur", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "zone_incompatible")

    def test_fixture_pays_field_eliminates_foreign_profile_for_local_offer(self) -> None:
        """The French country key used by real fixtures must enforce the same rule."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Casablanca", "Maghreb"]
        profile["pays"] = "Côte d’Ivoire"
        entites = {
            "zone": [{"valeur": "Casablanca", "score": 0.95}],
            "partenaire": [{"valeur": "distributeur", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "zone_incompatible")

    def test_unknown_country_keeps_local_zone_match_eligible(self) -> None:
        """Legacy profiles without country metadata should remain eligible when zones match."""
        profile = dict(self.base_profile)
        profile["zones"] = ["Casablanca", "Maghreb"]
        profile["country"] = None
        entites = {
            "zone": [{"valeur": "Casablanca", "score": 0.95}],
            "partenaire": [{"valeur": "distributeur", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_required_certification_eliminates_non_compliant_profile(self) -> None:
        """An explicit certification requirement is a hard C3 constraint."""
        profile = dict(self.base_profile)
        profile["certifications"] = ["ISO 27001"]
        entites = {
            "certif": [{"valeur": "ISO 9001", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "certification_requise_absente")

    def test_contaminated_certification_requirement_is_salvaged(self) -> None:
        """Legacy confidentiality prose must not disable the ISO hard filter."""
        entites = {
            "certif": [
                {
                    "valeur": "ISO 9001. Confidentialité : oui, partage sensible",
                    "score": 0.95,
                }
            ],
        }

        decision = self.rules.evaluate_profile(self.base_profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_low_confidence_certification_does_not_activate_filter(self) -> None:
        """Uncertain NER certification evidence must not hard-eliminate profiles."""
        profile = dict(self.base_profile)
        profile["certifications"] = []
        entites = {
            "certif": [{"valeur": "ISO 9001", "score": 0.40}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_partnership_alias_matches_the_profile_type(self) -> None:
        """Offer wording like `sous-traitance industrielle` should map correctly."""
        entites = {
            "partenaire": [{"valeur": "sous-traitance industrielle", "score": 0.96}],
        }

        decision = self.rules.evaluate_profile(self.base_profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_revendeur_maps_to_distributeur(self) -> None:
        """`revendeur` (reseller) must map to the canonical `distributeur` type.

        Regression for the live "Apres C3 = 0" failure: an offer asking for a
        `revendeur` previously matched no candidate and was eliminated by C3.
        """
        self.assertEqual(self.rules._normalize_partnership_type("revendeur"), "distributeur")
        entites = {
            "partenaire": [{"valeur": "revendeur", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(self.base_profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_integrateur_matches_profile_integration_variants(self) -> None:
        """Integrator wording must match the variants used by account profiles."""
        entites = {
            "partenaire": [{"valeur": "intégrateur", "score": 0.95}],
        }

        for profile_type in (
            "intégration",
            "intégration industrielle",
            "intégrateur logiciel",
            "intégrateurs industriels",
        ):
            with self.subTest(profile_type=profile_type):
                profile = dict(self.base_profile)
                profile["types_partenariat"] = [profile_type]
                decision = self.rules.evaluate_profile(profile, entites)
                self.assertTrue(decision.passed_c3)
                self.assertEqual(decision.raison_c3, "ok")

    def test_fournisseur_matches_supplier_profile_variants(self) -> None:
        """Supplier wording must resolve to the explicit C3 supplier family."""
        self.assertEqual(PARTNERSHIP_SIZE_THRESHOLDS["fournisseur"], 0.10)
        entites = {
            "partenaire": [{"valeur": "fournisseur technique", "score": 0.95}],
        }

        for profile_type in (
            "fournisseur",
            "fournisseur industriel",
            "fournisseur local",
        ):
            with self.subTest(profile_type=profile_type):
                profile = dict(self.base_profile)
                profile["types_partenariat"] = [profile_type]
                decision = self.rules.evaluate_profile(profile, entites)
                self.assertTrue(decision.passed_c3)
                self.assertEqual(decision.raison_c3, "ok")

    def test_size_threshold_changes_with_partnership_type(self) -> None:
        """The same size gap can pass for subcontracting and fail for co-production."""
        profile = dict(self.base_profile)
        profile["taille"] = {
            "effectif": 100,
            "ca_mad": 20_000_000,
            "categorie": "PME",
        }
        profile["types_partenariat"] = ["sous-traitant", "co-fabricant"]

        subcontracting_entites = {
            "partenaire": [{"valeur": "sous-traitance industrielle", "score": 0.95}],
            "taille": [{"valeur": "5", "score": 0.95}],
        }
        cofabrication_entites = {
            "partenaire": [{"valeur": "co-production", "score": 0.95}],
            "taille": [{"valeur": "5", "score": 0.95}],
        }

        subcontracting_decision = self.rules.evaluate_profile(profile, subcontracting_entites)
        cofabrication_decision = self.rules.evaluate_profile(profile, cofabrication_entites)

        self.assertTrue(subcontracting_decision.passed_c3)
        self.assertFalse(cofabrication_decision.passed_c3)
        self.assertEqual(cofabrication_decision.raison_c3, "taille_trop_asymetrique")

    def test_missing_availability_field_does_not_eliminate_in_v1(self) -> None:
        """Profiles without the field should pass because the current schema omits it."""
        entites = {
            "zone": [{"valeur": "Tanger", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(self.base_profile, entites)

        self.assertTrue(decision.passed_c3)

    def test_explicit_unavailability_eliminates_the_profile(self) -> None:
        """Profiles marked as unavailable should fail even if other rules pass."""
        profile = dict(self.base_profile)
        profile["disponibilite"] = "indisponible"
        entites = {
            "zone": [{"valeur": "Tanger", "score": 0.95}],
        }

        decision = self.rules.evaluate_profile(profile, entites)

        self.assertFalse(decision.passed_c3)
        self.assertEqual(decision.raison_c3, "profil_indisponible")

    def test_low_confidence_entities_do_not_trigger_hard_elimination(self) -> None:
        """Low-confidence entities should be ignored to avoid false eliminations."""
        entites = {
            "zone": [{"valeur": "Oujda", "score": 0.40}],
            "partenaire": [{"valeur": "co-production", "score": 0.30}],
            "taille": [{"valeur": "2", "score": 0.20}],
        }

        decision = self.rules.evaluate_profile(self.base_profile, entites)

        self.assertTrue(decision.passed_c3)


if __name__ == "__main__":
    unittest.main()
