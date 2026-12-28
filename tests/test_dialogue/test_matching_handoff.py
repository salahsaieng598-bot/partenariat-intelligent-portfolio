"""Non-regression tests for the Offre -> Matching handoff fidelity.

The Matching payload must carry the partner the user *asked for* (requirement
side), not the requester's own profile. These tests pin the field-by-field
semantics of `build_matching_entites_from_dialogue_state` so the company vs
partner distinction can never silently flatten again.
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

PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


schema_module = _load("handoff_dialogue_schema", PIPELINE_DIR / "dialogue_schema.py")
mapper_module = _load("handoff_contract_mapper", PIPELINE_DIR / "contract_mapper.py")

build_empty_dialogue_state = schema_module.build_empty_dialogue_state
build_matching_entites_from_dialogue_state = (
    mapper_module.build_matching_entites_from_dialogue_state
)


def _state(**values: Any) -> dict[str, dict[str, Any]]:
    """Build a dialogue state with the given field values set."""
    state = build_empty_dialogue_state()
    for field, value in values.items():
        state[field]["value"] = value
        state[field]["score"] = 0.95
        state[field]["source"] = "form"
    return state


def _values(entites: dict[str, list[dict[str, Any]]], family: str) -> list[str]:
    return [str(entity["valeur"]) for entity in entites.get(family, [])]


class MatchingHandoffFidelity(unittest.TestCase):
    """The Matching entities must reflect the partner requirement, not the requester."""

    def test_secteur_comes_from_partner_requirement_not_company(self) -> None:
        state = _state(
            secteur_activite="logistique industrielle",
            exigences_sectorielles_partenaire="agroalimentaire export",
            type_partenaire_recherche="distributeur",
            zone_cible="Casablanca",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        self.assertEqual(_values(entites, "secteur"), ["agroalimentaire export"])
        self.assertNotIn("logistique industrielle", _values(entites, "secteur"))

    def test_secteur_falls_back_to_company_sector_when_no_requirement(self) -> None:
        state = _state(
            secteur_activite="logistique industrielle",
            type_partenaire_recherche="distributeur",
            zone_cible="Casablanca",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        # No explicit partner-sector requirement -> company sector as a soft signal.
        self.assertEqual(_values(entites, "secteur"), ["logistique industrielle"])

    def test_secteur_absence_sentinel_falls_back_to_company(self) -> None:
        state = _state(
            secteur_activite="logistique industrielle",
            exigences_sectorielles_partenaire="Aucune exigence sectorielle specifique",
            type_partenaire_recherche="distributeur",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        self.assertEqual(_values(entites, "secteur"), ["logistique industrielle"])

    def test_certif_comes_from_required_partner_certs_not_company(self) -> None:
        state = _state(
            certifications_entreprise=["ISO 9001"],
            certifications_requises_partenaire=["ISO 22000", "HACCP"],
        )
        entites = build_matching_entites_from_dialogue_state(state)
        self.assertEqual(set(_values(entites, "certif")), {"ISO 22000", "HACCP"})
        self.assertNotIn("ISO 9001", _values(entites, "certif"))

    def test_company_certs_never_leak_into_matching(self) -> None:
        state = _state(certifications_entreprise=["ISO 9001", "ISO 14001"])
        entites = build_matching_entites_from_dialogue_state(state)
        # No partner cert requirement -> no certif signal at all (no company leak).
        self.assertEqual(_values(entites, "certif"), [])

    def test_certif_absence_sentinel_yields_no_requirement(self) -> None:
        state = _state(
            certifications_requises_partenaire="Aucune certification requise",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        self.assertEqual(_values(entites, "certif"), [])

    def test_certif_is_separated_from_confidentiality_for_legacy_offer(self) -> None:
        """Reopened polluted offers must still send a canonical certification."""
        state = _state(
            certifications_requises_partenaire=(
                "ISO 9001. Confidentialité : oui, des informations sensibles seront partagées"
            ),
        )

        entites = build_matching_entites_from_dialogue_state(state)

        self.assertEqual(_values(entites, "certif"), ["ISO 9001"])

    def test_taille_uses_explicit_preference_only(self) -> None:
        # An explicit partner-size preference drives the C3 size filter.
        with_pref = _state(
            preference_taille_partenaire="PME 50-250 salaries",
            taille_effectif="800",
        )
        entites = build_matching_entites_from_dialogue_state(with_pref)
        self.assertEqual(_values(entites, "taille"), ["PME 50-250 salaries"])

        # With NO explicit preference, the requester's OWN size must NOT leak in:
        # taille is a C3 hard filter and would otherwise shrink recall silently.
        without_pref = _state(taille_effectif="120")
        entites_fallback = build_matching_entites_from_dialogue_state(without_pref)
        self.assertEqual(_values(entites_fallback, "taille"), [])

    def test_zone_and_partenaire_are_requirement_side(self) -> None:
        state = _state(
            zone_implantation="Tanger",
            zone_cible="Casablanca",
            type_partenaire_recherche="distributeur",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        self.assertEqual(_values(entites, "zone"), ["Casablanca"])
        self.assertNotIn("Tanger", _values(entites, "zone"))
        self.assertEqual(_values(entites, "partenaire"), ["distributeur"])

    def test_company_only_fields_excluded_from_matching(self) -> None:
        state = _state(
            org_name="TransAtlas Logistics SARL",
            budget_partenariat_mad="12000000 MAD",
            duree_partenariat="3 ans",
            obligations_particulieres="Reporting trimestriel",
            exclusivite_partenariat="Exclusivite zone nord",
            type_partenaire_recherche="distributeur",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        # Matching consumes only secteur/nace/certif/zone/taille/partenaire.
        self.assertEqual(
            set(entites.keys()) - {"secteur", "nace", "certif", "zone", "taille", "partenaire"},
            set(),
        )
        self.assertNotIn("montant", entites)
        self.assertNotIn("org", entites)
        self.assertNotIn("duree", entites)

    def test_nace_preserved_from_ner_fallback(self) -> None:
        state = _state(type_partenaire_recherche="distributeur")
        ner_entities = {
            "nace": [{"valeur": "46.39", "score": 0.91, "source": "ner"}],
            "secteur": [{"valeur": "company noise", "score": 0.8}],
        }
        entites = build_matching_entites_from_dialogue_state(state, ner_entities)
        self.assertEqual(_values(entites, "nace"), ["46.39"])

    def test_ner_fallback_used_only_when_dialogue_silent(self) -> None:
        # Dialogue has the partner type; NER also proposes a (different) one.
        state = _state(type_partenaire_recherche="distributeur")
        ner_entities = {"partenaire": [{"valeur": "fournisseur", "score": 0.9}]}
        entites = build_matching_entites_from_dialogue_state(state, ner_entities)
        # The dialogue requirement wins; the NER value is not appended.
        self.assertEqual(_values(entites, "partenaire"), ["distributeur"])

    def test_requirement_values_pass_matching_confidence_threshold(self) -> None:
        state = _state(
            exigences_sectorielles_partenaire="agroalimentaire",
            zone_cible="Casablanca",
        )
        entites = build_matching_entites_from_dialogue_state(state)
        for family in ("secteur", "zone"):
            for entity in entites[family]:
                self.assertGreaterEqual(float(entity["score"]), 0.70)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
