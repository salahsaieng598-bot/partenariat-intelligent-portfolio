"""Tests for the public RFP artifact exposure (spec 3.3 / P0-P1).

An RFP generated for a published offer must be exposed publicly with the offer
(`has_public_rfp`), consultable via a public endpoint, and stripped of the internal
`REVISION REQUISE` banner. Unpublished offers expose nothing publicly.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "state_manager.py"
_SPEC = importlib.util.spec_from_file_location("rfp_public_state_manager", _PATH)
_MOD = importlib.util.module_from_spec(_SPEC)  # type: ignore[arg-type]
sys.modules[_SPEC.name] = _MOD  # type: ignore[union-attr]
_SPEC.loader.exec_module(_MOD)  # type: ignore[union-attr]
SQLiteStateManager = _MOD.SQLiteStateManager


def _slot(value: Any) -> dict[str, Any]:
    return {"value": value, "score": 0.95, "source": "chat", "question": None}


RFP_TEXT = "REVISION REQUISE\n\nAPPEL D'OFFRES\nObjet: recherche d'un revendeur a Fes.\n"


class RfpPublicArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.mgr = SQLiteStateManager(db_path=Path(self._tmp.name) / "rfp.sqlite3")
        self.addCleanup(self.mgr.close)
        self.mgr.upsert_owner_enterprise_profile(
            enterprise_id="account:atlas",
            owner_user_id="u1",
            company_name="Atlas Bridge Distribution",
            country="Maroc",
            city_region="Casablanca",
            primary_sector="distribution",
        )

    def _seed_offer_with_rfp(self, *, publish: bool) -> str:
        self.mgr.create_session(
            session_id="s1",
            offre_id="o1",
            owner_user_id="u1",
            owner_enterprise_id="account:atlas",
            owner_company_name="Atlas Bridge Distribution",
            owner_email="owner@atlas.ma",
        )
        self.mgr.update_session(
            "s1",
            {
                "state": "complete",
                "conversation_turns": 2,
                "review_summary": "Synthese interne priorite formation confidentielle",
                "dialogue_state": {
                    "org_name": _slot("Atlas Bridge Distribution"),
                    "type_partenaire_recherche": _slot("revendeur"),
                    "zone_cible": _slot("Fes"),
                    "secteur_activite": _slot("distribution"),
                },
                "docgen_result": {
                    "doc_type": "RFP",
                    "document": RFP_TEXT,
                    "clauses_used": 2,
                },
            },
        )
        if publish:
            self.mgr.publish_offer("o1", owner_user_id="u1")
        return "o1"

    def test_published_offer_exposes_public_rfp_flag(self) -> None:
        self._seed_offer_with_rfp(publish=True)
        detail = self.mgr.get_public_offer_detail("o1")
        self.assertIsNotNone(detail)
        self.assertTrue(detail["has_public_rfp"])
        # Public detail never leaks the internal synthesis.
        self.assertIsNone(detail["review_summary"])
        self.assertEqual(detail["requester_enterprise_id"], "account:atlas")

    def test_public_rfp_document_is_served_without_revision_banner(self) -> None:
        self._seed_offer_with_rfp(publish=True)
        doc = self.mgr.get_public_offer_document("o1", doc_type="RFP")
        self.assertIsNotNone(doc)
        self.assertFalse(doc["document_text"].upper().startswith("REVISION REQUISE"))
        self.assertIn("APPEL D'OFFRES", doc["document_text"])

    def test_unpublished_offer_has_no_public_detail_or_rfp(self) -> None:
        self._seed_offer_with_rfp(publish=False)
        self.assertIsNone(self.mgr.get_public_offer_detail("o1"))
        self.assertIsNone(self.mgr.get_public_offer_document("o1", doc_type="RFP"))

    def test_owner_side_keeps_documents_and_rfp_flag(self) -> None:
        self._seed_offer_with_rfp(publish=True)
        owned = self.mgr.get_business_offer("o1", owner_user_id="u1")
        self.assertTrue(owned["has_public_rfp"])
        self.assertGreaterEqual(owned["documents_count"], 1)


REALISTIC_RFP_TEXT = """**Appel a Candidatures pour un Projet de Partenariat**

**Presentation de l'Opportunite**

La presente consultation a pour objet de recevoir des candidatures.

**Documents a Fournir**

Les candidats doivent fournir les documents suivants :

* Registre de commerce (RC)
* Statuts de l'entreprise
* Presentation de l'entreprise
* References clients (au moins 2 projets similaires)
* Portfolio ou exemples de realisations techniques
* CV des profils cles (developpeurs / lead technique)

**Modalites de Soumission**

Les candidatures doivent etre soumises via la plateforme.

**REVISION REQUISE**

Le present document est une aide a la decision et non une selection automatique.
"""


class PublicMarketHygieneTests(unittest.TestCase):
    """Public serving must clean the sector, the RFP banner/phase, and expose pieces."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.mgr = SQLiteStateManager(db_path=Path(self._tmp.name) / "hygiene.sqlite3")
        self.addCleanup(self.mgr.close)
        self.mgr.upsert_owner_enterprise_profile(
            enterprise_id="account:nexa",
            owner_user_id="u1",
            company_name="NexaFlow Technologies",
            country="Maroc",
            city_region="Tanger",
            primary_sector="solutions logicielles B2B",
        )

    def _seed(self, *, sector_value: str, rfp_text: str = REALISTIC_RFP_TEXT) -> None:
        self.mgr.create_session(
            session_id="s1",
            offre_id="o1",
            owner_user_id="u1",
            owner_enterprise_id="account:nexa",
            owner_company_name="NexaFlow Technologies",
            owner_email="owner@nexa.ma",
        )
        self.mgr.update_session(
            "s1",
            {
                "state": "complete",
                "conversation_turns": 2,
                "dialogue_state": {
                    "org_name": _slot("NexaFlow Technologies"),
                    "secteur_activite": _slot(sector_value),
                    "type_partenaire_recherche": _slot("sous-traitance technique"),
                    "zone_cible": _slot("Maroc"),
                },
                "docgen_result": {"doc_type": "RFP", "document": rfp_text, "clauses_used": 2},
            },
        )
        self.mgr.publish_offer("o1", owner_user_id="u1")

    def test_polluted_sector_is_cut_at_field_markers(self) -> None:
        self._seed(
            sector_value=(
                "solutions logicielles B2B pour la supply chain "
                "Type de partenariat recherche : sous-traitance "
                "Description du besoin : developpement de modules "
                "Profil du partenaire : experience B2B"
            )
        )
        detail = self.mgr.get_public_offer_detail("o1")
        self.assertEqual(
            detail["source_sector"], "solutions logicielles B2B pour la supply chain"
        )

    def test_fully_polluted_sector_is_not_rendered_raw(self) -> None:
        self._seed(sector_value="Type de partenariat recherche : sous-traitance technique")
        detail = self.mgr.get_public_offer_detail("o1")
        self.assertIsNone(detail["source_sector"])

    def test_public_rfp_strips_mid_document_banner_and_fixes_phase(self) -> None:
        self._seed(sector_value="solutions logicielles B2B")
        document = self.mgr.get_public_offer_document("o1", doc_type="RFP")
        text = document["document_text"]
        # The bold mid-document banner is gone, the decision-support wording stays.
        self.assertNotIn("REVISION REQUISE", text.upper())
        self.assertIn("aide a la decision", text)
        # The published artifact carries the publication phase for the PDF header.
        self.assertIn("Phase : PUBLICATION / APPEL A CANDIDATURES", text)
        self.assertNotIn("PRE-PUBLICATION", text)

    def test_rfp_required_documents_extracted_into_public_detail(self) -> None:
        self._seed(sector_value="solutions logicielles B2B")
        detail = self.mgr.get_public_offer_detail("o1")
        pieces = detail["rfp_required_documents"]
        self.assertEqual(len(pieces), 6)
        self.assertEqual(pieces[0], "Registre de commerce (RC)")
        self.assertIn("CV des profils cles (developpeurs / lead technique)", pieces)
        # The list stops at the next section: no submission-modality leakage.
        self.assertFalse(any("plateforme" in piece for piece in pieces))

    def test_polluted_certifications_are_cleaned_and_absence_dropped(self) -> None:
        self.mgr.create_session(
            session_id="s3",
            offre_id="o3",
            owner_user_id="u1",
            owner_enterprise_id="account:nexa",
            owner_company_name="NexaFlow Technologies",
            owner_email="owner@nexa.ma",
        )
        self.mgr.update_session(
            "s3",
            {
                "state": "complete",
                "conversation_turns": 2,
                "dialogue_state": {
                    "org_name": _slot("NexaFlow Technologies"),
                    "secteur_activite": _slot("solutions logicielles B2B"),
                    "type_partenaire_recherche": _slot("sous-traitant"),
                    "zone_cible": _slot("Rabat"),
                    "certifications_requises_partenaire": _slot(
                        [
                            "ISO 9001 Confidentialite : oui, informations sensibles",
                            "aucune Confidentialite : oui, des informations partagees",
                        ]
                    ),
                },
            },
        )
        self.mgr.publish_offer("o3", owner_user_id="u1")
        detail = self.mgr.get_public_offer_detail("o3")
        # The polluted tail is cut; the absence sentinel never renders as a badge.
        self.assertEqual(detail["required_partner_certifications"], ["ISO 9001"])

    def test_offer_without_rfp_exposes_empty_checklist(self) -> None:
        self.mgr.create_session(
            session_id="s2",
            offre_id="o2",
            owner_user_id="u1",
            owner_enterprise_id="account:nexa",
            owner_company_name="NexaFlow Technologies",
            owner_email="owner@nexa.ma",
        )
        self.mgr.update_session(
            "s2",
            {
                "state": "complete",
                "conversation_turns": 2,
                "dialogue_state": {
                    "org_name": _slot("NexaFlow Technologies"),
                    "secteur_activite": _slot("distribution"),
                    "type_partenaire_recherche": _slot("distributeur"),
                    "zone_cible": _slot("Fes"),
                },
            },
        )
        self.mgr.publish_offer("o2", owner_user_id="u1")
        detail = self.mgr.get_public_offer_detail("o2")
        self.assertFalse(detail["has_public_rfp"])
        self.assertEqual(detail["rfp_required_documents"], [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
