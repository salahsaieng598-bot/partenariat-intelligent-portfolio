"""Unit tests for the French NER pipeline."""

from __future__ import annotations

import re
import sys
import unittest
import importlib.util
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient


SERVICE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

MAIN_SPEC = importlib.util.spec_from_file_location("nlp_service_main", SERVICE_ROOT / "main.py")
assert MAIN_SPEC is not None and MAIN_SPEC.loader is not None
nlp_main = importlib.util.module_from_spec(MAIN_SPEC)
sys.modules[MAIN_SPEC.name] = nlp_main
MAIN_SPEC.loader.exec_module(nlp_main)
from pipeline.entity_normalizer import EntityNormalizer
from pipeline.nace_mapper import NACEMapper
from pipeline.ner_fr import NERFrancais


SAMPLE_OFFERS: list[dict[str, object]] = [
    {
        "texte": (
            "SARL Atlas Distribution Maroc recherche un distributeur exclusif a Casablanca "
            "pour un projet de logistique industrielle. Certification ISO 9001 requise, "
            "budget estime a 500 000 MAD sur 24 mois et NDA requis avant echange."
        ),
        "expected_labels": {"org", "zone", "partenaire", "certif", "montant", "duree", "confidentialite", "exclusivite", "secteur"},
    },
    {
        "texte": (
            "SA Green Power Maroc, basee a Rabat, opere dans le secteur energie avec le "
            "code NACE 35.11. L'entreprise cherche un fournisseur capable d'assurer "
            "la livraison sous 30 jours conformement au Code de commerce Art. 12."
        ),
        "expected_labels": {"org", "zone", "secteur", "nace", "partenaire", "obligation", "legal"},
    },
    {
        "texte": (
            "SAS MedTech Solutions a Tanger souhaite un partenaire industriel pour un "
            "programme de sante numerique de 18 mois. L'offre mentionne ISO 27001 et "
            "une taille cible de 120 employes pour la structure locale."
        ),
        "expected_labels": {"org", "zone", "partenaire", "duree", "certif", "taille"},
    },
    {
        "texte": (
            "Cooperative Agro Sud a Agadir lance une offre agroalimentaire non exclusif "
            "avec informations confidentiel et enveloppe de 2 000 000 MAD. La mission "
            "vise des partenaires de distribution au Maroc."
        ),
        "expected_labels": {"org", "zone", "secteur", "exclusivite", "confidentialite", "montant"},
    },
    {
        "texte": (
            "GIE BTP Atlas a Marrakech recherche un sous-traitant pour des travaux de "
            "construction sur 36 mois. Le projet respecte les standards OHADA et impose "
            "une obligation de reporting mensuel detaille."
        ),
        "expected_labels": {"org", "zone", "partenaire", "secteur", "duree", "legal", "obligation"},
    },
    {
        "texte": (
            "SARL FinData Casablanca developpe une plateforme fintech et recherche un "
            "co-investisseur pour une levee de 750 000 MAD. NDA requis et gouvernance "
            "confidentielle avant toute diligence."
        ),
        "expected_labels": {"org", "zone", "secteur", "partenaire", "montant", "confidentialite"},
    },
    {
        "texte": (
            "SA PharmaCare Maroc a Fes prepare un accord pharmaceutique avec un "
            "distributeur regional. Certification ISO 22000, loi n 15-95 applicable et "
            "duree initiale de 12 mois pour le partenariat."
        ),
        "expected_labels": {"org", "zone", "secteur", "partenaire", "certif", "legal", "duree"},
    },
    {
        "texte": (
            "SAS Travel Connect Tanger-Med cherche un revendeur pour une offre tourisme "
            "et logistique. Budget de 300 000 DH, livraison sous 15 jours et zone cible "
            "Maghreb pour le deploiement initial."
        ),
        "expected_labels": {"org", "zone", "partenaire", "secteur", "montant", "obligation"},
    },
    {
        "texte": (
            "SCI Smart Campus Rabat opere dans les services education et informatique. "
            "L'offre vise un integrateur avec chiffre d'affaires de 3 000 000 MAD et "
            "presence exclusive sur le territoire marocain."
        ),
        "expected_labels": {"org", "zone", "secteur", "partenaire", "taille", "montant", "exclusivite"},
    },
    {
        "texte": (
            "SARL Industrie du Nord a Casablanca propose une alliance industrielle pour "
            "le secteur automobile. Un fournisseur certifie ISO 14001 est recherche "
            "pour un programme de 6 mois au Maroc."
        ),
        "expected_labels": {"org", "zone", "secteur", "partenaire", "certif", "duree"},
    },
]


class FakeTokenizer:
    """Tokenizer stub that returns one offset per non-space token."""

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
        truncation: bool = False,
    ) -> dict[str, list[tuple[int, int]]]:
        del add_special_tokens, return_offsets_mapping, truncation
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        return {"offset_mapping": offsets}


class FakeRunner:
    """Rule-driven inference stub used to keep tests fully offline."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, text: str) -> list[dict[str, object]]:
        self.calls.append(text)
        entities: list[dict[str, object]] = []

        for match in re.finditer(r"\b(?:SARL|SA|SAS|SCI|GIE|Cooperative)\s+[A-Z][\w&\-.]*(?:\s+[A-Z][\w&\-.]*)*", text):
            entities.append(self._entity("ORG", match.group(0), 0.95, match.start(), match.end()))

        for city in ("Casablanca", "Rabat", "Tanger", "Tanger-Med", "Marrakech", "Agadir", "Fes", "Maghreb", "Maroc"):
            for match in re.finditer(re.escape(city), text):
                entities.append(self._entity("LOC", match.group(0), 0.92, match.start(), match.end()))

        for match in re.finditer(r"\bISO\s*\d{4,5}\b", text, flags=re.IGNORECASE):
            entities.append(self._entity("MISC", match.group(0), 0.91, match.start(), match.end()))

        for match in re.finditer(r"\bdistributeur\b|\bfournisseur\b|\brevendeur\b|\bintegrateur\b", text, flags=re.IGNORECASE):
            entities.append(self._entity("MISC", match.group(0), 0.78, match.start(), match.end()))

        for match in re.finditer(r"\bNouaceur\b", text):
            entities.append(self._entity("LOC", match.group(0), 0.62, match.start(), match.end()))

        return entities

    def _entity(
        self,
        label: str,
        word: str,
        score: float,
        start: int,
        end: int,
    ) -> dict[str, object]:
        return {
            "entity_group": label,
            "word": word,
            "score": score,
            "start": start,
            "end": end,
        }


class FakeService:
    """Simple service stub for FastAPI route tests."""

    def __init__(self, response: dict[str, object]) -> None:
        self.response = response

    def analyze(self, offre_id: str, texte: str, source_type: str = "offre") -> dict[str, object]:
        del texte, source_type
        payload = dict(self.response)
        payload["offre_id"] = offre_id
        return payload

    def healthcheck(self) -> dict[str, str]:
        return {"status": "ok", "model": "camembert-ner-v1"}


class TestNERFrancais(unittest.TestCase):
    """Validate the Phase 1 French NER pipeline."""

    def setUp(self) -> None:
        self.runner = FakeRunner()
        self.service = NERFrancais(
            model_name="test-camembert-ner",
            inference_runner=self.runner,
            tokenizer=FakeTokenizer(),
            model_version="camembert-ner-v1-test",
        )

    def test_analyze_extracts_expected_labels_for_ten_french_offers(self) -> None:
        """The service should return the contract shape for ten sample offers."""
        self.assertEqual(len(SAMPLE_OFFERS), 10)

        for index, sample in enumerate(SAMPLE_OFFERS, start=1):
            result = self.service.analyze(
                offre_id=str(uuid4()),
                texte=str(sample["texte"]),
                source_type="offre",
            )

            self.assertEqual(result["langue"], "fr")
            self.assertIn(result["statut"], {"ok", "partial"})
            self.assertEqual(set(result["entites"].keys()), {
                "secteur",
                "nace",
                "certif",
                "zone",
                "taille",
                "partenaire",
                "org",
                "legal",
                "montant",
                "duree",
                "obligation",
                "exclusivite",
                "confidentialite",
            })
            self.assertEqual(result["metadata"]["model_version"], "camembert-ner-v1-test")

            for label in sample["expected_labels"]:
                self.assertTrue(
                    result["entites"][label],
                    msg=f"Missing expected label '{label}' for sample {index}",
                )

    def test_below_threshold_entities_are_flagged(self) -> None:
        """Entities below 0.70 must be kept only in entites_sous_seuil."""
        texte = (
            "La societe cherche un partenaire a Nouaceur pour une mission de coordination "
            "documentaire et de support local sans autre precision sectorielle."
        )

        result = self.service.analyze(offre_id=str(uuid4()), texte=texte, source_type="offre")

        self.assertEqual(result["statut"], "ok")
        self.assertEqual(result["entites"]["zone"], [])
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["partenaire"]],
            ["partenaire"],
        )
        self.assertTrue(result["entites_sous_seuil"])
        self.assertEqual(result["entites_sous_seuil"][0]["label"], "zone")

    def test_merge_keeps_clean_short_spans_and_removes_overlap_noise(self) -> None:
        """Overlap cleanup should keep one clean entity per business signal."""
        texte = str(SAMPLE_OFFERS[0]["texte"])

        result = self.service.analyze(offre_id=str(uuid4()), texte=texte, source_type="offre")

        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["org"]],
            ["SARL Atlas Distribution Maroc"],
        )
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["partenaire"]],
            ["distributeur exclusif"],
        )
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["zone"]],
            ["Casablanca"],
        )

    def test_long_text_is_split_with_overlap_for_model_inference(self) -> None:
        """Texts over the token window should be processed in multiple chunks."""
        words = [f"mot{i}" for i in range(620)]
        words[560] = "Casablanca"
        long_text = " ".join(words)

        result = self.service.analyze(offre_id=str(uuid4()), texte=long_text, source_type="offre")

        self.assertGreater(len(self.runner.calls), 1)
        self.assertTrue(result["entites"]["zone"])

    def test_entity_normalizer_canonicalizes_business_values(self) -> None:
        """Normalization should standardize key business entity variants."""
        normalizer = EntityNormalizer()

        self.assertEqual(normalizer.normalize("certif", "iso-9001"), "ISO 9001")
        self.assertEqual(normalizer.normalize("exclusivite", "non exclusif"), "non-exclusif")
        self.assertEqual(normalizer.normalize("confidentialite", "nda"), "NDA requis")
        self.assertEqual(normalizer.normalize("montant", "300 000 dhs"), "300 000 MAD")
        self.assertEqual(normalizer.normalize("org", "sarl Atlas Conseil"), "SARL Atlas Conseil")
        self.assertEqual(normalizer.normalize("zone", "Fès"), "Fes")
        self.assertEqual(normalizer.normalize("zone", "tanger med"), "Tanger-Med")
        self.assertEqual(normalizer.normalize("secteur", "Cyber securite"), "cybersecurite")

    def test_nace_mapper_enriches_sector_mentions(self) -> None:
        """Sector mentions should infer stable NACE codes during enrichment."""
        mapper = NACEMapper()
        self.assertEqual(mapper.map_sector_to_nace("logistique")[0].code, "52.29")

        result = self.service.analyze(
            offre_id=str(uuid4()),
            texte=str(SAMPLE_OFFERS[0]["texte"]),
            source_type="offre",
        )

        self.assertTrue(result["entites"]["nace"])
        self.assertIn("52.29", [entity["valeur"] for entity in result["entites"]["nace"]])

    def test_compound_zone_and_generic_partner_are_preserved(self) -> None:
        """Compound zones and explicit partenaire mentions should survive cleanup."""
        texte = (
            "SAS FinData Maroc recherche un partenaire exclusif a Tanger-Med pour une "
            "solution fintech. Un budget de 1 200 000 DH est prevu sur 24 mois."
        )

        result = self.service.analyze(
            offre_id=str(uuid4()),
            texte=texte,
            source_type="offre",
        )

        self.assertIn("partenaire", [entity["valeur"] for entity in result["entites"]["partenaire"]])
        self.assertIn("Tanger-Med", [entity["valeur"] for entity in result["entites"]["zone"]])

    def test_post_processing_handles_size_region_and_duration_overlap_generically(self) -> None:
        """Generic cleanup should improve rich offer texts beyond one-off examples."""
        texte = (
            "SARL Atlas Logistique Maroc, basée à Casablanca-Settat, recherche un distributeur exclusif "
            "pour une activité de logistique industrielle. Certification ISO 9001 requise. "
            "L'entreprise, PME de 120 employés, prévoit un budget de 850 000 MAD sur 24 mois. "
            "Le partenaire devra respecter une obligation de livraison sous 30 jours. "
            "Un NDA requis sera signé avant tout échange d'information confidentielle. "
            "Le code NACE 52.29 s'applique à l'activité principale."
        )

        result = self.service.analyze(
            offre_id=str(uuid4()),
            texte=texte,
            source_type="offre",
        )

        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["secteur"]],
            ["logistique industrielle"],
        )
        self.assertIn(
            "Casablanca-Settat",
            [entity["valeur"] for entity in result["entites"]["zone"]],
        )
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["taille"]],
            ["PME de 120 employés"],
        )
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["partenaire"]],
            ["distributeur exclusif"],
        )
        self.assertEqual(
            [entity["valeur"] for entity in result["entites"]["duree"]],
            ["24 mois"],
        )

    def test_long_rich_description_prefers_specific_business_spans(self) -> None:
        """Long offers should keep the specific business meaning instead of generic fragments."""
        texte = (
            "La sociÃ©tÃ© SA Maghreb Industrie Verte, implantÃ©e Ã  Tanger-TÃ©touan-Al Hoceima "
            "et disposant d'une unitÃ© secondaire Ã  Casablanca-Settat, recherche un partenaire "
            "technologique et un distributeur exclusif pour le dÃ©veloppement d'une activitÃ© "
            "d'Ã©nergie renouvelable appliquÃ©e aux infrastructures industrielles. Entreprise de "
            "taille ETI avec 280 employÃ©s et un chiffre d'affaires annuel estimÃ© Ã  48 000 000 MAD, "
            "elle souhaite structurer un partenariat sur 36 mois renouvelables. Les partenaires "
            "candidats devront dÃ©montrer une certification ISO 9001 ainsi qu'une certification "
            "ISO 14001. Une enveloppe d'investissement initiale de 12 500 000 MAD est prÃ©vue. "
            "Le partenaire retenu devra respecter une obligation de maintenance prÃ©ventive trimestrielle, "
            "une obligation de reporting mensuel de performance et une livraison des Ã©quipements "
            "critiques sous 21 jours ouvrÃ©s. Une clause d'exclusivitÃ© territoriale est prÃ©vue "
            "pour la zone Afrique du Nord pendant 24 mois. Un NDA requis ainsi qu'un accord de "
            "confidentialitÃ© renforcÃ© seront exigÃ©s avant tout accÃ¨s aux schÃ©mas techniques. "
            "L'activitÃ© principale correspond au code NACE 35.11, tandis qu'un volet complÃ©mentaire "
            "de services numÃ©riques pourra relever du code NACE 62.02."
        )

        result = self.service.analyze(
            offre_id=str(uuid4()),
            texte=texte,
            source_type="offre",
        )

        self.assertIn("energie renouvelable", [entity["valeur"] for entity in result["entites"]["secteur"]])
        self.assertNotIn("25.99", [entity["valeur"] for entity in result["entites"]["nace"]])
        self.assertIn("35.11", [entity["valeur"] for entity in result["entites"]["nace"]])
        self.assertIn("62.02", [entity["valeur"] for entity in result["entites"]["nace"]])
        self.assertIn("partenaire technologique", [entity["valeur"] for entity in result["entites"]["partenaire"]])
        self.assertIn("distributeur exclusif", [entity["valeur"] for entity in result["entites"]["partenaire"]])
        self.assertTrue(
            any(entity["valeur"].startswith("exclusivit") for entity in result["entites"]["exclusivite"])
        )
        self.assertIn("NDA requis", [entity["valeur"] for entity in result["entites"]["confidentialite"]])
        self.assertTrue(
            any(entity["valeur"].startswith("accord de confidentialit") for entity in result["entites"]["confidentialite"])
        )

    def test_api_endpoint_returns_contract_response(self) -> None:
        """The FastAPI route should expose the NER service with the expected schema."""
        response_payload = {
            "offre_id": str(uuid4()),
            "langue": "fr",
            "statut": "ok",
            "entites": {
                "secteur": [{"valeur": "logistique", "score": 0.83, "start": 10, "end": 20}],
                "nace": [],
                "certif": [],
                "zone": [],
                "taille": [],
                "partenaire": [],
                "org": [],
                "legal": [],
                "montant": [],
                "duree": [],
                "obligation": [],
                "exclusivite": [],
                "confidentialite": [],
            },
            "entites_sous_seuil": [],
            "metadata": {
                "model_version": "camembert-ner-v1-test",
                "processing_time_ms": 12,
                "timestamp": "2026-04-16T00:00:00+00:00",
            },
        }

        original_get_service = nlp_main.get_ner_service
        nlp_main.get_ner_service = lambda: FakeService(response_payload)
        try:
            client = TestClient(nlp_main.app)
            request_payload = {
                "offre_id": str(uuid4()),
                "texte": SAMPLE_OFFERS[0]["texte"],
                "source_type": "offre",
            }
            response = client.post("/api/nlp/ner", json=request_payload)
        finally:
            nlp_main.get_ner_service = original_get_service

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["langue"], "fr")
        self.assertEqual(body["statut"], "ok")
        self.assertIn("entites", body)
        self.assertIn("metadata", body)


if __name__ == "__main__":
    unittest.main()
