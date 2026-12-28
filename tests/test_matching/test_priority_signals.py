"""Tests for offer priorities enriching Matching C1/C2 as soft signals.

The offer's "priorites et attentes specifiques" (partner_expectations) must:
- enrich the C1 semantic query (appended after the core fields, never replacing)
- enrich the C2 BM25 tokens (discriminant terms, deduplicated, no noise explosion)
- NOT touch C3 (no hard filter, no elimination)
- optionally be explained in the response metadata

None of C1/C2/C3 core logic, the embedding model, or RRF k=60 changes.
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

PIPELINE = PROJECT_ROOT / "services" / "matching-service" / "pipeline"


def _load(module_name: str, filename: str) -> Any:
    module_path = PIPELINE / filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


priority_signals = _load("mp_priority_signals", "priority_signals.py")
c1_module = _load("mp_c1_vector_prio", "c1_vector.py")
c2_module = _load("mp_c2_lexical_prio", "c2_lexical.py")
matching_service_module = _load("mp_matching_service_prio", "matching_service.py")

MatchingVectorSearch = c1_module.MatchingVectorSearch
MatchingLexicalSearch = c2_module.MatchingLexicalSearch
MatchingService = matching_service_module.MatchingService

FLOWPILOT_PRIORITIES = [
    "integration sur site",
    "formation initiale",
    "support post-deploiement",
    "interfacage ERP/MES",
    "actifs dans l'automobile et l'electronique",
    "avant-vente",
    "portefeuille clients B2B industriels",
]


class PrioritySignalsNormalization(unittest.TestCase):
    """Validate the deterministic normalization of priority notes."""

    def test_normalize_phrases_dedupes_and_trims(self) -> None:
        phrases = priority_signals.normalize_priority_phrases(
            ["  Integration sur site ", "integration sur site", "", "Formation initiale"]
        )
        self.assertEqual(phrases, ["Integration sur site", "Formation initiale"])

    def test_build_query_text_joins_phrases(self) -> None:
        text = priority_signals.build_priority_query_text(["ERP/MES", "automobile"])
        self.assertEqual(text, "ERP/MES automobile")

    def test_extract_tokens_keeps_discriminant_terms(self) -> None:
        tokens = priority_signals.extract_priority_tokens(FLOWPILOT_PRIORITIES)
        # Business-discriminant terms survive.
        for expected in ("erp", "mes", "automobile", "electronique", "formation", "support"):
            self.assertIn(expected, tokens)
        # Stopwords / short function words are dropped.
        for noise in ("sur", "dans", "l", "et"):
            self.assertNotIn(noise, tokens)

    def test_extract_tokens_deduplicates(self) -> None:
        tokens = priority_signals.extract_priority_tokens(["ERP MES", "erp integration", "mes"])
        self.assertEqual(tokens.count("erp"), 1)
        self.assertEqual(tokens.count("mes"), 1)

    def test_empty_priorities_produce_empty_signals(self) -> None:
        self.assertEqual(priority_signals.normalize_priority_phrases(None), [])
        self.assertEqual(priority_signals.build_priority_query_text([]), "")
        self.assertEqual(priority_signals.extract_priority_tokens([]), [])


class C1QueryEnrichment(unittest.TestCase):
    """C1 semantic query enrichment with priority text."""

    def _search(self) -> Any:
        return MatchingVectorSearch(indexer=object())

    def test_core_fields_unchanged_without_priorities(self) -> None:
        entites = {
            "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
            "zone": [{"valeur": "Casablanca", "score": 0.9}],
        }
        self.assertEqual(
            self._search().build_query_text(entites),
            "query: informatique et IT Casablanca",
        )

    def test_priority_text_appended_after_core_fields(self) -> None:
        entites = {
            "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
            "partenaire": [{"valeur": "distributeur", "score": 0.8}],
        }
        query = self._search().build_query_text(entites, priority_text="ERP MES automobile")
        # Core signals still lead the query; priorities enrich the tail.
        self.assertTrue(query.startswith("query: informatique et IT distributeur"))
        self.assertTrue(query.endswith("ERP MES automobile"))


class C2TokenEnrichment(unittest.TestCase):
    """C2 lexical tokens enrichment with priority tokens."""

    def _search(self) -> Any:
        return MatchingLexicalSearch(indexer=object())

    def test_tokens_unchanged_without_priorities(self) -> None:
        entites = {"secteur": [{"valeur": "informatique et IT", "score": 0.95}]}
        self.assertEqual(
            self._search().build_query_tokens(entites),
            ["informatique", "et", "it"],
        )

    def test_priority_tokens_appended_and_deduped(self) -> None:
        entites = {"secteur": [{"valeur": "informatique", "score": 0.95}]}
        tokens = self._search().build_query_tokens(
            entites, priority_tokens=["informatique", "erp", "mes", "erp"]
        )
        # Core token kept once; new discriminant tokens appended; duplicates removed.
        self.assertEqual(tokens, ["informatique", "erp", "mes"])


class OrchestrationPriorityWiring(unittest.TestCase):
    """Priorities must reach C1/C2, appear in metadata, and never touch C3."""

    def _service(self) -> tuple[Any, Any, Any, Any]:
        c1 = _CapturingC1()
        c2 = _CapturingC2()
        c3 = _CapturingC3()
        # C4 pinned off: these tests target the C1/C2 priority wiring only.
        service = MatchingService(
            indexer=_FakeIndexer(),
            c1_search=c1,
            c2_search=c2,
            c3_rules=c3,
            rrf_fusion=_FakeRRF(),
            c4_mode="off",
        )
        return service, c1, c2, c3

    def test_offer_without_priorities_keeps_previous_behavior(self) -> None:
        service, c1, c2, _ = self._service()
        response = service.match(
            {"offre_id": "o1", "entites": {"secteur": [{"valeur": "logistique", "score": 0.9}]}}
        )
        # No priority kwargs forwarded, no priority metadata, no per-candidate annotation.
        self.assertEqual(c1.calls[0]["priority_text"], "")
        self.assertIsNone(c2.calls[0]["priority_tokens"])
        self.assertNotIn("priority_signals", response["metadata"])
        self.assertNotIn("priority_matches", response["top_N"][0])

    def test_priorities_enrich_c1_c2_and_metadata(self) -> None:
        service, c1, c2, c3 = self._service()
        response = service.match(
            {
                "offre_id": "flowpilot-1",
                "entites": {"secteur": [{"valeur": "solutions logicielles industrielles", "score": 0.9}]},
                "partner_expectations": FLOWPILOT_PRIORITIES,
            }
        )

        # C1 received an enrichment string carrying the priority phrases.
        self.assertIn("ERP/MES", c1.calls[0]["priority_text"])
        # C2 received discriminant tokens.
        for expected in ("erp", "mes", "automobile", "electronique"):
            self.assertIn(expected, c2.calls[0]["priority_tokens"])

        # C3 received the untouched entities: priorities are not hard filters.
        self.assertNotIn("partner_expectations", c3.last_entites)
        self.assertEqual(set(c3.last_entites.keys()), {"secteur"})

        # Metadata explains which signals were injected.
        signals = response["metadata"]["priority_signals"]
        self.assertIn("integration sur site", signals["expectations_used"])
        self.assertIn("erp", signals["c2_terms"])

        # Per-candidate explanation lists the covered priority terms (profile id_1
        # carries erp/mes/automobile in its keywords fixture).
        matches = response["top_N"][0]["priority_matches"]
        self.assertIn("erp", matches)
        self.assertIn("mes", matches)
        self.assertNotIn("electronique", matches)  # not in the profile fixture


# --------------------------------------------------------------------------- #
# Lightweight stubs for the orchestration wiring tests.
# --------------------------------------------------------------------------- #


class _CapturingC1:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def search(self, entites: dict[str, Any], top_k: int, priority_text: str = "") -> list[dict[str, Any]]:
        self.calls.append({"entites": entites, "top_k": top_k, "priority_text": priority_text})
        return [{"profil_id": "id_1", "org": "FlowPilot", "rang_c1": 1, "score_c1_cosinus": 0.9}]


class _CapturingC2:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def search(
        self, entites: dict[str, Any], top_k: int, priority_tokens: list[str] | None = None
    ) -> list[dict[str, Any]]:
        self.calls.append({"entites": entites, "top_k": top_k, "priority_tokens": priority_tokens})
        return [{"profil_id": "id_1", "org": "FlowPilot", "rang_c2": 1, "score_c2_bm25": 6.0}]


class _CapturingC3:
    def __init__(self) -> None:
        self.last_entites: dict[str, Any] | None = None

    def filter_profiles(self, profiles: list[dict[str, Any]], entites_offre: dict[str, Any]) -> list[dict[str, Any]]:
        self.last_entites = entites_offre
        return [{"profil_id": "id_1", "org": "FlowPilot", "passed_c3": True, "raison_c3": "ok"}]


class _FakeRRF:
    def fuse(self, c1_candidates, c2_candidates, c3_decisions, top_n) -> list[dict[str, Any]]:  # noqa: ANN001
        return [
            {
                "profil_id": "id_1",
                "org": "FlowPilot",
                "rrf_score": 0.03,
                "rang_c1": 1,
                "rang_c2": 1,
                "passed_c3": True,
                "score_c1_cosinus": 0.9,
                "score_c2_bm25": 6.0,
                "raison_c3": "ok",
            }
        ]


class _FakeIndexer:
    def load_profiles(self) -> list[dict[str, Any]]:
        return [
            {
                "profil_id": "id_1",
                "org": "FlowPilot",
                "statut": "actif",
                "secteur": "solutions logicielles industrielles",
                "description": "integration sur site et interfacage ERP",
                "keywords": ["erp", "mes", "automobile"],
                "zones": ["Casablanca"],
            }
        ]


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
