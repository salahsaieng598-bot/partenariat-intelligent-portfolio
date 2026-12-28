"""Unit tests for the Matching C2 lexical search layer."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "c2_lexical.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_c2_lexical", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching C2 module from {MODULE_PATH}")
matching_c2_lexical = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_c2_lexical
MODULE_SPEC.loader.exec_module(matching_c2_lexical)

LexicalCandidate = matching_c2_lexical.LexicalCandidate
MatchingLexicalSearch = matching_c2_lexical.MatchingLexicalSearch


class FakeBM25Index:
    """Simple BM25 stub so tests can control the lexical ranking deterministically."""

    def __init__(self, scores: list[float]) -> None:
        """Store one fixed score list returned for every query."""
        self.scores = scores
        self.last_query_tokens: list[str] | None = None

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Capture the query tokens and return deterministic BM25 scores."""
        self.last_query_tokens = query_tokens
        return self.scores


class FakeBundle:
    """Bundle stand-in matching the attributes used by the C2 module."""

    def __init__(self, scores: list[float]) -> None:
        """Populate a small lexical corpus with fixed metadata."""
        self.index = FakeBM25Index(scores)
        self.ids = ["id_1", "id_2", "id_3"]
        self.texts = [
            "52 10 iso 9001 logistique transport",
            "62 01 iso 27001 informatique logiciel",
            "46 90 ce marking distribution commerce",
        ]
        self.metadatas = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "zones": "[\"Tanger\", \"Maghreb\"]",
                "certifications": "[\"ISO 9001\"]",
                "types_partenariat": "[\"sous-traitant\"]",
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "zones": "[\"Rabat\", \"Casablanca\"]",
                "certifications": "[\"ISO 27001\"]",
                "types_partenariat": "[\"partenaire technologique\"]",
            },
            {
                "profil_id": "id_3",
                "org": "Atlas Commerce Exemple",
                "zones": "[\"Casablanca\"]",
                "certifications": "[\"CE marking\"]",
                "types_partenariat": "[\"distributeur\"]",
            },
        ]


class FakeIndexer:
    """Small indexer stub exposing the BM25 bundle accessor used by C2."""

    def __init__(self, scores: list[float]) -> None:
        """Attach one fake lexical bundle to the stub indexer."""
        self.bundle = FakeBundle(scores)

    def load_bm25_index(self) -> FakeBundle:
        """Return the fake BM25 bundle queried by the lexical layer."""
        return self.bundle


class TestMatchingLexicalSearch(unittest.TestCase):
    """Validate query tokenization and lexical result serialization."""

    def test_build_query_tokens_uses_expected_entity_families(self) -> None:
        """The lexical query should use sector, NACE, certif, and partner values."""
        search = MatchingLexicalSearch(indexer=FakeIndexer([0.0, 0.0, 0.0]))
        entites = {
            "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
            "nace": [{"valeur": "62.01", "score": 0.91}],
            "certif": [{"valeur": "ISO 27001", "score": 0.88}],
            "partenaire": [{"valeur": "partenaire technologique", "score": 0.42}],
            "zone": [{"valeur": "Rabat", "score": 0.97}],
        }

        tokens = search.build_query_tokens(entites)

        self.assertEqual(
            tokens,
            ["informatique", "et", "it", "62", "01", "iso", "27001", "partenaire", "technologique"],
        )

    def test_search_returns_ranked_bm25_candidates(self) -> None:
        """C2 should sort candidates by descending BM25 score and decode metadata."""
        fake_indexer = FakeIndexer([1.4, 3.8, 0.0])
        search = MatchingLexicalSearch(indexer=fake_indexer)
        entites = {
            "secteur": [{"valeur": "informatique et IT"}],
            "certif": [{"valeur": "ISO 27001"}],
        }

        candidates = search.search(entites, top_k=2)

        self.assertEqual(len(candidates), 2)
        self.assertIsInstance(candidates[0], LexicalCandidate)
        self.assertEqual(candidates[0].profil_id, "id_2")
        self.assertEqual(candidates[0].rang_c2, 1)
        self.assertEqual(candidates[0].score_c2_bm25, 3.8)
        self.assertEqual(candidates[1].profil_id, "id_1")
        self.assertEqual(candidates[1].rang_c2, 2)
        self.assertEqual(candidates[0].metadata["zones"], ["Rabat", "Casablanca"])
        self.assertEqual(
            fake_indexer.bundle.index.last_query_tokens,
            ["informatique", "et", "it", "iso", "27001"],
        )

    def test_search_returns_empty_list_when_query_has_no_signal(self) -> None:
        """The lexical layer should fail soft when no usable entity values exist."""
        search = MatchingLexicalSearch(indexer=FakeIndexer([1.0, 0.5, 0.2]))

        candidates = search.search({}, top_k=5)

        self.assertEqual(candidates, [])

    def test_search_discards_non_positive_bm25_scores(self) -> None:
        """Only strictly positive BM25 matches should become lexical candidates."""
        search = MatchingLexicalSearch(indexer=FakeIndexer([0.0, -0.2, 0.0]))
        entites = {"secteur": [{"valeur": "logistique industrielle"}]}

        candidates = search.search(entites, top_k=5)

        self.assertEqual(candidates, [])


if __name__ == "__main__":
    unittest.main()
