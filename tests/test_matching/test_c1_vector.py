"""Unit tests for the Matching C1 vector search layer."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "c1_vector.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_c1_vector", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching C1 module from {MODULE_PATH}")
matching_c1_vector = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_c1_vector
MODULE_SPEC.loader.exec_module(matching_c1_vector)

MatchingVectorSearch = matching_c1_vector.MatchingVectorSearch
VectorCandidate = matching_c1_vector.VectorCandidate


class FakeEmbedder:
    """Simple query embedder stub used to avoid real model downloads in tests."""

    def __init__(self) -> None:
        """Keep the last query text so tests can assert on the final prompt."""
        self.last_query: str | None = None

    def embed_query(self, text: str) -> list[float]:
        """Store the text and return a deterministic fake embedding."""
        self.last_query = text
        return [0.5, 0.1, 0.9]


class FakeCollection:
    """Very small Chroma collection stand-in for deterministic query tests."""

    def __init__(self, response: dict[str, list[list[object]]]) -> None:
        """Store one predefined query response."""
        self.response = response

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, list[list[object]]]:
        """Ignore the inputs and return the fixed payload for the test."""
        return self.response


class FakeIndexer:
    """Small indexer stub exposing the one collection accessor used by C1."""

    def __init__(self, response: dict[str, list[list[object]]]) -> None:
        """Attach one fake collection to the stub indexer."""
        self.collection = FakeCollection(response)

    def _get_collection(self) -> FakeCollection:
        """Return the fake collection queried by the vector layer."""
        return self.collection


class FakeSharedEmbedder:
    """Shared embedder stub used to verify indexer-level reuse in C1."""

    def __init__(self) -> None:
        """Store the last received query for assertions."""
        self.last_query: str | None = None

    def embed_query(self, text: str) -> list[float]:
        """Record the query and return a deterministic embedding."""
        self.last_query = text
        return [0.9, 0.2, 0.1]


class FakeIndexerWithSharedEmbedder(FakeIndexer):
    """Indexer stub that exposes a shared embedding client."""

    def __init__(self, response: dict[str, list[list[object]]], shared_embedder: FakeSharedEmbedder) -> None:
        """Attach both the fake collection and the reusable embedder."""
        super().__init__(response)
        self.shared_embedder = shared_embedder

    def get_embeddings_client(self) -> FakeSharedEmbedder:
        """Return the shared embedder that C1 should reuse."""
        return self.shared_embedder


class TestMatchingVectorSearch(unittest.TestCase):
    """Validate query construction and semantic result serialization."""

    def test_build_query_text_uses_the_expected_entity_order(self) -> None:
        """The query should follow the sector -> partner -> zones -> certifs order."""
        search = MatchingVectorSearch(indexer=FakeIndexer({"documents": [[]], "metadatas": [[]], "distances": [[]]}))
        entites = {
            "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
            "partenaire": [{"valeur": "partenaire technologique", "score": 0.42}],
            "zone": [{"valeur": "Rabat", "score": 0.91}, {"valeur": "Casablanca", "score": 0.30}],
            "certif": [{"valeur": "ISO 27001", "score": 0.88}],
        }

        query_text = search.build_query_text(entites)

        self.assertEqual(
            query_text,
            "query: informatique et IT partenaire technologique Rabat Casablanca ISO 27001",
        )

    def test_search_serializes_candidates_and_converts_distance_to_similarity(self) -> None:
        """A Chroma cosine distance should be converted back into a similarity-like score."""
        response = {
            "documents": [[
                "passage: First profile description",
                "passage: Second profile description",
            ]],
            "metadatas": [[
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
            ]],
            "distances": [[0.12, 0.35]],
        }
        fake_embedder = FakeEmbedder()
        search = MatchingVectorSearch(
            indexer=FakeIndexer(response),
            embedding_function=fake_embedder,
        )
        entites = {"secteur": [{"valeur": "logistique industrielle"}]}

        candidates = search.search(entites, top_k=2)

        self.assertEqual(len(candidates), 2)
        self.assertIsInstance(candidates[0], VectorCandidate)
        self.assertEqual(candidates[0].rang_c1, 1)
        self.assertEqual(candidates[0].profil_id, "id_1")
        self.assertEqual(candidates[0].score_c1_cosinus, 0.88)
        self.assertEqual(candidates[1].score_c1_cosinus, 0.65)
        self.assertEqual(fake_embedder.last_query, "query: logistique industrielle")
        self.assertEqual(candidates[0].metadata["zones"], ["Tanger", "Maghreb"])

    def test_search_returns_empty_list_when_query_has_no_signal(self) -> None:
        """The vector layer should fail soft when no usable NER values are available."""
        search = MatchingVectorSearch(
            indexer=FakeIndexer({"documents": [[]], "metadatas": [[]], "distances": [[]]}),
            embedding_function=FakeEmbedder(),
        )

        candidates = search.search({}, top_k=5)

        self.assertEqual(candidates, [])

    def test_search_reuses_the_indexer_shared_embedder_when_available(self) -> None:
        """C1 should reuse the same embedder instance already held by the indexer."""
        response = {
            "documents": [["passage: Shared embedder profile"]],
            "metadatas": [[{"profil_id": "id_1", "org": "Atlas Flux Exemple"}]],
            "distances": [[0.2]],
        }
        shared_embedder = FakeSharedEmbedder()
        search = MatchingVectorSearch(
            indexer=FakeIndexerWithSharedEmbedder(response, shared_embedder),
        )

        candidates = search.search({"secteur": [{"valeur": "energie renouvelable"}]}, top_k=1)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(shared_embedder.last_query, "query: energie renouvelable")


if __name__ == "__main__":
    unittest.main()
