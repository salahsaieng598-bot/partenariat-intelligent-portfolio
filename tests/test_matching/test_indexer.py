"""Unit tests for the Matching Step 2 indexer."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INDEXER_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "indexer.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_indexer", INDEXER_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching indexer module from {INDEXER_PATH}")
matching_indexer = importlib.util.module_from_spec(MODULE_SPEC)
# Dataclasses expect the imported module to be registered in sys.modules during execution.
sys.modules[MODULE_SPEC.name] = matching_indexer
MODULE_SPEC.loader.exec_module(matching_indexer)

MatchingIndexer = matching_indexer.MatchingIndexer
BM25IndexBundle = matching_indexer.BM25IndexBundle
SharedRAGEmbeddingAdapter = matching_indexer.SharedRAGEmbeddingAdapter
DEFAULT_COLLECTION_METADATA = matching_indexer.DEFAULT_COLLECTION_METADATA


class FakeEmbedder:
    """Tiny embedder stub so tests do not depend on model downloads."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic vectors with a fixed dimensionality."""
        return [[float(index + 1), float(len(text) % 10), 0.5] for index, text in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Return one deterministic query embedding for shared-client compatibility."""
        return [0.5, float(len(text) % 10), 1.0]


class FakeRAGEmbedder:
    """Minimal RAG embedder stub used to validate the prefix adapter."""

    def __init__(self) -> None:
        """Store the last delegated payloads for assertions."""
        self.last_documents: list[str] | None = None
        self.last_query: str | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Record the normalized documents passed through the adapter."""
        self.last_documents = texts
        return [[1.0, 2.0, 3.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        """Record the normalized query passed through the adapter."""
        self.last_query = text
        return [0.1, 0.2, 0.3]


class FakeCollection:
    """Small in-memory Chroma stand-in used to avoid filesystem locks in tests."""

    def __init__(self) -> None:
        """Initialize one empty record store."""
        self.records: list[dict[str, object]] = []

    def add(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, object]],
        embeddings: list[list[float]],
    ) -> None:
        """Store the indexed payload so tests can assert on the result."""
        self.records = [
            {
                "id": record_id,
                "document": document,
                "metadata": metadata,
                "embedding": embedding,
            }
            for record_id, document, metadata, embedding in zip(
                ids,
                documents,
                metadatas,
                embeddings,
                strict=True,
            )
        ]

    def count(self) -> int:
        """Return the number of indexed records."""
        return len(self.records)


class FakeChromaClient:
    """Very small Chroma client stand-in for deterministic unit tests."""

    def __init__(self) -> None:
        """Start with no collections so tests can verify create/reset behavior."""
        self.collections: dict[str, FakeCollection] = {}
        self.collection_metadata: dict[str, dict[str, str] | None] = {}

    def get_or_create_collection(
        self,
        name: str,
        metadata: dict[str, str] | None = None,
    ) -> FakeCollection:
        """Return one reusable in-memory collection per name."""
        self.collection_metadata[name] = metadata
        if name not in self.collections:
            self.collections[name] = FakeCollection()
        return self.collections[name]

    def delete_collection(self, name: str) -> None:
        """Delete an existing collection during deterministic re-indexing."""
        if name not in self.collections:
            raise ValueError("Collection does not exist")
        del self.collections[name]


class TestMatchingIndexer(unittest.TestCase):
    """Validate profile loading, lexical tokenization, and index persistence."""

    def setUp(self) -> None:
        """Create a temporary indexing workspace for each test."""
        self.temp_root = PROJECT_ROOT / ".tmp-tests"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        self.temp_dir = tempfile.TemporaryDirectory(dir=self.temp_root)
        self.workspace = Path(self.temp_dir.name)
        self.profiles_path = self.workspace / "profiles.json"
        self.chroma_path = self.workspace / "chroma"
        self.bm25_path = self.workspace / "bm25_index.pkl"

        self.sample_profiles = [
            {
                "profil_id": "11111111-1111-4111-8111-111111111111",
                "org": "Atlas Flux Exemple",
                "statut": "actif",
                "secteur": "logistique industrielle",
                "pays": "France",
                "nace_codes": ["52.10", "52.24"],
                "certifications": ["ISO 9001", "ISO 45001"],
                "zones": ["Tanger", "Maghreb"],
                "taille": {
                    "effectif": 186,
                    "ca_mad": 124000000,
                    "categorie": "ETI",
                },
                "types_partenariat": ["sous-traitant", "partenaire commercial"],
                "description": "passage: Profil logistique synthétique orienté flux industriels.",
                "keywords": ["entreposage", "cross-docking", "flux industriels"],
            },
            {
                "profil_id": "22222222-2222-4222-8222-222222222222",
                "org": "Nexa Digital Exemple",
                "statut": "actif",
                "secteur": "informatique et IT",
                "nace_codes": ["62.01", "62.09"],
                "certifications": ["ISO 27001", "ISO 9001"],
                "zones": ["Rabat", "Casablanca"],
                "taille": {
                    "effectif": 41,
                    "ca_mad": 19800000,
                    "categorie": "PME",
                },
                "types_partenariat": ["partenaire technologique", "joint-venture"],
                "description": "passage: Profil numérique synthétique orienté intégration B2B.",
                "keywords": ["API", "cybersécurité", "plateforme B2B"],
            },
        ]
        self.profiles_path.write_text(
            json.dumps(self.sample_profiles, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        """Clean up the temporary workspace after each test."""
        self.temp_dir.cleanup()

    def build_indexer(self) -> MatchingIndexer:
        """Create one indexer instance configured for the temporary workspace.

        These are JSON-loading unit tests, so the source mode is pinned to `json`.
        Without this, `auto` mode would opportunistically read the real on-disk
        dialogue DB (when present) and make the tests depend on ambient state.
        """
        return MatchingIndexer(
            profiles_path=self.profiles_path,
            chroma_path=self.chroma_path,
            bm25_path=self.bm25_path,
            embedding_function=FakeEmbedder(),
            chroma_client=FakeChromaClient(),
            profile_source="json",
        )

    def test_load_profiles_reads_valid_json_profiles(self) -> None:
        """Loading should return all profiles when the fixture file is valid."""
        indexer = self.build_indexer()

        profiles = indexer.load_profiles()

        self.assertEqual(len(profiles), 2)
        self.assertEqual(profiles[0]["org"], "Atlas Flux Exemple")

    def test_tokenize_profile_for_bm25_flattens_expected_fields(self) -> None:
        """Tokenization should include NACE, certifications, sector, and keywords."""
        tokens = MatchingIndexer.tokenize_profile_for_bm25(self.sample_profiles[0])

        self.assertIn("52", tokens)
        self.assertIn("10", tokens)
        self.assertIn("iso", tokens)
        self.assertIn("logistique", tokens)
        self.assertIn("cross", tokens)
        self.assertIn("docking", tokens)

    def test_profile_metadata_preserves_country_for_c3_diagnostics(self) -> None:
        """Country metadata must survive indexing even for French fixture keys."""
        metadata = self.build_indexer()._build_profile_metadata(self.sample_profiles[0])

        self.assertEqual(metadata["country"], "France")

    def test_index_profiles_persists_chroma_and_bm25_assets(self) -> None:
        """A full indexing run should create both the vector and lexical stores."""
        indexer = self.build_indexer()

        summary = indexer.index_profiles(self.sample_profiles)
        collection = indexer._get_collection()

        self.assertEqual(summary["profiles_indexed"], 2)
        self.assertTrue(self.bm25_path.exists())
        self.assertEqual(collection.count(), 2)
        self.assertEqual(
            indexer._chroma_client.collection_metadata[indexer.collection_name],
            DEFAULT_COLLECTION_METADATA,
        )

    def test_load_bm25_index_rebuilds_bundle_from_pickle(self) -> None:
        """Reloading the BM25 pickle should recreate a usable in-memory bundle."""
        indexer = self.build_indexer()
        indexer.index_profiles(self.sample_profiles)

        reloaded_bundle = indexer.load_bm25_index()

        self.assertIsInstance(reloaded_bundle, BM25IndexBundle)
        self.assertEqual(reloaded_bundle.ids, [profile["profil_id"] for profile in self.sample_profiles])
        self.assertEqual(len(reloaded_bundle.tokenized_corpus), 2)

    def test_load_profiles_rejects_missing_required_keys(self) -> None:
        """The indexer should fail fast when a profile does not match the agreed schema."""
        invalid_profiles = [dict(self.sample_profiles[0])]
        invalid_profiles[0].pop("keywords")
        self.profiles_path.write_text(
            json.dumps(invalid_profiles, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        indexer = self.build_indexer()

        with self.assertRaisesRegex(ValueError, "missing required keys"):
            indexer.load_profiles()

    def test_shared_rag_adapter_strips_existing_query_and_passage_prefixes(self) -> None:
        """RAG reuse should not accidentally double-prefix E5 inputs."""
        rag_embedder = FakeRAGEmbedder()
        adapter = SharedRAGEmbeddingAdapter(rag_embedder)

        adapter.embed_documents(["passage: Profil deja prefixe", "Texte brut"])
        adapter.embed_query("query: energie renouvelable partenaire technologique")

        self.assertEqual(rag_embedder.last_documents, ["Profil deja prefixe", "Texte brut"])
        self.assertEqual(rag_embedder.last_query, "energie renouvelable partenaire technologique")

    def test_resolve_embedding_model_source_prefers_cached_snapshot_path(self) -> None:
        """Matching should use a local cached snapshot path when one is available."""
        with patch.object(
            MatchingIndexer,
            "_find_cached_e5_snapshot",
            return_value=Path("C:/cache/e5-snapshot"),
        ):
            indexer = self.build_indexer()

        self.assertEqual(indexer.embedding_model_source, Path("C:/cache/e5-snapshot"))


if __name__ == "__main__":
    unittest.main()
