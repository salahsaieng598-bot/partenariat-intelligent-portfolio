"""Unit tests for the hybrid RAG retriever."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.rag.indexer import BM25IndexBundle
from services.rag.retriever import RAGRetriever, RetrievalCandidate


class FakeBM25Index:
    """Simple BM25 stand-in that returns a predefined score list."""

    def __init__(self, scores: list[float]) -> None:
        self.scores = scores

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Ignore tokens and return deterministic scores for the test."""
        return self.scores


class FakeIndexer:
    """Small indexer stub so retriever tests stay focused and fast."""

    def __init__(self, bundle: BM25IndexBundle | None = None) -> None:
        self.bundle = bundle
        self.embedding_model_name = "intfloat/multilingual-e5-base"
        self.chroma_path = "unused"

    def get_collection_name(self, doc_type: str) -> str:
        """Return the collection name shape expected by the retriever."""
        return f"rag_{doc_type.lower()}"

    def load_bm25_index(self, doc_type: str) -> BM25IndexBundle:
        """Return the fake BM25 bundle configured for the test."""
        if self.bundle is None:
            raise FileNotFoundError(f"BM25 index not found for doc type: {doc_type}")
        return self.bundle


class FakeCollection:
    """Simple vector collection stand-in with a fixed query response."""

    def __init__(self, response: dict[str, list[list[object]]]) -> None:
        self.response = response

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, list[list[object]]]:
        """Return the predefined response instead of calling Chroma."""
        return self.response


class FakeChromaClient:
    """Small Chroma client stub returning one fake collection."""

    def __init__(self, collection: FakeCollection) -> None:
        self.collection = collection

    def get_collection(self, name: str) -> FakeCollection:
        """Return the same collection for the requested doc type."""
        return self.collection


class FakeEmbeddings:
    """Embedding stub so vector tests do not depend on model downloads."""

    def embed_query(self, text: str) -> list[float]:
        """Return a deterministic fake query embedding."""
        return [0.1, 0.2, 0.3]


class TestRAGRetriever(unittest.TestCase):
    """Validate vector search, BM25 search, and RRF fusion."""

    def test_vector_search_returns_serialized_candidates(self) -> None:
        """Vector search should convert Chroma output into retriever candidates."""
        response = {
            "ids": [["v1", "v2"]],
            "documents": [["Clause NDA 1", "Clause NDA 2"]],
            "metadatas": [[
                {"source": "nda_a.pdf", "chunk_id": "chunk_1"},
                {"source": "nda_b.pdf", "chunk_id": "chunk_2"},
            ]],
            "distances": [[0.0, 1.0]],
        }

        retriever = RAGRetriever(indexer=FakeIndexer())
        retriever._chroma_client = FakeChromaClient(FakeCollection(response))
        retriever._embeddings = FakeEmbeddings()

        results = retriever.vector_search(query="confidentialite", doc_type="NDA", top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].text, "Clause NDA 1")
        self.assertEqual(results[0].source, "nda_a.pdf")
        self.assertEqual(results[0].score, 1.0)
        self.assertEqual(results[1].score, 0.5)

    def test_bm25_search_returns_best_ranked_chunks(self) -> None:
        """BM25 search should keep only positive scores and preserve metadata."""
        bundle = BM25IndexBundle(
            index=FakeBM25Index([1.5, 0.0, 0.7]),
            texts=["Clause 1", "Clause 2", "Clause 3"],
            ids=["id1", "id2", "id3"],
            metadatas=[
                {"source": "doc1.txt", "chunk_id": "chunk_1"},
                {"source": "doc2.txt", "chunk_id": "chunk_2"},
                {"source": "doc3.txt", "chunk_id": "chunk_3"},
            ],
            tokenized_corpus=[["clause"], ["clause"], ["clause"]],
        )
        retriever = RAGRetriever(indexer=FakeIndexer(bundle=bundle))

        results = retriever.bm25_search(query="clause", doc_type="NDA", top_k=3)

        self.assertEqual(len(results), 2)
        self.assertEqual([result.vector_id for result in results], ["id1", "id3"])
        self.assertEqual([result.source for result in results], ["doc1.txt", "doc3.txt"])

    def test_hybrid_search_fuses_vector_and_bm25_with_rrf(self) -> None:
        """Hybrid search should merge both rankings and keep the strongest fused order."""
        retriever = RAGRetriever(indexer=FakeIndexer())

        retriever.vector_search = lambda query, doc_type, top_k: [
            RetrievalCandidate("Vector A", "a.txt", "a1", 0.9, "id_a"),
            RetrievalCandidate("Vector B", "b.txt", "b1", 0.8, "id_b"),
        ]
        retriever.bm25_search = lambda query, doc_type, top_k: [
            RetrievalCandidate("Vector B", "b.txt", "b1", 4.0, "id_b"),
            RetrievalCandidate("Lexical C", "c.txt", "c1", 3.0, "id_c"),
        ]

        results = retriever.hybrid_search(query="partenariat", doc_type="NDA", top_k=3)

        # id_b appears in both rankings, so RRF should place it first.
        self.assertEqual([result["chunk_id"] for result in results], ["b1", "a1", "c1"])
        self.assertEqual(results[0]["source"], "b.txt")

    def test_hybrid_search_rejects_empty_queries(self) -> None:
        """Empty user queries should fail fast with a clear error."""
        retriever = RAGRetriever(indexer=FakeIndexer())

        with self.assertRaisesRegex(ValueError, "query must not be empty"):
            retriever.hybrid_search(query="   ", doc_type="NDA", top_k=3)


if __name__ == "__main__":
    unittest.main()
