"""Hybrid retrieval with vector search, BM25, and Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Final

from services.rag.indexer import DEFAULT_CHROMA_PATH, E5LangChainEmbeddings, RAGIndexer

logger = logging.getLogger(__name__)

RRF_K: Final[int] = 60


@dataclass(slots=True)
class RetrievalCandidate:
    """Single retrieval candidate before or after fusion."""

    text: str
    source: str
    chunk_id: str
    score: float
    vector_id: str


class RAGRetriever:
    """Run vector retrieval, BM25 retrieval, and merge them with RRF."""

    def __init__(
        self,
        indexer: RAGIndexer | None = None,
        chroma_path: str = DEFAULT_CHROMA_PATH,
    ) -> None:
        """Initialize the retriever with the indexer configuration it depends on."""
        self.indexer = indexer or RAGIndexer(chroma_path=chroma_path)
        self._chroma_client: Any | None = None
        self._embeddings: E5LangChainEmbeddings | None = None

    def hybrid_search(self, query: str, doc_type: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Combine vector and BM25 rankings using Reciprocal Rank Fusion."""
        self._validate_search_inputs(query=query, top_k=top_k)

        # Hybrid retrieval is just three steps:
        # 1. ask the vector index, 2. ask the BM25 index, 3. merge by rank with RRF.
        # We retrieve a slightly larger candidate pool from each retriever so
        # the fusion step has enough overlap and diversity to work with.
        candidate_pool_size = max(top_k * 2, top_k)
        vector_results = self.vector_search(query=query, doc_type=doc_type, top_k=candidate_pool_size)
        bm25_results = self.bm25_search(query=query, doc_type=doc_type, top_k=candidate_pool_size)

        fused_results = self._fuse_results_with_rrf(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=top_k,
        )
        logger.info(
            "Hybrid search returned %s results for doc type %s",
            len(fused_results),
            doc_type,
        )
        return [self._serialize_result(candidate) for candidate in fused_results]

    def vector_search(self, query: str, doc_type: str, top_k: int = 5) -> list[RetrievalCandidate]:
        """Search the Chroma vector index with an E5 query embedding."""
        self._validate_search_inputs(query=query, top_k=top_k)
        collection_name = self.indexer.get_collection_name(doc_type)

        try:
            collection = self._get_chroma_client().get_collection(name=collection_name)
        except Exception as exc:
            logger.exception("Vector collection not found for doc type %s", doc_type)
            raise ValueError(f"Vector collection not found for doc type: {doc_type}") from exc

        query_embedding = self._get_embeddings().embed_query(query)
        search_response = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        documents = search_response.get("documents", [[]])[0]
        metadatas = search_response.get("metadatas", [[]])[0]
        distances = search_response.get("distances", [[]])[0]
        ids = search_response.get("ids", [[]])[0]

        results: list[RetrievalCandidate] = []
        for vector_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            # Chroma returns distances, so we convert them to a simple monotonic score.
            # The exact value is less important than the ranking because RRF uses rank.
            score = 1.0 / (1.0 + float(distance))
            results.append(
                RetrievalCandidate(
                    text=str(text),
                    source=str(metadata["source"]),
                    chunk_id=str(metadata["chunk_id"]),
                    score=score,
                    vector_id=str(vector_id),
                )
            )

        return results

    def bm25_search(self, query: str, doc_type: str, top_k: int = 5) -> list[RetrievalCandidate]:
        """Search the persisted BM25 index for the requested document type."""
        self._validate_search_inputs(query=query, top_k=top_k)
        bundle = self.indexer.load_bm25_index(doc_type)
        if bundle.index is None:
            return []

        # BM25 works on token overlap, so we normalize the query into tokens first.
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = bundle.index.get_scores(query_tokens)

        # BM25 returns scores for the full corpus, so we keep the best `top_k`.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )[:top_k]

        results: list[RetrievalCandidate] = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue

            metadata = bundle.metadatas[index]
            results.append(
                RetrievalCandidate(
                    text=bundle.texts[index],
                    source=str(metadata["source"]),
                    chunk_id=str(metadata["chunk_id"]),
                    score=score,
                    vector_id=bundle.ids[index],
                )
            )

        return results

    def _fuse_results_with_rrf(
        self,
        vector_results: list[RetrievalCandidate],
        bm25_results: list[RetrievalCandidate],
        top_k: int,
    ) -> list[RetrievalCandidate]:
        """Apply the exact RRF formula from the specification."""
        fused_scores: dict[str, float] = {}
        candidate_lookup: dict[str, RetrievalCandidate] = {}

        # We score by rank position, not by raw score values, to keep fusion stable
        # across very different retrieval systems.
        for rank, candidate in enumerate(vector_results, start=1):
            fused_scores[candidate.vector_id] = fused_scores.get(candidate.vector_id, 0.0) + (
                1.0 / (RRF_K + rank)
            )
            candidate_lookup[candidate.vector_id] = candidate

        for rank, candidate in enumerate(bm25_results, start=1):
            fused_scores[candidate.vector_id] = fused_scores.get(candidate.vector_id, 0.0) + (
                1.0 / (RRF_K + rank)
            )
            candidate_lookup.setdefault(candidate.vector_id, candidate)

        ranked_candidates = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        fused_results: list[RetrievalCandidate] = []
        for vector_id, fused_score in ranked_candidates:
            candidate = candidate_lookup[vector_id]
            fused_results.append(
                RetrievalCandidate(
                    text=candidate.text,
                    source=candidate.source,
                    chunk_id=candidate.chunk_id,
                    score=fused_score,
                    vector_id=candidate.vector_id,
                )
            )

        return fused_results

    def _serialize_result(self, candidate: RetrievalCandidate) -> dict[str, Any]:
        """Convert an internal candidate into an API-friendly search result."""
        return {
            "text": candidate.text,
            "score": candidate.score,
            "source": candidate.source,
            "chunk_id": candidate.chunk_id,
        }

    def _get_chroma_client(self) -> Any:
        """Create the persistent Chroma client lazily."""
        if self._chroma_client is None:
            try:
                import chromadb
            except ImportError as exc:
                logger.exception("chromadb is required to run vector retrieval")
                raise ImportError("chromadb is required to run vector retrieval") from exc

            self._chroma_client = chromadb.PersistentClient(path=str(self.indexer.chroma_path))

        return self._chroma_client

    def _get_embeddings(self) -> E5LangChainEmbeddings:
        """Reuse the same E5 embedding logic as the indexer."""
        if self._embeddings is None:
            # Reusing the indexer's embedding client prevents loading the same
            # SentenceTransformer model twice and avoids extra HF cache checks.
            self._embeddings = self.indexer.get_embeddings_client()

        return self._embeddings

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize queries the same way the BM25 index tokenizes chunk text."""
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def _validate_search_inputs(self, query: str, top_k: int) -> None:
        """Guard against empty queries and invalid result counts."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")





