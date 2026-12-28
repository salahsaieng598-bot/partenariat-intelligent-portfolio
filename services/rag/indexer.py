"""Vector and lexical indexing for the RAG pipeline."""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from services.rag.chunker import ChunkRecord, DocumentChunker

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL: Final[str] = "intfloat/multilingual-e5-base"
DEFAULT_CHROMA_PATH: Final[str] = "./chroma_db"
DEFAULT_COLLECTION_PREFIX: Final[str] = "rag_"
PASSAGE_PREFIX: Final[str] = "passage: "
RAG_MODEL_PATH_ENV: Final[str] = "RAG_E5_MODEL_PATH"
RAG_CHROMA_PATH_ENV: Final[str] = "RAG_CHROMA_PATH"


@dataclass(slots=True)
class BM25IndexBundle:
    """In-memory BM25 assets for one document type."""

    index: Any | None
    texts: list[str]
    ids: list[str]
    metadatas: list[dict[str, Any]]
    tokenized_corpus: list[list[str]]


class E5LangChainEmbeddings(Embeddings):
    """LangChain-style embedding adapter for multilingual E5."""

    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        """Store the embedding model name and defer loading until needed."""
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._model: Any | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed indexed chunks using the E5 passage prefix."""
        if not texts:
            return []

        model = self._get_model()
        embeddings = model.encode(
            [f"{PASSAGE_PREFIX}{text}" for text in texts],
            batch_size=int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "32")),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a user query using the E5 query prefix."""
        model = self._get_model()
        embedding = model.encode(
            f"query: {text}",
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def _get_model(self) -> Any:
        """Load sentence-transformers only when embeddings are first needed."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                logger.exception(
                    "sentence-transformers is required to build embeddings with %s",
                    self.model_name,
                )
                raise ImportError(
                    "sentence-transformers is required to build embeddings"
                ) from exc

            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
            )

        return self._model


class RAGIndexer:
    """Build and persist ChromaDB vectors and BM25 indexes for RAG documents."""

    def __init__(
        self,
        chroma_path: str | Path = DEFAULT_CHROMA_PATH,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        collection_prefix: str = DEFAULT_COLLECTION_PREFIX,
        chunker: DocumentChunker | None = None,
    ) -> None:
        """Initialize indexer configuration and local storage paths."""
        configured_chroma_path = os.getenv(RAG_CHROMA_PATH_ENV, "").strip()
        resolved_chroma_path = (
            configured_chroma_path
            if configured_chroma_path and str(chroma_path) == DEFAULT_CHROMA_PATH
            else chroma_path
        )
        configured_model_path = os.getenv(RAG_MODEL_PATH_ENV, "").strip()
        resolved_model_name = (
            configured_model_path
            if configured_model_path and embedding_model_name == DEFAULT_EMBEDDING_MODEL
            else embedding_model_name
        )

        self.chroma_path = Path(resolved_chroma_path)
        self.embedding_model_name = str(resolved_model_name)
        self.collection_prefix = collection_prefix
        self.chunker = chunker or DocumentChunker()
        self.bm25_path = self.chroma_path / "bm25"
        self.bm25_indexes: dict[str, BM25IndexBundle] = {}
        self.local_files_only = os.getenv("HF_LOCAL_FILES_ONLY", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.bm25_path.mkdir(parents=True, exist_ok=True)

        self._chroma_client: Any | None = None
        self._embeddings: E5LangChainEmbeddings | None = None

    def index_files(self, doc_type: str, file_paths: list[str | Path]) -> dict[str, Any]:
        """Chunk and index a list of source files for one document type."""
        logger.info("Indexing %s files for doc type %s", len(file_paths), doc_type)

        all_chunks: list[ChunkRecord] = []
        for file_path in file_paths:
            chunks = self.chunker.chunk_document(file_path)
            all_chunks.extend(chunks)

        indexed_count = self.index_chunks(doc_type=doc_type, chunks=all_chunks)
        return {
            "doc_type": doc_type,
            "files_indexed": len(file_paths),
            "chunks_indexed": indexed_count,
            "collection_name": self.get_collection_name(doc_type),
        }

    def index_directory(
        self,
        doc_type: str,
        directory_path: str | Path,
        recursive: bool = True,
    ) -> dict[str, Any]:
        """Index all supported files from a directory for one document type."""
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        patterns = ("*.pdf", "*.docx", "*.txt")
        file_paths: list[Path] = []
        for pattern in patterns:
            iterator = directory.rglob(pattern) if recursive else directory.glob(pattern)
            file_paths.extend(iterator)

        file_paths = sorted(path for path in file_paths if path.is_file())
        logger.info("Discovered %s supported files in %s", len(file_paths), directory)
        return self.index_files(doc_type=doc_type, file_paths=file_paths)

    def index_chunks(self, doc_type: str, chunks: list[ChunkRecord]) -> int:
        """Persist chunk embeddings to ChromaDB and build the BM25 index."""
        if not chunks:
            logger.warning("No chunks available for doc type %s", doc_type)
            self.bm25_indexes[doc_type] = self._build_bm25_bundle(doc_type=doc_type, chunks=[])
            self._persist_bm25_bundle(doc_type)
            self._reset_collection(doc_type)
            return 0

        # Convert plain chunk dicts into LangChain Documents so the indexing flow
        # matches the rest of the LangChain-based pipeline more naturally.
        documents = self._to_langchain_documents(doc_type=doc_type, chunks=chunks)
        ids = [str(document.metadata["vector_id"]) for document in documents]
        texts = [document.page_content for document in documents]
        metadatas = [
            {
                "doc_type": str(document.metadata["doc_type"]),
                "source": str(document.metadata["source"]),
                "chunk_id": str(document.metadata["chunk_id"]),
            }
            for document in documents
        ]

        # The adapter hides the E5 prefix details behind a LangChain embeddings interface.
        embeddings = self._get_embeddings().embed_documents(texts)

        # Recreate the collection for deterministic reindexing.
        self._reset_collection(doc_type)
        collection = self._get_collection(doc_type)
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        self.bm25_indexes[doc_type] = self._build_bm25_bundle(doc_type=doc_type, chunks=chunks)
        self._persist_bm25_bundle(doc_type)

        logger.info("Indexed %s chunks for doc type %s", len(chunks), doc_type)
        return len(chunks)

    def load_bm25_index(self, doc_type: str) -> BM25IndexBundle:
        """Load a persisted BM25 index for one document type into memory."""
        if doc_type in self.bm25_indexes:
            return self.bm25_indexes[doc_type]

        bundle_path = self._get_bm25_bundle_path(doc_type)
        if not bundle_path.exists():
            raise FileNotFoundError(f"BM25 index not found for doc type: {doc_type}")

        try:
            with bundle_path.open("rb") as file:
                payload = pickle.load(file)
        except Exception as exc:
            logger.exception("Failed to load BM25 index for %s", doc_type)
            raise ValueError(f"Failed to load BM25 index for {doc_type}") from exc

        bm25_index = self._create_bm25_index(payload["tokenized_corpus"])
        bundle = BM25IndexBundle(
            index=bm25_index,
            texts=payload["texts"],
            ids=payload["ids"],
            metadatas=payload["metadatas"],
            tokenized_corpus=payload["tokenized_corpus"],
        )
        self.bm25_indexes[doc_type] = bundle
        return bundle

    def get_collection_name(self, doc_type: str) -> str:
        """Return the Chroma collection name for a document type."""
        normalized_doc_type = self._normalize_identifier(doc_type)
        return f"{self.collection_prefix}{normalized_doc_type}"

    def get_index_status(self, doc_type: str) -> dict[str, Any]:
        """Return current vector and BM25 indexing status for one document type."""
        collection_name = self.get_collection_name(doc_type)
        collection_count = 0

        try:
            collection = self._get_chroma_client().get_collection(name=collection_name)
            collection_count = collection.count()
        except Exception:
            logger.debug("Collection %s is not available yet", collection_name)

        bundle_path = self._get_bm25_bundle_path(doc_type)
        metadata_path = self._get_bm25_metadata_path(doc_type)

        return {
            "doc_type": doc_type,
            "collection_name": collection_name,
            "vector_chunks": collection_count,
            "bm25_available": bundle_path.exists(),
            "bm25_metadata_available": metadata_path.exists(),
        }

    def _build_bm25_bundle(self, doc_type: str, chunks: list[ChunkRecord]) -> BM25IndexBundle:
        """Create the in-memory BM25 structure from chunk payloads."""
        documents = self._to_langchain_documents(doc_type=doc_type, chunks=chunks)
        texts = [document.page_content for document in documents]
        ids = [str(document.metadata["vector_id"]) for document in documents]
        metadatas = [
            {
                "doc_type": str(document.metadata["doc_type"]),
                "source": str(document.metadata["source"]),
                "chunk_id": str(document.metadata["chunk_id"]),
            }
            for document in documents
        ]
        tokenized_corpus = [self._tokenize(text) for text in texts]
        bm25_index = self._create_bm25_index(tokenized_corpus)

        return BM25IndexBundle(
            index=bm25_index,
            texts=texts,
            ids=ids,
            metadatas=metadatas,
            tokenized_corpus=tokenized_corpus,
        )

    def _persist_bm25_bundle(self, doc_type: str) -> None:
        """Persist BM25 payloads so retrieval can reload them later."""
        bundle = self.bm25_indexes[doc_type]
        bundle_path = self._get_bm25_bundle_path(doc_type)
        metadata_path = self._get_bm25_metadata_path(doc_type)

        payload = {
            "texts": bundle.texts,
            "ids": bundle.ids,
            "metadatas": bundle.metadatas,
            "tokenized_corpus": bundle.tokenized_corpus,
        }

        try:
            with bundle_path.open("wb") as file:
                pickle.dump(payload, file)

            metadata = {
                "doc_type": doc_type,
                "chunk_count": len(bundle.texts),
                "embedding_model": self.embedding_model_name,
            }
            metadata_path.write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.exception("Failed to persist BM25 index for %s", doc_type)
            raise ValueError(f"Failed to persist BM25 index for {doc_type}") from exc

    def _reset_collection(self, doc_type: str) -> None:
        """Delete an existing collection before a clean reindex."""
        collection_name = self.get_collection_name(doc_type)
        client = self._get_chroma_client()

        try:
            client.delete_collection(name=collection_name)
        except Exception:
            logger.debug("Collection %s did not exist before reset", collection_name)

    def _get_collection(self, doc_type: str) -> Any:
        """Return the Chroma collection for the requested document type."""
        collection_name = self.get_collection_name(doc_type)
        client = self._get_chroma_client()
        return client.get_or_create_collection(
            name=collection_name,
            metadata={"embedding_model": self.embedding_model_name},
        )

    def _get_chroma_client(self) -> Any:
        """Create the persistent Chroma client lazily."""
        if self._chroma_client is None:
            try:
                import chromadb
            except ImportError as exc:
                logger.exception("chromadb is required to build the vector index")
                raise ImportError("chromadb is required to build the vector index") from exc

            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))

        return self._chroma_client

    def _get_embeddings(self) -> E5LangChainEmbeddings:
        """Create the LangChain-compatible embedding adapter lazily."""
        if self._embeddings is None:
            self._embeddings = E5LangChainEmbeddings(
                self.embedding_model_name,
                local_files_only=self.local_files_only,
            )

        return self._embeddings

    def get_embeddings_client(self) -> E5LangChainEmbeddings:
        """Expose the shared embedding adapter so other RAG components can reuse it."""
        return self._get_embeddings()

    def warm_up_embeddings(self) -> None:
        """Load the embedding model early to avoid first-request cold starts."""
        logger.info(
            "Warming up embedding model %s (local_files_only=%s)",
            self.embedding_model_name,
            self.local_files_only,
        )
        self._get_embeddings().embed_query("warmup")

    def _create_bm25_index(self, tokenized_corpus: list[list[str]]) -> Any:
        """Create a BM25Okapi index from tokenized chunk texts."""
        if not tokenized_corpus:
            return None

        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            logger.exception("rank_bm25 is required to build the lexical index")
            raise ImportError("rank_bm25 is required to build the lexical index") from exc

        return BM25Okapi(tokenized_corpus)

    def _get_bm25_bundle_path(self, doc_type: str) -> Path:
        """Return the pickle path for the BM25 payload."""
        return self.bm25_path / f"{self._normalize_identifier(doc_type)}.pkl"

    def _get_bm25_metadata_path(self, doc_type: str) -> Path:
        """Return the JSON metadata path for the BM25 payload."""
        return self.bm25_path / f"{self._normalize_identifier(doc_type)}.json"

    def _build_vector_id(self, doc_type: str, chunk: ChunkRecord) -> str:
        """Build a unique vector id from the doc type and chunk metadata."""
        normalized_doc_type = self._normalize_identifier(doc_type)
        normalized_source = self._normalize_identifier(chunk["source"])
        return f"{normalized_doc_type}__{normalized_source}__{chunk['chunk_id']}"

    def _to_langchain_documents(
        self,
        doc_type: str,
        chunks: list[ChunkRecord],
    ) -> list[Document]:
        """Wrap chunk dicts as LangChain Documents for downstream indexing steps."""
        return [
            Document(
                page_content=chunk["text"],
                metadata={
                    "doc_type": doc_type,
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "vector_id": self._build_vector_id(doc_type, chunk),
                },
            )
            for chunk in chunks
        ]

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for BM25 while keeping Unicode letters and digits."""
        return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

    def _normalize_identifier(self, value: str) -> str:
        """Normalize ids for filenames and Chroma collection naming."""
        normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip().lower()).strip("_")
        return normalized or "default"
