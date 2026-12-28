"""Build and persist the Matching indexes used by the hybrid retrieval pipeline.

This module is responsible for Step 2 of the Matching specification:
- load local JSON company profiles
- index profile descriptions into the ChromaDB `profiles` collection
- build and persist a BM25 lexical index over NACE, certifications, sector, and keywords

The implementation is intentionally written in a very explicit style because this file is
meant to be reviewed by both developers and instructors. Comments focus on *why* each
step exists so the indexing pipeline is easy to follow.
"""


from __future__ import annotations

import importlib
import json
import logging
import math
import os
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import chromadb

try:
    from .db_profile_source import DatabaseProfileSource
except ImportError:  # pragma: no cover - supports file-path module loading
    _MODULE_DIR = Path(__file__).resolve().parent
    if str(_MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(_MODULE_DIR))
    from db_profile_source import DatabaseProfileSource  # type: ignore

logger = logging.getLogger(__name__)

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_PROFILES_PATH: Final[Path] = PROJECT_ROOT / "data" / "matching" / "profiles_fixtures.json"
DEFAULT_BM25_PATH: Final[Path] = PROJECT_ROOT / "data" / "matching" / "bm25_index.pkl"
DEFAULT_COLLECTION_NAME: Final[str] = "profiles"
DEFAULT_EMBEDDING_MODEL: Final[str] = "intfloat/multilingual-e5-base"
DEFAULT_COLLECTION_METADATA: Final[dict[str, str]] = {"hnsw:space": "cosine"}
MATCHING_MODEL_PATH_ENV: Final[str] = "MATCHING_E5_MODEL_PATH"
HF_MODEL_CACHE_DIRNAME: Final[str] = "models--intfloat--multilingual-e5-base"
QUERY_PREFIX: Final[str] = "query: "
PASSAGE_PREFIX: Final[str] = "passage: "
# Controls where active Matching reads profiles from:
#   "db"   -> the SQLite enterprise store only
#   "json" -> the legacy JSON fixture only
#   "auto" -> the DB when it holds candidate profiles, else the JSON fixture
# Default is "auto" so the database is the effective source once profiles are
# imported, while the JSON fixture remains a safe transitional fallback/seed.
MATCHING_PROFILE_SOURCE_ENV: Final[str] = "MATCHING_PROFILE_SOURCE"
DEFAULT_MATCHING_PROFILE_SOURCE: Final[str] = "auto"
PROFILE_REQUIRED_KEYS: Final[set[str]] = {
    "profil_id",
    "org",
    "statut",
    "secteur",
    "nace_codes",
    "certifications",
    "zones",
    "taille",
    "types_partenariat",
    "description",
    "keywords",
}


def _default_matching_chroma_path() -> Path:
    """Choose a persistent Chroma path that is safer on Windows workspaces.

    Chroma's SQLite-backed store can become unstable inside synchronized folders such
    as OneDrive. Matching therefore prefers an explicit environment override first,
    then a local AppData path on Windows, and only falls back to the repository when
    no better local cache directory is available.
    """
    override = os.getenv("MATCHING_CHROMA_PATH", "").strip()
    if override:
        return Path(override)

    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "partenariat-intelligent" / "matching_chroma_db"

    return PROJECT_ROOT / "matching_chroma_db"


DEFAULT_CHROMA_PATH: Final[Path] = _default_matching_chroma_path()


class SupportsMatchingEmbeddings(Protocol):
    """Protocol representing the shared E5 client used by Matching.

    Matching needs both document embeddings for indexing and query embeddings for C1.
    Keeping both methods on the same protocol lets the two layers share one client.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts and return one vector per text."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one semantic query and return a dense vector."""


try:
    from rank_bm25 import BM25Okapi as ExternalBM25Okapi
except ImportError:
    ExternalBM25Okapi = None
    


class FallbackBM25Okapi:
    """Minimal BM25 implementation used only when rank_bm25 is unavailable locally.

    The project specification requires BM25Okapi. In normal runtime, `rank_bm25`
    should be installed and imported. This fallback only exists so local tests and
    review can still run in environments where the dependency is missing.
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        """Pre-compute corpus statistics needed by the BM25 formula."""
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.doc_count = len(corpus)
        self.doc_lengths = [len(document) for document in corpus]
        self.avgdl = sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        self.term_frequencies: list[dict[str, int]] = []
        self.document_frequencies: dict[str, int] = {}

        for document in corpus:
            frequencies: dict[str, int] = {}
            for token in document:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.term_frequencies.append(frequencies)

            for token in frequencies:
                self.document_frequencies[token] = self.document_frequencies.get(token, 0) + 1

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """Return one BM25 score per indexed document."""
        scores = [0.0] * self.doc_count
        if not query_tokens or not self.doc_count:
            return scores

        for token in query_tokens:
            document_frequency = self.document_frequencies.get(token, 0)
            if document_frequency == 0:
                continue

            # The smoothed IDF keeps scores stable on small synthetic corpora.
            idf = math.log(1 + (self.doc_count - document_frequency + 0.5) / (document_frequency + 0.5))

            for index, term_frequency in enumerate(self.term_frequencies):
                frequency = term_frequency.get(token, 0)
                if frequency == 0:
                    continue

                document_length = self.doc_lengths[index]
                numerator = frequency * (self.k1 + 1)
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * (document_length / self.avgdl if self.avgdl else 0.0)
                )
                scores[index] += idf * (numerator / denominator)

        return scores


BM25Implementation = ExternalBM25Okapi or FallbackBM25Okapi


@dataclass(slots=True)
class BM25IndexBundle:
    """Container holding the lexical assets persisted alongside the BM25 object."""

    index: Any | None
    texts: list[str]
    ids: list[str]
    metadatas: list[dict[str, Any]]
    tokenized_corpus: list[list[str]]


class E5MatchingEmbedder:
    """Sentence-transformers adapter used when Matching runs without RAG reuse.

    This local fallback keeps Matching self-contained, but the preferred path is to
    reuse the RAG embedding client so the same E5 model instance serves both pipelines.
    """

    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        """Store configuration and defer heavy model loading until it is really needed."""
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._model: Any | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed profile texts using the E5 passage prefix convention."""
        if not texts:
            return []

        model = self._get_model()
        encoded = model.encode(
            [self._ensure_passage_prefix(text) for text in texts],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return encoded.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed one semantic query using the E5 query prefix convention."""
        model = self._get_model()
        encoded = model.encode(
            self._ensure_query_prefix(text),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return encoded.tolist()

    def _get_model(self) -> Any:
        """Load sentence-transformers lazily so imports stay cheap until indexing time."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required to build Matching embeddings"
                ) from exc

            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
                device="cpu",
            )

        return self._model

    @staticmethod
    def _ensure_passage_prefix(text: str) -> str:
        """Avoid double-prefixing when a profile description already starts with `passage:`."""
        return text if text.startswith(PASSAGE_PREFIX) else f"{PASSAGE_PREFIX}{text}"

    @staticmethod
    def _ensure_query_prefix(text: str) -> str:
        """Avoid double-prefixing when a query already starts with `query:`."""
        return text if text.startswith(QUERY_PREFIX) else f"{QUERY_PREFIX}{text}"


class SharedRAGEmbeddingAdapter:
    """Wrap the RAG E5 client so Matching can reuse it safely.

    RAG's helper automatically adds `query:` and `passage:` prefixes. Matching already
    prepares texts with those conventions in some places, so this adapter strips an
    existing prefix before delegating. That avoids accidental `query: query: ...` or
    `passage: passage: ...` prompts while still reusing the same model instance.
    """

    def __init__(self, rag_embeddings: Any) -> None:
        """Store the already-constructed RAG embedding client."""
        self.rag_embeddings = rag_embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Delegate document embeddings to the shared RAG client."""
        normalized_texts = [self._strip_passage_prefix(text) for text in texts]
        return self.rag_embeddings.embed_documents(normalized_texts)

    def embed_query(self, text: str) -> list[float]:
        """Delegate query embeddings to the shared RAG client."""
        normalized_text = self._strip_query_prefix(text)
        return self.rag_embeddings.embed_query(normalized_text)

    @staticmethod
    def _strip_passage_prefix(text: str) -> str:
        """Remove one leading `passage:` prefix before delegating to RAG."""
        return text[len(PASSAGE_PREFIX):] if text.startswith(PASSAGE_PREFIX) else text

    @staticmethod
    def _strip_query_prefix(text: str) -> str:
        """Remove one leading `query:` prefix before delegating to RAG."""
        return text[len(QUERY_PREFIX):] if text.startswith(QUERY_PREFIX) else text


class MatchingIndexer:
    """Build and persist ChromaDB and BM25 indexes for company profiles."""

    def __init__(
        self,
        profiles_path: str | Path = DEFAULT_PROFILES_PATH,
        chroma_path: str | Path = DEFAULT_CHROMA_PATH,
        bm25_path: str | Path = DEFAULT_BM25_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedding_function: SupportsMatchingEmbeddings | None = None,
        chroma_client: chromadb.ClientAPI | None = None,
        db_profile_source: DatabaseProfileSource | None = None,
        profile_source: str | None = None,
    ) -> None:
        """Configure the local storage paths and optional injected dependencies.

        Args:
            profiles_path: JSON fixture file containing matching profiles.
            chroma_path: Persistent ChromaDB directory.
            bm25_path: Pickle path used to persist lexical assets.
            collection_name: Chroma collection name. The spec fixes this to `profiles`.
            embedding_model_name: Only the multilingual E5 model is allowed here.
            embedding_function: Optional injected embedder used in tests or later reuse.
            chroma_client: Optional injected Chroma client for tests.
            db_profile_source: Optional injected DB-backed profile source (tests).
            profile_source: Optional explicit source mode ("db"/"json"/"auto");
                overrides the MATCHING_PROFILE_SOURCE environment variable.
        Returns:
            None.
        """
        self.profiles_path = Path(profiles_path)
        self.chroma_path = Path(chroma_path)
        self.bm25_path = Path(bm25_path)
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        # Matching v1 must stay fully local. We therefore resolve a local model source
        # eagerly and keep local-only loading enabled even when the caller did not pass
        # any explicit Hugging Face environment flags.
        self.embedding_model_source = self._resolve_embedding_model_source(embedding_model_name)
        self.local_files_only = True

        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)

        self._embedding_function = embedding_function
        self._chroma_client = chroma_client
        self._bm25_bundle: BM25IndexBundle | None = None
        self._db_profile_source = db_profile_source
        self._profile_source_mode = (
            profile_source
            or os.getenv(MATCHING_PROFILE_SOURCE_ENV, "").strip().lower()
            or DEFAULT_MATCHING_PROFILE_SOURCE
        )

    def load_profiles(self, profiles_path: str | Path | None = None) -> list[dict[str, Any]]:
        """Load and validate Matching profiles from the configured source.

        An explicit `profiles_path` always reads that JSON file (backward-compatible
        override). Otherwise the source is resolved from `profile_source` mode:
        `db` (SQLite only), `json` (fixture only), or `auto` (DB when it holds
        candidate profiles, else the JSON fixture). The returned shape is identical
        regardless of source, so C1/C2/C3 retrieval is unaffected.

        Args:
            profiles_path: Optional explicit JSON path overriding the resolved source.
        Returns:
            A list of validated profile dictionaries.
        """
        if profiles_path is not None:
            return self._load_profiles_from_json(profiles_path)

        mode = self._profile_source_mode
        if mode == "json":
            return self._load_profiles_from_json(self.profiles_path)
        if mode == "db":
            profiles = self._load_profiles_from_db()
            logger.info("Loaded %s profiles from the DB source (db mode)", len(profiles))
            return profiles

        # "auto": prefer the database when it actually holds candidate profiles.
        db_profiles = self._try_load_profiles_from_db()
        if db_profiles:
            logger.info("Loaded %s profiles from the DB source (auto mode)", len(db_profiles))
            return db_profiles
        logger.info("DB profile source empty/unavailable; falling back to the JSON fixture")
        return self._load_profiles_from_json(self.profiles_path)

    def _load_profiles_from_json(self, profiles_path: str | Path) -> list[dict[str, Any]]:
        """Load and validate profiles from a JSON fixture file."""
        target_path = Path(profiles_path)
        if not target_path.exists():
            raise FileNotFoundError(f"Profiles fixtures file not found: {target_path}")

        with target_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        if not isinstance(payload, list):
            raise ValueError("Profiles fixtures must be a JSON array")

        validated_profiles = self._validate_profiles(payload, source=str(target_path))
        logger.info("Loaded %s profiles from %s", len(validated_profiles), target_path)
        return validated_profiles

    def _get_db_profile_source(self) -> DatabaseProfileSource:
        """Return the injected DB profile source, or a lazily-built default one."""
        if self._db_profile_source is None:
            self._db_profile_source = DatabaseProfileSource()
        return self._db_profile_source

    def _load_profiles_from_db(self) -> list[dict[str, Any]]:
        """Load and validate profiles from the SQLite enterprise store."""
        profiles = self._get_db_profile_source().load_profiles()
        return self._validate_profiles(profiles, source="database")

    def _try_load_profiles_from_db(self) -> list[dict[str, Any]]:
        """Best-effort DB load used by `auto` mode; returns [] on any failure."""
        try:
            return self._load_profiles_from_db()
        except Exception:  # pragma: no cover - defensive auto fallback
            logger.debug("DB profile source failed; will fall back to JSON", exc_info=True)
            return []

    @staticmethod
    def _validate_profiles(payload: Any, source: str) -> list[dict[str, Any]]:
        """Validate that every profile carries the required Matching keys."""
        if not isinstance(payload, list):
            raise ValueError(f"Profiles from {source} must be a list")

        validated_profiles: list[dict[str, Any]] = []
        for index, profile in enumerate(payload, start=1):
            if not isinstance(profile, dict):
                raise ValueError(f"Profile at index {index} from {source} must be an object")

            missing_keys = PROFILE_REQUIRED_KEYS - set(profile.keys())
            if missing_keys:
                missing = ", ".join(sorted(missing_keys))
                raise ValueError(
                    f"Profile at index {index} from {source} is missing required keys: {missing}"
                )

            validated_profiles.append(profile)

        return validated_profiles

    def index_profiles(self, profiles: list[dict[str, Any]]) -> dict[str, Any]:
        """Index already-loaded profiles into both retrieval backends.

        Args:
            profiles: Validated profile dictionaries matching the fixture schema.
        Returns:
            A compact summary describing what was indexed and where it was stored.
        """
        if not profiles:
            raise ValueError("At least one profile is required to build the Matching indexes")

        documents = [self._build_vector_document(profile) for profile in profiles]
        metadatas = [self._build_profile_metadata(profile) for profile in profiles]
        ids = [str(profile["profil_id"]) for profile in profiles]

        # Chroma stores the semantic representation used later by the vector search layer.
        self._reset_collection()
        collection = self._get_collection()
        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=self._get_embedder().embed_documents(documents),
        )

        # BM25 keeps the lexical side of the hybrid retrieval strategy aligned with the spec.
        tokenized_corpus = [self.tokenize_profile_for_bm25(profile) for profile in profiles]
        texts = [self.build_bm25_text(profile) for profile in profiles]
        self._bm25_bundle = BM25IndexBundle(
            index=self._create_bm25_index(tokenized_corpus),
            texts=texts,
            ids=ids,
            metadatas=metadatas,
            tokenized_corpus=tokenized_corpus,
        )
        self._persist_bm25_bundle()

        summary = {
            "profiles_indexed": len(profiles),
            "collection_name": self.collection_name,
            "bm25_path": str(self.bm25_path),
            "chroma_path": str(self.chroma_path),
            "embedding_model": self.embedding_model_name,
        }
        logger.info("Indexed %s matching profiles into ChromaDB and BM25", len(profiles))
        return summary

    def index_profiles_from_path(self, profiles_path: str | Path | None = None) -> dict[str, Any]:
        """Load profiles from disk and index them in one high-level call.

        Args:
            profiles_path: Optional override for the source JSON file.
        Returns:
            A summary of the completed indexing job.
        """
        profiles = self.load_profiles(profiles_path=profiles_path)
        return self.index_profiles(profiles)

    def load_bm25_index(self) -> BM25IndexBundle:
        """Load the persisted BM25 bundle back into memory.

        Args:
            None.
        Returns:
            A BM25IndexBundle ready for retrieval-time lexical search.
        """
        if self._bm25_bundle is not None:
            return self._bm25_bundle

        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 index file not found: {self.bm25_path}")

        with self.bm25_path.open("rb") as file:
            payload = pickle.load(file)

        self._bm25_bundle = BM25IndexBundle(
            index=self._create_bm25_index(payload["tokenized_corpus"]),
            texts=payload["texts"],
            ids=payload["ids"],
            metadatas=payload["metadatas"],
            tokenized_corpus=payload["tokenized_corpus"],
        )
        return self._bm25_bundle

    @staticmethod
    def build_bm25_text(profile: dict[str, Any]) -> str:
        """Flatten the lexical fields exactly specified for the BM25 layer.

        Args:
            profile: One matching profile dictionary.
        Returns:
            A flattened string made from NACE codes, certifications, sector, and keywords.
        """
        parts = [
            " ".join(str(code) for code in profile.get("nace_codes", [])),
            " ".join(str(certification) for certification in profile.get("certifications", [])),
            str(profile.get("secteur", "")),
            " ".join(str(keyword) for keyword in profile.get("keywords", [])),
        ]
        return " ".join(part for part in parts if part).strip()

    @staticmethod
    def tokenize_profile_for_bm25(profile: dict[str, Any]) -> list[str]:
        """Tokenize a profile using the normalization rules defined in the spec.

        Args:
            profile: One matching profile dictionary.
        Returns:
            Lowercased lexical tokens split on whitespace and punctuation.
        """
        flattened_text = MatchingIndexer.build_bm25_text(profile)
        return [token for token in re.split(r"[\W_]+", flattened_text.lower()) if token]

    def _get_embedder(self) -> SupportsMatchingEmbeddings:
        """Return the shared embedder, preferring the RAG E5 client when available."""
        if self._embedding_function is None:
            if self.embedding_model_name != DEFAULT_EMBEDDING_MODEL:
                raise ValueError(
                    "Matching indexer only supports the intfloat/multilingual-e5-base model"
                )
            self._embedding_function = self._build_preferred_embedder()

        return self._embedding_function

    def get_embeddings_client(self) -> SupportsMatchingEmbeddings:
        """Expose the shared Matching embedder so C1 can reuse the same model instance."""
        return self._get_embedder()

    def _build_preferred_embedder(self) -> SupportsMatchingEmbeddings:
        """Build the preferred embedder with a clear reuse-first strategy.

        Matching should reuse the RAG E5 embedding client when that module is
        available. If that import path is not usable in the current process, we
        fall back to a local Matching-owned E5 client so the service remains usable.
        """
        rag_embedder = self._load_rag_embeddings_client()
        if rag_embedder is not None:
            logger.info("Matching is reusing the shared RAG E5 embedding client")
            return SharedRAGEmbeddingAdapter(rag_embedder)

        logger.info("Matching is using its local E5 embedding client fallback")
        return E5MatchingEmbedder(
            model_name=str(self.embedding_model_source),
            local_files_only=self.local_files_only,
        )

    def _load_rag_embeddings_client(self) -> Any | None:
        """Try to load the RAG embedding client without making Matching depend on it.

        Returning `None` keeps Matching robust when the RAG package is unavailable in
        a test or isolated runtime. This method never raises on import failure because
        Matching still has a valid local fallback path.
        """
        try:
            rag_indexer_module = importlib.import_module("services.rag.indexer")
        except Exception:
            logger.debug("RAG embedding client is not importable in this runtime", exc_info=True)
            return None

        rag_indexer_class = getattr(rag_indexer_module, "RAGIndexer", None)
        if rag_indexer_class is None:
            logger.debug("RAGIndexer symbol is not available for embedder reuse")
            return None

        try:
            rag_indexer = rag_indexer_class(
                embedding_model_name=str(self.embedding_model_source),
            )
            return rag_indexer.get_embeddings_client()
        except Exception:
            logger.debug("Falling back to local Matching embedder after RAG reuse failure", exc_info=True)
            return None

    def _resolve_embedding_model_source(self, model_name: str) -> str | Path:
        """Resolve the actual local model source used by Matching.

        The spec requires fully local execution. If the user provides an explicit
        local path, we trust it. Otherwise, for the mandated E5 model, we look for a
        cached Hugging Face snapshot and use that exact filesystem path so model
        loading does not need to query the Hub by model id.
        """
        explicit_path = os.getenv(MATCHING_MODEL_PATH_ENV, "").strip()
        if explicit_path:
            return Path(explicit_path)

        if model_name == DEFAULT_EMBEDDING_MODEL:
            cached_snapshot = self._find_cached_e5_snapshot()
            if cached_snapshot is not None:
                logger.info("Matching will load E5 from local cache: %s", cached_snapshot)
                return cached_snapshot

        # Falling back to the original name keeps the code usable in isolated tests.
        # Because local-only loading stays enabled, runtime will still fail fast if the
        # model is missing instead of silently downloading from the network.
        return model_name

    @staticmethod
    def _find_cached_e5_snapshot() -> Path | None:
        """Find the locally cached E5 snapshot in common Hugging Face cache roots."""
        cache_roots: list[Path] = []
        if os.getenv("HF_HOME", "").strip():
            cache_roots.append(Path(os.environ["HF_HOME"]).expanduser())

        cache_roots.extend(
            [
                Path.home() / ".cache" / "huggingface",
                Path(os.getenv("LOCALAPPDATA", "")) / "huggingface" if os.getenv("LOCALAPPDATA") else None,
                Path(os.getenv("APPDATA", "")) / "huggingface" if os.getenv("APPDATA") else None,
            ]
        )

        for cache_root in [root for root in cache_roots if root is not None]:
            hub_root = cache_root / "hub"
            snapshot_parent = hub_root / HF_MODEL_CACHE_DIRNAME / "snapshots"
            if not snapshot_parent.exists():
                continue

            snapshots = sorted(
                [path for path in snapshot_parent.iterdir() if path.is_dir()],
                key=lambda path: path.name,
                reverse=True,
            )
            if snapshots:
                return snapshots[0]

        return None

    def _get_chroma_client(self) -> chromadb.ClientAPI:
        """Create the persistent Chroma client lazily to keep construction cheap."""
        if self._chroma_client is None:
            self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_path))
        return self._chroma_client

    def _get_collection(self) -> Any:
        """Return the fixed `profiles` collection, creating it if necessary.

        The collection metadata explicitly requests cosine space because C1 is
        specified as cosine similarity over multilingual E5 embeddings.
        """
        client = self._get_chroma_client()
        return client.get_or_create_collection(
            name=self.collection_name,
            metadata=DEFAULT_COLLECTION_METADATA,
        )

    def _reset_collection(self) -> None:
        """Drop and recreate the collection so re-indexing stays deterministic."""
        client = self._get_chroma_client()
        try:
            client.delete_collection(name=self.collection_name)
        except Exception:
            # Deleting may fail when the collection does not exist yet, which is harmless here.
            logger.debug("Collection %s did not exist before reset", self.collection_name)

    def _persist_bm25_bundle(self) -> None:
        """Persist only the serializable lexical assets, not the live BM25 object itself."""
        if self._bm25_bundle is None:
            raise ValueError("BM25 bundle is not available for persistence")

        payload = {
            "ids": self._bm25_bundle.ids,
            "texts": self._bm25_bundle.texts,
            "metadatas": self._bm25_bundle.metadatas,
            "tokenized_corpus": self._bm25_bundle.tokenized_corpus,
        }

        with self.bm25_path.open("wb") as file:
            pickle.dump(payload, file)

    @staticmethod
    def _create_bm25_index(tokenized_corpus: list[list[str]]) -> Any | None:
        """Build the BM25 object if the corpus is non-empty.

        Args:
            tokenized_corpus: Lexical token lists, one document per profile.
        Returns:
            A BM25-compatible index object or None when no documents are available.
        """
        if not tokenized_corpus:
            return None
        return BM25Implementation(tokenized_corpus)

    @staticmethod
    def _build_vector_document(profile: dict[str, Any]) -> str:
        """Prepare the text sent to the semantic index.

        The vector layer should primarily describe what the company does. We keep the
        description first, then append compact structured hints so semantically similar
        offers can still benefit from high-signal metadata.
        """
        parts = [
            str(profile.get("description", "")),
            f"Secteur: {profile.get('secteur', '')}",
            f"Zones: {', '.join(profile.get('zones', []))}",
            f"Partenariats: {', '.join(profile.get('types_partenariat', []))}",
            f"Certifications: {', '.join(profile.get('certifications', []))}",
        ]
        return " | ".join(part for part in parts if part and not part.endswith(": "))

    @staticmethod
    def _build_profile_metadata(profile: dict[str, Any]) -> dict[str, Any]:
        """Keep metadata compact so later retrieval layers can reuse the original fields."""
        return {
            "profil_id": str(profile["profil_id"]),
            "org": str(profile["org"]),
            "statut": str(profile["statut"]),
            "secteur": str(profile["secteur"]),
            "country": str(profile.get("country") or profile.get("pays") or ""),
            "zones": json.dumps(profile.get("zones", []), ensure_ascii=False),
            "certifications": json.dumps(profile.get("certifications", []), ensure_ascii=False),
            "types_partenariat": json.dumps(
                profile.get("types_partenariat", []),
                ensure_ascii=False,
            ),
            "taille_categorie": str(profile.get("taille", {}).get("categorie", "")),
        }
