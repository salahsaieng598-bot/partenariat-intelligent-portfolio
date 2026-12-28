"""Run the C1 vector search layer for the Matching pipeline.

This module implements only the semantic retrieval step described in the specification:
- build the query text from the NER entities
- embed that query with multilingual-e5-base using the `query:` prefix
- query the ChromaDB `profiles` collection
- return the top-K candidates with their semantic rank and cosine-style score

Comments are intentionally explicit because this module is expected to be reviewed
by instructors as well as developers.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Final, Protocol

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL: Final[str] = "intfloat/multilingual-e5-base"
DEFAULT_TOP_K: Final[int] = 50
QUERY_PREFIX: Final[str] = "query: "


class SupportsQueryEmbedding(Protocol):
    """Protocol used so tests can inject a fake query embedder."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one semantic query and return a dense vector."""


@dataclass(slots=True)
class VectorCandidate:
    """One semantic candidate returned by the C1 search layer."""

    profil_id: str
    org: str
    rang_c1: int
    score_c1_cosinus: float
    description: str
    metadata: dict[str, Any]


class E5QueryEmbedder:
    """Sentence-transformers adapter dedicated to C1 query embeddings."""

    def __init__(self, model_name: str, local_files_only: bool = False) -> None:
        """Store configuration and defer model loading until query time."""
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._model: Any | None = None

    def embed_query(self, text: str) -> list[float]:
        """Embed one query using the E5 query prefix convention.

        Args:
            text: Human-readable query text built from NER entities.
        Returns:
            One normalized embedding vector.
        """
        model = self._get_model()
        embedding = model.encode(
            self._ensure_query_prefix(text),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def _get_model(self) -> Any:
        """Load sentence-transformers lazily so import cost stays minimal."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required to run Matching C1 vector search"
                ) from exc

            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
                device="cpu",
            )

        return self._model

    @staticmethod
    def _ensure_query_prefix(text: str) -> str:
        """Avoid accidental double-prefixing if the caller already included `query:`."""
        return text if text.startswith(QUERY_PREFIX) else f"{QUERY_PREFIX}{text}"


class MatchingVectorSearch:
    """Semantic retrieval layer for Matching C1."""

    def __init__(
        self,
        indexer: Any,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        embedding_function: SupportsQueryEmbedding | None = None,
    ) -> None:
        """Bind the vector search to an existing Matching indexer.

        Args:
            indexer: Matching indexer instance exposing the collection and model settings.
            embedding_model_name: Allowed semantic model name for E5 query embeddings.
            embedding_function: Optional injected query embedder used in tests.
        Returns:
            None.
        """
        self.indexer = indexer
        self.embedding_model_name = embedding_model_name
        self._embedding_function = embedding_function
        # Matching must stay fully local in v1, so even the fallback query embedder
        # is configured for local-only loading.
        self.local_files_only = True

    def build_query_text(
        self,
        entites: dict[str, list[dict[str, Any]]],
        priority_text: str = "",
    ) -> str:
        """Build the semantic query exactly from the fields defined in the spec.

        We deliberately do not re-filter by confidence here. The NER contract states
        that low-confidence entities should already be excluded or separated upstream,
        so C1 consumes the entity set it receives.

        `priority_text` is an optional soft enrichment built from the offer's
        "priorites et attentes specifiques". It is appended AFTER the core fields
        so the fundamental signals (secteur, partenaire, zone, certif) still lead
        the query and are never drowned; when empty, the query is unchanged.

        Args:
            entites: Matching input entities coming from the NER service.
            priority_text: Optional soft semantic enrichment from offer priorities.
        Returns:
            One normalized `query: ...` string ready for E5 embedding.
        """
        parts = [
            self._first_entity_value(entites, "secteur"),
            self._first_entity_value(entites, "partenaire"),
            " ".join(self._all_entity_values(entites, "zone")),
            " ".join(self._all_entity_values(entites, "certif")),
            # Priorities enrich the tail of the query (semantic boost, not a filter).
            str(priority_text or "").strip(),
        ]

        # Removing empty fragments keeps the prompt compact and avoids injecting
        # multiple extra spaces into the E5 query text.
        compact_text = " ".join(part.strip() for part in parts if part and part.strip())
        return f"{QUERY_PREFIX}{compact_text}".strip()

    def search(
        self,
        entites: dict[str, list[dict[str, Any]]],
        top_k: int = DEFAULT_TOP_K,
        priority_text: str = "",
    ) -> list[VectorCandidate]:
        """Query the Chroma profile collection and serialize the C1 candidates.

        Args:
            entites: Matching input entities from the NER service.
            top_k: Maximum number of vector candidates to return.
            priority_text: Optional soft semantic enrichment from offer priorities.
        Returns:
            A ranked list of vector candidates ready for downstream fusion.
        """
        query_text = self.build_query_text(entites, priority_text=priority_text)
        if query_text == QUERY_PREFIX.strip():
            logger.warning("C1 vector search received no usable query signal")
            return []

        response = self.indexer._get_collection().query(
            query_embeddings=[self._get_embedder().embed_query(query_text)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return self._serialize_query_response(response)

    def _get_embedder(self) -> SupportsQueryEmbedding:
        """Create the query embedder lazily so tests can inject a stub cheaply.

        The preferred path is to reuse the exact same embedder instance already held
        by the Matching indexer. That allows C1 queries and profile indexing to stay
        on one shared E5 client, which also matches the project requirement to avoid
        redundant model loading when a reusable client already exists.
        """
        if self._embedding_function is None:
            if self.embedding_model_name != DEFAULT_EMBEDDING_MODEL:
                raise ValueError(
                    "Matching C1 only supports the intfloat/multilingual-e5-base model"
                )

            if hasattr(self.indexer, "get_embeddings_client"):
                shared_embedder = self.indexer.get_embeddings_client()
                if hasattr(shared_embedder, "embed_query"):
                    self._embedding_function = shared_embedder

            if self._embedding_function is None:
                self._embedding_function = E5QueryEmbedder(
                    model_name=self.embedding_model_name,
                    local_files_only=self.local_files_only,
                )

        return self._embedding_function

    @staticmethod
    def _serialize_query_response(response: dict[str, list[list[Any]]]) -> list[VectorCandidate]:
        """Convert the Chroma query payload into stable Matching candidates.

        Args:
            response: Raw Chroma query response.
        Returns:
            Structured C1 candidates with 1-indexed ranks.
        """
        documents = response.get("documents", [[]])[0]
        metadatas = response.get("metadatas", [[]])[0]
        distances = response.get("distances", [[]])[0]

        candidates: list[VectorCandidate] = []
        for index, (document, metadata, distance) in enumerate(
            zip(documents, metadatas, distances, strict=False),
            start=1,
        ):
            parsed_metadata = MatchingVectorSearch._deserialize_metadata(metadata or {})

            # Chroma returns cosine distance when the collection space is configured as cosine.
            # Because the spec expresses C1 in similarity terms, we convert back to a score
            # where larger means "more aligned".
            similarity = round(max(0.0, 1.0 - float(distance)), 6)
            candidates.append(
                VectorCandidate(
                    profil_id=str(parsed_metadata.get("profil_id", "")),
                    org=str(parsed_metadata.get("org", "")),
                    rang_c1=index,
                    score_c1_cosinus=similarity,
                    description=str(document),
                    metadata=parsed_metadata,
                )
            )

        return candidates

    @staticmethod
    def _deserialize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """Decode list-like metadata fields persisted as JSON strings by the indexer."""
        parsed_metadata = dict(metadata)
        for key in ("zones", "certifications", "types_partenariat"):
            value = parsed_metadata.get(key)
            if isinstance(value, str):
                try:
                    parsed_metadata[key] = json.loads(value)
                except json.JSONDecodeError:
                    # If decoding fails we keep the original string so downstream code
                    # can still inspect what was stored instead of crashing here.
                    logger.debug("Could not decode metadata field %s as JSON", key)
        return parsed_metadata

    @staticmethod
    def _first_entity_value(entites: dict[str, list[dict[str, Any]]], key: str) -> str:
        """Return the first entity value for one entity family, if present."""
        entities = entites.get(key, [])
        if not entities:
            return ""
        return str(entities[0].get("valeur", "")).strip()

    @staticmethod
    def _all_entity_values(entites: dict[str, list[dict[str, Any]]], key: str) -> list[str]:
        """Return all non-empty entity values for one entity family."""
        values: list[str] = []
        for entity in entites.get(key, []):
            value = str(entity.get("valeur", "")).strip()
            if value:
                values.append(value)
        return values
