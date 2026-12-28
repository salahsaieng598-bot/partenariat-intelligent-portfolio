"""Run the C2 lexical search layer for the Matching pipeline.

This module implements the BM25 retrieval step described in the Matching specification:
- load the persisted lexical index produced by the Matching indexer
- build a lexical query from the NER entities used by the BM25 layer
- score all indexed profiles with BM25
- return the top-K candidates with their lexical rank and BM25 score

Comments are intentionally explicit because this code is part of a reviewed academic
project and should remain easy to follow for instructors as well as developers.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Final, Sequence

logger = logging.getLogger(__name__)

DEFAULT_TOP_K: Final[int] = 50
TOKEN_SPLIT_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\W_]+")
LEXICAL_ENTITY_ORDER: Final[tuple[str, ...]] = ("secteur", "nace", "certif", "partenaire")


@dataclass(slots=True)
class LexicalCandidate:
    """One lexical candidate returned by the C2 BM25 layer."""

    profil_id: str
    org: str
    rang_c2: int
    score_c2_bm25: float
    lexical_text: str
    metadata: dict[str, Any]


class MatchingLexicalSearch:
    """BM25 retrieval layer for Matching C2."""

    def __init__(self, indexer: Any) -> None:
        """Bind the lexical layer to an existing Matching indexer.

        Args:
            indexer: Matching indexer instance exposing the persisted BM25 bundle.
        Returns:
            None.
        """
        self.indexer = indexer

    def build_query_tokens(
        self,
        entites: dict[str, list[dict[str, Any]]],
        priority_tokens: Sequence[str] | None = None,
    ) -> list[str]:
        """Build the lexical BM25 query tokens from the entity families defined in the spec.

        We intentionally do not re-check the entity confidence values in this layer.
        The upstream NER contract is responsible for passing only usable entities to
        Matching, which keeps C1 and C2 consistent with each other.

        `priority_tokens` are optional discriminant terms extracted from the offer's
        "priorites et attentes specifiques". They are appended AFTER the entity
        tokens and deduplicated against them, so priorities enrich the lexical query
        without duplicating core signals or exploding lexical noise. When empty, the
        token list is exactly the spec-defined one.

        Args:
            entites: Matching input entities coming from the NER service.
            priority_tokens: Optional discriminant lexical tokens from offer priorities.
        Returns:
            Lowercased lexical tokens ready for BM25 scoring.
        """
        tokens: list[str] = []

        # The entity order is kept explicit so the query construction stays easy to
        # compare with the written specification during reviews.
        for entite_type in LEXICAL_ENTITY_ORDER:
            for entite in entites.get(entite_type, []):
                valeur = str(entite.get("valeur", "")).strip()
                if not valeur:
                    continue
                tokens.extend(self._tokenize_text(valeur))

        # Soft enrichment: add priority tokens not already carried by the entities.
        if priority_tokens:
            present = set(tokens)
            for token in priority_tokens:
                normalized = str(token or "").strip().lower()
                if normalized and normalized not in present:
                    present.add(normalized)
                    tokens.append(normalized)

        return tokens

    def search(
        self,
        entites: dict[str, list[dict[str, Any]]],
        top_k: int = DEFAULT_TOP_K,
        priority_tokens: Sequence[str] | None = None,
    ) -> list[LexicalCandidate]:
        """Score indexed profiles lexically and return the best BM25 candidates.

        Args:
            entites: Matching input entities from the NER service.
            top_k: Maximum number of lexical candidates to return.
            priority_tokens: Optional discriminant lexical tokens from offer priorities.
        Returns:
            A ranked list of C2 candidates ready for downstream fusion.
        """
        query_tokens = self.build_query_tokens(entites, priority_tokens=priority_tokens)
        if not query_tokens:
            logger.warning("C2 lexical search received no usable query signal")
            return []

        bundle = self.indexer.load_bm25_index()
        if bundle.index is None:
            logger.warning("C2 lexical search cannot run because the BM25 index is empty")
            return []

        raw_scores = bundle.index.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(raw_scores)),
            key=lambda index: raw_scores[index],
            reverse=True,
        )

        candidates: list[LexicalCandidate] = []
        for corpus_index in ranked_indexes:
            score = float(raw_scores[corpus_index])

            # Documents with a non-positive BM25 score do not provide useful lexical
            # evidence for the current query, so we stop once the sorted list reaches them.
            if score <= 0.0:
                break

            metadata = self._deserialize_metadata(bundle.metadatas[corpus_index])
            candidates.append(
                LexicalCandidate(
                    profil_id=str(bundle.ids[corpus_index]),
                    org=str(metadata.get("org", "")),
                    rang_c2=len(candidates) + 1,
                    score_c2_bm25=round(score, 6),
                    lexical_text=str(bundle.texts[corpus_index]),
                    metadata=metadata,
                )
            )

            # We stop as soon as enough useful candidates have been collected so the
            # lexical layer remains aligned with the spec top-K contract.
            if len(candidates) >= top_k:
                break

        return candidates

    @staticmethod
    def _tokenize_text(text: str) -> list[str]:
        """Tokenize text with the same normalization rule used by the BM25 indexer.

        Args:
            text: Raw entity value or lexical string.
        Returns:
            Lowercased tokens split on punctuation and whitespace.
        """
        return [token for token in TOKEN_SPLIT_PATTERN.split(text.lower()) if token]

    @staticmethod
    def _deserialize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """Decode list-like metadata fields stored as JSON strings by the indexer.

        Args:
            metadata: Raw metadata dictionary loaded from the BM25 bundle.
        Returns:
            A metadata dictionary where list-like fields are decoded when possible.
        """
        parsed_metadata = dict(metadata)
        for key in ("zones", "certifications", "types_partenariat"):
            value = parsed_metadata.get(key)
            if isinstance(value, str):
                try:
                    parsed_metadata[key] = json.loads(value)
                except json.JSONDecodeError:
                    # Keeping the original string is safer than failing here because
                    # downstream layers may still prefer partial metadata over a crash.
                    logger.debug("Could not decode metadata field %s as JSON", key)
        return parsed_metadata
