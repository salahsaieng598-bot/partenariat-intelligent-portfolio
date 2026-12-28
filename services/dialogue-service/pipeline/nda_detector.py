"""Contractual signal detection for the Dialogue Advisory Agent pipeline.

This module implements Step 6 of `dialogue_pipeline_spec.md`.
It detects confidentiality and exclusivity signals from:

- the assembled offer text
- the extracted entity payload already stored by the dialogue service

The detector is intentionally simple and local in v1. Its role is to turn
implicit wording into explicit workflow flags that later dialogue orchestration
can use to propose NDA generation or highlight exclusivity clauses.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Final, Mapping, Sequence

NDA_KEYWORDS: Final[tuple[str, ...]] = (
    "confidentiel",
    "confidentialite",
    "accord de confidentialite",
    "secret",
    "proprietaire",
    "schema technique",
    "projections financieres",
    "donnees sensibles",
    "non-divulgation",
    "accord de non-divulgation",
)

EXCLUSIVITY_KEYWORDS: Final[tuple[str, ...]] = (
    "exclusif",
    "exclusivite",
    "zone exclusive",
    "non exclusif",
    "exclusivite territoriale",
    "droit exclusif",
)

ACTIONABLE_NDA_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"\b(?:besoin|necessite|necessaire|requis|obligatoire|prevoir|prevoyons|prevu|"
        r"signe|signer|avec|sous)\b(?:\s+\w+){0,4}\s+\bnda\b"
    ),
    re.compile(
        r"\bnda\b(?:\s+\w+){0,4}\s+\b(?:requis|necessaire|obligatoire|prevu|"
        r"signe|signer)\b"
    ),
)

ADVISORY_NDA_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bqu est ce qu un nda\b"),
    re.compile(r"\bc est quoi un nda\b"),
    re.compile(r"\bexpliquez moi un nda\b"),
    re.compile(r"\bdefinition d un nda\b"),
)

ENTITY_KEY_ALIASES: Final[tuple[str, ...]] = ("entites", "entites_validees")


def detecter_signaux_contractuels(
    texte: str,
    ner_output: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect NDA and exclusivity signals from text and extracted entities.

    Args:
        texte: Assembled offer text or current dialogue description.
        ner_output: Optional payload containing `entites` or `entites_validees`.
    Returns:
        A small structured payload with boolean flags and short user-facing
        messages when a contractual signal is detected.
    """
    normalized_text = fold_text(texte or "")
    entities = _extract_entities(ner_output or {})

    nda_from_text = _has_nda_signal_from_text(normalized_text)
    nda_from_entities = _has_non_empty_field(entities, "confidentialite")

    exclusivity_from_text = any(
        keyword in normalized_text for keyword in EXCLUSIVITY_KEYWORDS
    )
    exclusivity_from_entities = _has_non_empty_field(entities, "exclusivite")

    nda_required = nda_from_text or nda_from_entities
    exclusivity_detected = exclusivity_from_text or exclusivity_from_entities

    return {
        "nda_required": nda_required,
        "exclusivity_detected": exclusivity_detected,
        "message_nda": (
            "Un NDA est recommandé — des informations confidentielles ont été détectées."
            if nda_required
            else None
        ),
        "message_exclusivite": (
            "Une clause d'exclusivité a été détectée dans votre offre."
            if exclusivity_detected
            else None
        ),
    }


def _extract_entities(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve the entity container from supported dialogue or NER payload shapes."""
    for key in ENTITY_KEY_ALIASES:
        if key in payload and isinstance(payload[key], Mapping):
            return payload[key]

    if _looks_like_entities_mapping(payload):
        return payload

    return {}


def _looks_like_entities_mapping(payload: Mapping[str, Any]) -> bool:
    """Check whether the payload is already the entity mapping itself."""
    if not payload:
        return False

    supported_fields = {"confidentialite", "exclusivite"}
    return any(field_name in payload for field_name in supported_fields)


def _has_non_empty_field(entities: Mapping[str, Any], field_name: str) -> bool:
    """Return `True` when one entity list contains at least one usable item."""
    field_value = entities.get(field_name, [])
    if not isinstance(field_value, Sequence) or isinstance(field_value, (str, bytes)):
        return False

    for item in field_value:
        if isinstance(item, Mapping) and str(item.get("valeur", "")).strip():
            return True

    return False


def fold_text(value: str) -> str:
    """Lowercase and remove accents for robust keyword matching."""
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(char for char in normalized if not unicodedata.combining(char)).lower()


def _has_nda_signal_from_text(normalized_text: str) -> bool:
    """Return `True` only for actionable confidentiality wording in the offer text."""
    collapsed_text = normalize_signal_text(normalized_text)

    if _looks_like_advisory_nda_reference(collapsed_text):
        return False

    if any(keyword in collapsed_text for keyword in NDA_KEYWORDS):
        return True

    return any(pattern.search(collapsed_text) for pattern in ACTIONABLE_NDA_PATTERNS)


def normalize_signal_text(value: str) -> str:
    """Collapse punctuation so local NDA phrase matching stays predictable."""
    return re.sub(r"[^a-z0-9]+", " ", fold_text(value)).strip()


def _looks_like_advisory_nda_reference(normalized_text: str) -> bool:
    """Return `True` for question-style NDA mentions that should stay advisory."""
    return any(pattern.search(normalized_text) for pattern in ADVISORY_NDA_PATTERNS)
