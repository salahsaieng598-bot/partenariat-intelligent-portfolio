"""Completeness rules for the Dialogue Advisory Agent pipeline.

This module implements Step 2 of `dialogue_pipeline_spec.md`.
It exposes the required field sets for each downstream pipeline plus a
small, pure helper that reports which fields are still missing.

The validator intentionally stays local and deterministic:
- no API calls
- no model loading
- no session mutation

It is designed to work with the NER-shaped payload (`entites`) and the
dialogue-side validated memory shape (`entites_validees`) so later steps can
reuse the same rules before and after the canonical NER handoff.
"""

from __future__ import annotations

from typing import Any, Mapping

CONFIDENCE_THRESHOLD: float = 0.70

FIELDS_MATCHING: tuple[str, ...] = ("secteur", "zone", "partenaire")
FIELDS_BASS: tuple[str, ...] = ("secteur", "zone", "taille", "certif", "partenaire")
FIELDS_DOCGEN: tuple[str, ...] = ("org", "zone", "duree", "montant")

REQUIRED_FIELDS_BY_PIPELINE: dict[str, tuple[str, ...]] = {
    "matching": FIELDS_MATCHING,
    "bass": FIELDS_BASS,
    "docgen": FIELDS_DOCGEN,
}

KNOWN_ENTITY_FIELDS: set[str] = {
    "secteur",
    "nace",
    "certif",
    "zone",
    "taille",
    "partenaire",
    "org",
    "montant",
    "duree",
    "obligation",
    "exclusivite",
    "confidentialite",
    "legal",
}


def champs_manquants(
    payload: Mapping[str, Any],
    pipeline: str,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> list[str]:
    """Return the missing fields for one downstream pipeline.

    A field is considered missing when:
    - it is absent from the entities container
    - it is present but empty
    - all extracted entities for that field stay below the confidence threshold

    Args:
        payload: Either a full NER/dialogue payload containing `entites` or
            `entites_validees`, or a direct mapping of entity fields.
        pipeline: Target downstream pipeline name (`matching`, `bass`, or
            `docgen`).
        confidence_threshold: Minimum confidence score accepted as usable.
    Returns:
        The ordered list of missing field names for the target pipeline.
    Raises:
        ValueError: If the pipeline name is unsupported or the payload shape
            cannot be interpreted as an entity container.
    """
    required_fields = get_required_fields(pipeline)
    entities = _extract_entities(payload)

    return [
        field_name
        for field_name in required_fields
        if _is_field_missing(
            field_entities=entities.get(field_name, []),
            confidence_threshold=confidence_threshold,
        )
    ]


def get_required_fields(pipeline: str) -> tuple[str, ...]:
    """Return the required fields for one supported downstream pipeline."""
    normalized_pipeline = pipeline.strip().lower()
    try:
        return REQUIRED_FIELDS_BY_PIPELINE[normalized_pipeline]
    except KeyError as exc:
        supported = ", ".join(sorted(REQUIRED_FIELDS_BY_PIPELINE))
        raise ValueError(
            f"Unsupported pipeline '{pipeline}'. Supported pipelines: {supported}."
        ) from exc


def est_pret_pour_pipeline(
    payload: Mapping[str, Any],
    pipeline: str,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> bool:
    """Return `True` when no required field is missing for the target pipeline."""
    return not champs_manquants(
        payload=payload,
        pipeline=pipeline,
        confidence_threshold=confidence_threshold,
    )


def _extract_entities(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve the entity container from supported dialogue or NER payloads.

    Supported shapes:
    - `{"entites": {...}}` from the NER contract
    - `{"entites_validees": {...}}` from the dialogue internal state
    - `{...}` direct entity mapping when the caller already extracted the
      nested container
    """
    if "entites" in payload and isinstance(payload["entites"], Mapping):
        return payload["entites"]

    if "entites_validees" in payload and isinstance(payload["entites_validees"], Mapping):
        return payload["entites_validees"]

    if _looks_like_direct_entities_mapping(payload):
        return payload

    raise ValueError(
        "Payload must contain 'entites' or 'entites_validees', or be a direct "
        "entity mapping."
    )


def _looks_like_direct_entities_mapping(payload: Mapping[str, Any]) -> bool:
    """Check whether the payload already looks like an entities container."""
    return bool(payload) and all(field_name in KNOWN_ENTITY_FIELDS for field_name in payload)


def _is_field_missing(field_entities: Any, confidence_threshold: float) -> bool:
    """Return `True` when no usable entity exists for one field."""
    if not isinstance(field_entities, list) or not field_entities:
        return True

    # A single entity at or above the threshold is enough to consider the field
    # complete for the current pipeline step.
    return not any(
        _entity_score(entity) >= confidence_threshold for entity in field_entities
    )


def _entity_score(entity: Any) -> float:
    """Read an entity confidence score defensively.

    Invalid or missing scores fall back to `0.0` so malformed items never count
    as complete.
    """
    if not isinstance(entity, Mapping):
        return 0.0

    score = entity.get("score", 0.0)
    if isinstance(score, (int, float)):
        return float(score)

    return 0.0
