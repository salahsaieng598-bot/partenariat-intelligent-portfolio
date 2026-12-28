"""Mapping helpers between the richer dialogue state and the existing contracts.

The dialogue branch can now store a fuller internal schema while preserving the
unchanged NER-shaped payload required by Matching.
"""

from __future__ import annotations

from copy import deepcopy
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from .dialogue_schema import (
        DIALOGUE_FIELD_DEFINITIONS,
        build_empty_dialogue_state,
        build_priority_status,
        clone_dialogue_state,
        is_absence_value,
    )
except ImportError:
    MODULE_DIR = Path(__file__).resolve().parent
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    from dialogue_schema import (  # type: ignore
        DIALOGUE_FIELD_DEFINITIONS,
        build_empty_dialogue_state,
        build_priority_status,
        clone_dialogue_state,
        is_absence_value,
    )

DIALOGUE_FORM_KEY_ALIASES: dict[str, str] = {
    "org": "org_name",
    "nom_entreprise": "org_name",
    "company_name": "org_name",
    "forme_juridique": "forme_juridique",
    "legal_form": "forme_juridique",
    "zone_implantation": "zone_implantation",
    "ville_siege": "zone_implantation",
    "region_siege": "zone_implantation",
    "date_creation": "date_creation",
    "anciennete": "date_creation",
    "description_activite": "description_activite",
    "description_profil": "description_activite",
    "certifications_entreprise": "certifications_entreprise",
    "taille_effectif": "taille_effectif",
    "effectif_entreprise": "taille_effectif",
    "chiffre_affaires_annuel_mad": "chiffre_affaires_annuel_mad",
    "chiffre_affaires": "chiffre_affaires_annuel_mad",
    "ca_annuel": "chiffre_affaires_annuel_mad",
    "type_partenaire": "type_partenaire_recherche",
    "partenaire_recherche": "type_partenaire_recherche",
    "zone_cible": "zone_cible",
    "target_zone": "zone_cible",
    "exigences_sectorielles": "exigences_sectorielles_partenaire",
    "sector_requirements": "exigences_sectorielles_partenaire",
    "certifications_requises": "certifications_requises_partenaire",
    "required_certifications": "certifications_requises_partenaire",
    "duree": "duree_partenariat",
    "duree_partenariat": "duree_partenariat",
    "montant": "budget_partenariat_mad",
    "budget": "budget_partenariat_mad",
    "budget_partenariat_mad": "budget_partenariat_mad",
    "obligation": "obligations_particulieres",
    "obligations": "obligations_particulieres",
    "exclusivite": "exclusivite_partenariat",
    "confidentialite": "confidentialite_partagee",
    "experience_partenariat": "experience_partenariat",
    "historique_partenariat": "experience_partenariat",
    "preference_taille_partenaire": "preference_taille_partenaire",
    "taille_partenaire_preferee": "preference_taille_partenaire",
    "exclusions": "exclusions_partenaire",
    "liste_noire": "exclusions_partenaire",
    "delai_recherche": "delai_recherche",
    "urgence": "delai_recherche",
}

ENTITY_TO_DIALOGUE_FIELD_MAP: dict[str, tuple[str, ...]] = {
    "org": ("org_name",),
    "secteur": ("secteur_activite",),
    "certif": ("certifications_entreprise",),
    "taille": ("taille_effectif",),
    "partenaire": ("type_partenaire_recherche",),
    "zone": ("zone_cible",),
    "montant": ("budget_partenariat_mad",),
    "duree": ("duree_partenariat",),
    "obligation": ("obligations_particulieres",),
    "exclusivite": ("exclusivite_partenariat",),
    "confidentialite": ("confidentialite_partagee",),
}

DIALOGUE_TO_ENTITY_FIELD_MAP: dict[str, str] = {
    "org_name": "org",
    "secteur_activite": "secteur",
    "certifications_entreprise": "certif",
    "certifications_requises_partenaire": "certif",
    "zone_cible": "zone",
    "type_partenaire_recherche": "partenaire",
    "preference_taille_partenaire": "taille",
    "taille_effectif": "taille",
    "chiffre_affaires_annuel_mad": "taille",
    "budget_partenariat_mad": "montant",
    "duree_partenariat": "duree",
    "obligations_particulieres": "obligation",
    "exclusivite_partenariat": "exclusivite",
    "confidentialite_partagee": "confidentialite",
}


def build_dialogue_state_snapshot(
    current_state: Mapping[str, Mapping[str, Any]] | None,
    entites_validees: Mapping[str, list[Mapping[str, Any]]] | None,
    raw_form_payload: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Merge entity/form signals into the richer 22-field dialogue state."""
    next_state = clone_dialogue_state(current_state)
    _apply_form_updates(next_state, raw_form_payload or {})
    _apply_entity_updates(next_state, entites_validees or {})
    return next_state, build_priority_status(next_state)


def dialogue_state_to_entity_payload(
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
    fallback_entities: Mapping[str, list[Mapping[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Map the richer state back to the existing NER-like entity payload."""
    merged_entities = _clone_entities(fallback_entities)
    state = dialogue_state or build_empty_dialogue_state()

    for dialogue_field, entity_field in DIALOGUE_TO_ENTITY_FIELD_MAP.items():
        slot = state.get(dialogue_field, {})
        value = slot.get("value")
        score = slot.get("score")
        source = slot.get("source")
        if is_absence_value(dialogue_field, value):
            continue
        for normalized_value in _iter_dialogue_values(value):
            _upsert_entity(
                merged_entities,
                entity_field,
                normalized_value,
                score if isinstance(score, (int, float)) else 0.95,
                str(source or "dialogue_state"),
            )

    return merged_entities


def build_matching_contract_from_dialogue_state(
    offre_id: str,
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
    fallback_entities: Mapping[str, list[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build the unchanged Matching handoff contract from the richer state."""
    return {
        "offre_id": offre_id,
        "entites": dialogue_state_to_entity_payload(
            dialogue_state=dialogue_state,
            fallback_entities=fallback_entities,
        ),
    }


# Authoritative requirement-side -> Matching field mapping.
# Source of truth: the `matching_contract_field` declarations in dialogue_schema.
# Only partner-requirement fields drive Matching (see dialogue_schema docstring);
# requester-side facts stay in offer persistence / docgen / future BASS.
MATCHING_PRIMARY_DIALOGUE_FIELD: dict[str, str] = {
    definition.matching_contract_field: definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.matching_contract_field is not None
}

# Company-side soft fallback, used ONLY when the requirement is not stated.
# - secteur: "same sector as me" is the common implicit intent -> use the company
#   sector as a soft C1/C2 RANKING signal. secteur is NOT a C3 hard filter, so this
#   can never wrongly eliminate a candidate.
#
# taille is deliberately EXCLUDED here: it is a C3 hard filter, so injecting the
# requester's own size as a fallback would activate the size-asymmetry elimination
# even when the user never expressed a size preference, silently shrinking recall.
# C3 already skips the size rule when no size reference is given, which is exactly
# the conservative behavior we want. certif, zone and partenaire likewise have no
# company-side fallback so the requester's facts never pollute the partner signal.
MATCHING_COMPANY_FALLBACK_FIELD: dict[str, str] = {
    "secteur": "secteur_activite",
}

# Entity families consumed by Matching (ner_rag_contract section 7). `nace` has no
# dialogue field, so it is only ever sourced from the NER fallback payload.
MATCHING_ENTITY_FAMILIES: tuple[str, ...] = (
    "secteur",
    "nace",
    "certif",
    "zone",
    "taille",
    "partenaire",
)

# Confidence assigned to explicit, user-confirmed requirement values so they pass
# the downstream Matching threshold (score >= 0.70 in C2/C3).
_REQUIREMENT_CONFIDENCE: float = 0.95
_CERTIFICATION_BOUNDARY_PATTERN = re.compile(r"\bconfidentialit", re.IGNORECASE)
_ISO_CERTIFICATION_PATTERN = re.compile(
    r"\bISO(?:\s*/\s*IEC)?\s*[-:]?\s*\d{4,5}(?::\d{4})?\b",
    re.IGNORECASE,
)
_CERTIFICATION_ABSENCE_PREFIXES: tuple[str, ...] = (
    "aucune",
    "none",
    "sans certification",
    "pas de certification",
)
_RELATIVE_SECTOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bmeme\s+secteur\b", re.IGNORECASE),
    re.compile(r"\bsecteur\s+proche\b", re.IGNORECASE),
    re.compile(r"\bsecteur\s+connexe\b", re.IGNORECASE),
    re.compile(r"\bsecteur\s+similaire\b", re.IGNORECASE),
    re.compile(r"\bsame\s+sector\b", re.IGNORECASE),
    re.compile(r"\bclose\s+sector\b", re.IGNORECASE),
)


def build_matching_entites_from_dialogue_state(
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
    fallback_entities: Mapping[str, list[Mapping[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build the Matching `entites` payload from requirement-side dialogue slots.

    This is the faithful Offre -> Matching handoff: Matching must search for the
    partner the user *asked for*, not for companies resembling the requester. The
    payload is therefore built from the partner-requirement fields declared in
    `dialogue_schema` (`matching_contract_field`), with two documented company-side
    fallbacks (secteur, taille) used only when no requirement is stated.

    The NER fallback payload is used for `nace` (no dialogue field exists) and as a
    last-resort source for any requirement family the dialogue could not provide.

    Args:
        dialogue_state: The richer dialogue state holding company and partner slots.
        fallback_entities: NER-derived entities, used for nace and as a fallback.
    Returns:
        A Matching-shaped entity payload limited to the families Matching consumes.
    """
    state = dialogue_state or {}
    ner_entities = fallback_entities or {}
    # Always expose the full set of consumed families (empty when no signal) so the
    # handoff contract stays a stable, predictable shape for the Matching service.
    matching_entites: dict[str, list[dict[str, Any]]] = {
        family: [] for family in MATCHING_ENTITY_FAMILIES
    }

    for matching_field in MATCHING_ENTITY_FAMILIES:
        if matching_field == "nace":
            # NACE is never collected by the dialogue; keep the NER value as-is.
            _copy_fallback_family(matching_entites, ner_entities, "nace")
            continue

        primary_field = MATCHING_PRIMARY_DIALOGUE_FIELD.get(matching_field)
        values = _requirement_values_for_field(state, primary_field)
        source = "partner_requirement"

        if matching_field == "secteur":
            values, source = _resolve_matching_sector_values(
                dialogue_state=state,
                requirement_values=values,
                requirement_field=primary_field,
            )

        if not values:
            fallback_field = MATCHING_COMPANY_FALLBACK_FIELD.get(matching_field)
            fallback_values = _requirement_values_for_field(state, fallback_field)
            if fallback_values:
                values = fallback_values
                source = "inferred_company_profile"

        if values:
            for value in values:
                _upsert_entity(
                    matching_entites,
                    matching_field,
                    value,
                    _REQUIREMENT_CONFIDENCE,
                    source,
                )
            continue

        # Nothing from the dialogue: fall back to whatever NER extracted.
        _copy_fallback_family(matching_entites, ner_entities, matching_field)

    _sanitize_matching_certification_entities(matching_entites)
    return matching_entites


def _sanitize_matching_certification_entities(
    matching_entites: dict[str, list[dict[str, Any]]],
) -> None:
    """Keep certification requirements separate from adjacent offer prose.

    Older offers may contain values such as ``ISO 9001. Confidentialite : oui``
    because both fields were written in one compact message. Matching and BASS
    must receive only the certification label, including when such an offer is
    reopened without rewriting its persisted dialogue state.
    """
    original_entities = list(matching_entites.get("certif") or [])
    matching_entites["certif"] = []
    for entity in original_entities:
        try:
            score = float(entity.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        source = str(entity.get("source") or "dialogue_state")
        for value in _clean_certification_values([entity.get("valeur")]):
            _upsert_entity(matching_entites, "certif", value, score, source)


def _clean_certification_values(values: Iterable[Any]) -> list[str]:
    """Extract usable certification labels from compact free-text values."""
    cleaned: list[str] = []
    for value in values:
        raw_value = str(value or "").strip()
        if not raw_value:
            continue
        raw_value = _CERTIFICATION_BOUNDARY_PATTERN.split(raw_value, maxsplit=1)[0]
        raw_value = raw_value.strip(" \t\r\n,.;:-")
        normalized_prefix = re.sub(r"\s+", " ", raw_value.casefold()).strip()
        if not raw_value or normalized_prefix.startswith(_CERTIFICATION_ABSENCE_PREFIXES):
            continue

        for fragment in re.split(r"[,;|\n]+|\s+(?:et|and)\s+", raw_value):
            candidate = fragment.strip(" \t\r\n,.;:-")
            if not candidate:
                continue
            iso_labels = _ISO_CERTIFICATION_PATTERN.findall(candidate)
            if iso_labels:
                cleaned.extend(re.sub(r"\s+", " ", label).upper() for label in iso_labels)
                continue
            candidate = re.sub(
                r"\s+(?:requise?|obligatoire|souhaitee?|souhaitée?)s?\s*$",
                "",
                candidate,
                flags=re.IGNORECASE,
            ).strip()
            if candidate and len(candidate.split()) <= 8:
                cleaned.append(candidate)
    return _deduplicate_values(cleaned)


def _requirement_values_for_field(
    dialogue_state: Mapping[str, Mapping[str, Any]],
    field_key: str | None,
) -> list[str]:
    """Return usable string values for one dialogue field, skipping absence answers."""
    if not field_key:
        return []
    slot = dialogue_state.get(field_key, {})
    if not isinstance(slot, Mapping):
        return []
    value = slot.get("value")
    if is_absence_value(field_key, value):
        return []
    return list(_iter_dialogue_values(value))


def _resolve_matching_sector_values(
    *,
    dialogue_state: Mapping[str, Mapping[str, Any]],
    requirement_values: list[str],
    requirement_field: str | None,
) -> tuple[list[str], str]:
    """Map relative sector requirements back to the requester's actual sector.

    `meme secteur`, `secteur proche`, and similar phrases are business relations,
    not usable sector queries. Matching should therefore search on the real
    requester sector while keeping the relative requirement only in dialogue
    state for later explanations or future scoring layers.
    """
    if not requirement_values:
        return requirement_values, "partner_requirement"

    if not all(_is_relative_sector_requirement(value) for value in requirement_values):
        return requirement_values, "partner_requirement"

    requester_sector_values = _requirement_values_for_field(dialogue_state, "secteur_activite")
    if requester_sector_values:
        return requester_sector_values, "partner_requirement_relative_to_company_sector"

    # Defensive fallback: if the user expressed only a relative rule but the
    # company sector is still missing, do not emit the noisy placeholder as a
    # lexical/vector sector query. The outer fallback chain can still use NER.
    return [], "partner_requirement"


def _is_relative_sector_requirement(value: str) -> bool:
    """Return True when the text describes a relation to the company sector."""
    normalized_value = str(value or "").strip()
    if not normalized_value:
        return False
    return any(pattern.search(normalized_value) for pattern in _RELATIVE_SECTOR_PATTERNS)


def _copy_fallback_family(
    target: dict[str, list[dict[str, Any]]],
    fallback_entities: Mapping[str, list[Mapping[str, Any]]],
    family: str,
) -> None:
    """Copy one NER entity family into the Matching payload when present."""
    entities = fallback_entities.get(family) or []
    for entity in entities:
        value = str(entity.get("valeur", "")).strip()
        if not value:
            continue
        try:
            score = float(entity.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        _upsert_entity(
            target,
            family,
            value,
            score,
            str(entity.get("source", "ner")),
        )


def _apply_form_updates(
    dialogue_state: dict[str, dict[str, Any]],
    raw_form_payload: Mapping[str, Any],
) -> None:
    """Map richer raw form fields into the dialogue state."""
    for raw_key, raw_value in raw_form_payload.items():
        if not isinstance(raw_key, str):
            continue
        normalized_key = raw_key.strip().lower()
        canonical_field = DIALOGUE_FORM_KEY_ALIASES.get(normalized_key)
        if canonical_field is None and normalized_key in dialogue_state:
            canonical_field = normalized_key
        if canonical_field is None or canonical_field not in dialogue_state:
            continue

        slot = dialogue_state[canonical_field]
        values = list(_iter_form_values(raw_value))
        if not values:
            continue

        if isinstance(slot.get("value"), list):
            slot["value"] = _deduplicate_values(values)
        else:
            slot["value"] = values[0]

        slot["score"] = 0.95
        slot["source"] = "form"


def _apply_entity_updates(
    dialogue_state: dict[str, dict[str, Any]],
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
) -> None:
    """Project the existing validated entities into the richer dialogue schema."""
    for entity_field, dialogue_fields in ENTITY_TO_DIALOGUE_FIELD_MAP.items():
        entity_values = entites_validees.get(entity_field, [])
        if not entity_values:
            continue

        primary_entity = _highest_score_entity(entity_values)
        if primary_entity is None:
            continue

        for dialogue_field in dialogue_fields:
            if dialogue_field not in dialogue_state:
                continue
            slot = dialogue_state[dialogue_field]
            value = str(primary_entity.get("valeur", "")).strip()
            if not value:
                continue

            if isinstance(slot.get("value"), list):
                combined_values = [
                    *list(_iter_dialogue_values(slot.get("value"))),
                    value,
                ]
                slot["value"] = _deduplicate_values(combined_values)
            elif not slot.get("value"):
                slot["value"] = value

            slot["score"] = float(primary_entity.get("score", 0.0))
            slot["source"] = str(primary_entity.get("source", "dialogue_entities"))


def _clone_entities(
    payload: Mapping[str, list[Mapping[str, Any]]] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Clone a validated-entities payload while preserving its current shape."""
    if not payload:
        return {}
    return {
        str(field_name): [deepcopy(dict(entity)) for entity in field_entities]
        for field_name, field_entities in payload.items()
    }


def _iter_form_values(raw_value: Any) -> Iterable[str]:
    """Flatten one form value into clean string values."""
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        values: list[str] = []
        for item in raw_value:
            values.extend(list(_iter_form_values(item)))
        return values
    if isinstance(raw_value, Mapping):
        value = raw_value.get("valeur") or raw_value.get("value")
        return list(_iter_form_values(value))
    text = str(raw_value).strip()
    return [text] if text else []


def _iter_dialogue_values(value: Any) -> Iterable[str]:
    """Yield normalized string values from one dialogue-state slot value."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _highest_score_entity(
    entities: Iterable[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Return the entity with the highest score for one field."""
    best_entity: Mapping[str, Any] | None = None
    best_score = float("-inf")

    for entity in entities:
        try:
            score = float(entity.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        if best_entity is None or score > best_score:
            best_entity = entity
            best_score = score

    return best_entity


def _upsert_entity(
    payload: dict[str, list[dict[str, Any]]],
    field_name: str,
    value: str,
    score: float,
    source: str,
) -> None:
    """Insert one entity while keeping the highest-score duplicate."""
    cleaned_value = value.strip()
    if not cleaned_value:
        return

    field_entities = payload.setdefault(field_name, [])
    normalized_value = cleaned_value.casefold()
    for index, existing_entity in enumerate(field_entities):
        if str(existing_entity.get("valeur", "")).strip().casefold() != normalized_value:
            continue
        try:
            existing_score = float(existing_entity.get("score", 0.0))
        except (TypeError, ValueError):
            existing_score = 0.0
        if existing_score >= score:
            return
        field_entities[index] = {
            "valeur": cleaned_value,
            "score": round(float(score), 2),
            "source": source,
        }
        return

    field_entities.append(
        {
            "valeur": cleaned_value,
            "score": round(float(score), 2),
            "source": source,
        }
    )


def _deduplicate_values(values: Iterable[str]) -> list[str]:
    """Deduplicate plain strings while preserving order."""
    seen: set[str] = set()
    deduplicated: list[str] = []

    for value in values:
        cleaned_value = str(value).strip()
        if not cleaned_value:
            continue
        key = cleaned_value.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(cleaned_value)

    return deduplicated
