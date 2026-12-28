"""Local slot filling utilities for the Dialogue Advisory Agent pipeline.

This module implements Step 4 of `dialogue_pipeline_spec.md`.
It provides a lightweight, fully local slot filler that can:

- extract simple entities from one free-text chat message
- normalize website form input into the same internal entity shape
- merge both sources into one payload ready for the dialogue state store

The implementation intentionally uses only deterministic rules for v1:
- regular expressions
- keyword matching
- small normalization helpers

No external API call or model inference is performed here.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from copy import deepcopy
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

Entity = dict[str, Any]
EntityPayload = dict[str, list[Entity]]

MESSAGE_SOURCE = "chat"
FORM_SOURCE = "form"
COMBINED_SOURCE = "chat_and_form"
MESSAGE_SCORE = 0.82
FORM_SCORE = 0.95

ENTITY_FIELDS: tuple[str, ...] = (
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
)

FORM_KEY_ALIASES: dict[str, str] = {
    "secteur": "secteur",
    "sector": "secteur",
    "activite": "secteur",
    "domaine": "secteur",
    "nace": "nace",
    "naf": "nace",
    "code_nace": "nace",
    "code_naf": "nace",
    "certif": "certif",
    "certification": "certif",
    "certifications": "certif",
    "certifications_entreprise": "certif",
    "zone": "zone",
    "zone_geographique": "zone",
    "zone_geo": "zone",
    "region": "zone",
    "ville": "zone",
    "localisation": "zone",
    "taille": "taille",
    "effectif": "taille",
    "taille_effectif": "taille",
    "effectif_entreprise": "taille",
    "ca": "taille",
    "chiffre_affaires": "taille",
    "chiffre_affaires_annuel_mad": "taille",
    "partenaire": "partenaire",
    "type_partenaire": "partenaire",
    "partner_type": "partenaire",
    "org": "org",
    "entreprise": "org",
    "societe": "org",
    "nom_entreprise": "org",
    "nom_societe": "org",
    "montant": "montant",
    "budget": "montant",
    "investissement": "montant",
    "duree": "duree",
    "duration": "duree",
    "obligation": "obligation",
    "conditions": "obligation",
    "exclusivite": "exclusivite",
    "confidentialite": "confidentialite",
    "nda": "confidentialite",
    "counterparty_name": "counterparty_name",
    "counterparty_zone": "counterparty_zone",
    "counterparty_sector": "counterparty_sector",
    "counterparty_registration": "counterparty_registration",
    "counterparty_representative": "counterparty_representative",
    "publication_title": "publication_title",
    "public_opportunity_summary": "public_opportunity_summary",
    "submission_deadline": "submission_deadline",
    "submission_channel": "submission_channel",
    "contact_email_or_point": "contact_email_or_point",
    "required_candidate_documents": "required_candidate_documents",
    "eligibility_criteria_required": "eligibility_criteria_required",
    "evaluation_criteria": "evaluation_criteria",
    "submission_language": "submission_language",
    "nda_type": "nda_type",
    "nda_purpose": "nda_purpose",
    "nda_confidential_scope": "nda_confidential_scope",
    "nda_duration": "nda_duration",
    "nda_return_destroy_obligation": "nda_return_destroy_obligation",
    "nda_authorized_access": "nda_authorized_access",
    "nda_exclusions": "nda_exclusions",
    "loi_object": "loi_object",
    "binding_scope": "binding_scope",
    "loi_validity_period": "loi_validity_period",
    "preliminary_commitments": "preliminary_commitments",
    "conditions_precedent": "conditions_precedent",
    "signature_place": "signature_place",
    "signature_date": "signature_date",
    "governing_law": "governing_law",
    "jurisdiction_clause": "jurisdiction_clause",
}

SECTOR_KEYWORDS: dict[str, tuple[str, ...]] = {
    "logistique industrielle": ("logistique industrielle", "logistique"),
    "transport routier": ("transport routier",),
    "agroalimentaire": ("agroalimentaire", "alimentaire"),
    "informatique et IT": ("informatique", "logiciel", "erp", "saas"),
    "BTP et construction": ("btp", "construction", "batiment", "chantier"),
    "textile et habillement": ("textile", "habillement", "confection"),
    "industrie metallique": ("industrie metallique", "metallurgie", "metallique"),
    "energie renouvelable": ("energie renouvelable", "solaire", "eolien", "photovolta"),
    "agriculture": ("agriculture", "agricole"),
    "commerce et distribution": ("commerce et distribution", "commerce"),
    "sante et pharmacie": ("sante", "pharmacie", "pharmaceutique", "medical"),
}

SHORT_SECTOR_REPLY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "industrie generale",
        re.compile(r"^\s*indus(?:t[a-z]*|r[a-z]*)\s*$", re.IGNORECASE),
    ),
)

ZONE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Europe": ("europe", "union europeenne", "ue"),
    "Tanger": ("tanger",),
    "Casablanca": ("casablanca",),
    "Rabat": ("rabat",),
    "Fes": ("fes", "fès"),
    "Meknes": ("meknes", "meknès"),
    "Marrakech": ("marrakech",),
    "Agadir": ("agadir",),
    "Oujda": ("oujda",),
    "Tetouan": ("tetouan", "tétouan"),
    "France": ("france",),
    "Espagne": ("espagne",),
    "Belgique": ("belgique",),
    "Maghreb": ("maghreb",),
    "Tanger-Tetouan-Al Hoceima": (
        "tanger tetouan al hoceima",
        "tanger-tetouan-al hoceima",
        "tanger-tetouan-al-hoceima",
    ),
}

PARTNER_KEYWORDS: dict[str, tuple[str, ...]] = {
    "distributeur": ("distributeur",),
    "revendeur": ("revendeur",),
    "integrateur": ("integrateur", "intégrateur"),
    "prestataire technique": ("prestataire technique",),
    "partenaire technologique": ("partenaire technologique",),
    "sous-traitant": ("sous-traitant", "sous traitant", "sous-traitance"),
    "fournisseur": ("fournisseur",),
    "joint-venture": ("joint venture", "joint-venture", "coentreprise"),
    "franchise": (
        "franchise",
        "franchiseur",
        "franchisseur",
        "franchisee",
        "franchisé",
        "franchise",
    ),
    "investisseur": ("investisseur", "financement"),
}

CERTIFICATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ISO 9001", re.compile(r"\bISO[\s-]*9001\b", re.IGNORECASE)),
    ("ISO 14001", re.compile(r"\bISO[\s-]*14001\b", re.IGNORECASE)),
    ("ISO 27001", re.compile(r"\bISO[\s-]*27001\b", re.IGNORECASE)),
    ("ISO 45001", re.compile(r"\bISO[\s-]*45001\b", re.IGNORECASE)),
    ("Halal certification", re.compile(r"\bhalal\b", re.IGNORECASE)),
    ("CE marking", re.compile(r"\b(?:marquage\s+ce|ce\s+marking)\b", re.IGNORECASE)),
    ("Bureau Veritas", re.compile(r"\bbureau\s+veritas\b", re.IGNORECASE)),
)

CONFIDENTIALITY_KEYWORDS: tuple[str, ...] = (
    "confidentiel",
    "confidentialite",
    "accord de confidentialite",
    "non-divulgation",
    "donnees sensibles",
    "projections financieres",
)

ACTIONABLE_NDA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:besoin|necessite|necessaire|requis|obligatoire|prevoir|prevoyons|prevu|"
        r"signe|signer|avec|sous)\b(?:\s+\w+){0,4}\s+\bnda\b"
    ),
    re.compile(
        r"\bnda\b(?:\s+\w+){0,4}\s+\b(?:requis|necessaire|obligatoire|prevu|"
        r"signe|signer)\b"
    ),
)

ADVISORY_NDA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bqu est ce qu un nda\b"),
    re.compile(r"\bc est quoi un nda\b"),
    re.compile(r"\bexpliquez moi un nda\b"),
    re.compile(r"\bdefinition d un nda\b"),
)

EXCLUSIVITY_KEYWORDS: tuple[str, ...] = (
    "non exclusif",
    "exclusivite territoriale",
    "zone exclusive",
    "exclusivite",
    "exclusif",
)

NACE_PATTERN = re.compile(r"\b\d{2}(?:\.\d{2})\b")
EMPLOYEE_PATTERN = re.compile(
    r"\b\d{1,5}\s*(?:employes?|employés?|salaries?|salariés?|collaborateurs?)\b",
    re.IGNORECASE,
)
SIZE_CATEGORY_PATTERN = re.compile(r"\b(TPE|PME|ETI|grande entreprise)\b", re.IGNORECASE)
AMOUNT_PATTERN = re.compile(
    r"(?:budget|montant|investissement|enveloppe)\s*(?:de|d'|est de|:)?\s*"
    r"([\d\s.,]+)\s*(MAD|DH|dirhams?|EUR|euros?|€)",
    re.IGNORECASE,
)
DURATION_PATTERN = re.compile(
    r"\b(\d{1,3})\s*(mois|ans?|annees?|années?|semaines?)\b",
    re.IGNORECASE,
)
ORG_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:offre\s+de\s+partenariat|offre)\s+pour\s+"
        r"([A-Z0-9][A-Za-z0-9&'/-]*(?:\s+[A-Z0-9][A-Za-z0-9&'/-]*){0,5})"
        r"(?=\.|,|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:[Jj]e\s+[Ss]uis|[Nn]ous\s+[Ss]ommes|[Jj]e\s+represente|[Jj]e\s+représente)\s+"
        r"([A-Z0-9][A-Za-z0-9&'/-]*(?:\s+[A-Z0-9][A-Za-z0-9&'/-]*){0,5})"
        r"(?=,|\s+entreprise\b|\s+societe\b|\s+société\b|\.|$)"
    ),
    re.compile(
        r"(?:nom de l'entreprise|nom de la societe|nom de la société|notre entreprise|notre societe|notre société)\s*(?:est|:)?\s*"
        r"([A-Z0-9][A-Za-z0-9&' .-]{2,60})",
        re.IGNORECASE,
    ),
    re.compile(r"\b(SARL|SAS|SA|SCI)\s+([A-Z0-9][A-Za-z0-9&' .-]{2,60})"),
    # "[Brand] SARL" / "[Brand] SAS" — legal form trailing the name.
    re.compile(
        r"\b([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,3})\s+(SARL|SAS|SA|SCI)\b"
    ),
    # "[Brand] est une [descriptor]" — natural offer-pitch opening.
    re.compile(
        r"\b([A-Z][A-Za-z0-9&'-]+(?:\s+[A-Z][A-Za-z0-9&'-]+){0,3})\s+"
        r"est\s+(?:une?|la|le)\s+(?:PME|TPE|ETI|grande\s+entreprise|"
        r"societe|société|entreprise|startup|marque|groupe|holding|industriel|"
        r"distributeur|fabricant|producteur)\b"
    ),
)
OBLIGATION_PATTERN = re.compile(
    r"\b(?:obligation(?:s)?|condition(?:s)?|clause(?:s)?|exigence(?:s)?)\b\s*(?:[:\-]|de|d')?\s*([^.;!?]+)",
    re.IGNORECASE,
)


class SlotFiller:
    """Extract and normalize dialogue slots using local deterministic rules."""

    def fill_slots(
        self,
        message: str | None = None,
        form_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Normalize one dialogue turn into the internal dialogue structure.

        Args:
            message: Optional user chat message in free text French.
            form_payload: Optional website form payload.
        Returns:
            A dictionary ready to merge into the dialogue session state.
        Raises:
            ValueError: If both inputs are missing or empty.
        """
        cleaned_message = _clean_text(message)
        normalized_form = normalize_form_input(form_payload or {})

        if not cleaned_message and not normalized_form:
            raise ValueError("At least one non-empty message or form payload is required.")

        message_entities = (
            self.extract_from_message(cleaned_message)
            if cleaned_message
            else empty_entities_payload()
        )
        form_entities = (
            self.normalize_form_payload(normalized_form)
            if normalized_form
            else empty_entities_payload()
        )

        merged_entities = merge_entity_payloads(message_entities, form_entities)
        description = build_description_brute(
            message=cleaned_message,
            normalized_form=normalized_form,
        )

        return {
            "normalized_input": {
                "source": resolve_input_source(cleaned_message, normalized_form),
                "message": cleaned_message or None,
                "form_payload": normalized_form,
            },
            "description_brute": description,
            "entites_validees": merged_entities,
        }

    def extract_from_message(self, message: str) -> EntityPayload:
        """Extract a first-pass entity payload from one free-text message."""
        payload = empty_entities_payload()
        if not message.strip():
            return payload

        normalized_text = fold_text(message)

        self._add_keyword_matches(
            payload=payload,
            field_name="secteur",
            normalized_text=normalized_text,
            keyword_map=SECTOR_KEYWORDS,
            score=MESSAGE_SCORE,
        )
        self._add_keyword_matches(
            payload=payload,
            field_name="zone",
            normalized_text=normalized_text,
            keyword_map=ZONE_KEYWORDS,
            score=MESSAGE_SCORE,
        )
        self._add_keyword_matches(
            payload=payload,
            field_name="partenaire",
            normalized_text=normalized_text,
            keyword_map=PARTNER_KEYWORDS,
            score=MESSAGE_SCORE,
        )

        if not payload["secteur"]:
            short_sector_value = detect_short_sector_reply(message)
            if short_sector_value is not None:
                add_entity(
                    payload,
                    "secteur",
                    short_sector_value,
                    MESSAGE_SCORE,
                    MESSAGE_SOURCE,
                )

        for nace_code in NACE_PATTERN.findall(message):
            add_entity(payload, "nace", nace_code, MESSAGE_SCORE, MESSAGE_SOURCE)

        for certification_value, pattern in CERTIFICATION_PATTERNS:
            if pattern.search(message):
                add_entity(payload, "certif", certification_value, MESSAGE_SCORE, MESSAGE_SOURCE)

        size_category_match = SIZE_CATEGORY_PATTERN.search(message)
        if size_category_match is not None:
            add_entity(
                payload,
                "taille",
                size_category_match.group(1).upper(),
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        employee_match = EMPLOYEE_PATTERN.search(message)
        if employee_match is not None:
            add_entity(
                payload,
                "taille",
                employee_match.group(0).strip(),
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        amount_match = AMOUNT_PATTERN.search(message)
        if amount_match is not None:
            add_entity(
                payload,
                "montant",
                f"{amount_match.group(1).strip()} {amount_match.group(2).strip()}",
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        duration_match = DURATION_PATTERN.search(message)
        if duration_match is not None:
            add_entity(
                payload,
                "duree",
                f"{duration_match.group(1)} {duration_match.group(2)}",
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        for org_value in extract_org_candidates(message):
            add_entity(payload, "org", org_value, MESSAGE_SCORE, MESSAGE_SOURCE)

        obligation_match = OBLIGATION_PATTERN.search(message)
        if obligation_match is not None:
            obligation_value = obligation_match.group(1).strip()
            if obligation_value:
                add_entity(payload, "obligation", obligation_value, MESSAGE_SCORE, MESSAGE_SOURCE)

        exclusivite_value = detect_exclusivite(normalized_text)
        if exclusivite_value is not None:
            add_entity(
                payload,
                "exclusivite",
                exclusivite_value,
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        confidentialite_value = detect_confidentialite(normalized_text)
        if confidentialite_value is not None:
            add_entity(
                payload,
                "confidentialite",
                confidentialite_value,
                MESSAGE_SCORE,
                MESSAGE_SOURCE,
            )

        return payload

    def normalize_form_payload(self, form_payload: Mapping[str, Any]) -> EntityPayload:
        """Convert canonical form values into the internal entity payload shape."""
        payload = empty_entities_payload()

        for field_name, raw_value in form_payload.items():
            for entity in iter_form_entities(field_name=field_name, raw_value=raw_value):
                add_entity(
                    payload,
                    field_name,
                    entity["valeur"],
                    entity["score"],
                    FORM_SOURCE,
                )

        return payload

    def _add_keyword_matches(
        self,
        payload: EntityPayload,
        field_name: str,
        normalized_text: str,
        keyword_map: Mapping[str, Iterable[str]],
        score: float,
    ) -> None:
        """Add canonical values when any of their keywords appear in the message."""
        for canonical_value, keywords in keyword_map.items():
            if any(_keyword_in_text(normalized_text, keyword) for keyword in keywords):
                add_entity(payload, field_name, canonical_value, score, MESSAGE_SOURCE)


def empty_entities_payload() -> EntityPayload:
    """Return the empty internal entity container used by the dialogue service."""
    return {field_name: [] for field_name in ENTITY_FIELDS}


def normalize_form_input(form_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize form field names while preserving the original raw values."""
    normalized_form: dict[str, Any] = {}

    for raw_key, raw_value in form_payload.items():
        canonical_key = canonicalize_form_key(raw_key)
        if canonical_key is None:
            logger.debug("Ignoring unsupported form field '%s'.", raw_key)
            continue

        normalized_form[canonical_key] = deepcopy(raw_value)

    return normalized_form


def canonicalize_form_key(raw_key: Any) -> str | None:
    """Map one raw form field name to the canonical dialogue field name."""
    if not isinstance(raw_key, str):
        return None

    key = fold_text(raw_key).replace("-", "_").replace(" ", "_")
    return FORM_KEY_ALIASES.get(key)


def iter_form_entities(field_name: str, raw_value: Any) -> list[Entity]:
    """Normalize one form field value into one or more entities."""
    if isinstance(raw_value, list):
        entities: list[Entity] = []
        for item in raw_value:
            entities.extend(iter_form_entities(field_name, item))
        return entities

    if isinstance(raw_value, Mapping):
        valeur = raw_value.get("valeur") or raw_value.get("value")
        score = raw_value.get("score", FORM_SCORE)
        if not valeur:
            return []
        return [build_entity(str(valeur), float(score), FORM_SOURCE)]

    if isinstance(raw_value, bool):
        return entities_from_boolean_field(field_name, raw_value)

    if raw_value is None:
        return []

    value_text = _clean_text(str(raw_value))
    if not value_text:
        return []

    return [build_entity(value_text, FORM_SCORE, FORM_SOURCE)]


def entities_from_boolean_field(field_name: str, value: bool) -> list[Entity]:
    """Convert boolean form flags into explicit entity values when relevant."""
    if not value:
        return []

    if field_name == "confidentialite":
        return [build_entity("NDA requis", FORM_SCORE, FORM_SOURCE)]

    if field_name == "exclusivite":
        return [build_entity("exclusif", FORM_SCORE, FORM_SOURCE)]

    return []


def merge_entity_payloads(*payloads: Mapping[str, list[Mapping[str, Any]]]) -> EntityPayload:
    """Merge multiple entity payloads while deduplicating by value per field."""
    merged = empty_entities_payload()

    for payload in payloads:
        for field_name in ENTITY_FIELDS:
            for entity in payload.get(field_name, []):
                if not isinstance(entity, Mapping):
                    continue
                valeur = entity.get("valeur")
                score = entity.get("score", 0.0)
                source = entity.get("source", MESSAGE_SOURCE)
                if not valeur:
                    continue
                add_entity(
                    merged,
                    field_name,
                    str(valeur),
                    float(score) if isinstance(score, (int, float)) else 0.0,
                    str(source),
                )

    return merged


def build_description_brute(
    message: str | None,
    normalized_form: Mapping[str, Any],
) -> str:
    """Build the raw description text stored in dialogue memory for this turn."""
    parts: list[str] = []
    if message:
        parts.append(message.strip())

    form_description = compose_form_description(normalized_form)
    if form_description:
        parts.append(form_description)

    return " ".join(parts).strip()


def compose_form_description(form_payload: Mapping[str, Any]) -> str:
    """Convert canonical form fields into a simple French description snippet."""
    if not form_payload:
        return ""

    label_map = {
        "org": "Entreprise",
        "secteur": "Secteur",
        "nace": "Code NACE",
        "certif": "Certifications",
        "zone": "Zone",
        "taille": "Taille",
        "partenaire": "Partenaire recherche",
        "montant": "Budget",
        "duree": "Duree",
        "obligation": "Obligations",
        "exclusivite": "Exclusivite",
        "confidentialite": "Confidentialite",
    }
    sentences: list[str] = []

    for field_name in ENTITY_FIELDS:
        if field_name not in form_payload:
            continue

        rendered_value = render_form_value(form_payload[field_name])
        if not rendered_value:
            continue

        label = label_map.get(field_name, field_name)
        sentences.append(f"{label}: {rendered_value}.")

    return " ".join(sentences)


def render_form_value(value: Any) -> str:
    """Render a form field value into a readable string for the raw description."""
    if isinstance(value, list):
        rendered_items = [render_form_value(item) for item in value]
        return ", ".join(item for item in rendered_items if item)

    if isinstance(value, Mapping):
        inner_value = value.get("valeur") or value.get("value")
        return _clean_text(str(inner_value)) if inner_value is not None else ""

    if isinstance(value, bool):
        return "oui" if value else "non"

    if value is None:
        return ""

    return _clean_text(str(value))


def resolve_input_source(message: str | None, normalized_form: Mapping[str, Any]) -> str:
    """Return the normalized source label for the current input turn."""
    if message and normalized_form:
        return COMBINED_SOURCE
    if normalized_form:
        return FORM_SOURCE
    return MESSAGE_SOURCE


def build_entity(valeur: str, score: float, source: str) -> Entity:
    """Create one normalized internal entity record."""
    return {
        "valeur": valeur.strip(),
        "score": round(score, 2),
        "source": source,
    }


def add_entity(
    payload: EntityPayload,
    field_name: str,
    valeur: str,
    score: float,
    source: str,
) -> None:
    """Insert one entity while deduplicating by case-insensitive normalized value."""
    cleaned_value = _clean_text(valeur)
    if not cleaned_value or field_name not in payload:
        return

    normalized_value = fold_text(cleaned_value)
    for index, existing_entity in enumerate(payload[field_name]):
        if fold_text(str(existing_entity.get("valeur", ""))) != normalized_value:
            continue

        if float(existing_entity.get("score", 0.0)) >= score:
            return

        payload[field_name][index] = build_entity(cleaned_value, score, source)
        return

    payload[field_name].append(build_entity(cleaned_value, score, source))


_LEGAL_FORMS: frozenset[str] = frozenset({"SARL", "SAS", "SA", "SCI"})


def extract_org_candidates(message: str) -> list[str]:
    """Extract simple organization-name candidates from the free-text message."""
    candidates: list[str] = []
    for pattern in ORG_PATTERNS:
        match = pattern.search(message)
        if match is None:
            continue

        if len(match.groups()) == 1:
            candidates.append(match.group(1).strip())
            continue

        # Two-group patterns may carry the legal form in either group depending
        # on whether the name appears before or after the form. We assemble the
        # candidate so the brand stays readable and the form stays uppercase.
        group_one = match.group(1).strip()
        group_two = match.group(2).strip()
        if group_one.upper() in _LEGAL_FORMS:
            candidates.append(f"{group_one.upper()} {group_two}")
        elif group_two.upper() in _LEGAL_FORMS:
            candidates.append(f"{group_one} {group_two.upper()}")
        else:
            candidates.append(group_one)

    return _deduplicate_strings(candidates)


def detect_exclusivite(normalized_text: str) -> str | None:
    """Detect exclusivity language and map it to a simple canonical value."""
    if "non exclusif" in normalized_text:
        return "non exclusif"
    if "exclusivite territoriale" in normalized_text:
        return "exclusivite territoriale"
    if any(keyword in normalized_text for keyword in EXCLUSIVITY_KEYWORDS):
        return "exclusif"
    return None


def detect_confidentialite(normalized_text: str) -> str | None:
    """Detect confidentiality or NDA language from one message."""
    signal_text = normalize_signal_text(normalized_text)

    if _looks_like_advisory_nda_reference(signal_text):
        return None

    if any(keyword in signal_text for keyword in CONFIDENTIALITY_KEYWORDS):
        return "confidentialite"
    if _looks_like_actionable_nda_need(signal_text):
        return "NDA requis"
    return None


def detect_short_sector_reply(message: str) -> str | None:
    """Map very short sector-only answers to a canonical sector value."""
    cleaned_message = _clean_text(message)
    if not cleaned_message:
        return None

    if len(cleaned_message.split()) > 3:
        return None

    normalized_message = fold_text(cleaned_message)
    for canonical_value, pattern in SHORT_SECTOR_REPLY_PATTERNS:
        if pattern.match(normalized_message):
            return canonical_value

    return None


def fold_text(value: str) -> str:
    """Lowercase and remove accents for robust keyword matching."""
    normalized = unicodedata.normalize("NFKD", value)
    return "".join(char for char in normalized if not unicodedata.combining(char)).lower()


def normalize_signal_text(value: str) -> str:
    """Collapse punctuation so contract-signal phrases are easy to match locally."""
    return re.sub(r"[^a-z0-9]+", " ", fold_text(value)).strip()


def _clean_text(value: str | None) -> str:
    """Trim and collapse whitespace in free text values."""
    if value is None:
        return ""

    return " ".join(value.strip().split())


def _looks_like_actionable_nda_need(normalized_text: str) -> bool:
    """Return `True` when the message says an NDA is actually needed."""
    return any(pattern.search(normalized_text) for pattern in ACTIONABLE_NDA_PATTERNS)


def _looks_like_advisory_nda_reference(normalized_text: str) -> bool:
    """Return `True` for question-style NDA mentions that should stay advisory."""
    return any(pattern.search(normalized_text) for pattern in ADVISORY_NDA_PATTERNS)


def _deduplicate_strings(values: Iterable[str]) -> list[str]:
    """Deduplicate strings while preserving the original order."""
    seen: set[str] = set()
    deduplicated: list[str] = []

    for value in values:
        normalized_value = fold_text(value)
        if normalized_value in seen:
            continue
        seen.add(normalized_value)
        deduplicated.append(value)

    return deduplicated


def _keyword_in_text(normalized_text: str, keyword: str) -> bool:
    """Match one keyword as a standalone token or phrase inside normalized text."""
    return re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", normalized_text) is not None
