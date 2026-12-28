"""Richer dialogue-state schema for the offer-building branch.

This module keeps two perspectives explicit inside the dialogue layer:

- ``company_profile`` describes the enterprise making the request
- ``partnership_requirements`` describes the partner and deal requirements

The downstream NER/Matching contract stays unchanged, but only
requirement-side fields should be translated into Matching filters.
Requester-side facts remain available for offer persistence, later BASS
scoring, and document context.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class DialogueFieldDefinition:
    """Describe one internal dialogue-state field."""

    key: str
    label: str
    question: str
    block: str
    bucket: str
    layer: str
    multi_value: bool = False
    matching_contract_field: str | None = None


DIALOGUE_FIELD_DEFINITIONS: tuple[DialogueFieldDefinition, ...] = (
    DialogueFieldDefinition(
        key="org_name",
        label="Nom de l'entreprise",
        question="Quel est le nom de votre entreprise ?",
        block="identite_entreprise",
        bucket="company_profile",
        layer="layer_1",
    ),
    DialogueFieldDefinition(
        key="forme_juridique",
        label="Forme juridique",
        question="Quelle est la forme juridique de votre entreprise ?",
        block="identite_entreprise",
        bucket="company_profile",
        layer="layer_3",
    ),
    DialogueFieldDefinition(
        key="zone_implantation",
        label="Ville ou region de l'entreprise",
        question="Dans quelle ville ou region votre entreprise est-elle basee ?",
        block="identite_entreprise",
        bucket="company_profile",
        layer="layer_3",
    ),
    DialogueFieldDefinition(
        key="date_creation",
        label="Date de creation",
        question="Depuis combien d'annees votre entreprise est-elle active ?",
        block="identite_entreprise",
        bucket="company_profile",
        layer="layer_3",
    ),
    DialogueFieldDefinition(
        key="secteur_activite",
        label="Secteur d'activite principal",
        question="Dans quel secteur votre entreprise opere-t-elle principalement ?",
        block="activite_principale",
        bucket="company_profile",
        layer="layer_1",
    ),
    DialogueFieldDefinition(
        key="description_activite",
        label="Description de l'activite",
        question="Pouvez-vous decrire brievement l'activite de votre entreprise en 2-3 phrases ?",
        block="activite_principale",
        bucket="company_profile",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="certifications_entreprise",
        label="Certifications de l'entreprise",
        question="Quelles certifications ISO ou equivalentes votre entreprise possede-t-elle ?",
        block="activite_principale",
        bucket="company_profile",
        layer="layer_2",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="taille_effectif",
        label="Effectif de l'entreprise",
        question="Combien d'employes compte votre entreprise ?",
        block="activite_principale",
        bucket="company_profile",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="chiffre_affaires_annuel_mad",
        label="Chiffre d'affaires annuel",
        question="Quel est votre chiffre d'affaires annuel approximatif en MAD ?",
        block="activite_principale",
        bucket="company_profile",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="type_partenaire_recherche",
        label="Type de partenaire recherche",
        question="Quel type de partenaire recherchez-vous ?",
        block="partenariat_recherche",
        bucket="partnership_requirements",
        layer="layer_1",
        matching_contract_field="partenaire",
    ),
    DialogueFieldDefinition(
        key="zone_cible",
        label="Zone geographique cible",
        question="Dans quelle zone geographique souhaitez-vous trouver ce partenaire ?",
        block="partenariat_recherche",
        bucket="partnership_requirements",
        layer="layer_1",
        matching_contract_field="zone",
    ),
    DialogueFieldDefinition(
        key="exigences_sectorielles_partenaire",
        label="Exigences sectorielles pour le partenaire",
        question=(
            "Souhaitez-vous un partenaire dans le meme secteur que votre entreprise "
            "ou dans un secteur precis ?"
        ),
        block="partenariat_recherche",
        bucket="partnership_requirements",
        layer="layer_2",
        matching_contract_field="secteur",
    ),
    DialogueFieldDefinition(
        key="certifications_requises_partenaire",
        label="Certifications requises du partenaire",
        question="Exigez-vous des certifications specifiques chez le partenaire recherche ?",
        block="partenariat_recherche",
        bucket="partnership_requirements",
        layer="layer_2",
        multi_value=True,
        matching_contract_field="certif",
    ),
    DialogueFieldDefinition(
        key="duree_partenariat",
        label="Duree souhaitee",
        question="Quelle est la duree souhaitee pour ce partenariat ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="budget_partenariat_mad",
        label="Budget ou volume d'affaires",
        question="Quel est le budget ou le volume d'affaires prevu ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="obligations_particulieres",
        label="Obligations ou conditions particulieres",
        question="Y a-t-il des obligations ou conditions particulieres a imposer au partenariat ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        # Internal, semi-structured memory of free-form refinement instructions
        # ("oriente vers...", "ajoute une priorite...", "precise que le partenaire
        # doit...") that do not map to a narrow NER slot. It enriches the active
        # offer + docgen context, but is deliberately NOT a matching hard filter
        # and is NOT auto-published (publication only exposes the public subset).
        key="partner_expectations",
        label="Attentes et priorites specifiques sur le partenaire",
        question="Souhaitez-vous preciser des attentes ou priorites particulieres sur le partenaire ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="exclusivite_partenariat",
        label="Exclusivite",
        question="Souhaitez-vous que ce partenariat soit exclusif sur une zone ou un secteur ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="confidentialite_partagee",
        label="Confidentialite partagee",
        question="Des informations confidentielles seront-elles partagees dans ce partenariat ?",
        block="conditions_contractuelles",
        bucket="partnership_requirements",
        layer="layer_2",
    ),
    DialogueFieldDefinition(
        key="experience_partenariat",
        label="Experience en partenariats",
        question="Votre entreprise a-t-elle deja eu des partenariats similaires ?",
        block="contexte_preferences",
        bucket="company_profile",
        layer="layer_3",
    ),
    DialogueFieldDefinition(
        key="preference_taille_partenaire",
        label="Preference de taille du partenaire",
        question="Avez-vous une preference sur la taille du partenaire recherche ?",
        block="contexte_preferences",
        bucket="partnership_requirements",
        layer="layer_3",
        matching_contract_field="taille",
    ),
    DialogueFieldDefinition(
        key="exclusions_partenaire",
        label="Secteurs ou entreprises a exclure",
        question="Y a-t-il des secteurs ou entreprises a exclure chez le partenaire recherche ?",
        block="contexte_preferences",
        bucket="partnership_requirements",
        layer="layer_3",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="delai_recherche",
        label="Delai souhaite",
        question="Sous quel delai souhaitez-vous trouver un partenaire ?",
        block="contexte_preferences",
        bucket="partnership_requirements",
        layer="layer_3",
    ),
    DialogueFieldDefinition(
        key="counterparty_name",
        label="Nom de la contrepartie",
        question="Quel est le nom exact de l'autre partie ou du partenaire concerne par ce document ?",
        block="contrepartie_documentaire",
        bucket="counterparty_profile",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="counterparty_zone",
        label="Zone de la contrepartie",
        question="Dans quelle ville, region ou pays cette contrepartie est-elle basee ?",
        block="contrepartie_documentaire",
        bucket="counterparty_profile",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="counterparty_sector",
        label="Secteur de la contrepartie",
        question="Dans quel secteur d'activite opere cette contrepartie ?",
        block="contrepartie_documentaire",
        bucket="counterparty_profile",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="counterparty_registration",
        label="Immatriculation de la contrepartie",
        question="Connaissez-vous le numero d'immatriculation ou les references legales de cette contrepartie ?",
        block="contrepartie_documentaire",
        bucket="counterparty_profile",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="counterparty_representative",
        label="Representant de la contrepartie",
        question="Quel est le nom et la fonction du representant de cette contrepartie ?",
        block="contrepartie_documentaire",
        bucket="counterparty_profile",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="signature_place",
        label="Lieu de signature",
        question="Dans quelle ville ou quel lieu ce document sera-t-il signe ?",
        block="meta_document",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="signature_date",
        label="Date de signature",
        question="Faut-il mentionner une date de signature precise pour ce document ?",
        block="meta_document",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="governing_law",
        label="Droit applicable",
        question="Quel droit applicable souhaitez-vous mentionner dans ce document ?",
        block="meta_document",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="jurisdiction_clause",
        label="Juridiction competente",
        question="Souhaitez-vous preciser une juridiction ou un tribunal competent ?",
        block="meta_document",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="publication_title",
        label="Titre de publication",
        question="Quel titre public souhaitez-vous donner a cet appel a candidatures ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="public_opportunity_summary",
        label="Resume public de l'opportunite",
        question="Comment souhaitez-vous presenter publiquement cette opportunite en quelques lignes ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="submission_deadline",
        label="Date limite de soumission",
        question="Quelle est la date limite de soumission des candidatures ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="submission_channel",
        label="Canal de soumission",
        question="Par quel canal les candidatures doivent-elles etre envoyees ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="contact_email_or_point",
        label="Contact de publication",
        question="Quel contact ou quelle adresse email faut-il afficher pour cette publication ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="required_candidate_documents",
        label="Documents candidats requis",
        question="Quels documents les candidats doivent-ils fournir obligatoirement ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="eligibility_criteria_required",
        label="Criteres d'eligibilite obligatoires",
        question="Quels sont les criteres d'eligibilite obligatoires pour les candidats ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="evaluation_criteria",
        label="Criteres d'evaluation",
        question="Quels sont les criteres d'evaluation principaux a afficher ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="submission_language",
        label="Langue de soumission",
        question="Dans quelle langue les candidatures doivent-elles etre soumises ?",
        block="rfp_publication",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_type",
        label="Type de NDA",
        question="Souhaitez-vous un NDA unilateral ou mutuel ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_purpose",
        label="Objet du NDA",
        question="Dans quel but les informations confidentielles seront-elles partagees ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_confidential_scope",
        label="Perimetre de confidentialite",
        question="Quelles informations doivent etre considerees comme confidentielles ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_duration",
        label="Duree de confidentialite",
        question="Pendant combien de temps l'obligation de confidentialite doit-elle s'appliquer ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_return_destroy_obligation",
        label="Restitution ou destruction",
        question="Faut-il prevoir la restitution ou la destruction des informations en fin de relation ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_authorized_access",
        label="Acces autorise aux informations",
        question="Qui pourra acceder aux informations confidentielles cote destinataire ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="nda_exclusions",
        label="Exclusions du NDA",
        question="Souhaitez-vous mentionner des exclusions classiques a la confidentialite ?",
        block="nda_details",
        bucket="document_context",
        layer="docgen",
        multi_value=True,
    ),
    DialogueFieldDefinition(
        key="loi_object",
        label="Objet de la LOI",
        question="Quel est l'objet precis de cette lettre d'intention ?",
        block="loi_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="binding_scope",
        label="Portee contraignante",
        question="Cette lettre d'intention doit-elle etre non contraignante ou certaines clauses doivent-elles etre contraignantes ?",
        block="loi_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="loi_validity_period",
        label="Duree de validite de la LOI",
        question="Pendant combien de temps cette lettre d'intention restera-t-elle valable ?",
        block="loi_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="preliminary_commitments",
        label="Engagements preliminaires",
        question="Quels engagements preliminaires les parties acceptent-elles deja de mentionner ?",
        block="loi_details",
        bucket="document_context",
        layer="docgen",
    ),
    DialogueFieldDefinition(
        key="conditions_precedent",
        label="Conditions suspensives",
        question="Y a-t-il des conditions suspensives ou prealables a mentionner dans cette LOI ?",
        block="loi_details",
        bucket="document_context",
        layer="docgen",
        multi_value=True,
    ),
)

DIALOGUE_FIELDS_BY_KEY: dict[str, DialogueFieldDefinition] = {
    definition.key: definition for definition in DIALOGUE_FIELD_DEFINITIONS
}

COMPANY_PROFILE_FIELDS: tuple[str, ...] = tuple(
    definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.bucket == "company_profile"
)
PARTNERSHIP_REQUIREMENT_FIELDS: tuple[str, ...] = tuple(
    definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.bucket == "partnership_requirements"
)
COUNTERPARTY_PROFILE_FIELDS: tuple[str, ...] = tuple(
    definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.bucket == "counterparty_profile"
)
DOCUMENT_CONTEXT_FIELDS: tuple[str, ...] = tuple(
    definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.bucket == "document_context"
)
MATCHING_REQUIREMENT_FIELDS: tuple[str, ...] = tuple(
    definition.key
    for definition in DIALOGUE_FIELD_DEFINITIONS
    if definition.matching_contract_field is not None
)
DUAL_PERSPECTIVE_FIELD_FAMILIES: dict[str, tuple[str, str]] = {
    "secteur": ("secteur_activite", "exigences_sectorielles_partenaire"),
    "zone": ("zone_implantation", "zone_cible"),
    "certif": ("certifications_entreprise", "certifications_requises_partenaire"),
    "taille": ("taille_effectif", "preference_taille_partenaire"),
}
ABSENCE_SENTINELS_BY_FIELD: dict[str, str] = {
    "certifications_entreprise": "Aucune certification",
    "certifications_requises_partenaire": "Aucune certification requise",
    "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
    "preference_taille_partenaire": "Aucune preference de taille",
    "exclusivite_partenariat": "Aucune exclusivite demandee",
    "confidentialite_partagee": "Aucune exigence de confidentialite particuliere",
}

PRIORITY_LAYER_1_FIELDS: tuple[str, ...] = (
    "org_name",
    "secteur_activite",
    "type_partenaire_recherche",
    "zone_cible",
)
PRIORITY_LAYER_2_FIELDS: tuple[str, ...] = (
    "description_activite",
    "certifications_entreprise",
    "taille_effectif",
    "chiffre_affaires_annuel_mad",
    "exigences_sectorielles_partenaire",
    "certifications_requises_partenaire",
    "duree_partenariat",
    "budget_partenariat_mad",
    "obligations_particulieres",
    "exclusivite_partenariat",
    "confidentialite_partagee",
)
PRIORITY_LAYER_3_FIELDS: tuple[str, ...] = (
    "forme_juridique",
    "zone_implantation",
    "date_creation",
    "experience_partenariat",
    "preference_taille_partenaire",
    "exclusions_partenaire",
    "delai_recherche",
)

PRIORITY_GROUPS: dict[str, dict[str, Any]] = {
    "layer_1": {
        "label": "Fondation offre et matching",
        "fields": PRIORITY_LAYER_1_FIELDS,
        "notes": (
            "ORG reste requis pour le futur record d'offre. Seuls les besoins "
            "partenaire issus de cette couche pourront alimenter le handoff Matching."
        ),
    },
    "layer_2": {
        "label": "Enrichissement metier et contractuel",
        "fields": PRIORITY_LAYER_2_FIELDS,
        "notes": (
            "Champs fortement recommandes pour enrichir l'offre sans confondre le "
            "profil entreprise avec les exigences sur le partenaire."
        ),
    },
    "layer_3": {
        "label": "Contexte et preferences optionnelles",
        "fields": PRIORITY_LAYER_3_FIELDS,
        "notes": "Contexte utile pour les futures versions et les filtres plus fins.",
    },
}

BLOCKING_PRIORITY_LAYERS: tuple[str, ...] = ("layer_1",)


def build_empty_dialogue_state() -> dict[str, dict[str, Any]]:
    """Return the empty richer dialogue-state container."""
    return {
        definition.key: {
            "value": [] if definition.multi_value else None,
            "score": None,
            "source": None,
            "question": definition.question,
        }
        for definition in DIALOGUE_FIELD_DEFINITIONS
    }


def build_priority_status(
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Compute completion status for the three priority layers."""
    state = dialogue_state or {}
    status: dict[str, dict[str, Any]] = {}

    for layer_name, metadata in PRIORITY_GROUPS.items():
        fields = tuple(metadata["fields"])
        missing_fields = [
            field_name
            for field_name in fields
            if not has_dialogue_value((state.get(field_name) or {}).get("value"))
        ]
        status[layer_name] = {
            "label": metadata["label"],
            "fields": list(fields),
            "missing_fields": missing_fields,
            "is_complete": not missing_fields,
            "notes": metadata["notes"],
        }

    return status


def has_dialogue_value(value: Any) -> bool:
    """Return ``True`` when a dialogue-state slot contains a meaningful value."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(has_dialogue_value(item) for item in value)
    return True


def is_absence_value(field_key: str, value: Any) -> bool:
    """Return ``True`` when a slot value encodes an explicit absence or no-preference answer."""
    if value is None:
        return False
    sentinel = ABSENCE_SENTINELS_BY_FIELD.get(field_key)
    if sentinel is None:
        return False
    if isinstance(value, list):
        return any(is_absence_value(field_key, item) for item in value)
    return str(value).strip().casefold() == sentinel.casefold()


def get_dialogue_field_definition(field_key: str) -> DialogueFieldDefinition:
    """Return one field definition by key."""
    return DIALOGUE_FIELDS_BY_KEY[field_key]


def get_fields_for_bucket(bucket: str) -> tuple[str, ...]:
    """Return the ordered field keys that belong to one dialogue bucket."""
    if bucket == "company_profile":
        return COMPANY_PROFILE_FIELDS
    if bucket == "partnership_requirements":
        return PARTNERSHIP_REQUIREMENT_FIELDS
    if bucket == "counterparty_profile":
        return COUNTERPARTY_PROFILE_FIELDS
    if bucket == "document_context":
        return DOCUMENT_CONTEXT_FIELDS
    raise ValueError(f"Unknown dialogue bucket: {bucket}")


def split_dialogue_state_by_bucket(
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return a bucketed snapshot of the richer dialogue state."""
    state = clone_dialogue_state(dialogue_state)
    return {
        "company_profile": {
            field_key: deepcopy(state[field_key]) for field_key in COMPANY_PROFILE_FIELDS
        },
        "partnership_requirements": {
            field_key: deepcopy(state[field_key])
            for field_key in PARTNERSHIP_REQUIREMENT_FIELDS
        },
        "counterparty_profile": {
            field_key: deepcopy(state[field_key]) for field_key in COUNTERPARTY_PROFILE_FIELDS
        },
        "document_context": {
            field_key: deepcopy(state[field_key]) for field_key in DOCUMENT_CONTEXT_FIELDS
        },
    }


def get_blocking_missing_fields(
    priority_status: Mapping[str, Mapping[str, Any]] | None,
    blocking_layers: tuple[str, ...] = BLOCKING_PRIORITY_LAYERS,
) -> list[str]:
    """Return the ordered missing fields that currently block offer progression."""
    status = priority_status or {}
    missing_fields: list[str] = []

    for layer_name in blocking_layers:
        layer_status = status.get(layer_name, {})
        layer_missing_fields = layer_status.get("missing_fields", [])
        if isinstance(layer_missing_fields, list):
            missing_fields.extend(str(field_name) for field_name in layer_missing_fields)

    return missing_fields


def select_next_blocking_field(
    priority_status: Mapping[str, Mapping[str, Any]] | None,
    blocking_layers: tuple[str, ...] = BLOCKING_PRIORITY_LAYERS,
) -> str | None:
    """Return the next richer dialogue field that should be asked now."""
    missing_fields = get_blocking_missing_fields(
        priority_status=priority_status,
        blocking_layers=blocking_layers,
    )
    return missing_fields[0] if missing_fields else None


def clone_dialogue_state(
    dialogue_state: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Return a mutable deep copy of a richer dialogue-state payload."""
    if not dialogue_state:
        return build_empty_dialogue_state()
    return deepcopy(dict(dialogue_state))
