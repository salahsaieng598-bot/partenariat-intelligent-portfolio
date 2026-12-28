"""Prompt template for the subcontracting contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Parties",
    "Objet et perimetre prestations",
    "Prix et facturation",
    "Delais et planning",
    "Obligations qualite et certifications",
    "Responsabilites et penalites",
    "Sous-traitance cascade",
    "Propriete intellectuelle",
    "Resiliation",
    "Droit applicable",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
    "Loi 73-17 sur les delais de paiement.",
    "Loi 09-08 relative a la protection des donnees personnelles.",
)

ADDITIONAL_RULES = (
    "Les clauses de prix et facturation doivent respecter la Loi 73-17.",
    "Integre les exigences qualite, certifications et responsabilites de sous-traitance.",
    "Utilise entreprise_a comme donneur d'ordre / Client et entreprise_b comme sous-traitant si ces informations sont presentes dans le contexte.",
    "N'invente jamais de prix, pourcentages de penalites, montants, delais chiffres, certifications techniques, normes ISO/CE ou verification OMPIC si ces elements ne sont pas fournis dans le contexte.",
    "Si un element commercial ou technique manque, utilise un placeholder juridique propre comme [A COMPLETER].",
    "N'ajoute jamais REVISION REQUISE ou REVISION REQUISEE de toi-meme. Ce bandeau est gere par le systeme apres validation.",
)


def build_contrat_st_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the subcontracting contract prompt."""
    return build_document_prompt(
        document_name="Contrat de Sous-Traitance",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_contrat_st_prompt(context, retrieved_clauses)
