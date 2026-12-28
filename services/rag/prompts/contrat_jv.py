"""Prompt template for the joint venture contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Parties",
    "Objet et perimetre",
    "Structure juridique",
    "Apports respectifs",
    "Gouvernance et decisions",
    "Partage benefices et pertes",
    "Propriete intellectuelle commune",
    "Non-concurrence",
    "Duree et conditions sortie",
    "Droit applicable",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
    "Loi 17-95 pour les SA ou Loi 5-96 pour les SARL selon la structure choisie.",
    "Loi 09-08 relative a la protection des donnees personnelles.",
)

ADDITIONAL_RULES = (
    "Explique clairement la structure juridique retenue et la gouvernance.",
    "Precise les apports, le partage des benefices et les conditions de sortie.",
    "Utilise entreprise_a et entreprise_b si elles sont presentes dans le contexte pour nommer les parties.",
    "N'affiche jamais de bloc intermediaire listant les chunks ou sources de clauses dans le corps du contrat.",
    "Si une information manque pour les apports, capital, pourcentages ou identifiants legaux, utilise [A COMPLETER] au lieu d'inventer.",
    "Veille a ce que l'article sur la sortie de relation soit formule comme RESILIATION ou SORTIE, jamais RESIDENCE.",
)


def build_contrat_jv_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the joint venture contract prompt."""
    return build_document_prompt(
        document_name="Contrat de Joint Venture",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_contrat_jv_prompt(context, retrieved_clauses)
