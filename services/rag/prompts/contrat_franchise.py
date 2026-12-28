"""Prompt template for the franchise contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Parties",
    "Objet et perimetre reseau",
    "Marque et signes distinctifs",
    "Savoir-faire et assistance",
    "Conditions financieres",
    "Obligations franchiseur",
    "Obligations franchise",
    "Duree et renouvellement",
    "Resiliation",
    "Droit applicable",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
    "Federation Marocaine de la Franchise (FMF) - pas de loi specifique franchise au Maroc.",
    "Loi 73-17 sur les delais de paiement.",
    "Loi 09-08 relative a la protection des donnees personnelles.",
)

ADDITIONAL_RULES = (
    "Compense l'absence de loi specifique franchise par des clauses claires et robustes.",
    "Precise le savoir-faire transmis, l'usage de la marque et l'assistance continue.",
    "Utilise entreprise_a comme franchiseur et entreprise_b comme franchise si ces informations sont presentes dans le contexte.",
    "N'invente pas de montants, pourcentages, nombre de points de vente, duree precise ou seuils financiers si ces elements ne sont pas fournis dans le contexte; utilise [A COMPLETER] ou une formulation neutre.",
    "N'affiche jamais de note explicative, de remarque interne ou de bloc intermediaire de traçabilite dans le corps du contrat.",
)


def build_contrat_franchise_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the franchise contract prompt."""
    return build_document_prompt(
        document_name="Contrat de Franchise",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_contrat_franchise_prompt(context, retrieved_clauses)
