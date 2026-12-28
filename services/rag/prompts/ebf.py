"""Prompt template for the EBF document."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Presentation entreprise A",
    "Contexte et motivation",
    "Description besoin",
    "Profil recherche",
    "Perimetre collaboration",
    "Budget et delais",
    "Criteres evaluation",
    "Prochaines etapes",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
)

ADDITIONAL_RULES = (
    "Marque le document en tete avec : CONFIDENTIEL - Usage interne uniquement.",
    "Presente les budgets en MAD.",
    "Reste sur une logique de cadrage interne pour l'entreprise A.",
)


def build_ebf_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the EBF prompt from context and retrieved clauses."""
    return build_document_prompt(
        document_name="EBF - Expression de Besoin Formalisee",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_ebf_prompt(context, retrieved_clauses)
