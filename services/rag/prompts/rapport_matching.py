"""Prompt template for the matching report."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Synthese du processus",
    "Top-N candidats",
    "Score BASS par candidat avec explication causale",
    "Alertes risque",
    "Recommandation principale",
    "Prochaines etapes suggerees",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
)

ADDITIONAL_RULES = (
    "Le rapport doit rester une aide a la decision humaine, jamais une decision automatique.",
    "Si un candidat a un risk score > 0.75, il faut le signaler explicitement dans la section Alertes risque.",
    "Le tableau Top-N doit etre lisible et expliquer les scores BASS de facon causale.",
)


def build_rapport_matching_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the matching report prompt."""
    return build_document_prompt(
        document_name="Rapport de Matching",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_rapport_matching_prompt(context, retrieved_clauses)
