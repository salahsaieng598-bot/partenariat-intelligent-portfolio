"""Prompt template for the multicriteria evaluation grid."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Tableau comparatif Top-N sur 7 variables BASS",
    "Legende des niveaux FAIBLE / MOYEN / ELEVE",
    "Scores numeriques",
    "Alertes risque par candidat",
    "Ligne de synthese",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
)

ADDITIONAL_RULES = (
    "La grille doit etre lisible comme un document d'audit et de comparaison.",
    "Affiche clairement les niveaux, scores numeriques et alertes risque pour chaque candidat.",
)


def build_grille_evaluation_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the evaluation grid prompt."""
    return build_document_prompt(
        document_name="Grille d'Evaluation Multicriteres",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_grille_evaluation_prompt(context, retrieved_clauses)
