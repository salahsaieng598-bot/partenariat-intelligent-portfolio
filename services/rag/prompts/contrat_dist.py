"""Prompt template for the distribution contract."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Parties",
    "Produits et services",
    "Territoire exclusif ou non exclusif",
    "Obligations distributeur",
    "Obligations fournisseur",
    "Conditions financieres",
    "Objectifs et quotas",
    "Duree et renouvellement",
    "Resiliation et reprise stock",
    "Droit applicable",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
    "Loi 73-17 sur les delais de paiement.",
    "Loi 09-08 relative a la protection des donnees personnelles.",
)

ADDITIONAL_RULES = (
    "Precise clairement le territoire, l'exclusivite et les obligations commerciales.",
    "Definis la reprise du stock et les conditions de sortie de relation.",
)


def build_contrat_dist_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the distribution contract prompt."""
    return build_document_prompt(
        document_name="Contrat de Distribution",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_contrat_dist_prompt(context, retrieved_clauses)
