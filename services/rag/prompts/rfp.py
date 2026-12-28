"""Prompt template for the RFP document."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Presentation opportunite",
    "Profil entreprise A",
    "Nature partenariat",
    "Criteres eligibilite obligatoires",
    "Criteres souhaitables",
    "Documents a fournir",
    "Modalites soumission",
    "Criteres evaluation",
    "Confidentialite",
    "Contact",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
)

ADDITIONAL_RULES = (
    "Le ton doit rester public, professionnel et ouvert aux candidatures.",
    "Presente clairement les pieces a fournir et les delais de soumission.",
    "Mentionne le caractere d'aide a la decision et non de selection automatique.",
)


def build_rfp_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the RFP prompt from context and retrieved clauses."""
    return build_document_prompt(
        document_name="RFP - Request for Partnership / Appel a Candidatures",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_rfp_prompt(context, retrieved_clauses)
