"""Prompt template for the LOI document."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Identification parties",
    "Objet de l'intention",
    "Points d'accord preliminaires",
    "Engagements mutuels",
    "Conditions suspensives",
    "Duree validite LOI",
    "Droit applicable marocain",
    "Mention non contraignant",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
)

ADDITIONAL_RULES = (
    "Rappelle explicitement le caractere precontractuel de la lettre d'intention.",
    "Distingue les clauses engageantes des clauses non contraignantes.",
    "N'invente jamais de forme juridique, de nationalite, de ville, d'adresse, de numero d'immatriculation ou de representant si ces informations ne sont pas presentes dans le contexte.",
    "N'invente jamais de delai, d'engagement operationnel, d'engagement financier, de condition suspensive ou de calendrier si ces informations ne sont pas explicitement fournies dans le contexte.",
    "Si une information manque, conserve [A COMPLETER] ou une formulation neutre plutot que d'affirmer un fait non fourni.",
    "N'insere pas d'identifiant technique, d'UUID d'offre, de note de revision ou de commentaire interne dans le document final.",
)


def build_loi_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the LOI prompt from context and retrieved clauses."""
    return build_document_prompt(
        document_name="LOI - Lettre d'Intention",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_loi_prompt(context, retrieved_clauses)
