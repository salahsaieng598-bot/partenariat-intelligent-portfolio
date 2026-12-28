"""Prompt template for the NDA document."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from services.rag.prompts import build_prompt as build_document_prompt

SECTIONS = (
    "Identification parties",
    "Definition informations confidentielles",
    "Obligations confidentialite",
    "Duree et exceptions",
    "Sanctions violation",
    "Droit applicable marocain",
)

LEGAL_REFERENCES = (
    "Droit applicable : Droit marocain - Code de commerce Loi 15-95.",
    "Loi 09-08 relative a la protection des donnees personnelles.",
    "Tribunal competent : Tribunal de Commerce.",
)

ADDITIONAL_RULES = (
    "Le document final doit etre un NDA propre et complet, pas un resume des clauses retrouvees.",
    "Utilise entreprise_a et entreprise_b comme parties principales si ces champs sont fournis dans le contexte.",
    "Ne conserve les noms provenant des clauses RAG que s'ils correspondent au contexte fourni; sinon remplace-les par les parties du contexte ou par [A COMPLETER].",
    "Utilise les clauses RAG pour leur structure juridique, pas pour leurs exemples metier specifiques.",
    "Si une clause RAG mentionne un projet, un secteur, une institution, une activite ou un cas d'usage qui n'apparait pas dans le contexte fourni, ignore ce contenu specifique et remplace-le par une formulation neutre ou adaptee au contexte courant.",
    "Ne reprends jamais dans le document final un projet ou une activite specifique provenant d'un template si ce projet n'est pas explicitement mentionne dans le contexte utilisateur.",
    "N'invente jamais d'adresse, de numero d'immatriculation, de qualite du representant ou d'identifiant legal si ces informations ne sont pas presentes dans le contexte.",
    "N'invente jamais de ville, de nationalite, de delai operationnel ou d'engagement commercial si ces informations ne sont pas explicitement fournies dans le contexte.",
    "Si une information d'identification manque, conserve [A COMPLETER] plutot que d'inventer un fait juridique ou societaire.",
    "La definition des informations confidentielles doit rester concise et directement liee au contexte fourni; n'ecris jamais de liste encyclopedique ou repetitive.",
    "Definis clairement les informations confidentielles et les exceptions.",
    "Precise les sanctions et voies de recours en cas de violation.",
    "Si date_generation est fournie dans le contexte, reutilise-la telle quelle dans le pied de page.",
    "Dans le pied de page, liste uniquement les references de sources sous la forme 'source | chunk_id'.",
)


def build_nda_prompt(
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
) -> str:
    """Build the NDA prompt from context and retrieved clauses."""
    return build_document_prompt(
        document_name="NDA - Accord de Confidentialite",
        context=context,
        retrieved_clauses=retrieved_clauses,
        sections=SECTIONS,
        legal_references=LEGAL_REFERENCES,
        additional_rules=ADDITIONAL_RULES,
    )


def build_prompt(context: Mapping[str, Any], retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Convenience alias used later by the generator."""
    return build_nda_prompt(context, retrieved_clauses)
