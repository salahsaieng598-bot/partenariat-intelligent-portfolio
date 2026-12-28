"""Shared helpers for RAG prompt templates."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from langchain_core.prompts import PromptTemplate

SYSTEM_ROLE = "Tu es un expert juridique marocain specialise en droit des affaires."

COMMON_RULES: tuple[str, ...] = (
    "Redige tout le document en francais professionnel.",
    "Produis uniquement le document final. N'affiche jamais les titres internes du prompt comme 'Clauses recuperees depuis le RAG', 'Contexte de generation', 'Structure obligatoire du document', 'References juridiques marocaines' ou 'Regles obligatoires'.",
    "N'explique pas ta methode et ne commente pas les consignes. Ne recopie pas le prompt.",
    "Inscris clairement que le systeme est une aide a la decision et que la decision finale appartient a l'humain.",
    "Utilise le contexte marocain pour les montants, les regions et la verification OMPIC.",
    "Si un nom d'entreprise est fourni en arabe, propose une transliteration lisible en francais.",
    "Appuie-toi sur les clauses recuperees ci-dessous pour rediger, mais ne les recopie pas brut. Reformule-les dans un document final propre.",
    "Cite les sources de clauses uniquement dans le pied de page de tracabilite.",
    "Ne fabrique pas de loi et reste strictement dans le droit marocain mentionne.",
    "Utilise les valeurs du contexte si elles sont presentes. N'invente pas de noms, dates, adresses, montants ou numeros d'immatriculation qui ne sont pas fournis.",
    "Si une information manque, laisse un placeholder juridique propre comme [A COMPLETER] au lieu d'inventer.",
    "Ajoute un pied de page de tracabilite avec la date de generation, la version du modele et les sources de clauses utilisees.",
    "Si des contradictions apparaissent entre clauses, ajoute seulement en tete du document : REVISION REQUISE.",
)

TRACEABILITY_RULE = (
    "Le pied de page obligatoire doit contenir exactement ces libelles : date_generation, model_version, clause_sources_utilisees."
)
MAX_CLAUSE_CHARS = 600
MAX_TOTAL_CLAUSE_CHARS = 2200


def build_prompt(
    *,
    document_name: str,
    context: Mapping[str, Any],
    retrieved_clauses: Sequence[Mapping[str, Any] | str],
    sections: Sequence[str],
    legal_references: Sequence[str],
    additional_rules: Sequence[str] = (),
) -> str:
    """Build the final prompt text for one document family."""
    # Each prompt follows the same recipe:
    # 1. fixed legal role, 2. retrieved clauses, 3. business context,
    # 4. required structure, 5. legal constraints, 6. document-specific rules.
    # We also add a strict output contract so smaller local models are less likely
    # to leak prompt instructions into the generated document.
    template = PromptTemplate.from_template(
        """
{system_role}

Redige uniquement le document final demande, en francais professionnel.
Document a generer : {document_name}

Clauses RAG utiles :
{clauses_block}

Contexte :
{context_block}

Sections obligatoires :
{sections_block}

References juridiques :
{legal_references_block}

Regles :
{rules_block}

Sortie attendue :
- Commence directement par le document final.
- Ne recopie jamais les titres du prompt.
- Termine par le pied de page de tracabilite obligatoire.
""".strip()
    )

    return template.format(
        system_role=SYSTEM_ROLE,
        document_name=document_name,
        clauses_block=_format_clauses(retrieved_clauses),
        context_block=_format_context(context),
        sections_block=_format_numbered_sections(sections),
        legal_references_block=_format_bullets(legal_references),
        rules_block=_format_bullets([*COMMON_RULES, TRACEABILITY_RULE, *additional_rules]),
    )


def _format_context(context: Mapping[str, Any]) -> str:
    """Render the generation context as an easy-to-read bullet list."""
    if not context:
        return "- Aucun contexte fourni."

    lines = []
    for key, value in context.items():
        lines.append(f"- {key}: {_format_value(value)}")
    return "\n".join(lines)


def _format_clauses(retrieved_clauses: Sequence[Mapping[str, Any] | str]) -> str:
    """Render retrieved clauses and keep source metadata visible for citation."""
    if not retrieved_clauses:
        return "- Aucune clause recuperee. Si l'information manque, reste prudent et signale les hypothses minimales."

    lines: list[str] = []
    total_chars = 0
    for index, clause in enumerate(retrieved_clauses, start=1):
        if isinstance(clause, str):
            compact_text = _compact_text(clause, MAX_CLAUSE_CHARS)
            lines.append(f"{index}. [source inconnue] {compact_text}")
            total_chars += len(compact_text)
            if total_chars >= MAX_TOTAL_CLAUSE_CHARS:
                break
            continue

        source = clause.get("source", "source_inconnue")
        chunk_id = clause.get("chunk_id", "chunk_inconnu")
        text = clause.get("text", "")
        compact_text = _compact_text(str(text), MAX_CLAUSE_CHARS)
        lines.append(f"{index}. [{source} | {chunk_id}] {compact_text}")
        total_chars += len(compact_text)
        if total_chars >= MAX_TOTAL_CLAUSE_CHARS:
            break

    return "\n".join(lines)


def _format_numbered_sections(sections: Sequence[str]) -> str:
    """Render the mandatory section plan as a numbered list."""
    return "\n".join(f"{index}. {section}" for index, section in enumerate(sections, start=1))


def _format_bullets(items: Sequence[str]) -> str:
    """Render plain bullet lines for readable instructions."""
    return "\n".join(f"- {item}" for item in items)


def _format_value(value: Any) -> str:
    """Convert context values to readable prompt text."""
    if value is None:
        return "null"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) if value else "[]"
    if isinstance(value, dict):
        return ", ".join(f"{key}={_format_value(item)}" for key, item in value.items()) or "{}"
    return str(value)


def _compact_text(text: str, max_chars: int) -> str:
    """Compact whitespace and trim clause text so prompts stay CPU-friendly."""
    compacted = re.sub(r"\s+", " ", text).strip()
    if len(compacted) <= max_chars:
        return compacted
    return compacted[: max_chars - 3].rstrip() + "..."
