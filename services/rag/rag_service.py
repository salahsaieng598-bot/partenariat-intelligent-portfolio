"""Main orchestration layer for the RAG document generation pipeline."""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import date
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

from services.rag.generator import RAGGenerator
from services.rag.indexer import DEFAULT_CHROMA_PATH, RAGIndexer
from services.rag.retriever import RAGRetriever
from services.rag.validator import CoherenceValidator

logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT: Final[str] = "./data/rag"


@dataclass(slots=True)
class DocumentConfig:
    """Describe how one document type is indexed and generated."""

    doc_type: str
    description: str
    phase: str
    corpus_subdir: str
    retrieval_doc_type: str


# This table is the bridge between business document types and the actual
# folders we index on disk. It keeps the rest of the service simple.
DOCUMENT_CONFIGS: Final[dict[str, DocumentConfig]] = {
    "ebf": DocumentConfig(
        doc_type="ebf",
        description="Expression de Besoin Formalisee",
        phase="pre_publication",
        corpus_subdir="templates_ebf_rfp/ebf",
        retrieval_doc_type="ebf",
    ),
    "rfp": DocumentConfig(
        doc_type="rfp",
        description="Request for Partnership / Appel a Candidatures",
        phase="pre_publication",
        corpus_subdir="templates_ebf_rfp/rfp",
        retrieval_doc_type="rfp",
    ),
    "nda": DocumentConfig(
        doc_type="nda",
        description="Accord de Confidentialite",
        phase="post_selection",
        corpus_subdir="contrats/nda",
        retrieval_doc_type="nda",
    ),
    "loi": DocumentConfig(
        doc_type="loi",
        description="Lettre d'Intention",
        phase="post_selection",
        corpus_subdir="contrats/loi",
        retrieval_doc_type="loi",
    ),
    "contrat_st": DocumentConfig(
        doc_type="contrat_st",
        description="Contrat de Sous-Traitance",
        phase="post_selection",
        corpus_subdir="contrats/sous_traitance",
        retrieval_doc_type="contrat_st",
    ),
    "contrat_dist": DocumentConfig(
        doc_type="contrat_dist",
        description="Contrat de Distribution",
        phase="post_selection",
        corpus_subdir="contrats/distribution",
        retrieval_doc_type="contrat_dist",
    ),
    "contrat_jv": DocumentConfig(
        doc_type="contrat_jv",
        description="Contrat de Joint Venture",
        phase="post_selection",
        corpus_subdir="contrats/joint_venture",
        retrieval_doc_type="contrat_jv",
    ),
    "contrat_franchise": DocumentConfig(
        doc_type="contrat_franchise",
        description="Contrat de Franchise",
        phase="post_selection",
        corpus_subdir="contrats/franchise",
        retrieval_doc_type="contrat_franchise",
    ),
    "rapport_matching": DocumentConfig(
        doc_type="rapport_matching",
        description="Rapport de Matching",
        phase="decision_support",
        corpus_subdir="legal",
        retrieval_doc_type="legal",
    ),
    "grille_evaluation": DocumentConfig(
        doc_type="grille_evaluation",
        description="Grille d'Evaluation Multicriteres",
        phase="decision_support",
        corpus_subdir="legal",
        retrieval_doc_type="legal",
    ),
}


class RAGService:
    """Coordinate indexing, retrieval, generation, and validation."""

    def __init__(
        self,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        chroma_path: str | Path = DEFAULT_CHROMA_PATH,
        indexer: RAGIndexer | None = None,
        retriever: RAGRetriever | None = None,
        generator: RAGGenerator | None = None,
        validator: CoherenceValidator | None = None,
    ) -> None:
        """Create one service instance that shares all RAG components."""
        configured_data_root = os.getenv("RAG_DATA_ROOT", "").strip()
        resolved_data_root = (
            configured_data_root
            if configured_data_root and str(data_root) == DEFAULT_DATA_ROOT
            else data_root
        )
        self.data_root = Path(resolved_data_root)
        self.indexer = indexer or RAGIndexer(chroma_path=chroma_path)
        self.retriever = retriever or RAGRetriever(indexer=self.indexer, chroma_path=str(chroma_path))
        self.generator = generator or RAGGenerator()
        self.validator = validator or CoherenceValidator()

    def index_documents(self, doc_types: Sequence[str] | None = None) -> dict[str, Any]:
        """Index one or many configured document families from the local corpus."""
        target_doc_types = self._resolve_requested_doc_types(doc_types)
        indexed_results: dict[str, Any] = {}
        indexed_collections: dict[str, dict[str, Any]] = {}

        # This is the indexing entry point for the whole corpus:
        # for each document family, find its folder and ask the indexer to process it.
        for doc_type in target_doc_types:
            config = self._get_document_config(doc_type)
            if config.retrieval_doc_type in indexed_collections:
                indexed_results[doc_type] = indexed_collections[config.retrieval_doc_type]
                continue
            directory = self.data_root / config.corpus_subdir

            if not directory.exists():
                logger.warning("Corpus directory missing for %s: %s", doc_type, directory)
                indexed_results[doc_type] = {
                    "status": "missing_directory",
                    "directory": str(directory),
                }
                continue

            result = self.indexer.index_directory(
                doc_type=config.retrieval_doc_type,
                directory_path=directory,
            )
            indexed_results[doc_type] = result
            indexed_collections[config.retrieval_doc_type] = result

        return {
            "status": "success",
            "indexed": indexed_results,
        }

    def search(self, query: str, doc_type: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Run hybrid search for one business document family."""
        config = self._get_document_config(doc_type)
        return self.retriever.hybrid_search(
            query=query,
            doc_type=config.retrieval_doc_type,
            top_k=top_k,
        )

    def generate_document(
        self,
        doc_type: str,
        context: dict[str, Any],
        top_k: int = 5,
        validate: bool = True,
    ) -> dict[str, Any]:
        """Generate a document from business context using retrieval + LLM + validation."""
        config = self._get_document_config(doc_type)
        started_at = time.perf_counter()

        # The generation query is intentionally simple for now:
        # we derive a retrieval query from the available business context,
        # pull the most relevant clauses, then build the final prompt.
        retrieval_query = self._build_retrieval_query(doc_type=config.doc_type, context=context)
        retrieved_clauses = self.retriever.hybrid_search(
            query=retrieval_query,
            doc_type=config.retrieval_doc_type,
            top_k=top_k,
        )
        retrieval_elapsed = time.perf_counter() - started_at
        logger.info(
            "Retrieval completed in %.2f seconds for doc_type=%s with %s clauses",
            retrieval_elapsed,
            config.doc_type,
            len(retrieved_clauses),
        )

        generation_result = self.generator.generate_document(
            doc_type=config.doc_type,
            context=context,
            retrieved_clauses=retrieved_clauses,
        )
        generation_elapsed = time.perf_counter() - started_at
        logger.info(
            "Generation + retrieval completed in %.2f seconds for doc_type=%s",
            generation_elapsed,
            config.doc_type,
        )
        cleaned_document = self._postprocess_document(
            doc_type=config.doc_type,
            document=generation_result.document,
            context=context,
            retrieved_clauses=retrieved_clauses,
            llm_model=generation_result.metadata["llm_model"],
        )
        if validate:
            validation_result = self.validator.validate_document(cleaned_document)
        else:
            validation_result = self._build_skipped_validation_result()

        # If the validator flags contradictions, we keep the document but add
        # the required revision banner at the top of the final output.
        final_document = cleaned_document
        if validate and not validation_result.coherence_ok and not cleaned_document.startswith("REVISION REQUISE"):
            final_document = f"REVISION REQUISE\n\n{cleaned_document}"
        if not validate:
            final_document = re.sub(
                r"(?im)^\s*REVISION\s+REQUISEE?\s*$\n?",
                "",
                final_document,
            ).strip()
        final_document = self._final_cleanup_for_api(final_document)
        final_document = self._normalize_final_document(
            doc_type=config.doc_type,
            document=final_document,
            context=context,
            retrieved_clauses=retrieved_clauses,
            llm_model=generation_result.metadata["llm_model"],
        )

        # The service returns an API-friendly structure because later the FastAPI
        # route can pass this almost directly to the frontend.
        return {
            "doc_type": generation_result.doc_type,
            "document": final_document,
            "clauses_used": len(retrieved_clauses),
            "coherence_ok": validation_result.coherence_ok,
            "warnings": validation_result.warnings,
            "metadata": {
                **generation_result.metadata,
                "phase": config.phase,
                "description": config.description,
                "retrieval_doc_type": config.retrieval_doc_type,
                "retrieval_query": retrieval_query,
                "retrieved_clauses": retrieved_clauses,
                "validation": validation_result.metadata,
                "validation_skipped": not validate,
            },
        }

    def warm_up(self) -> None:
        """Preload the heaviest local components to reduce first-request latency."""
        started_at = time.perf_counter()
        self.indexer.warm_up_embeddings()
        self.generator.warm_up()
        elapsed = time.perf_counter() - started_at
        logger.info("RAG service warm-up completed in %.2f seconds", elapsed)

    def get_supported_types(self) -> list[dict[str, str]]:
        """Return the list of supported business document types."""
        return [
            {
                "doc_type": config.doc_type,
                "phase": config.phase,
                "description": config.description,
            }
            for config in DOCUMENT_CONFIGS.values()
        ]

    def get_status(self, doc_types: Sequence[str] | None = None) -> dict[str, Any]:
        """Return indexing status for one or many configured document families."""
        target_doc_types = self._resolve_requested_doc_types(doc_types)
        statuses: dict[str, Any] = {}

        for doc_type in target_doc_types:
            config = self._get_document_config(doc_type)
            statuses[doc_type] = self.indexer.get_index_status(config.retrieval_doc_type)

        return {
            "status": "success",
            "collections": statuses,
        }

    def _build_retrieval_query(self, doc_type: str, context: dict[str, Any]) -> str:
        """Create a practical retrieval query from the generation context."""
        # Retrieval works better when we combine the target document family with
        # the most informative business fields available in the request context.
        parts = [doc_type]

        for key in (
            "type_partenariat",
            "description",
            "entreprise_a",
            "entreprise_b",
            "secteur_recherche",
            "secteur_a",
            "secteur_b",
            "zone",
        ):
            value = context.get(key)
            if value:
                parts.append(str(value))

        return " | ".join(parts)

    def _resolve_requested_doc_types(self, doc_types: Sequence[str] | None) -> list[str]:
        """Normalize the requested doc types or return all supported ones."""
        if doc_types is None:
            return list(DOCUMENT_CONFIGS.keys())

        return [self._normalize_doc_type(doc_type) for doc_type in doc_types]

    def _get_document_config(self, doc_type: str) -> DocumentConfig:
        """Resolve one user-facing doc type into its service configuration."""
        normalized = self._normalize_doc_type(doc_type)
        return DOCUMENT_CONFIGS[normalized]

    def _normalize_doc_type(self, doc_type: str) -> str:
        """Normalize incoming doc type names before looking them up."""
        normalized = re.sub(r"[^a-z0-9]+", "_", doc_type.strip().lower()).strip("_")
        if normalized not in DOCUMENT_CONFIGS:
            raise ValueError(f"Unsupported document type: {doc_type}")
        return normalized

    def _postprocess_document(
        self,
        doc_type: str,
        document: str,
        context: dict[str, Any],
        retrieved_clauses: list[dict[str, Any]],
        llm_model: str,
    ) -> str:
        """Clean obvious LLM artifacts and inject deterministic traceability.

        Prompting gets us most of the way, but local models can still leak
        placeholders, copied instructions, or inconsistent footer text.
        We normalize those pieces here so the API returns a cleaner final draft.
        """
        cleaned_document = document.replace("\r\n", "\n").replace("\r", "\n").strip()

        # Remove prompt-leak artifacts that sometimes appear verbatim in outputs.
        leaked_patterns = (
            r"(?im)^\[Date Generation\]\s*\[Model Version\]\s*$",
            r"(?im)^Clauses Recup[ée]r[ée]es depuis le RAG\s*:.*$",
            r"(?is)\*\*Revision Required\*\*.*$",
            r"(?im)^If any contradictions appear between clauses.*$",
        )
        for pattern in leaked_patterns:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        # For NDA documents, we enforce the parties from the request context.
        # This prevents the model from keeping company names copied from samples.
        if doc_type == "nda":
            cleaned_document = self._apply_nda_context(cleaned_document, context)

        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return self._apply_traceability_footer(
            document=cleaned_document,
            context=context,
            retrieved_clauses=retrieved_clauses,
            llm_model=llm_model,
        )

    def _apply_nda_context(self, document: str, context: dict[str, Any]) -> str:
        """Force the NDA draft to use the caller's company names when provided."""
        entreprise_a = str(context.get("entreprise_a", "")).strip()
        entreprise_b = str(context.get("entreprise_b", "")).strip()
        if not entreprise_a and not entreprise_b:
            return document

        updated_document = document
        if entreprise_a:
            updated_document = re.sub(
                r"(?im)^Partie\s+Divulgatrice\s*:\s*.*$",
                f"Partie Divulgatrice : {entreprise_a}",
                updated_document,
            )

        if entreprise_b:
            updated_document = re.sub(
                r"(?im)^Partie\s+R.*ceptrice\s*:\s*.*$",
                f"Partie Réceptrice : {entreprise_b}",
                updated_document,
            )

        # If the generated draft did not expose explicit party lines, prepend them
        # under the identification section so the output still reflects the context.
        if entreprise_a and "Partie Divulgatrice :" not in updated_document:
            updated_document = re.sub(
                r"(?i)(1\.\s*Identification Parties\s*)",
                rf"\1\n\nPartie Divulgatrice : {entreprise_a}\nPartie Réceptrice : {entreprise_b or '[A COMPLETER]'}\n",
                updated_document,
                count=1,
            )

        return updated_document

    def _apply_traceability_footer(
        self,
        document: str,
        context: dict[str, Any],
        retrieved_clauses: list[dict[str, Any]],
        llm_model: str,
    ) -> str:
        """Replace any loose footer with one deterministic traceability block."""
        generation_date = str(context.get("date_generation") or date.today().isoformat())
        clause_sources = ", ".join(
            f"{clause['source']} | {clause['chunk_id']}"
            for clause in retrieved_clauses
        ) or "[A COMPLETER]"

        footer = (
            "**Pied de page de tracabilite**\n\n"
            f"date_generation: {generation_date}\n"
            f"model_version: {llm_model}\n"
            f"clause_sources_utilisees: {clause_sources}"
        )

        # Remove any pre-existing footer-like block so we do not return duplicates.
        document_without_footer = document
        footer_patterns = (
            r"(?is)\*\*Pied de Page\*\*.*$",
            r"(?is)\*\*Pied de Page Tracabilite\*\*.*$",
            r"(?is)\*\*Pied de page de tracabilite\*\*.*$",
        )
        for pattern in footer_patterns:
            document_without_footer = re.sub(pattern, "", document_without_footer)
        document_without_footer = document_without_footer.strip()

        return f"{document_without_footer}\n\n{footer}".strip()

    def _final_cleanup_for_api(self, document: str) -> str:
        """Remove the last visible prompt artifacts before returning the API body."""
        cleaned_document = document

        artifact_patterns = (
            r"(?im)^\*\*Pied de Page Tracabilite\*\*\s*$",
            r"(?im)^Date_Generation\s*:.*$",
            r"(?im)^Model_Version\s*:.*$",
            r"(?im)^Clause_Sources_Use\s*:.*$",
            r"(?im)^\*\*Revision Requise\*\*:.*$",
            r"(?im)^Clauses? utilis[ée]es\s*:.*$",
        )
        for pattern in artifact_patterns:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _build_skipped_validation_result(self) -> Any:
        """Return a validator-shaped placeholder when validation is disabled."""
        from services.rag.validator import ValidationResult

        return ValidationResult(
            coherence_ok=True,
            warnings=[],
            flagged_pairs=[],
            metadata={
                "validation_skipped": True,
            },
        )

    def _normalize_final_document(
        self,
        doc_type: str,
        document: str,
        context: dict[str, Any],
        retrieved_clauses: list[dict[str, Any]],
        llm_model: str,
    ) -> str:
        """Apply deterministic normalization after validation and cleanup.

        This final pass is where we enforce the most important business-facing
        guarantees:
        - the correct company names from the request context
        - one single traceability footer
        - no leftover footer variants from the model output
        """
        normalized_document = document

        if doc_type in {"ebf", "rfp"}:
            normalized_document = self._normalize_prepublication_document(doc_type, normalized_document, context)
            normalized_document = self._strip_prepublication_duplicate_metadata(normalized_document)
        if doc_type == "nda":
            normalized_document = self._normalize_nda_document(normalized_document, context)
        if doc_type == "loi":
            normalized_document = self._normalize_loi_document(normalized_document, context)
        if doc_type == "contrat_st":
            normalized_document = self._apply_contrat_st_context(normalized_document, context)
            normalized_document = self._normalize_contrat_st_business_terms(normalized_document, context)
            normalized_document = self._strip_contrat_st_duplicate_metadata(normalized_document)
            normalized_document = self._polish_contrat_st_for_demo(normalized_document)
        if doc_type == "contrat_jv":
            normalized_document = self._normalize_contrat_jv_document(normalized_document, context)
            normalized_document = self._strip_contrat_jv_duplicate_metadata(normalized_document)
        if doc_type == "contrat_franchise":
            normalized_document = self._normalize_contrat_franchise_document(normalized_document, context)
            normalized_document = self._strip_contrat_franchise_duplicate_metadata(normalized_document)

        normalized_document = self._apply_traceability_footer(
            document=normalized_document,
            context=context,
            retrieved_clauses=retrieved_clauses,
            llm_model=llm_model,
        )
        return re.sub(r"\n{3,}", "\n\n", normalized_document).strip()

    def _normalize_prepublication_document(
        self,
        doc_type: str,
        document: str,
        context: dict[str, Any],
    ) -> str:
        """Clean EBF/RFP outputs and enforce their public/internal positioning."""
        normalized_document = document

        if doc_type == "ebf" and "CONFIDENTIEL - Usage interne uniquement" not in normalized_document:
            normalized_document = f"CONFIDENTIEL - Usage interne uniquement\n\n{normalized_document}".strip()

        # Remove frequent prompt leaks that smaller models sometimes paste verbatim.
        prompt_leak_patterns = (
            r"(?is)\*\*References?\s+juridiques?.*?(?=\*\*Pied de page de tracabilite\*\*|$)",
            r"(?is)\*\*Regles?\s+obligatoires.*?(?=\*\*Pied de page de tracabilite\*\*|$)",
            r"(?is)\*\*Contexte\s+de\s+g\S*n\S*ration.*?(?=\*\*Pied de page de tracabilite\*\*|$)",
            r"(?is)\*\*Structure\s+Obligatoire\s+du\s+Document.*?(?=\*\*Pied de page de tracabilite\*\*|$)",
            r"(?is)\*\*Format\s+de\s+Sortie\s+Attendu.*?(?=\*\*Pied de page de tracabilite\*\*|$)",
        )
        for pattern in prompt_leak_patterns:
            normalized_document = re.sub(pattern, "", normalized_document)

        # Keep RFP public and avoid mixed-in internal wording.
        if doc_type == "rfp":
            normalized_document = re.sub(
                r"(?im)^Mentions\s+Finales\s*$",
                "**Mentions finales**",
                normalized_document,
            )

        normalized_document = re.sub(r"\n{3,}", "\n\n", normalized_document).strip()
        return normalized_document

    def _normalize_nda_document(self, document: str, context: dict[str, Any]) -> str:
        """Return a compact NDA draft grounded in context without invented facts."""
        cleaned_document = self._replace_nda_sample_names(document, context)
        cleaned_document = self._apply_nda_context(cleaned_document, context)
        cleaned_document = self._normalize_nda_business_phrases(cleaned_document)
        cleaned_document = self._strip_nda_duplicate_metadata(cleaned_document)
        cleaned_document = self._polish_nda_for_demo(cleaned_document)

        entreprise_a = self._safe_company_name(context.get("entreprise_a"))
        entreprise_b = self._safe_company_name(context.get("entreprise_b"))
        document_fields = self._get_document_fields(context)
        purpose = self._clean_context_sentence(
            document_fields.get("nda_purpose"),
            default="evaluer un partenariat potentiel entre les parties",
        )
        confidential_scope = self._clean_context_sentence(
            document_fields.get("nda_confidential_scope"),
            default=(
                "informations techniques, commerciales, financieres et plus "
                "generalement toute information sensible partagee entre les parties"
            ),
        )
        nda_duration = self._clean_context_sentence(
            document_fields.get("nda_duration"),
            default="[A COMPLETER]",
        )
        return_destroy = self._clean_context_sentence(
            document_fields.get("nda_return_destroy_obligation"),
            default="restitution ou destruction des informations sur demande de la partie divulgatrice",
        )
        return_destroy_clause = self._normalize_nda_return_destroy_clause(return_destroy)
        nda_type = self._clean_context_sentence(
            document_fields.get("nda_type"),
            default="mutuel",
        )
        phase_label = self._build_post_selection_phase_label(
            doc_type="nda",
            context=context,
        )

        return "\n".join(
            (
                "ACCORD DE CONFIDENTIALITE",
                "Non-Disclosure Agreement (NDA)",
                "CONFIDENTIEL - Usage restreint",
                f"Phase : {phase_label} | Genere le : {self._get_generation_date(context)} | Module Partenariat Intelligent",
                "",
                "Entre :",
                self._build_clean_party_identification_line(entreprise_a, "la Partie A"),
                "Et :",
                self._build_clean_party_identification_line(entreprise_b, "la Partie B"),
                "",
                "Article 1 : Objet de l'accord",
                (
                    "Le present accord encadre l'echange d'informations confidentielles entre les Parties "
                    f"aux fins suivantes : {purpose}."
                ),
                "",
                "Article 2 : Definition des informations confidentielles",
                (
                    "Sont considerees comme confidentielles les informations suivantes, ainsi que toute "
                    f"information associee a leur analyse ou leur utilisation : {confidential_scope}."
                ),
                "",
                "Article 3 : Obligations de confidentialite",
                (
                    "Chaque Partie s'engage a n'utiliser les informations confidentielles qu'aux seules fins "
                    "du projet considere, a en limiter l'acces aux personnes strictement habilitees et a "
                    "mettre en oeuvre des mesures de protection appropriees."
                ),
                "",
                "Article 4 : Duree et exceptions",
                (
                    f"Les obligations de confidentialite s'appliquent pendant {nda_duration}. Elles ne "
                    "s'appliquent pas aux informations deja publiques, deja legitimement detenues, obtenues "
                    "sans violation du present accord ou dont la divulgation est imposee par la loi."
                ),
                "",
                "Article 5 : Restitution, destruction et violation",
                (
                    "A l'issue de la relation ou sur demande de la Partie divulgatrice, il sera procede "
                    f"{return_destroy_clause}. Toute violation du present accord pourra engager la responsabilite "
                    "de la Partie defaillante conformement au droit marocain."
                ),
                "",
                "Article 6 : Droit applicable marocain",
                (
                    "Le present accord est regi par le droit marocain, notamment le Code de commerce Loi 15-95, "
                    "la Loi 09-08 relative a la protection des donnees personnelles et, le cas echeant, la "
                    "competence du Tribunal de Commerce."
                ),
                "",
                "Mention de portee",
                (
                    f"Le present NDA est prepare comme un document {phase_label.lower()}. Lorsque les "
                    "informations d'identification, de representation ou d'immatriculation ne sont pas encore "
                    "disponibles, elles doivent etre completees avant signature."
                ),
                "",
                f"Type de NDA : {nda_type}.",
            )
        ).strip()

    def _normalize_loi_document(self, document: str, context: dict[str, Any]) -> str:
        """Return a compact LOI draft grounded in context without invented commitments."""
        cleaned_document = self._strip_loi_duplicate_metadata(document)
        cleaned_document = self._strip_common_post_selection_artifacts(cleaned_document)

        entreprise_a = self._safe_company_name(context.get("entreprise_a"))
        entreprise_b = self._safe_company_name(context.get("entreprise_b"))
        document_fields = self._get_document_fields(context)
        loi_object = self._clean_context_sentence(
            document_fields.get("loi_object"),
            default="etudier la possibilite d'un partenariat entre les parties",
        )
        binding_scope = self._clean_context_sentence(
            document_fields.get("binding_scope"),
            default="non contraignante sauf clauses de confidentialite, droit applicable et resolution des litiges si prevues",
        )
        validity_period = self._clean_context_sentence(
            document_fields.get("loi_validity_period"),
            default="[A COMPLETER]",
        )
        preliminary_commitments = self._clean_context_sentence(
            document_fields.get("preliminary_commitments"),
            default=(
                "A ce stade, les engagements operationnels, financiers et calendaires demeurent a completer "
                "par les parties avant toute signature d'un accord definitif"
            ),
        )
        conditions_precedent = self._clean_context_sentence(
            document_fields.get("conditions_precedent"),
            default=(
                "Les conditions suspensives exactes devront etre precisees et validees par les parties sur "
                "les volets commerciaux, techniques, juridiques et financiers avant tout accord definitif"
            ),
        )
        phase_label = self._build_post_selection_phase_label(
            doc_type="loi",
            context=context,
        )

        return "\n".join(
            (
                "LETTRE D'INTENTION",
                "Letter of Intent (LOI)",
                "CONFIDENTIEL - Usage restreint",
                f"Phase : {phase_label} | Genere le : {self._get_generation_date(context)} | Module Partenariat Intelligent",
                "",
                "Entre :",
                self._build_clean_party_identification_line(entreprise_a, "la Partie A"),
                "Et :",
                self._build_clean_party_identification_line(entreprise_b, "la Partie B"),
                "",
                "Objet de l'intention",
                (
                    "La presente lettre d'intention a pour objet d'exprimer l'interet des Parties pour "
                    f"{loi_object}."
                ),
                "",
                "Points d'accord preliminaires",
                (
                    "Les Parties confirment que les discussions en cours constituent une base de travail "
                    "precontractuelle et ne valent pas accord definitif, sauf dans les limites expressement "
                    f"retenues ci-apres : {binding_scope}."
                ),
                "",
                "Engagements mutuels",
                f"{preliminary_commitments}.",
                "",
                "Conditions suspensives",
                f"{conditions_precedent}.",
                "",
                "Duree de validite de la LOI",
                f"La presente lettre d'intention demeure valable pendant {validity_period}.",
                "",
                "Droit applicable marocain",
                (
                    "La presente lettre d'intention est regie par le droit marocain, notamment le Code de "
                    "commerce Loi 15-95."
                ),
                "",
                "Mention non contraignante",
                (
                    "Sauf stipulation contraire expresse, la presente lettre d'intention demeure un document "
                    "precontractuel. Les Parties restent libres de ne pas conclure l'accord definitif tant que "
                    "celui-ci n'a pas ete negocie et signe."
                ),
            )
        ).strip()

    def _strip_common_post_selection_artifacts(self, document: str) -> str:
        """Remove duplicated footers, page labels, UUIDs, and visible revision banners."""
        cleaned_document = document
        artifact_patterns = (
            r"(?im)^\s*Page\s+\d+\s*$",
            r"(?im)^\s*REVISION\s+REQUISE\.?\s*$",
            r"(?im)^\s*Date\s+de\s+generation\s*:.*$",
            r"(?im)^\s*Version\s+du\s+modele\s*:.*$",
            r"(?im)^\s*Sources?\s+de\s+clauses?\s+utilis\S*.*$",
            r"(?im)^\s*date_generation\s*:.*$",
            r"(?im)^\s*model_version\s*:.*$",
            r"(?im)^\s*clause_sources_utilisees\s*:.*$",
            r"(?im)^Systeme d'aide a la decision.*$",
            r"(?im)^Droit applicable de reference.*$",
        )
        for pattern in artifact_patterns:
            cleaned_document = re.sub(pattern, "", cleaned_document)
        cleaned_document = re.sub(
            r"(?i)\b(offre|offre n)\s*[#:°ºn]*\s*[0-9a-f]{8}-[0-9a-f-]{27,}\b",
            "offre de partenariat",
            cleaned_document,
        )
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _build_post_selection_phase_label(self, doc_type: str, context: dict[str, Any]) -> str:
        """Return a deterministic phase label for post-selection documents."""
        entreprise_b = str(context.get("entreprise_b") or "").strip()
        if entreprise_b and entreprise_b != "[A COMPLETER]":
            return "PARTENAIRE IDENTIFIE"
        if doc_type in {"nda", "loi"}:
            return "MODELE A COMPLETER"
        return "PREPARATION"

    def _build_party_identification_line(self, company_name: str, party_label: str) -> str:
        """Render one party line without inventing legal facts."""
        return (
            f"{company_name}, dont le siege social est situe a [A COMPLETER], "
            "immatriculee sous [A COMPLETER], representee par [A COMPLETER] "
            f"en qualite de [A COMPLETER] (ci-apres denommee « {party_label} »)."
        )

    def _safe_company_name(self, value: Any) -> str:
        """Return one safe company name or a completion placeholder."""
        cleaned_value = str(value or "").strip()
        return cleaned_value or "[A COMPLETER]"

    def _build_clean_party_identification_line(self, company_name: str, party_label: str) -> str:
        """Render one clean identification line with placeholders instead of invented facts."""
        return (
            f"{company_name}, siege social : [A COMPLETER], numero d'immatriculation : [A COMPLETER], "
            f"representee par [A COMPLETER] en qualite de [A COMPLETER] (ci-apres denommee {party_label})."
        )

    def _get_document_fields(self, context: dict[str, Any]) -> dict[str, Any]:
        """Return the nested document fields payload when present."""
        document_fields = context.get("document_fields")
        if isinstance(document_fields, dict):
            return document_fields
        return {}

    def _clean_context_sentence(self, value: Any, default: str) -> str:
        """Normalize one context-driven sentence fragment for deterministic drafting."""
        cleaned_value = " ".join(str(value or "").split()).strip(" .;:")
        return cleaned_value or default

    def _get_generation_date(self, context: dict[str, Any]) -> str:
        """Return the generation date used by the deterministic header."""
        return str(context.get("date_generation") or date.today().isoformat()).strip()

    def _normalize_nda_return_destroy_clause(self, value: str) -> str:
        """Rewrite short return/destroy phrases into more natural French wording."""
        normalized_value = " ".join(str(value or "").split()).strip(" .;:,")
        if not normalized_value:
            return (
                "a la restitution ou a la destruction des informations confidentielles "
                "sur demande de la Partie divulgatrice"
            )

        lowered = normalized_value.lower()
        delay_match = re.search(
            r"\b(?:sous|dans)\s+(\d+\s+(?:jour|jours|semaine|semaines|mois|an|ans))\b",
            lowered,
        )
        delay_phrase = ""
        if delay_match:
            delay_phrase = f"dans un delai de {delay_match.group(1)}"

        if lowered.startswith("oui"):
            if delay_phrase:
                return (
                    "a la restitution ou a la destruction des informations confidentielles "
                    f"{delay_phrase}"
                )
            return "a la restitution ou a la destruction des informations confidentielles"

        if lowered.startswith("restitution ou destruction"):
            suffix = normalized_value[len("restitution ou destruction") :].strip(" .;:,")
            if delay_phrase:
                return (
                    "a la restitution ou a la destruction des informations confidentielles "
                    f"{delay_phrase}"
                )
            if suffix:
                return f"a la restitution ou a la destruction {suffix}".strip()
            return "a la restitution ou a la destruction des informations confidentielles"

        if "restitution" in lowered or "destruction" in lowered:
            if delay_phrase:
                return (
                    "a la restitution ou a la destruction des informations confidentielles "
                    f"{delay_phrase}"
                )
            return f"a {normalized_value[0].lower()}{normalized_value[1:]}".strip()

        return (
            "a la restitution ou a la destruction des informations confidentielles "
            f"selon les modalites suivantes : {normalized_value}"
        )

    def _strip_prepublication_duplicate_metadata(self, document: str) -> str:
        """Remove duplicate metadata/footer blocks for EBF and RFP documents."""
        cleaned_document = document

        duplicate_blocks = (
            r"(?is)\*\*Pied\s+de\s+page\s+de\s+tracabilit\S*\s*:?\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?im)^Date\s+g\S*n\S*ration\s*:.*$",
            r"(?im)^Version\s+du\s+mod\S*le\s*:.*$",
            r"(?im)^Sources?\s+de\s+clauses\s+utilis\S*es\s*:.*$",
            r"(?im)^date_generation\s*:.*$",
            r"(?im)^model_version\s*:.*$",
            r"(?im)^clause_sources_utilisees\s*:.*$",
            r"(?im)^-\s*\[[^\]]+\]\s*$",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _polish_nda_for_demo(self, document: str) -> str:
        """Apply a last NDA cleanup pass for live-demo readability."""
        cleaned_document = document
        cleaned_document = re.sub(
            r"(?is)^\s*AVIS IMPORTANT\s*:.*?(?=\n[A-Z][^\n]*\n|$)",
            "",
            cleaned_document,
            count=1,
        )
        cleaned_document = re.sub(
            r"\(Ci-apr[eè]s\s+d[ée]sign[ée]\s+la\s+«\s*Partie\s+Divulgatrice\s*»\s+ou\s+la\s+«\s*Partie\s+R[ée]ceptrice\s*».*?\)",
            '(Ci-apres designee la « Partie Divulgatrice »)',
            cleaned_document,
            flags=re.IGNORECASE,
        )
        cleaned_document = re.sub(
            r"\(Ci-apr[eè]s\s+d[ée]sign[ée]\s+la\s+«\s*Partie\s+R[ée]ceptrice\s*»\s+ou\s+la\s+«\s*Partie\s+Divulgatrice\s*».*?\)",
            '(Ci-apres designee la « Partie Receptrice »)',
            cleaned_document,
            flags=re.IGNORECASE,
        )
        cleaned_document = re.sub(
            r"(?im)^Les Parties [ée]tant d[ée]sign[ée]es individuellement.*$",
            "Les Parties sont designees individuellement une « Partie » et collectivement les « Parties ».",
            cleaned_document,
        )
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _replace_nda_sample_names(self, document: str, context: dict[str, Any]) -> str:
        """Replace the most common template-company names with request context values.

        The retrieved NDA samples contain fixed company names. Small local models
        often keep those names in the final draft, so we normalize them here using
        the actual request context.
        """
        entreprise_a = str(context.get("entreprise_a", "")).strip()
        entreprise_b = str(context.get("entreprise_b", "")).strip()
        updated_document = document

        if entreprise_a:
            patterns_a = (
                r"(?i)Global Health and Education Invest(?:\s*\(GHEI\))?",
                r"(?i)le Communiquant",
            )
            for pattern in patterns_a:
                updated_document = re.sub(pattern, entreprise_a, updated_document)

        if entreprise_b:
            patterns_b = (
                r"(?i)M\.E\.S",
                r"(?i)American University of Morocco(?:\s*\(Priv[ée]\))?",
                r"(?i)Recevant",
            )
            for pattern in patterns_b:
                updated_document = re.sub(pattern, entreprise_b, updated_document)

        # Clean small label leftovers from template examples after replacement.
        updated_document = re.sub(r"\(\s*Partie\s+[AB]\s*\)", "", updated_document, flags=re.IGNORECASE)
        updated_document = re.sub(r"(?im)^\*\*Titre\s*:.*$\n?", "", updated_document)
        updated_document = re.sub(r"\(\s*([^)]+)\s*\)\s*\(\s*\1\s*\)", r"(\1)", updated_document)

        return updated_document

    def _normalize_nda_business_phrases(self, document: str) -> str:
        """Replace business-specific template wording with neutral NDA phrasing.

        NDA templates often contain sample project descriptions that do not match
        the current request. We keep the legal structure but neutralize those
        business details so the final document stays generic and reusable.
        """
        normalized_document = document
        replacements = (
            (
                r"(?i)li\S*\s+[àa]\s+la\s+cr\S*ation\s+d['’]une\s+universit\S*",
                "lies au projet de partenariat envisage",
            ),
            (
                r"(?i)sciences?\s+de\s+la\s+sant\S*\s+au\s+Royaume\s+du\s+Maroc",
                "activites visees par le projet de partenariat",
            ),
            (
                r"(?i)cr\S*ation\s+d['’]une\s+institution\s+de\s+pointe\s+d\S*di\S*e?\s+[àa]\s+la\s+formation\s+des\s+professionnels.*?(?:\.|$)",
                "mise en oeuvre du projet de partenariat envisage.",
            ),
            (
                r"(?i)Les\s+strat\S*gies\s+commerciales,\s+plans\s+et\s+op\S*rations\s+li\S*\s+au\s+projet\s+de\s+partenariat\s+envisage\.",
                "Les strategies commerciales, plans et operations lies au projet de partenariat envisage.",
            ),
            (
                r"(?i)Les\s+strat\S*gies\s+commerciales,\s+plans\s+et\s+op\S*rations\s+li\S*\s+[àa]\s+la\s+cr\S*ation\s+de\s+l['’]universit\S*\.",
                "Les strategies commerciales, plans et operations lies au projet de partenariat envisage.",
            ),
        )
        for pattern, replacement in replacements:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        normalized_document = re.sub(
            r"(?im)^Les\s+[^\n]*universit\S*\.\s*$",
            "Les strategies commerciales, plans et operations lies au projet de partenariat envisage.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?i)cr\S*ation\s+de\s+l['â€™]universit\S*",
            "projet de partenariat envisage",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?i)American University of Morocco(?:\s*\([^)]+\))?",
            "projet de partenariat envisage",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?i)\bProjet défini à l'Article 1\b",
            "projet de partenariat defini a l'Article 1",
            normalized_document,
        )

        # Remove residual model/source hints that should never appear in the final draft.
        residual_artifacts = (
            r"(?im)^\s*[-*•]?\s*Clauses\s+recup[ée]r[ée]es\s+depuis\s+le\s+RAG\s*:.*$",
            r"(?im)^\s*[-*•]?\s*Sources?\s+de\s+Clauses\s+Utilis[ée]es?\s*:.*$",
            r"(?im)^\s*[-*•]?\s*Ce document a été reformulé.*$",
        )
        for pattern in residual_artifacts:
            normalized_document = re.sub(pattern, "", normalized_document)

        # Break compacted inline lists/labels into cleaner lines for downstream PDF rendering.
        inline_break_patterns = (
            (r"\s*:-\s*(?=Partie\s+Divulgatrice\s*:)", "\n- "),
            (r"\s*:-\s*(?=Partie\s+R[ée]ceptrice\s*:)", "\n- "),
            (r"\s*:-\s*(?=Les\s+discussions)", "\n- "),
            (r"\s*:-\s*(?=Les\s+informations)", "\n- "),
            (r"\s*:-\s*(?=Les\s+Parties)", "\n- "),
            (r"\s*:-\s*(?=qui\s+sont)", "\n- "),
            (r"\.\s*-\s*(?=[A-ZÉÈÊÎÔÂ])", ".\n- "),
            (r";\s*-\s*", ";\n- "),
            (r"(?im)^(Identification des Parties)\s*-\s*", r"\1\n- "),
            (r"(?im)^(Cela inclut,?\s+mais ne se limite pas à)\s*:\s*-\s*", r"\1 :\n- "),
            (r"(?im)^(Les obligations de ce contrat ne s'appliquent pas aux informations)\s*:\s*-\s*", r"\1 :\n- "),
        )
        for pattern, replacement in inline_break_patterns:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        normalized_document = re.sub(r"\n{3,}", "\n\n", normalized_document).strip()
        return normalized_document

    def _strip_nda_duplicate_metadata(self, document: str) -> str:
        """Remove NDA metadata blocks that the model may insert before the real footer."""
        cleaned_document = document

        # Remove the top metadata banner that some models emit before the real content.
        leading_metadata_patterns = (
            r"(?im)^\*\*Date\s+de\s+g\S*n\S*ration\s*:\*\*.*$",
            r"(?im)^\*\*Version\s+du\s+mod\S*le\s*:\*\*.*$",
            r"(?im)^\*\*R\S*f\S*rence\s+des\s+clauses\s*:\*\*.*$",
            r"(?im)^\*\*R\S*vision\s+requise\s*:\*\*.*$",
        )
        for pattern in leading_metadata_patterns:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        # Remove any model-generated source/traceability section before we inject the final one.
        duplicate_blocks = (
            r"(?is)###\s*Source\(s\)\s+de\s+Clauses\s+Utilis\S*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Pied\s+de\s+page\s+tracabilit\S*\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?im)^\s*[-*•]?\s*Clauses\s+recup[ée]r[ée]es\s+depuis\s+le\s+RAG\s*:.*$",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _strip_loi_duplicate_metadata(self, document: str) -> str:
        """Remove LOI metadata blocks duplicated before the deterministic footer.

        The LOI output is generally fine functionally, but smaller models often
        append one or two extra source/traceability blocks before the final footer.
        We remove those duplicates and keep the clean deterministic footer added
        later by `_apply_traceability_footer`.
        """
        cleaned_document = document

        leading_metadata_patterns = (
            r"(?im)^\*\*Date\s+de\s+g\S*n\S*ration\s*:\*?\*?.*$",
            r"(?im)^\*\*Version\s+du\s+mod\S*le\s*:\*?\*?.*$",
            r"(?im)^\*\*Clause[_\s]sources?\s+utilis\S*\s*:\*?\*?.*$",
            r"(?im)^\*\*Date\s+de\s+g\S*n\S*ration\s*\*\*.*$",
            r"(?im)^\*\*Version\s+du\s+mod\S*le\s*\*\*.*$",
            r"(?im)^\*\*Clauses?\s+sources?\s+utilis\S*\s*\*\*.*$",
        )
        for pattern in leading_metadata_patterns:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        duplicate_blocks = (
            r"(?is)###\s*Source(?:\(s\))?\s+de\s+Clauses\s+Utilis\S*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Sources?\s+de\s+clauses?\s+utilis\S*\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Pied\s+de\s+page\s+tracabilit\S*\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Date\s+de\s+g\S*n\S*ration\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Date\s+de\s+g\S*n\S*ration\s*\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _apply_contrat_st_context(self, document: str, context: dict[str, Any]) -> str:
        """Inject the request companies into subcontracting drafts when possible."""
        entreprise_a = str(context.get("entreprise_a", "")).strip()
        entreprise_b = str(context.get("entreprise_b", "")).strip()
        updated_document = document

        if entreprise_a and entreprise_b:
            updated_document = re.sub(
                r"(?im)^Titre\s*:.*$",
                f"Titre : Contrat de Sous-Traitance Industrielle entre {entreprise_a} et {entreprise_b}",
                updated_document,
            )

        if entreprise_a:
            updated_document = re.sub(
                r"(?im)^1\.\s*\[A\s+COMPLETER\].*$",
                f"1. {entreprise_a}, ci-apres denomme « le Client ».",
                updated_document,
            )
        if entreprise_b:
            updated_document = re.sub(
                r"(?im)^2\.\s*\[A\s+COMPLETER\].*$",
                f"2. {entreprise_b}, ci-apres denomme « le Sous-traitant ».",
                updated_document,
            )

        return updated_document

    def _normalize_contrat_st_business_terms(self, document: str, context: dict[str, Any]) -> str:
        """Remove overly specific subcontracting terms that were not provided."""
        normalized_document = document
        context_text = " ".join(str(value) for value in context.values()).lower()

        typo_replacements = (
            (r"(?i)\bici+inafter\b", "ci-apres"),
            (r"(?i)\bhereinafter\b", "ci-apres"),
            (r"(?i)\bnumbre\b", "numero"),
            (r"(?i)\bnumbre d'immatriculation\b", "numero d'immatriculation"),
        )
        for pattern, replacement in typo_replacements:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        # Remove OMPIC references unless the caller explicitly requested them.
        if "ompic" not in context_text:
            normalized_document = re.sub(
                r"(?im)^Verification\s+OMPIC\s*:\s*$\n?",
                "",
                normalized_document,
            )
            normalized_document = re.sub(
                r"(?im)^.*\bverification\s+OMPIC\b.*$\n?",
                "",
                normalized_document,
            )

        targeted_replacements = (
            (
                r"(?im)^Le prix est fix\S*\s+.*$",
                "Les conditions financieres, le prix, les modalites de facturation et les delais de paiement devront etre definis par les parties dans le contrat final ou dans une annexe commerciale.",
            ),
            (
                r"(?im)^Les factures seront payables.*$",
                "Les modalites de facturation et de paiement seront definies conformement a la Loi 73-17 et aux stipulations convenues entre les parties.",
            ),
            (
                r"(?im)^Le Sous-traitant s'engage a fournir des produits conformes aux normes ISO et CE\..*$",
                "Le Sous-traitant s'engage a respecter les exigences de qualite applicables aux produits et prestations objet du contrat, selon les specifications techniques et controles convenus entre les parties.",
            ),
            (
                r"(?im)^En cas de non-respect des conditions contractuelles.*$",
                "Les responsabilites, penalites et mecanismes d'indemnisation applicables en cas de manquement devront etre precisement definis par les parties conformement au droit marocain.",
            ),
            (
                r"(?im)^Si un retard est constat\S*.*$",
                "Toute sous-traitance de second rang devra faire l'objet d'une autorisation prealable du Client et respecter les obligations contractuelles applicables au present contrat.",
            ),
        )
        for pattern, replacement in targeted_replacements:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        # Replace generic certification hallucinations with a neutral quality clause.
        normalized_document = re.sub(
            r"(?im)^.*\bISO\s*/?\s*CE\b.*$",
            "Le Sous-traitant s'engage a respecter les exigences de qualite applicables aux produits et prestations objet du contrat, selon les specifications techniques et controles convenus entre les parties.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^.*\bnormes?\s+ISO\b.*$",
            "Le Sous-traitant s'engage a respecter les exigences de qualite applicables aux produits et prestations objet du contrat, selon les specifications techniques et controles convenus entre les parties.",
            normalized_document,
        )

        # Remove raw numeric inventions that local models often introduce.
        normalized_document = re.sub(
            r"(?im)^.*\b\d+\s*DH\b.*$",
            "Les montants et prix applicables sont a definir entre les parties dans les conditions contractuelles finales.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^.*\b\d+\s*%\b.*$",
            "Les penalites eventuelles doivent etre definies contractuellement entre les parties.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^Ce contrat est r\S*gie et interpr\S*t\S*e.*$",
            "Ce contrat est regi et interprete conformement au droit marocain, notamment au Code de commerce Loi 15-95.",
            normalized_document,
        )

        normalized_document = re.sub(r"(?im)^REVISION\s+REQUISEE?\s*$", "", normalized_document)
        normalized_document = re.sub(r"\n{3,}", "\n\n", normalized_document).strip()
        return normalized_document

    def _strip_contrat_st_duplicate_metadata(self, document: str) -> str:
        """Remove subcontracting metadata blocks duplicated before the real footer."""
        cleaned_document = document

        duplicate_blocks = (
            r"(?is)Pied\s+de\s+Page\s+Tracabilite\s*:.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)Ce\s+document\s+a\s+[ée]t[ée]\s+r[ée]dig[ée].*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _polish_contrat_st_for_demo(self, document: str) -> str:
        """Remove explanatory placeholders and source hints from subcontracting drafts."""
        cleaned_document = document
        replacements = (
            (
                r"\[Forme juridique de [^\]]+\]",
                "[A COMPLETER]",
            ),
            (
                r"\[Capital social de [^\]]+\]",
                "[A COMPLETER]",
            ),
            (
                r"\[Nom et Prénom du représentant de [^\]]+\]",
                "[A COMPLETER]",
            ),
        )
        for pattern, replacement in replacements:
            cleaned_document = re.sub(pattern, replacement, cleaned_document, flags=re.IGNORECASE)

        cleaned_document = re.sub(
            r"\s*\[Clause inspir[ée]e? de [^\]]+\]",
            "",
            cleaned_document,
            flags=re.IGNORECASE,
        )
        cleaned_document = re.sub(
            r"(?im)^Le présent document est généré par un système d'aide à la décision\..*$",
            "",
            cleaned_document,
        )
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _normalize_contrat_jv_document(self, document: str, context: dict[str, Any]) -> str:
        """Clean the most common JV output artifacts while preserving placeholders."""
        normalized_document = document
        entreprise_a = str(context.get("entreprise_a", "")).strip()
        entreprise_b = str(context.get("entreprise_b", "")).strip()

        if entreprise_a:
            normalized_document = re.sub(
                r"(?im)^SOCI[ÉE]T[ÉE]\s*A\s*:\s*.*$",
                f"SOCIETE A: {entreprise_a} Société de droit marocain sise à [A COMPLETER], immatriculée sous le numéro [RC/IF], représentée par [Nom, Fonction].",
                normalized_document,
            )
        if entreprise_b:
            normalized_document = re.sub(
                r"(?im)^SOCI[ÉE]T[ÉE]\s*B\s*:\s*.*$",
                f"SOCIETE B: {entreprise_b} Société de droit marocain sise à [A COMPLETER], immatriculée sous le numéro [RC/IF], représentée par [Nom, Fonction].",
                normalized_document,
            )

        replacements = (
            (r"(?im)^ARTICLE\s+10\s*:\s*R\S*SIDENCE\s*$", "ARTICLE 10 : RESILIATION"),
            (r"(?im)^ARTICLE\s+11\s*:\s*R[ÉE]GL[ÈE]MENT\s+DES\s+LITIGES\s*$", "ARTICLE 11 : REGLEMENT DES LITIGES"),
            (r"(?im)^ARTICLE\s+6\s*:\s*R[ÉE]PARTITION\s+DES\s+BENEFICES\s+ET\s+PERTES\s*$", "ARTICLE 6 : REPARTITION DES BENEFICES ET PERTES"),
            (r"(?im)^ARTICLE\s+8\s*:\s*CONFIDENTIALIT[ÉE]\s*$", "ARTICLE 8 : CONFIDENTIALITE"),
        )
        for pattern, replacement in replacements:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        normalized_document = re.sub(r"\[Joint_venture\.pdf\s*\|.*$", "", normalized_document, flags=re.MULTILINE)
        normalized_document = re.sub(r"(?m)^---\s*$", "", normalized_document)
        normalized_document = re.sub(r"\n{3,}", "\n\n", normalized_document).strip()
        return normalized_document

    def _strip_contrat_jv_duplicate_metadata(self, document: str) -> str:
        """Remove JV source lists and duplicate metadata before the final footer."""
        cleaned_document = document

        duplicate_blocks = (
            r"(?is)\[Joint_venture\.pdf\s*\|.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?im)^Date\s+de\s+g\S*n\S*ration\s*:.*$",
            r"(?im)^Version\s+du\s+mod\S*le\s*:.*$",
            r"(?im)^Sources?\s+de\s+clauses\s+utilis\S*es\s*:.*$",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document

    def _normalize_contrat_franchise_document(self, document: str, context: dict[str, Any]) -> str:
        """Apply stable cleanup rules for franchise contracts."""
        normalized_document = document
        entreprise_a = str(context.get("entreprise_a", "")).strip()
        entreprise_b = str(context.get("entreprise_b", "")).strip()

        if entreprise_a:
            normalized_document = re.sub(
                r"(?im)^1\.\s*.+\(le\s+franchiseur\)\s*$",
                f"1. {entreprise_a} (le franchiseur)",
                normalized_document,
            )
            normalized_document = re.sub(
                r"(?im)^-+\s*Marque\s+.*$",
                lambda m: m.group(0),
                normalized_document,
            )
        if entreprise_b:
            normalized_document = re.sub(
                r"(?im)^2\.\s*.+\(le\s+franchis[ée]\)\s*$",
                f"2. {entreprise_b} (le franchise)",
                normalized_document,
            )

        replacements = (
            (
                r"(?im)^-\s*Investissement local minimal.*$",
                "- Investissement local : [A COMPLETER] ou selon les conditions convenues entre les parties",
            ),
            (
                r"(?im)^-\s*R[ée]servation d['’]un point de vente minimum.*$",
                "- Nombre de points de vente et conditions d'exploitation : [A COMPLETER]",
            ),
            (
                r"(?im)^Le contrat prend effet .* dure\s+\d+\s+ans\..*$",
                "Le contrat prend effet a compter de la signature pour une duree a definir entre les parties. Il peut etre renouvele par accord mutuel.",
            ),
            (
                r"(?im)^\*\*R[ée]vision Requise\s*:\*\*.*$",
                "",
            ),
        )
        for pattern, replacement in replacements:
            normalized_document = re.sub(pattern, replacement, normalized_document)

        # Remove invented numeric constraints when not present in the context.
        normalized_document = re.sub(
            r"(?im)^.*\b\d+\s*%\b.*$",
            "Les conditions financieres detaillees, y compris les pourcentages ou redevances eventuelles, doivent etre definies entre les parties.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^.*\b\d+\s*points?\b.*$",
            "Le nombre de points de vente ou d'implantations sera defini entre les parties selon le developpement du reseau.",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^.*\b\d+\s*ans\b.*$",
            "La duree du contrat doit etre definie entre les parties dans les conditions contractuelles finales.",
            normalized_document,
        )

        normalized_document = re.sub(
            r"(?im)^2\.\s*(.+)\(le franchis[ée]\)\s*$",
            r"2. \1(le franchise)",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^-\s*Marque Renault\s*$",
            "- Marque : Renault",
            normalized_document,
        )
        normalized_document = re.sub(
            r"(?im)^-\s*Logo Renault\s*$",
            "- Signes distinctifs et logo de l'enseigne : [A COMPLETER]",
            normalized_document,
        )

        normalized_document = re.sub(r"(?im)^\*\*R\S*vision\s+Requise\s*:\*\*.*$\n?", "", normalized_document)
        normalized_document = re.sub(r"(?im)^R\S*vision\s+Requise.*$\n?", "", normalized_document)
        normalized_document = re.sub(r"(?im)^Si une information manque .*r\S*vision requise.*$\n?", "", normalized_document)
        normalized_document = re.sub(r"\n{3,}", "\n\n", normalized_document).strip()
        return normalized_document

    def _strip_contrat_franchise_duplicate_metadata(self, document: str) -> str:
        """Keep only the deterministic footer for franchise contracts."""
        cleaned_document = document

        duplicate_blocks = (
            r"(?is)\*\*Pied de Page de Tracabilite\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?is)\*\*Note\s*:\*\*.*?(?=(\*\*Pied de page de tracabilite\*\*|$))",
            r"(?im)^Date\s+g\S*n\S*ration\s*:.*$",
            r"(?im)^Version\s+du\s+mod\S*le\s*:.*$",
            r"(?im)^Sources?\s+de\s+clauses\s+utilis\S*es\s*:.*$",
        )
        for pattern in duplicate_blocks:
            cleaned_document = re.sub(pattern, "", cleaned_document)

        cleaned_document = re.sub(r"(?m)^\s*---\s*$", "", cleaned_document)
        cleaned_document = re.sub(r"\n{3,}", "\n\n", cleaned_document).strip()
        return cleaned_document
