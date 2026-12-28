"""French NER pipeline for partnership offer texts."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from transformers import AutoTokenizer, pipeline

from pipeline.entity_normalizer import EntityNormalizer
from pipeline.nace_mapper import NACEMapper


LOGGER = logging.getLogger(__name__)

DEFAULT_FINE_TUNED_MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "camembert-ner-ft"
CONFIDENCE_THRESHOLD = 0.70
MAX_MODEL_TOKENS = 510
TOKEN_OVERLAP = 50

ENTITY_KEYS: tuple[str, ...] = (
    "secteur",
    "nace",
    "certif",
    "zone",
    "taille",
    "partenaire",
    "org",
    "legal",
    "montant",
    "duree",
    "obligation",
    "exclusivite",
    "confidentialite",
)

MODEL_LABEL_TO_KEY = {
    "ORG": "org",
    "LOC": "zone",
}

SECTOR_TERMS = (
    "agriculture maraichere",
    "agriculture maraîchère",
    "agroalimentaire",
    "automobile",
    "btp",
    "construction",
    "cybersecurite",
    "distribution",
    "education",
    "energie renouvelable",
    "énergie renouvelable",
    "energie",
    "fintech",
    "industrie metallique et usinage",
    "industrie",
    "informatique",
    "logistique industrielle",
    "logistique",
    "manufacture",
    "pharmaceutique",
    "sante",
    "sante numerique",
    "santé numérique",
    "tourisme",
)

SECTOR_PATTERNS = (
    r"\blogistique industrielle\b",
    r"\b(?:e|é)nergie renouvelable\b",
    r"\bsant(?:e|é) num(?:e|é)rique\b",
    r"\bagriculture mara[iî]ch[èe]re\b",
    r"\bindustrie metallique et usinage\b",
)

PARTNER_TERMS = (
    "agent commercial",
    "co-investisseur",
    "co-producteur",
    "distributeur",
    "distributeur exclusif",
    "fournisseur",
    "importateur",
    "integrateur",
    "partenaire",
    "partenaire commercial",
    "partenaire technologique",
    "partenaire industriel",
    "partenaire financier",
    "partenaire r&d",
    "revendeur",
    "sous-traitant",
)

EXCLUSIVITY_TERMS = (
    "exclusif",
    "exclusive",
    "exclusivite",
    "non exclusif",
    "non-exclusive",
    "non exclusivite",
)

EXCLUSIVITY_PATTERNS = (
    r"\bexclusivit[^\s.,;:\n]{0,6}\s+territoriale\b",
    r"\bclause d'exclusivit[^\s.,;:\n]{0,6}\s+territoriale\b",
    r"\bzone exclusive\b",
)

CONFIDENTIALITY_TERMS = (
    "confidentiel",
    "confidentialite",
    "nda",
    "non divulgation",
    "accord de confidentialite",
    "accord de confidentialité",
    "accord de confidentialite renforce",
    "accord de confidentialité renforcé",
)

CONFIDENTIALITY_PATTERNS = (
    r"\bnda requis\b",
    r"\baccord de confidentialit\S*(?:\s+renforc\S*)?\b",
    r"\binformation(?:s)? confidentielle(?:s)?\b",
)

LEGAL_PATTERNS = (
    r"\bcode de commerce(?:\s+art\.?\s*\d+[a-z]?)?",
    r"\bohada\b",
    r"\bloi n[°o]?\s*[\d\-\.]+",
    r"\bart\.?\s*\d+[a-z]?",
)

OBLIGATION_PATTERNS = (
    r"\blivraison sous \d+\s*(?:jours|jour|semaines|semaine|mois|ans|an)\b",
    r"\bdoit(?:vent)? [^.,;:]{5,120}",
    r"\bs'engage(?:nt)? a [^.,;:]{5,120}",
    r"\bobligation de [^.,;:]{5,120}",
)

DURATION_PATTERN = r"\b\d+\s*(?:jours|jour|semaines|semaine|mois|ans|an)\b"
NACE_PATTERN = r"\b\d{2}\.\d{2}\b"
MONEY_PATTERN = r"\b\d[\d\s.,]*(?:mad|dhs|dh|eur|euro|euros)\b"
SIZE_PATTERN = (
    r"\b(?:tpe|pme|eti|grande entreprise)(?:\s+de\s+\d[\d\s.,]*\s*(?:employ[ée]s?|salari[ée]s?|collaborateurs|personnes))?\b|"
    r"\b\d[\d\s.,]*(?:employ[ée]s?|salari[ée]s?|collaborateurs|personnes)\b|"
    r"\b(?:chiffre d'affaires|ca)\s*(?:de|:)?\s*\d[\d\s.,]*(?:mad|dhs|dh|eur)\b"
)
ZONE_PATTERN = (
    r"\b(?:casablanca|rabat|tanger-med|tanger med|tanger|marrakech|fes|f[eè]s|agadir|meknes|"
    r"oujda|kenitra|maroc|maghreb|afrique du nord)\b"
)
ORG_PATTERN = r"\b(?:SARL|SA|SAS|SCI|GIE|Cooperative)\s+[A-Z][\w&\-.]*(?:\s+[A-Z][\w&\-.]*)*"

LABEL_MAX_CHARS = {
    "zone": 40,
    "partenaire": 40,
    "secteur": 50,
    "certif": 25,
    "nace": 10,
    "montant": 25,
    "duree": 20,
    "taille": 35,
    "org": 120,
    "legal": 120,
    "obligation": 120,
    "exclusivite": 25,
    "confidentialite": 40,
}

LABEL_SOURCE_PRIORITY = {
    "org": {"model": 3, "rule": 2},
    "zone": {"model": 3, "rule": 2},
    "secteur": {"model": 3, "rule": 2},
    "partenaire": {"model": 3, "rule": 2},
    "certif": {"rule": 3, "model": 2},
    "nace": {"rule": 3, "model": 2},
    "montant": {"rule": 3, "model": 2},
    "duree": {"rule": 3, "model": 2},
    "taille": {"rule": 3, "model": 2},
    "legal": {"rule": 3, "model": 2},
    "obligation": {"rule": 3, "model": 2},
    "exclusivite": {"rule": 3, "model": 2},
    "confidentialite": {"rule": 3, "model": 2},
}

SHORT_SPAN_LABELS = {"zone", "partenaire", "secteur", "certif", "nace", "montant", "duree"}
LONG_SPAN_LABELS = {"org", "legal", "obligation"}
GENERIC_PARTNER_VALUES = {"partenaire"}
COMPOUND_ZONE_TERMS = (
    "Casablanca-Settat",
    "Rabat-Salé-Kénitra",
    "Rabat-Sale-Kenitra",
    "Tanger-Tétouan-Al Hoceima",
    "Tanger-Tetouan-Al Hoceima",
    "Marrakech-Safi",
    "Fès-Meknès",
    "Fes-Meknes",
    "Souss-Massa",
    "Afrique du Nord",
)
GENERIC_ORG_EMBEDDED_ZONES = {"Maroc", "Maghreb", "Afrique du Nord"}


class NERFrancais:
    """Run local French NER inference and shape the contract response."""

    def __init__(
        self,
        model_name: str | None = None,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        max_model_tokens: int = MAX_MODEL_TOKENS,
        token_overlap: int = TOKEN_OVERLAP,
        inference_runner: Callable[[str], list[dict[str, Any]]] | None = None,
        tokenizer: Any | None = None,
        model_version: str | None = None,
        entity_normalizer: EntityNormalizer | None = None,
        nace_mapper: NACEMapper | None = None,
    ) -> None:
        """Initialize the service with optional test doubles."""
        self.model_name = model_name or self._resolve_model_name()
        self.confidence_threshold = confidence_threshold
        self.max_model_tokens = max_model_tokens
        self.token_overlap = token_overlap
        self._inference_runner = inference_runner
        self._tokenizer = tokenizer
        self.model_version = model_version or self._resolve_model_version()
        self._entity_normalizer = entity_normalizer or EntityNormalizer()
        self._nace_mapper = nace_mapper or NACEMapper()

    def analyze(
        self,
        offre_id: str,
        texte: str,
        source_type: str = "offre",
    ) -> dict[str, Any]:
        """Extract entities and return the contract-compliant payload."""
        started_at = time.perf_counter()
        normalized_text = self._normalize_text(texte)

        try:
            model_entities = self._extract_model_entities(normalized_text)
            heuristic_entities = self._extract_rule_based_entities(normalized_text)
            inferred_nace_entities = self._infer_nace_entities(model_entities + heuristic_entities)
            merged_entities = self._merge_entities(model_entities + heuristic_entities + inferred_nace_entities)
            post_processed_entities = self._post_process_entities(merged_entities)
            accepted_entities, low_confidence_entities = self._split_by_confidence(post_processed_entities)
            status = self._resolve_status(accepted_entities, low_confidence_entities)

            return {
                "offre_id": offre_id,
                "langue": "fr",
                "statut": status,
                "entites": accepted_entities,
                "entites_sous_seuil": low_confidence_entities,
                "metadata": self._build_metadata(started_at),
            }
        except Exception as exc:
            LOGGER.exception("NER processing failed for offre_id=%s", offre_id)
            return {
                "offre_id": offre_id,
                "langue": "fr",
                "statut": "erreur",
                "entites": self._empty_entity_payload(),
                "entites_sous_seuil": [
                    {
                        "label": "system",
                        "valeur": str(exc),
                        "score": 0.0,
                        "start": 0,
                        "end": 0,
                    }
                ],
                "metadata": self._build_metadata(started_at),
            }

    def healthcheck(self) -> dict[str, str]:
        """Return a small health payload without forcing model warm-up."""
        return {
            "status": "ok",
            "model": self.model_version,
        }

    def _extract_model_entities(self, texte: str) -> list[dict[str, Any]]:
        """Run the HuggingFace pipeline on each chunk of text."""
        runner = self._get_inference_runner()
        entities: list[dict[str, Any]] = []

        for chunk in self._split_text(texte):
            chunk_entities = runner(chunk["text"])
            for entity in chunk_entities:
                mapped_entity = self._map_model_entity(entity, chunk["start"])
                if mapped_entity is not None:
                    entities.append(mapped_entity)

        return entities

    def _extract_rule_based_entities(self, texte: str) -> list[dict[str, Any]]:
        """Extract domain entities that the base model does not cover well yet."""
        entities: list[dict[str, Any]] = []

        entities.extend(self._find_matches(texte, NACE_PATTERN, "nace", 0.97))
        entities.extend(self._find_matches(texte, MONEY_PATTERN, "montant", 0.94, re.IGNORECASE))
        entities.extend(self._find_matches(texte, DURATION_PATTERN, "duree", 0.93))
        entities.extend(self._find_matches(texte, SIZE_PATTERN, "taille", 0.92, re.IGNORECASE))
        entities.extend(self._find_matches(texte, ZONE_PATTERN, "zone", 0.91, re.IGNORECASE))
        entities.extend(self._find_matches(texte, ORG_PATTERN, "org", 0.90))

        for pattern in LEGAL_PATTERNS:
            entities.extend(self._find_matches(texte, pattern, "legal", 0.91, re.IGNORECASE))

        for pattern in OBLIGATION_PATTERNS:
            entities.extend(self._find_matches(texte, pattern, "obligation", 0.88, re.IGNORECASE))

        for term in SECTOR_TERMS:
            entities.extend(self._find_term(texte, term, "secteur", 0.83))

        for pattern in SECTOR_PATTERNS:
            entities.extend(self._find_matches(texte, pattern, "secteur", 0.84, re.IGNORECASE))

        for term in PARTNER_TERMS:
            entities.extend(self._find_term(texte, term, "partenaire", 0.84))

        for term in EXCLUSIVITY_TERMS:
            entities.extend(self._find_term(texte, term, "exclusivite", 0.95))

        for pattern in EXCLUSIVITY_PATTERNS:
            entities.extend(self._find_matches(texte, pattern, "exclusivite", 0.95, re.IGNORECASE))

        for term in CONFIDENTIALITY_TERMS:
            entities.extend(self._find_term(texte, term, "confidentialite", 0.95))

        for pattern in CONFIDENTIALITY_PATTERNS:
            entities.extend(self._find_matches(texte, pattern, "confidentialite", 0.95, re.IGNORECASE))

        entities.extend(self._extract_misc_patterns(texte))

        return entities

    def _extract_misc_patterns(self, texte: str) -> list[dict[str, Any]]:
        """Pick up structured business phrases using lightweight heuristics."""
        entities: list[dict[str, Any]] = []

        partnership_pattern = r"\brecherche(?:ons)? un ([^.,;:]{3,80})"
        for match in re.finditer(partnership_pattern, texte, flags=re.IGNORECASE):
            entities.append(
                self._build_entity(
                    key="partenaire",
                    value=match.group(1).strip(),
                    score=0.79,
                    start=match.start(1),
                    end=match.end(1),
                    source="rule",
                )
            )

        sector_pattern = r"\bsecteur(?: d'activite)?(?: principal)?\s*:\s*([^.,;:\n]{3,80})"
        for match in re.finditer(sector_pattern, texte, flags=re.IGNORECASE):
            entities.append(
                self._build_entity(
                    key="secteur",
                    value=match.group(1).strip(),
                    score=0.82,
                    start=match.start(1),
                    end=match.end(1),
                    source="rule",
                )
            )

        sector_activity_pattern = r"\bactivit\S*\s+d\S*\s+([^.,;:\n]{3,80})"
        for match in re.finditer(sector_activity_pattern, texte, flags=re.IGNORECASE):
            entities.append(
                self._build_entity(
                    key="secteur",
                    value=match.group(1).strip(),
                    score=0.84,
                    start=match.start(1),
                    end=match.end(1),
                    source="rule",
                )
            )

        specific_sector_context_pattern = (
            r"\bactivit\S*[^.,;:\n]{0,25}\b("
            r"(?:e|é)nergie renouvelable|"
            r"logistique industrielle|"
            r"sant(?:e|é) num(?:e|é)rique|"
            r"agriculture mara[iî]ch[èe]re|"
            r"industrie metallique et usinage"
            r")\b"
        )
        for match in re.finditer(specific_sector_context_pattern, texte, flags=re.IGNORECASE):
            entities.append(
                self._build_entity(
                    key="secteur",
                    value=match.group(1).strip(),
                    score=0.86,
                    start=match.start(1),
                    end=match.end(1),
                    source="rule",
                )
            )

        certif_pattern = r"\biso\s*\d{4,5}\b"
        entities.extend(self._find_matches(texte, certif_pattern, "certif", 0.96, re.IGNORECASE))

        for term in COMPOUND_ZONE_TERMS:
            entities.extend(self._find_term(texte, term, "zone", 0.94))

        return entities

    def _split_text(self, texte: str) -> list[dict[str, Any]]:
        """Split text by token windows with overlap to respect model limits."""
        tokenizer = self._get_tokenizer()
        if tokenizer is None:
            return [{"text": texte, "start": 0}]

        encoded = tokenizer(
            texte,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets: list[tuple[int, int]] = [
            tuple(offset) for offset in encoded.get("offset_mapping", []) if offset[1] > offset[0]
        ]

        if not offsets or len(offsets) <= self.max_model_tokens:
            return [{"text": texte, "start": 0}]

        chunks: list[dict[str, Any]] = []
        step = max(self.max_model_tokens - self.token_overlap, 1)

        for index in range(0, len(offsets), step):
            window = offsets[index : index + self.max_model_tokens]
            if not window:
                continue
            start = window[0][0]
            end = window[-1][1]
            chunks.append({"text": texte[start:end], "start": start})
            if index + self.max_model_tokens >= len(offsets):
                break

        return chunks

    def _map_model_entity(self, entity: dict[str, Any], chunk_start: int) -> dict[str, Any] | None:
        """Map base-model labels into the contract entity keys."""
        raw_label = str(entity.get("entity_group") or entity.get("entity") or "").upper()
        raw_value = str(entity.get("word") or entity.get("text") or "").strip()
        value = re.sub(r"\s+", " ", raw_value).strip()
        start = int(entity.get("start", 0)) + chunk_start
        end = int(entity.get("end", start)) + chunk_start
        score = float(entity.get("score", 0.0))

        if not value:
            return None

        if raw_label in MODEL_LABEL_TO_KEY:
            return self._build_entity(
                MODEL_LABEL_TO_KEY[raw_label],
                value,
                score,
                start,
                end,
                source="model",
            )

        if raw_label == "MISC":
            mapped_key = self._classify_misc_value(value)
            if mapped_key is None:
                return None
            return self._build_entity(mapped_key, value, score, start, end, source="model")

        return None

    def _classify_misc_value(self, value: str) -> str | None:
        """Map generic MISC entities into domain-specific keys when possible."""
        lowered = value.lower()
        if re.search(NACE_PATTERN, value):
            return "nace"
        if re.search(r"\biso\s*\d{4,5}\b", lowered):
            return "certif"
        if re.search(MONEY_PATTERN, lowered):
            return "montant"
        if re.search(DURATION_PATTERN, lowered):
            return "duree"
        if any(term in lowered for term in CONFIDENTIALITY_TERMS):
            return "confidentialite"
        if any(term in lowered for term in EXCLUSIVITY_TERMS):
            return "exclusivite"
        if any(term in lowered for term in PARTNER_TERMS):
            return "partenaire"
        if any(term in lowered for term in SECTOR_TERMS):
            return "secteur"
        return None

    def _merge_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Deduplicate entities from overlapping chunks and regex heuristics."""
        harmonized = self._harmonize_compound_zone_entities(entities)
        filtered = [entity for entity in harmonized if self._is_entity_candidate_valid(entity)]
        deduplicated: list[dict[str, Any]] = []

        for entity in sorted(filtered, key=self._candidate_sort_key, reverse=True):
            replacement_index: int | None = None
            should_skip = False

            for index, kept in enumerate(deduplicated):
                if entity["label"] != kept["label"]:
                    continue
                if self._are_near_duplicates(entity, kept):
                    if self._is_better_candidate(entity, kept):
                        replacement_index = index
                    else:
                        should_skip = True
                    break
                if self._entities_overlap(entity, kept):
                    better = self._prefer_overlap_candidate(entity, kept)
                    if better is entity:
                        replacement_index = index
                    else:
                        should_skip = True
                    break

            if should_skip:
                continue
            if replacement_index is not None:
                deduplicated[replacement_index] = entity
            else:
                deduplicated.append(entity)

        return sorted(deduplicated, key=lambda item: (item["start"], item["end"], item["label"]))

    def _post_process_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply generic cross-entity cleanup after the first-pass merge."""
        processed = list(entities)
        processed = self._drop_entities_inside_org(processed)
        processed = self._deduplicate_repeated_values(processed)
        processed = self._drop_generic_partner_when_specific_exists(processed)
        processed = self._drop_generic_exclusivity_when_specific_exists(processed)
        processed = self._drop_generic_confidentiality_when_specific_exists(processed)
        processed = self._split_multi_clause_obligations(processed)
        processed = self._drop_duration_inside_obligation(processed)
        return sorted(processed, key=lambda item: (item["start"], item["end"], item["label"]))

    def _drop_entities_inside_org(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove sector or zone fragments that are only artifacts of an organization span."""
        organizations = [entity for entity in entities if entity["label"] == "org"]
        if not organizations:
            return entities

        filtered: list[dict[str, Any]] = []
        for entity in entities:
            if entity["label"] not in {"zone", "secteur"}:
                filtered.append(entity)
                continue

            nested_in_org = any(
                entity["start"] >= organization["start"] and entity["end"] <= organization["end"]
                for organization in organizations
            )
            if entity["label"] == "secteur" and nested_in_org:
                continue
            if entity["label"] == "zone" and nested_in_org and entity["valeur"] in GENERIC_ORG_EMBEDDED_ZONES:
                continue
            filtered.append(entity)
        return filtered

    def _deduplicate_repeated_values(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse repeated normalized values for labels that should usually appear once."""
        deduplicated: list[dict[str, Any]] = []
        seen_by_label_value: dict[tuple[str, str], dict[str, Any]] = {}

        for entity in entities:
            key = (entity["label"], entity["valeur"].lower())
            if entity["label"] not in {"secteur", "certif", "nace", "partenaire"}:
                deduplicated.append(entity)
                continue

            kept = seen_by_label_value.get(key)
            if kept is None:
                seen_by_label_value[key] = entity
                deduplicated.append(entity)
                continue

            if self._is_better_candidate(entity, kept):
                deduplicated[deduplicated.index(kept)] = entity
                seen_by_label_value[key] = entity

        return deduplicated

    def _drop_generic_partner_when_specific_exists(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove generic partner mentions when a more specific partner is already present."""
        partner_entities = [entity for entity in entities if entity["label"] == "partenaire"]
        if len(partner_entities) < 2:
            return entities

        specific_partners = [
            entity for entity in partner_entities if entity["valeur"].lower() not in GENERIC_PARTNER_VALUES
        ]
        if not specific_partners:
            return entities

        filtered: list[dict[str, Any]] = []
        for entity in entities:
            if entity["label"] != "partenaire" or entity["valeur"].lower() not in GENERIC_PARTNER_VALUES:
                filtered.append(entity)
                continue
            if any(specific["score"] >= entity["score"] for specific in specific_partners):
                continue
            filtered.append(entity)
        return filtered

    def _drop_generic_exclusivity_when_specific_exists(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Prefer richer exclusivity clauses over bare exclusivity markers."""
        exclusivity_entities = [entity for entity in entities if entity["label"] == "exclusivite"]
        if len(exclusivity_entities) < 2:
            return entities

        specific_exclusivities = [
            entity
            for entity in exclusivity_entities
            if any(token in entity["valeur"].lower() for token in {"territorial", "zone", "clause"})
        ]
        if not specific_exclusivities:
            return entities

        filtered: list[dict[str, Any]] = []
        for entity in entities:
            if entity["label"] != "exclusivite":
                filtered.append(entity)
                continue

            if entity in specific_exclusivities:
                filtered.append(entity)
                continue

            lowered = entity["valeur"].lower()
            if lowered in {"exclusif", "exclusive", "exclusivite"}:
                continue
            filtered.append(entity)
        return filtered

    def _drop_generic_confidentiality_when_specific_exists(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Prefer explicit confidentiality clause names over generic confidentiality markers."""
        confidentiality_entities = [entity for entity in entities if entity["label"] == "confidentialite"]
        if len(confidentiality_entities) < 2:
            return entities

        specific_confidentiality = [
            entity
            for entity in confidentiality_entities
            if "accord de confidentialit" in entity["valeur"].lower()
        ]
        if not specific_confidentiality:
            return entities

        filtered: list[dict[str, Any]] = []
        for entity in entities:
            if entity["label"] != "confidentialite":
                filtered.append(entity)
                continue

            if entity in specific_confidentiality or entity["valeur"] == "NDA requis":
                filtered.append(entity)
                continue

            if entity["valeur"].lower() == "confidentiel":
                continue
            filtered.append(entity)
        return filtered

    def _split_multi_clause_obligations(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Split obligation spans that accidentally merge several contractual clauses."""
        expanded: list[dict[str, Any]] = []
        splitter = re.compile(r"\s+et\s+(?=(?:une?\s+)?(?:livraison|reporting|maintenance|audit|obligation)\b)", re.IGNORECASE)

        for entity in entities:
            if entity["label"] != "obligation" or " et " not in entity["valeur"]:
                expanded.append(entity)
                continue

            parts = [part.strip(" ,;:.") for part in splitter.split(entity["valeur"]) if part.strip(" ,;:.")]
            if len(parts) <= 1:
                expanded.append(entity)
                continue

            cursor = 0
            for part in parts:
                relative_start = entity["valeur"].find(part, cursor)
                if relative_start < 0:
                    continue
                relative_end = relative_start + len(part)
                expanded.append(
                    {
                        **entity,
                        "valeur": part,
                        "start": entity["start"] + relative_start,
                        "end": entity["start"] + relative_end,
                    }
                )
                cursor = relative_end

        return expanded

    def _drop_duration_inside_obligation(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Do not keep delivery or operational sub-durations as standalone contract duration."""
        obligations = [entity for entity in entities if entity["label"] == "obligation"]
        if not obligations:
            return entities

        filtered: list[dict[str, Any]] = []
        for entity in entities:
            if entity["label"] != "duree":
                filtered.append(entity)
                continue

            overlaps_obligation = any(self._entities_overlap(entity, obligation) for obligation in obligations)
            if overlaps_obligation:
                continue
            filtered.append(entity)

        return filtered

    def _harmonize_compound_zone_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace shorter zone fragments with compound place names when obvious."""
        harmonized = [dict(entity) for entity in entities]
        text_entities = sorted(
            [entity for entity in harmonized if entity["label"] == "zone"],
            key=lambda item: (item["start"], item["end"]),
        )

        for candidate in text_entities:
            if candidate["valeur"] != "Tanger":
                continue
            for other in text_entities:
                if other is candidate:
                    continue
                if other["valeur"] in {"Tanger-Med", "Tanger med"} and abs(other["start"] - candidate["start"]) <= 1:
                    candidate["valeur"] = "Tanger-Med"
                    candidate["end"] = max(candidate["end"], other["end"])
                    candidate["score"] = max(candidate["score"], other["score"])
        for candidate in text_entities:
            if candidate["valeur"] not in {"Casablanca", "Rabat", "Tanger", "Marrakech", "Fes", "Agadir"}:
                continue
            for other in text_entities:
                if other is candidate:
                    continue
                if other["start"] == candidate["start"] and len(other["valeur"]) > len(candidate["valeur"]):
                    candidate["valeur"] = other["valeur"]
                    candidate["end"] = other["end"]
                    candidate["score"] = max(candidate["score"], other["score"])
        return harmonized

    def _infer_nace_entities(self, entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Infer NACE candidates from accepted sector vocabulary when no code is explicit."""
        inferred: list[dict[str, Any]] = []
        explicit_nace = [entity for entity in entities if entity["label"] == "nace"]
        if explicit_nace:
            return inferred
        explicit_values = {entity["valeur"] for entity in explicit_nace}

        for sector_entity in entities:
            if sector_entity["label"] != "secteur":
                continue
            for candidate in self._nace_mapper.map_sector_to_nace(sector_entity["valeur"]):
                if candidate.code in explicit_values:
                    continue
                inferred.append(
                    self._build_entity(
                        key="nace",
                        value=candidate.code,
                        score=min(max(sector_entity["score"], candidate.score), 0.89),
                        start=sector_entity["start"],
                        end=sector_entity["end"],
                        source="rule",
                    )
                )
                explicit_values.add(candidate.code)

        return inferred

    def _split_by_confidence(
        self,
        entities: list[dict[str, Any]],
    ) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        """Separate accepted entities from below-threshold predictions."""
        accepted = self._empty_entity_payload()
        low_confidence: list[dict[str, Any]] = []

        for entity in entities:
            payload = {
                "valeur": entity["valeur"],
                "score": round(float(entity["score"]), 4),
                "start": int(entity["start"]),
                "end": int(entity["end"]),
            }
            if entity["score"] >= self.confidence_threshold:
                accepted[entity["label"]].append(payload)
            else:
                low_confidence.append({"label": entity["label"], **payload})

        for key in accepted:
            accepted[key].sort(key=lambda item: (item["start"], item["end"], -item["score"]))

        low_confidence.sort(key=lambda item: (item["start"], item["end"], item["label"]))
        return accepted, low_confidence

    def _resolve_status(
        self,
        accepted_entities: dict[str, list[dict[str, Any]]],
        low_confidence_entities: list[dict[str, Any]],
    ) -> str:
        """Resolve the service status according to the contract."""
        if any(values for values in accepted_entities.values()):
            return "ok"
        if low_confidence_entities:
            return "partial"
        return "partial"

    def _build_entity(
        self,
        key: str,
        value: str,
        score: float,
        start: int,
        end: int,
        source: str = "rule",
    ) -> dict[str, Any]:
        """Create one normalized entity payload."""
        return {
            "label": key,
            "valeur": self._normalize_value(key, value),
            "score": float(score),
            "start": int(start),
            "end": int(end),
            "_source": source,
        }

    def _find_matches(
        self,
        texte: str,
        pattern: str,
        key: str,
        score: float,
        flags: int = 0,
    ) -> list[dict[str, Any]]:
        """Return entities for each regex match of the given pattern."""
        entities: list[dict[str, Any]] = []
        for match in re.finditer(pattern, texte, flags=flags):
            entities.append(
                self._build_entity(
                    key=key,
                    value=match.group(0),
                    score=score,
                    start=match.start(),
                    end=match.end(),
                    source="rule",
                )
            )
        return entities

    def _find_term(self, texte: str, term: str, key: str, score: float) -> list[dict[str, Any]]:
        """Find all case-insensitive occurrences of a fixed term."""
        return self._find_matches(
            texte=texte,
            pattern=rf"\b{re.escape(term)}\b",
            key=key,
            score=score,
            flags=re.IGNORECASE,
        )

    def _normalize_text(self, texte: str) -> str:
        """Collapse repeated whitespace while preserving offsets as much as possible."""
        return texte.replace("\r\n", "\n").replace("\r", "\n")

    def _normalize_value(self, label: str, value: str) -> str:
        """Normalize spacing and canonical business forms inside entity values."""
        normalized = re.sub(r"\s+", " ", value).strip(" ,;:.")
        return self._entity_normalizer.normalize(label=label, value=normalized)

    def _is_entity_candidate_valid(self, entity: dict[str, Any]) -> bool:
        """Filter out obviously noisy spans before confidence splitting."""
        value = entity["valeur"].strip()
        label = entity["label"]
        if not value:
            return False

        max_chars = LABEL_MAX_CHARS.get(label)
        if max_chars is not None and len(value) > max_chars:
            return False

        words = value.split()
        if label in SHORT_SPAN_LABELS and len(words) > 5:
            return False
        if label == "partenaire" and len(words) > 3:
            return False
        if label == "zone" and len(words) > 3:
            return False
        if label == "secteur" and len(words) > 4:
            return False
        if label == "taille" and len(words) > 7:
            return False
        if label == "org" and len(words) < 2:
            return False

        return True

    def _candidate_sort_key(self, entity: dict[str, Any]) -> tuple[float, int, int, int]:
        """Sort candidates so stronger spans are considered first."""
        priority = self._source_priority(entity)
        length = entity["end"] - entity["start"]
        return (float(entity["score"]), priority, self._length_preference(entity), length)

    def _source_priority(self, entity: dict[str, Any]) -> int:
        """Return the configured source priority for one label."""
        label = entity["label"]
        source = entity.get("_source", "rule")
        return LABEL_SOURCE_PRIORITY.get(label, {}).get(source, 1)

    def _length_preference(self, entity: dict[str, Any]) -> int:
        """Return a label-specific length preference score."""
        length = entity["end"] - entity["start"]
        label = entity["label"]
        if label in LONG_SPAN_LABELS:
            return length
        if label in SHORT_SPAN_LABELS:
            return -length
        return 0

    def _are_near_duplicates(self, left: dict[str, Any], right: dict[str, Any]) -> bool:
        """Detect duplicates that differ only slightly in offsets or source."""
        same_value = left["valeur"].lower() == right["valeur"].lower()
        close_offsets = abs(left["start"] - right["start"]) <= 1 and abs(left["end"] - right["end"]) <= 1
        return same_value and close_offsets

    def _entities_overlap(self, left: dict[str, Any], right: dict[str, Any]) -> bool:
        """Return True when two spans overlap in the source text."""
        return left["start"] < right["end"] and right["start"] < left["end"]

    def _prefer_overlap_candidate(
        self,
        candidate: dict[str, Any],
        kept: dict[str, Any],
    ) -> dict[str, Any]:
        """Choose the better candidate when two spans with the same label overlap."""
        label = candidate["label"]
        if label == "org":
            return self._prefer_org_candidate(candidate, kept)
        if label == "zone":
            return self._prefer_zone_candidate(candidate, kept)
        if label == "taille":
            return self._prefer_long_candidate(candidate, kept)
        if label == "partenaire":
            return self._prefer_long_candidate(candidate, kept)
        if label == "secteur":
            return self._prefer_long_candidate(candidate, kept)
        if label in {"partenaire", "zone", "certif", "nace", "montant", "duree", "exclusivite", "confidentialite"}:
            return self._prefer_short_clean_candidate(candidate, kept)
        return candidate if self._is_better_candidate(candidate, kept) else kept

    def _prefer_org_candidate(self, candidate: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
        """Prefer richer organization spans with legal form and better confidence."""
        candidate_has_legal_form = bool(re.match(r"^(SARL|SA|SAS|SCI|GIE|Cooperative)\b", candidate["valeur"]))
        kept_has_legal_form = bool(re.match(r"^(SARL|SA|SAS|SCI|GIE|Cooperative)\b", kept["valeur"]))
        if candidate_has_legal_form != kept_has_legal_form:
            return candidate if candidate_has_legal_form else kept

        candidate_length = candidate["end"] - candidate["start"]
        kept_length = kept["end"] - kept["start"]
        if candidate_length != kept_length:
            return candidate if candidate_length > kept_length else kept
        return candidate if self._is_better_candidate(candidate, kept) else kept

    def _prefer_short_clean_candidate(self, candidate: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
        """Prefer shorter clean spans for compact business labels."""
        candidate_length = candidate["end"] - candidate["start"]
        kept_length = kept["end"] - kept["start"]
        if candidate_length != kept_length:
            return candidate if candidate_length < kept_length else kept
        return candidate if self._is_better_candidate(candidate, kept) else kept

    def _prefer_zone_candidate(self, candidate: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
        """Prefer canonical compound region names over shorter city fragments when they overlap."""
        candidate_compound = "-" in candidate["valeur"] or " " in candidate["valeur"]
        kept_compound = "-" in kept["valeur"] or " " in kept["valeur"]
        if candidate_compound != kept_compound:
            return candidate if candidate_compound else kept
        return self._prefer_short_clean_candidate(candidate, kept)

    def _prefer_long_candidate(self, candidate: dict[str, Any], kept: dict[str, Any]) -> dict[str, Any]:
        """Prefer richer spans when a compact label has an attached qualifier or quantity."""
        candidate_length = candidate["end"] - candidate["start"]
        kept_length = kept["end"] - kept["start"]
        if candidate_length != kept_length:
            return candidate if candidate_length > kept_length else kept
        return candidate if self._is_better_candidate(candidate, kept) else kept

    def _is_better_candidate(self, candidate: dict[str, Any], kept: dict[str, Any]) -> bool:
        """Compare two candidates using score, source priority, and label-aware length."""
        candidate_score = (
            round(float(candidate["score"]), 6),
            self._source_priority(candidate),
            self._length_preference(candidate),
        )
        kept_score = (
            round(float(kept["score"]), 6),
            self._source_priority(kept),
            self._length_preference(kept),
        )
        return candidate_score > kept_score

    def _build_metadata(self, started_at: float) -> dict[str, Any]:
        """Return processing metadata for traceability."""
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        return {
            "model_version": self.model_version,
            "processing_time_ms": elapsed_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _empty_entity_payload(self) -> dict[str, list[dict[str, Any]]]:
        """Return the full empty entity structure required by the contract."""
        return {key: [] for key in ENTITY_KEYS}

    def _get_inference_runner(self) -> Callable[[str], list[dict[str, Any]]]:
        """Lazily create the HuggingFace token classification pipeline."""
        if self._inference_runner is None:
            LOGGER.info("Loading local NER model %s", self.model_name)
            tokenizer = self._get_tokenizer()
            self._inference_runner = pipeline(
                task="token-classification",
                model=self.model_name,
                tokenizer=tokenizer,
                aggregation_strategy="simple",
                device=-1,
            )
        return self._inference_runner

    def _get_tokenizer(self) -> Any | None:
        """Lazily create the tokenizer used for text chunking."""
        if self._tokenizer is None:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    use_fast=False,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Unable to load the CamemBERT tokenizer locally. "
                    "Install the `sentencepiece` package in the active virtual environment."
                ) from exc
        return self._tokenizer

    def _resolve_model_name(self) -> str:
        """Resolve the local fine-tuned model path, with no fallback to the base checkpoint."""
        env_model_path = os.getenv("NER_MODEL_PATH", "").strip()
        if env_model_path:
            return env_model_path
        if DEFAULT_FINE_TUNED_MODEL_DIR.exists():
            return str(DEFAULT_FINE_TUNED_MODEL_DIR)
        raise RuntimeError(
            "Fine-tuned NER model not found. Expected it at "
            f"{DEFAULT_FINE_TUNED_MODEL_DIR}. Train the model first or set NER_MODEL_PATH."
        )

    def _resolve_model_version(self) -> str:
        """Expose a traceable model version string for metadata and health checks."""
        env_version = os.getenv("NER_MODEL_VERSION", "").strip()
        if env_version:
            return env_version

        model_path = Path(self.model_name)
        if model_path.exists():
            summary_path = model_path / "training_summary.json"
            if summary_path.exists():
                try:
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    train_samples = payload.get("train_samples")
                    valid_samples = payload.get("valid_samples")
                    test_samples = payload.get("test_samples")
                    return f"camembert-ner-ft-{train_samples}t-{valid_samples}v-{test_samples}s"
                except Exception:
                    LOGGER.warning("Unable to read training summary from %s", summary_path, exc_info=True)
            return model_path.name

        return "camembert-ner-ft"
