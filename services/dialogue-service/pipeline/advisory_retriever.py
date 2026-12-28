"""Corpus-backed retrieval for the read-only pedagogical assistant.


This module powers the "Assistant Conseil" with a lightweight MVP retrieval
layer over the curated legal/commercial corpus stored in `data/rag/legal`.
The implementation intentionally stays separate from the DocGen RAG pipeline:

- no document generation
- no write actions
- no operational offer state mutation

The first iteration uses a curated whitelist plus lexical scoring so the
assistant can already ground answers in the local corpus before a richer
vector-backed advisory index is added.
"""



from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import logging
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import unicodedata

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ADVISORY_CORPUS_ROOT = PROJECT_ROOT / "data" / "rag" / "legal"
DEFAULT_ADVISORY_MANIFEST_PATH = DEFAULT_ADVISORY_CORPUS_ROOT / "ADVISORY_MVP_MANIFEST.json"
DEFAULT_ADVISORY_CACHE_DIR = DEFAULT_ADVISORY_CORPUS_ROOT / ".advisory_cache"
DEFAULT_ADVISORY_CACHE_PATH = DEFAULT_ADVISORY_CACHE_DIR / "advisory_mvp_chunks.json"
DEFAULT_CHUNK_MAX_CHARS = 900
DEFAULT_CHUNK_MIN_CHARS = 180
DEFAULT_MIN_CORPUS_SCORE = 3.2
DEFAULT_CACHE_SCHEMA_VERSION = 1

_INTENT_KEYWORDS: dict[str, frozenset[str]] = {
    "confidentialite": frozenset(
        {
            "confidentialite",
            "confidentiel",
            "confidentielles",
            "nda",
            "divulgation",
            "non",
            "secret",
        }
    ),
    "secret_affaires": frozenset(
        {
            "secret",
            "affaires",
            "savoir",
            "faire",
            "sensible",
            "sensibles",
        }
    ),
    "distribution": frozenset(
        {
            "distribution",
            "distributeur",
            "distributeurs",
            "concession",
            "exclusive",
            "selective",
            "franchise",
            "agence",
            "commerciale",
        }
    ),
    "precontractuel": frozenset(
        {
            "lettre",
            "intention",
            "pourparlers",
            "precontractuelle",
            "precontractuel",
            "negociation",
            "negociations",
            "offre",
            "accord",
            "principe",
        }
    ),
    "sous_traitance": frozenset(
        {
            "sous",
            "traitance",
            "traitant",
            "traitants",
            "donneur",
            "ordre",
            "specification",
            "specifications",
            "cahier",
            "charges",
        }
    ),
}

_INTENT_TOPIC_BOOSTS: dict[str, dict[str, float]] = {
    "confidentialite": {
        "confidentialite": 5.0,
        "nda": 4.5,
        "secret_affaires": 3.2,
        "contrats": 0.8,
    },
    "secret_affaires": {
        "secret_affaires": 5.4,
        "confidentialite": 3.6,
        "nda": 2.8,
        "contrats": 0.6,
    },
    "distribution": {
        "distribution": 5.2,
        "franchise_distribution": 3.1,
        "concurrence": 2.2,
        "commerce": 1.4,
    },
    "precontractuel": {
        "precontractuel": 5.1,
        "confidentialite": 2.3,
        "nda": 2.1,
        "due_diligence": 1.8,
        "contrats": 0.9,
    },
    "sous_traitance": {
        "sous_traitance": 5.3,
        "confidentialite": 2.5,
        "secret_affaires": 2.3,
        "nda": 1.9,
        "donnees_personnelles": 0.8,
    },
}

_INTENT_REQUIRED_TERMS: dict[str, frozenset[str]] = {
    "confidentialite": frozenset({"confidentialite", "confidentiel", "divulgation", "nda", "secret"}),
    "secret_affaires": frozenset({"secret", "affaires", "confidentialite", "divulgation", "nda"}),
    "precontractuel": frozenset({"lettre", "intention", "pourparlers", "offre", "accord", "principe"}),
    "sous_traitance": frozenset({"sous", "traitance", "traitant", "donneur", "ordre", "specification"}),
}

_GENERIC_TOPICS = frozenset({"commerce", "contrats", "droit_des_affaires"})
_ALLOWED_TOPICS_BY_INTENT: dict[str, frozenset[str]] = {
    "confidentialite": frozenset(
        {"confidentialite", "nda", "secret_affaires", "precontractuel", "sous_traitance"}
    ),
    "secret_affaires": frozenset(
        {"secret_affaires", "confidentialite", "nda", "sous_traitance", "precontractuel"}
    ),
    "distribution": frozenset(
        {"distribution", "franchise_distribution", "concurrence", "precontractuel"}
    ),
    "precontractuel": frozenset(
        {"precontractuel", "confidentialite", "nda", "due_diligence", "distribution"}
    ),
    "sous_traitance": frozenset(
        {"sous_traitance", "confidentialite", "secret_affaires", "nda", "donnees_personnelles"}
    ),
}
_NOISY_CONFIDENTIALITY_PATTERNS = (
    "clause des quatres coins",
    "clause des quatre coins",
    "le preambule n est pas obligatoire",
    "formation et le diplome envisage",
    "la clause de confidentialite interdit au salarie",
    "les droits des personnes",
    "memoire",
)


@dataclass(frozen=True, slots=True)
class AdvisoryPassage:
    """One advisory passage returned to the pedagogical assistant."""

    title: str
    excerpt: str
    source: str
    topic: str


@dataclass(frozen=True, slots=True)
class AdvisoryDocumentSpec:
    """One advisory corpus document declared in the MVP manifest."""

    relative_path: str
    title: str
    topic: str
    priority: str
    aliases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AdvisoryChunk:
    """One searchable chunk extracted from the advisory corpus."""

    title: str
    excerpt: str
    source: str
    topic: str
    priority: str
    aliases: tuple[str, ...]
    normalized_search_text: str
    normalized_tokens: frozenset[str]


@dataclass(frozen=True, slots=True)
class AdvisoryRetrievalResult:
    """Structured retrieval output used by the pedagogical assistant."""

    passages: tuple[AdvisoryPassage, ...]
    source_mode: str
    best_score: float
    corpus_hits: int
    used_seed_fallback: bool


_SEED_PASSAGES: tuple[tuple[AdvisoryPassage, tuple[str, ...]], ...] = (
    (
        AdvisoryPassage(
            title="Choisir entre distributeur et sous-traitant",
            excerpt=(
                "Un distributeur commercialise votre offre sur un territoire ou un segment, "
                "alors qu'un sous-traitant execute une partie de votre production ou de votre service."
            ),
            source="advisory_seed_partnership_models",
            topic="partnership_model",
        ),
        ("distributeur", "sous-traitant", "sous traitant", "difference", "modele"),
    ),
    (
        AdvisoryPassage(
            title="Quand recommander un NDA",
            excerpt=(
                "Un NDA est recommande avant l'echange de projections financieres, d'informations "
                "techniques sensibles ou de documents proprietaires avec un partenaire potentiel."
            ),
            source="advisory_seed_nda_usage",
            topic="nda",
        ),
        ("nda", "confidentialite", "confidentiel", "non-divulgation", "non divulgation"),
    ),
    (
        AdvisoryPassage(
            title="Exclusivite territoriale",
            excerpt=(
                "Une exclusivite territoriale peut proteger un distributeur sur une zone cible, mais "
                "elle doit etre justifiee par des engagements de performance, de couverture ou d'investissement."
            ),
            source="advisory_seed_exclusivity",
            topic="exclusivity",
        ),
        ("exclusivite", "territoriale", "territoire", "exclusive"),
    ),
    (
        AdvisoryPassage(
            title="Avant de publier une offre",
            excerpt=(
                "Avant publication, il faut clarifier le type de partenaire recherche, la zone cible, "
                "la duree, les conditions de soumission et les documents contractuels a joindre."
            ),
            source="advisory_seed_offer_publication",
            topic="offer_publication",
        ),
        ("publier", "publication", "offre", "deadline", "soumission"),
    ),
)


class AdvisoryRetriever:
    """Retrieve grounded passages for the pedagogical assistant."""

    def __init__(
        self,
        *,
        corpus_root: Path | None = None,
        manifest_path: Path | None = None,
        cache_path: Path | None = None,
        corpus_chunks: Sequence[AdvisoryChunk] | None = None,
    ) -> None:
        """Store corpus configuration and optional injected chunks for tests."""
        self.corpus_root = Path(corpus_root or DEFAULT_ADVISORY_CORPUS_ROOT)
        self.manifest_path = Path(manifest_path or DEFAULT_ADVISORY_MANIFEST_PATH)
        self.cache_path = Path(cache_path or DEFAULT_ADVISORY_CACHE_PATH)
        self._injected_chunks = list(corpus_chunks) if corpus_chunks is not None else None
        self._loaded_chunks: list[AdvisoryChunk] | None = list(corpus_chunks) if corpus_chunks is not None else None
        self._document_specs_cache: list[AdvisoryDocumentSpec] | None = None

    def retrieve(self, question: str, top_k: int = 3) -> list[AdvisoryPassage]:
        """Return up to `top_k` passages relevant to one advisory question."""
        return list(self.retrieve_bundle(question, top_k=top_k).passages)

    def ensure_index(self, *, force_rebuild: bool = False) -> int:
        """Build or load the persisted advisory index and return the chunk count."""
        return len(self._load_corpus_chunks(force_rebuild=force_rebuild))

    def retrieve_bundle(self, question: str, top_k: int = 3) -> AdvisoryRetrievalResult:
        """Return passages plus the retrieval mode selected for this question."""
        normalized_question = _normalize_text(question)
        if not normalized_question:
            return AdvisoryRetrievalResult(
                passages=(),
                source_mode="none",
                best_score=0.0,
                corpus_hits=0,
                used_seed_fallback=False,
            )

        corpus_results, best_corpus_score = self._retrieve_from_corpus(normalized_question, top_k=top_k)
        if corpus_results and best_corpus_score >= DEFAULT_MIN_CORPUS_SCORE:
            return AdvisoryRetrievalResult(
                passages=tuple(corpus_results[: max(1, top_k)]),
                source_mode="local_rag",
                best_score=best_corpus_score,
                corpus_hits=len(corpus_results),
                used_seed_fallback=False,
            )

        fallback_results = self._retrieve_from_seed_rules(normalized_question, top_k=top_k)
        if fallback_results:
            merged = self._merge_results(corpus_results, fallback_results, top_k=max(1, top_k))
            return AdvisoryRetrievalResult(
                passages=tuple(merged),
                source_mode="local_seed",
                best_score=best_corpus_score,
                corpus_hits=len(corpus_results),
                used_seed_fallback=True,
            )

        return AdvisoryRetrievalResult(
            passages=tuple(corpus_results[: max(1, top_k)]),
            source_mode="none",
            best_score=best_corpus_score,
            corpus_hits=len(corpus_results),
            used_seed_fallback=False,
        )

    def list_topics(self) -> list[str]:
        """Expose the currently available advisory topics for debugging and demos."""
        topics = {chunk.topic for chunk in self._load_corpus_chunks()}
        topics.update({passage.topic for passage, _ in _SEED_PASSAGES})
        return sorted(topics)

    def iter_seed_passages(self) -> Iterable[AdvisoryPassage]:
        """Yield the current built-in passages, useful for tests and fallbacks."""
        for passage, _ in _SEED_PASSAGES:
            yield passage

    def iter_active_document_specs(self) -> Iterable[AdvisoryDocumentSpec]:
        """Yield the manifest-backed advisory corpus documents."""
        for spec in self._load_document_specs():
            yield spec

    def _retrieve_from_corpus(self, normalized_question: str, top_k: int) -> tuple[list[AdvisoryPassage], float]:
        """Search the active advisory corpus with lightweight lexical scoring."""
        query_tokens = _tokenize(normalized_question)
        if not query_tokens:
            return [], 0.0
        query_intents = _detect_query_intents(query_tokens)

        scored_chunks: list[tuple[float, AdvisoryChunk]] = []
        for chunk in self._load_corpus_chunks():
            score = self._score_chunk(
                normalized_question=normalized_question,
                query_tokens=query_tokens,
                query_intents=query_intents,
                chunk=chunk,
            )
            if score <= 0:
                continue
            scored_chunks.append((score, chunk))

        if not scored_chunks:
            return [], 0.0

        scored_chunks = self._apply_precision_filters(
            scored_chunks=scored_chunks,
            query_intents=query_intents,
            normalized_question=normalized_question,
        )
        if not scored_chunks:
            return [], 0.0

        scored_chunks.sort(key=lambda item: (-item[0], item[1].title, item[1].source))
        passages = [
            AdvisoryPassage(
                title=chunk.title,
                excerpt=chunk.excerpt,
                source=chunk.source,
                topic=chunk.topic,
            )
            for _, chunk in scored_chunks[: max(1, top_k)]
        ]
        return passages, scored_chunks[0][0]

    def _apply_precision_filters(
        self,
        *,
        scored_chunks: Sequence[tuple[float, AdvisoryChunk]],
        query_intents: frozenset[str],
        normalized_question: str,
    ) -> list[tuple[float, AdvisoryChunk]]:
        """Remove off-topic and generic chunks once specialized evidence exists."""
        filtered = list(scored_chunks)
        allowed_topics = _resolve_allowed_topics(query_intents)
        if allowed_topics:
            specialized_hits = [
                (score, chunk)
                for score, chunk in filtered
                if chunk.topic in allowed_topics and score >= DEFAULT_MIN_CORPUS_SCORE - 0.8
            ]
            if specialized_hits:
                best_specialized_score = max(score for score, _ in specialized_hits)
                filtered = [
                    (score, chunk)
                    for score, chunk in filtered
                    if chunk.topic in allowed_topics
                    or (
                        chunk.topic in _GENERIC_TOPICS
                        and score >= best_specialized_score + 0.2
                        and _generic_chunk_mentions_query_focus(
                            chunk=chunk,
                            query_intents=query_intents,
                            normalized_question=normalized_question,
                        )
                    )
                ]

        specialized_scores = [
            score for score, chunk in filtered if chunk.topic not in _GENERIC_TOPICS
        ]
        if specialized_scores:
            best_specialized_score = max(specialized_scores)
            filtered = [
                (score, chunk)
                for score, chunk in filtered
                if chunk.topic not in _GENERIC_TOPICS
                or score >= best_specialized_score + 0.2
            ]

        return filtered

    def _retrieve_from_seed_rules(self, normalized_question: str, top_k: int) -> list[AdvisoryPassage]:
        """Fallback to deterministic seed passages for uncovered business questions."""
        scored_passages: list[tuple[int, AdvisoryPassage]] = []
        for passage, keywords in _SEED_PASSAGES:
            score = sum(1 for keyword in keywords if _normalize_text(keyword) in normalized_question)
            if score > 0:
                scored_passages.append((score, passage))

        scored_passages.sort(key=lambda item: (-item[0], item[1].title))
        return [passage for _, passage in scored_passages[: max(1, top_k)]]

    def _merge_results(
        self,
        primary: Sequence[AdvisoryPassage],
        secondary: Sequence[AdvisoryPassage],
        *,
        top_k: int,
    ) -> list[AdvisoryPassage]:
        """Merge retrieved passages while preserving source uniqueness."""
        merged: list[AdvisoryPassage] = []
        seen_keys: set[tuple[str, str]] = set()
        for passage in list(primary) + list(secondary):
            key = (passage.title, passage.source)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(passage)
            if len(merged) >= top_k:
                break
        return merged

    def _score_chunk(
        self,
        *,
        normalized_question: str,
        query_tokens: frozenset[str],
        query_intents: frozenset[str],
        chunk: AdvisoryChunk,
    ) -> float:
        """Compute a simple lexical relevance score for one advisory chunk."""
        exact_overlap = len(query_tokens & chunk.normalized_tokens)
        fuzzy_overlap = 0
        for token in query_tokens:
            if token in chunk.normalized_tokens:
                continue
            if len(token) < 7:
                continue
            if any(_token_similarity(token, candidate) >= 0.88 for candidate in chunk.normalized_tokens):
                fuzzy_overlap += 1

        alias_hits = sum(
            1
            for alias in chunk.aliases
            if alias and _normalize_text(alias) in normalized_question
        )
        phrase_bonus = 1.0 if normalized_question in chunk.normalized_search_text else 0.0
        priority_bonus = 0.6 if chunk.priority == "primary" else 0.25
        topic_bonus = _score_topic_bonus(chunk.topic, query_intents)
        generic_penalty = _score_generic_penalty(
            chunk=chunk,
            query_intents=query_intents,
            normalized_question=normalized_question,
        )
        noise_penalty = _score_noise_penalty(chunk)

        score = (exact_overlap * 1.8) + (fuzzy_overlap * 0.9) + (alias_hits * 3.0) + phrase_bonus
        if score > 0:
            score += priority_bonus + topic_bonus - generic_penalty - noise_penalty
        return score

    def _load_corpus_chunks(self, *, force_rebuild: bool = False) -> list[AdvisoryChunk]:
        """Load and cache the searchable advisory corpus chunks."""
        if self._loaded_chunks is not None and not force_rebuild:
            return self._loaded_chunks

        if self._injected_chunks is not None:
            self._loaded_chunks = list(self._injected_chunks)
            return self._loaded_chunks

        if not force_rebuild:
            cached_chunks = self._load_chunks_from_cache()
            if cached_chunks is not None:
                self._loaded_chunks = cached_chunks
                logger.info(
                    "Loaded %s advisory chunks from cache %s.",
                    len(cached_chunks),
                    self.cache_path,
                )
                return self._loaded_chunks

        chunks: list[AdvisoryChunk] = []
        specs = self._load_document_specs()
        for spec in specs:
            chunks.extend(self._extract_document_chunks(spec))

        self._loaded_chunks = chunks
        self._persist_chunks_cache(chunks)
        logger.info("Loaded %s advisory chunks from %s active legal documents.", len(chunks), len(specs))
        return self._loaded_chunks

    def _load_document_specs(self) -> list[AdvisoryDocumentSpec]:
        """Read the active advisory document manifest from disk."""
        if self._document_specs_cache is not None:
            return list(self._document_specs_cache)

        try:
            raw_data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            logger.warning("Advisory manifest not found at %s; using seed passages only.", self.manifest_path)
            return []

        if not isinstance(raw_data, list):
            raise ValueError("The advisory manifest must contain a JSON array.")

        specs: list[AdvisoryDocumentSpec] = []
        for item in raw_data:
            if not isinstance(item, dict):
                continue
            relative_path = str(item.get("relative_path") or "").strip()
            title = str(item.get("title") or "").strip()
            topic = str(item.get("topic") or "").strip()
            priority = str(item.get("priority") or "secondary").strip() or "secondary"
            aliases = tuple(
                str(alias).strip()
                for alias in item.get("aliases", [])
                if str(alias).strip()
            )
            if not relative_path or not title or not topic:
                continue
            specs.append(
                AdvisoryDocumentSpec(
                    relative_path=relative_path,
                    title=title,
                    topic=topic,
                    priority=priority,
                    aliases=aliases,
                )
            )
        self._document_specs_cache = list(specs)
        return list(self._document_specs_cache)

    def _extract_document_chunks(self, spec: AdvisoryDocumentSpec) -> list[AdvisoryChunk]:
        """Extract searchable chunks from one manifest-backed advisory source."""
        document_path = self.corpus_root / spec.relative_path
        if not document_path.exists():
            logger.warning("Advisory corpus file not found: %s", document_path)
            return []

        if document_path.suffix.lower() in {".txt", ".md"}:
            return self._extract_plaintext_chunks(spec, document_path)

        try:
            from pypdf import PdfReader
        except Exception as exc:  # pragma: no cover - dependency error path
            logger.warning("pypdf is unavailable for advisory retrieval: %s", exc)
            return []

        try:
            reader = PdfReader(str(document_path))
        except Exception as exc:
            logger.warning("Could not open advisory corpus file %s: %s", document_path, exc)
            return []

        chunks: list[AdvisoryChunk] = []
        for page_index, page in enumerate(reader.pages, start=1):
            try:
                page_text = str(page.extract_text() or "")
            except Exception:
                logger.debug("Could not extract text from %s page %s.", document_path, page_index, exc_info=True)
                continue

            normalized_page_text = _collapse_whitespace(page_text)
            if len(normalized_page_text) < DEFAULT_CHUNK_MIN_CHARS:
                continue

            for excerpt in _split_text_into_chunks(normalized_page_text):
                chunk = self._build_chunk(
                    spec=spec,
                    excerpt=excerpt,
                    source=f"{spec.relative_path}#page={page_index}",
                )
                if chunk is not None:
                    chunks.append(chunk)

        return chunks

    def _extract_plaintext_chunks(self, spec: AdvisoryDocumentSpec, document_path: Path) -> list[AdvisoryChunk]:
        """Extract searchable chunks from one manifest-backed plain-text source."""
        try:
            document_text = document_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            document_text = document_path.read_text(encoding="latin-1")
        except OSError as exc:
            logger.warning("Could not read advisory corpus file %s: %s", document_path, exc)
            return []

        normalized_text = _collapse_whitespace(document_text)
        if len(normalized_text) < DEFAULT_CHUNK_MIN_CHARS:
            return []

        chunks: list[AdvisoryChunk] = []
        for section_index, excerpt in enumerate(_split_text_into_chunks(normalized_text), start=1):
            chunk = self._build_chunk(
                spec=spec,
                excerpt=excerpt,
                source=f"{spec.relative_path}#section={section_index}",
            )
            if chunk is not None:
                chunks.append(chunk)
        return chunks

    def _build_chunk(
        self,
        *,
        spec: AdvisoryDocumentSpec,
        excerpt: str,
        source: str,
    ) -> AdvisoryChunk | None:
        """Create one normalized advisory chunk from an excerpt."""
        normalized_excerpt = _normalize_text(excerpt)
        tokens = _tokenize(normalized_excerpt)
        if not tokens:
            return None

        normalized_search_text = " ".join(
            part
            for part in (
                normalized_excerpt,
                _normalize_text(spec.title),
                " ".join(_normalize_text(alias) for alias in spec.aliases),
                _normalize_text(spec.topic),
            )
            if part
        )
        return AdvisoryChunk(
            title=spec.title,
            excerpt=excerpt,
            source=source,
            topic=spec.topic,
            priority=spec.priority,
            aliases=spec.aliases,
            normalized_search_text=normalized_search_text,
            normalized_tokens=tokens,
        )

    def _load_chunks_from_cache(self) -> list[AdvisoryChunk] | None:
        """Load persisted advisory chunks when the cache fingerprint still matches."""
        try:
            raw_payload = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except json.JSONDecodeError:
            logger.warning("Ignoring invalid advisory cache file at %s.", self.cache_path)
            return None

        expected_fingerprint = self._build_cache_fingerprint()
        cached_fingerprint = raw_payload.get("fingerprint")
        if cached_fingerprint != expected_fingerprint:
            logger.info("Advisory cache fingerprint mismatch; rebuilding %s.", self.cache_path)
            return None

        raw_chunks = raw_payload.get("chunks")
        if not isinstance(raw_chunks, list):
            logger.warning("Advisory cache at %s has no valid chunk list.", self.cache_path)
            return None

        chunks: list[AdvisoryChunk] = []
        for item in raw_chunks:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            excerpt = str(item.get("excerpt") or "").strip()
            source = str(item.get("source") or "").strip()
            topic = str(item.get("topic") or "").strip()
            priority = str(item.get("priority") or "secondary").strip() or "secondary"
            normalized_search_text = str(item.get("normalized_search_text") or "").strip()
            aliases = tuple(
                str(alias).strip()
                for alias in item.get("aliases", [])
                if str(alias).strip()
            )
            normalized_tokens = frozenset(
                str(token).strip()
                for token in item.get("normalized_tokens", [])
                if str(token).strip()
            )
            if not title or not excerpt or not source or not topic or not normalized_tokens:
                continue
            chunks.append(
                AdvisoryChunk(
                    title=title,
                    excerpt=excerpt,
                    source=source,
                    topic=topic,
                    priority=priority,
                    aliases=aliases,
                    normalized_search_text=normalized_search_text,
                    normalized_tokens=normalized_tokens,
                )
            )
        return chunks

    def _persist_chunks_cache(self, chunks: Sequence[AdvisoryChunk]) -> None:
        """Persist advisory chunks to disk so later boots avoid PDF extraction."""
        if self._injected_chunks is not None:
            return
        if not chunks:
            logger.info("Skipping advisory cache persistence because no chunks were extracted.")
            return

        payload = {
            "fingerprint": self._build_cache_fingerprint(),
            "chunks": [
                {
                    "title": chunk.title,
                    "excerpt": chunk.excerpt,
                    "source": chunk.source,
                    "topic": chunk.topic,
                    "priority": chunk.priority,
                    "aliases": list(chunk.aliases),
                    "normalized_search_text": chunk.normalized_search_text,
                    "normalized_tokens": sorted(chunk.normalized_tokens),
                }
                for chunk in chunks
            ],
        }

        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            logger.warning("Could not persist advisory cache to %s.", self.cache_path, exc_info=True)

    def _build_cache_fingerprint(self) -> dict[str, Any]:
        """Describe the current advisory corpus state for cache invalidation."""
        return {
            "schema_version": DEFAULT_CACHE_SCHEMA_VERSION,
            "chunking": {
                "max_chars": DEFAULT_CHUNK_MAX_CHARS,
                "min_chars": DEFAULT_CHUNK_MIN_CHARS,
            },
            "manifest": self._fingerprint_path(self.manifest_path),
            "documents": [
                {
                    "relative_path": spec.relative_path,
                    "file": self._fingerprint_path(self.corpus_root / spec.relative_path),
                }
                for spec in self._load_document_specs()
            ],
        }

    @staticmethod
    def _fingerprint_path(path: Path) -> dict[str, Any]:
        """Return a lightweight fingerprint for one manifest or corpus file."""
        if not path.exists():
            return {"exists": False}
        stat = path.stat()
        return {
            "exists": True,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }


def _split_text_into_chunks(text: str, max_chars: int = DEFAULT_CHUNK_MAX_CHARS) -> list[str]:
    """Split one normalized text block into compact excerpts."""
    sentences = re.split(r"(?<=[\.\!\?;:])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        cleaned_sentence = sentence.strip()
        if not cleaned_sentence:
            continue
        if not current:
            current = cleaned_sentence
            continue
        if len(current) + 1 + len(cleaned_sentence) <= max_chars:
            current = f"{current} {cleaned_sentence}"
            continue
        if len(current) >= DEFAULT_CHUNK_MIN_CHARS:
            chunks.append(current)
        current = cleaned_sentence

    if current:
        chunks.append(current)
    return chunks


def _collapse_whitespace(text: str) -> str:
    """Normalize free text into one compact whitespace shape."""
    sanitized_text = _strip_invalid_unicode(str(text or "")).replace("\x00", " ")
    return " ".join(sanitized_text.split())


def _strip_invalid_unicode(text: str) -> str:
    """Remove surrogate code points that break JSON/cache persistence."""
    return "".join(char for char in text if unicodedata.category(char) != "Cs")


def _normalize_text(text: str) -> str:
    """Normalize one text into a lowercase ASCII-friendly form."""
    collapsed = _collapse_whitespace(text).lower()
    collapsed = collapsed.replace("distrubution", "distribution")
    normalized = unicodedata.normalize("NFKD", collapsed)
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-z0-9]+", " ", ascii_text).split())


def _tokenize(text: str) -> frozenset[str]:
    """Tokenize a normalized text into a deduplicated token set."""
    normalized = _normalize_text(text)
    return frozenset(token for token in normalized.split() if len(token) >= 2)


def _token_similarity(left: str, right: str) -> float:
    """Return a simple similarity score between two normalized tokens."""
    if left == right:
        return 1.0
    return SequenceMatcher(a=left, b=right).ratio()


def _detect_query_intents(query_tokens: frozenset[str]) -> frozenset[str]:
    """Infer a few high-level advisory intents from the normalized query tokens."""
    intents: set[str] = set()
    for intent, keywords in _INTENT_KEYWORDS.items():
        if query_tokens & keywords:
            intents.add(intent)
    if "secret_affaires" in intents:
        intents.add("confidentialite")
    return frozenset(intents)


def _score_topic_bonus(topic: str, query_intents: frozenset[str]) -> float:
    """Boost chunks whose topic matches the dominant user intent."""
    normalized_topic = str(topic or "").strip().lower()
    bonus = 0.0
    for intent in query_intents:
        bonus += _INTENT_TOPIC_BOOSTS.get(intent, {}).get(normalized_topic, 0.0)
    return bonus


def _score_generic_penalty(
    *,
    chunk: AdvisoryChunk,
    query_intents: frozenset[str],
    normalized_question: str,
) -> float:
    """Penalize generic legal chunks when the user asks for specialized advice."""
    if not query_intents:
        return 0.0
    if chunk.topic not in _GENERIC_TOPICS:
        return 0.0

    normalized_chunk_text = f"{chunk.normalized_search_text} {' '.join(sorted(chunk.normalized_tokens))}"
    penalty = 0.0
    for intent in query_intents:
        required_terms = _INTENT_REQUIRED_TERMS.get(intent)
        if not required_terms:
            continue
        if any(term in normalized_chunk_text for term in required_terms):
            continue
        if any(term in normalized_question for term in required_terms):
            penalty += 4.2
    return penalty


def _resolve_allowed_topics(query_intents: frozenset[str]) -> frozenset[str]:
    """Return the set of specialized topics allowed for the current query."""
    allowed_topics: set[str] = set()
    for intent in query_intents:
        allowed_topics.update(_ALLOWED_TOPICS_BY_INTENT.get(intent, ()))
    return frozenset(allowed_topics)


def _generic_chunk_mentions_query_focus(
    *,
    chunk: AdvisoryChunk,
    query_intents: frozenset[str],
    normalized_question: str,
) -> bool:
    """Keep a generic DOC chunk only if it explicitly covers the specialized focus."""
    normalized_chunk_text = f"{chunk.normalized_search_text} {' '.join(sorted(chunk.normalized_tokens))}"
    for intent in query_intents:
        required_terms = _INTENT_REQUIRED_TERMS.get(intent)
        if required_terms and any(term in normalized_chunk_text for term in required_terms):
            return True
    return any(term in normalized_chunk_text for term in normalized_question.split())


def _score_noise_penalty(chunk: AdvisoryChunk) -> float:
    """Downweight noisy corpus excerpts that tend to pollute advisory answers."""
    normalized_excerpt = _normalize_text(chunk.excerpt)
    penalty = 0.0

    if chunk.topic in {"confidentialite", "secret_affaires", "nda"}:
        if any(pattern in normalized_excerpt for pattern in _NOISY_CONFIDENTIALITY_PATTERNS):
            penalty += 4.5
        if _looks_like_mojibake(chunk.excerpt):
            penalty += 3.2

    if _looks_like_mojibake(chunk.excerpt):
        penalty += 1.0

    return penalty


def _looks_like_mojibake(text: str) -> bool:
    """Detect common Windows/PDF encoding artifacts that should be deprioritized."""
    raw_text = str(text or "")
    suspicious_chars = ("Ã", "Â", "Ø", "Ù", "Ð", "�")
    suspicious_count = sum(raw_text.count(char) for char in suspicious_chars)
    return suspicious_count >= 6
