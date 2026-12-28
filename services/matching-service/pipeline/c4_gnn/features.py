"""Node and offer feature construction for the C4 GNN layer.

Implements the modelisation's section 3 (node features) and section 6.2 (offer
pseudo-profile) with one shared layout:

    [ e5 text embedding (768)
    | one-hot secteur        (|S|)
    | one-hot pays           (|P|)
    | size ordinal           (1)   TPE=0.25 PME=0.5 ETI=0.75 GE=1.0
    | log-norm effectif      (1)
    | log-norm CA            (1)
    | multi-hot certifications (|C|)
    | multi-hot codes NACE     (|N|)
    | multi-hot types partenariat (|T|)
    | multi-hot zones          (|Z|) ]

Vocabularies are learned from the snapshot and serialized with the artifacts -
never hardcoded. Offer-side unavailable fields (pays, effectif, CA) stay 0, per
section 6.2.

Offer priorities ("priorites et attentes specifiques" / partner_expectations)
are consumed here as SOFT text-side signals: they enrich the text embedded by
e5 for the offer pseudo-profile, exactly mirroring the C1 philosophy. They are
never graph nodes, never hard filters, never persistent company features.

Design note: enterprise `keywords` are appended to the node text before e5
embedding (semantic capture) instead of adding a high-cardinality multi-hot
vocabulary; this follows the modelisation's principle that e5 dominates while
structured families stay compact.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

E5_DIMENSION = 768
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

SIZE_CATEGORY_ORDINALS: dict[str, float] = {
    "TPE": 0.25,
    "PME": 0.5,
    "ETI": 0.75,
    "GE": 1.0,
}


class SupportsTextEmbedding(Protocol):
    """Protocol so tests can inject a fast deterministic text embedder."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed enterprise texts (passage side)."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one offer text (query side)."""


@dataclass
class FeatureSpace:
    """Learned vocabularies + normalization constants defining the feature layout."""

    sectors: list[str]
    countries: list[str]
    certifications: list[str]
    nace_codes: list[str]
    partnership_types: list[str]
    zones: list[str]
    max_employee_count: float
    max_revenue: float
    text_dimension: int = E5_DIMENSION

    @property
    def dimension(self) -> int:
        """Total feature dimension d0."""
        return (
            self.text_dimension
            + len(self.sectors)
            + len(self.countries)
            + 3  # size ordinal + effectif + CA
            + len(self.certifications)
            + len(self.nace_codes)
            + len(self.partnership_types)
            + len(self.zones)
        )

    def segments(self) -> list[tuple[str, int]]:
        """Return the ordered (name, width) layout used to build vectors."""
        return [
            ("text", self.text_dimension),
            ("sector", len(self.sectors)),
            ("country", len(self.countries)),
            ("size_ordinal", 1),
            ("employee_count", 1),
            ("revenue", 1),
            ("certifications", len(self.certifications)),
            ("nace_codes", len(self.nace_codes)),
            ("partnership_types", len(self.partnership_types)),
            ("zones", len(self.zones)),
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the feature space for artifact persistence."""
        return {
            "sectors": self.sectors,
            "countries": self.countries,
            "certifications": self.certifications,
            "nace_codes": self.nace_codes,
            "partnership_types": self.partnership_types,
            "zones": self.zones,
            "max_employee_count": self.max_employee_count,
            "max_revenue": self.max_revenue,
            "text_dimension": self.text_dimension,
            "dimension": self.dimension,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeatureSpace":
        """Rebuild a feature space from its serialized artifact form."""
        return cls(
            sectors=list(payload["sectors"]),
            countries=list(payload["countries"]),
            certifications=list(payload["certifications"]),
            nace_codes=list(payload["nace_codes"]),
            partnership_types=list(payload["partnership_types"]),
            zones=list(payload["zones"]),
            max_employee_count=float(payload["max_employee_count"]),
            max_revenue=float(payload["max_revenue"]),
            text_dimension=int(payload.get("text_dimension", E5_DIMENSION)),
        )


@dataclass
class OfferFeatures:
    """The offer pseudo-profile vector plus the signals used to build it."""

    vector: np.ndarray
    offer_text: str
    priority_phrases: list[str] = field(default_factory=list)
    priority_tokens: list[str] = field(default_factory=list)


def build_feature_space(
    profiles: Sequence[Mapping[str, Any]],
    text_dimension: int = E5_DIMENSION,
) -> FeatureSpace:
    """Learn the categorical vocabularies and normalization bounds from profiles.

    Vocabularies are sorted for deterministic ordering across runs.
    """
    sectors: set[str] = set()
    countries: set[str] = set()
    certifications: set[str] = set()
    nace_codes: set[str] = set()
    partnership_types: set[str] = set()
    zones: set[str] = set()
    max_employees = 1.0
    max_revenue = 1.0

    for profile in profiles:
        sector = _clean(profile.get("secteur"))
        if sector:
            sectors.add(sector)
        country = _clean(profile.get("pays"))
        if country:
            countries.add(country)
        for value in profile.get("certifications") or []:
            cleaned = _clean(value)
            if cleaned:
                certifications.add(cleaned)
        for value in profile.get("nace_codes") or []:
            cleaned = _clean(value)
            if cleaned:
                nace_codes.add(cleaned)
        for value in profile.get("types_partenariat") or []:
            cleaned = _clean(value)
            if cleaned:
                partnership_types.add(cleaned)
        for value in profile.get("zones") or []:
            cleaned = _clean(value)
            if cleaned:
                zones.add(cleaned)

        taille = profile.get("taille") or {}
        if isinstance(taille, Mapping):
            max_employees = max(max_employees, _as_float(taille.get("effectif")))
            max_revenue = max(max_revenue, _as_float(taille.get("ca_mad")))

    return FeatureSpace(
        sectors=sorted(sectors),
        countries=sorted(countries),
        certifications=sorted(certifications),
        nace_codes=sorted(nace_codes),
        partnership_types=sorted(partnership_types),
        zones=sorted(zones),
        max_employee_count=max_employees,
        max_revenue=max_revenue,
        text_dimension=text_dimension,
    )


def build_node_text(profile: Mapping[str, Any]) -> str:
    """Build the text embedded by e5 for one enterprise node.

    Uses `description` (already `passage:`-prefixed in the staged dataset) and
    appends the free-form keywords so their semantics are captured without a
    dedicated high-cardinality vocabulary.
    """
    description = _clean(profile.get("description"))
    keywords = [
        _clean(value) for value in profile.get("keywords") or [] if _clean(value)
    ]
    text = description or _clean(profile.get("org"))
    if keywords:
        text = f"{text} {' '.join(keywords)}".strip()
    if not text.startswith(PASSAGE_PREFIX):
        text = f"{PASSAGE_PREFIX}{text}"
    return text


def build_node_features(
    profiles: Sequence[Mapping[str, Any]],
    space: FeatureSpace,
    text_embeddings: np.ndarray,
) -> np.ndarray:
    """Assemble the node feature matrix X [N, d0] from profiles + text embeddings.

    Args:
        profiles: Enterprise profiles in node order.
        space: The learned feature space.
        text_embeddings: e5 embeddings aligned with `profiles` ([N, text_dim]).
    Returns:
        A float32 matrix of shape [N, space.dimension].
    """
    if len(profiles) != text_embeddings.shape[0]:
        raise ValueError(
            "Profiles and text embeddings are misaligned: "
            f"{len(profiles)} profiles vs {text_embeddings.shape[0]} embeddings"
        )
    if text_embeddings.shape[1] != space.text_dimension:
        raise ValueError(
            f"Text embedding dimension {text_embeddings.shape[1]} does not match "
            f"the feature space ({space.text_dimension})"
        )

    rows = []
    for index, profile in enumerate(profiles):
        taille = profile.get("taille") or {}
        if not isinstance(taille, Mapping):
            taille = {}
        rows.append(
            _assemble_vector(
                space=space,
                text_vector=text_embeddings[index],
                sector=_clean(profile.get("secteur")),
                country=_clean(profile.get("pays")),
                size_ordinal=_size_ordinal(_clean(taille.get("categorie"))),
                employee_count=_as_float(taille.get("effectif")),
                revenue=_as_float(taille.get("ca_mad")),
                certifications=[_clean(v) for v in profile.get("certifications") or []],
                nace_codes=[_clean(v) for v in profile.get("nace_codes") or []],
                partnership_types=[_clean(v) for v in profile.get("types_partenariat") or []],
                zones=[_clean(v) for v in profile.get("zones") or []],
            )
        )
    return np.stack(rows).astype(np.float32)


def build_offer_text(
    entites: Mapping[str, Any],
    priority_phrases: Sequence[str],
) -> str:
    """Build the e5 query text for the offer pseudo-profile.

    Mirrors the C1 query construction (secteur, partenaire, zones, certifs) and
    appends the priority phrases at the tail, exactly like the C1/C2 soft-signal
    philosophy: fundamentals lead, priorities enrich.
    """
    parts = [
        _first_entity(entites, "secteur"),
        _first_entity(entites, "partenaire"),
        " ".join(_all_entities(entites, "zone")),
        " ".join(_all_entities(entites, "certif")),
        " ".join(priority_phrases),
    ]
    compact = " ".join(part for part in parts if part)
    return f"{QUERY_PREFIX}{compact}".strip()


def build_offer_features(
    offer_payload: Mapping[str, Any],
    space: FeatureSpace,
    text_embedder: SupportsTextEmbedding,
) -> OfferFeatures:
    """Build the offer pseudo-profile vector from a matching-style payload.

    Accepts the exact payload shape the dialogue service already produces:
    `{"offre_id", "entites": {...}, "partner_expectations": [...]}`.

    Per the modelisation section 6.2, offer-side unavailable fields (pays,
    effectif, CA) are left at zero. Priorities enrich the embedded offer text
    and are surfaced back for explanation.
    """
    entites = offer_payload.get("entites")
    if not isinstance(entites, Mapping):
        raise ValueError("C4 offer payload must include an `entites` object")

    raw_expectations = offer_payload.get("partner_expectations")
    expectations = raw_expectations if isinstance(raw_expectations, list) else []
    priority_phrases, priority_tokens = _normalize_priorities(expectations)

    offer_text = build_offer_text(entites, priority_phrases)
    text_vector = np.asarray(text_embedder.embed_query(offer_text), dtype=np.float32)
    if text_vector.shape[0] != space.text_dimension:
        raise ValueError(
            f"Offer text embedding dimension {text_vector.shape[0]} does not match "
            f"the feature space ({space.text_dimension})"
        )

    vector = _assemble_vector(
        space=space,
        text_vector=text_vector,
        sector=_first_entity(entites, "secteur"),
        country="",  # unavailable offer-side -> neutral zeros
        size_ordinal=_size_ordinal_from_entities(entites),
        employee_count=0.0,  # unavailable offer-side
        revenue=0.0,  # unavailable offer-side
        certifications=_all_entities(entites, "certif"),
        nace_codes=_all_entities(entites, "nace"),
        partnership_types=_all_entities(entites, "partenaire"),
        zones=_all_entities(entites, "zone"),
    )
    return OfferFeatures(
        vector=vector.astype(np.float32),
        offer_text=offer_text,
        priority_phrases=priority_phrases,
        priority_tokens=priority_tokens,
    )


def build_enterprise_pseudo_offer_vector(
    profile: Mapping[str, Any],
    space: FeatureSpace,
    text_vector: np.ndarray,
) -> np.ndarray:
    """Build an enterprise's own pseudo-offer vector for the auxiliary MLP loss.

    Section 8.5: each enterprise is re-encoded "as if it were an offer" - same
    layout, with the offer-side unavailable fields (pays, effectif, CA) zeroed -
    so the projection MLP learns to map offer-shaped inputs onto GNN embeddings.
    """
    taille = profile.get("taille") or {}
    if not isinstance(taille, Mapping):
        taille = {}
    return _assemble_vector(
        space=space,
        text_vector=text_vector,
        sector=_clean(profile.get("secteur")),
        country="",  # masked: not available on real offers
        size_ordinal=_size_ordinal(_clean(taille.get("categorie"))),
        employee_count=0.0,  # masked
        revenue=0.0,  # masked
        certifications=[_clean(v) for v in profile.get("certifications") or []],
        nace_codes=[_clean(v) for v in profile.get("nace_codes") or []],
        partnership_types=[_clean(v) for v in profile.get("types_partenariat") or []],
        zones=[_clean(v) for v in profile.get("zones") or []],
    ).astype(np.float32)


class E5TextEmbedder:
    """Production text embedder reusing the same e5 model family as C1/RAG."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base") -> None:
        """Store configuration; the model loads lazily on first use."""
        self.model_name = model_name
        self._model: Any | None = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed enterprise texts with the passage-prefix convention."""
        if not texts:
            return []
        model = self._get_model()
        encoded = model.encode(
            [t if t.startswith(PASSAGE_PREFIX) else f"{PASSAGE_PREFIX}{t}" for t in texts],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return encoded.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed one offer text with the query-prefix convention."""
        model = self._get_model()
        encoded = model.encode(
            text if text.startswith(QUERY_PREFIX) else f"{QUERY_PREFIX}{text}",
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return encoded.tolist()

    def _get_model(self) -> Any:
        """Load sentence-transformers lazily, preferring the local model cache."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.model_name, local_files_only=True, device="cpu"
                )
            except Exception:  # noqa: BLE001 - fall back to a one-time download
                logger.info("e5 model not in local cache; downloading %s", self.model_name)
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model


def compute_text_embeddings_cached(
    texts: list[str],
    text_embedder: SupportsTextEmbedding,
    cache_path: Any | None = None,
) -> np.ndarray:
    """Embed node texts, reusing an on-disk cache keyed by the text contents.

    Re-training with an unchanged snapshot then skips the ~90 e5 forward passes.
    """
    from pathlib import Path

    digest = hashlib.sha256("\x1e".join(texts).encode("utf-8")).hexdigest()[:16]
    cache_file = None
    if cache_path is not None:
        cache_file = Path(cache_path) / f"text_embeddings_{digest}.npy"
        if cache_file.exists():
            cached = np.load(cache_file)
            if cached.shape[0] == len(texts):
                logger.info("Loaded %s cached node text embeddings", cached.shape[0])
                return cached.astype(np.float32)

    embeddings = np.asarray(text_embedder.embed_documents(texts), dtype=np.float32)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, embeddings)
    return embeddings


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _assemble_vector(
    *,
    space: FeatureSpace,
    text_vector: np.ndarray,
    sector: str,
    country: str,
    size_ordinal: float,
    employee_count: float,
    revenue: float,
    certifications: Sequence[str],
    nace_codes: Sequence[str],
    partnership_types: Sequence[str],
    zones: Sequence[str],
) -> np.ndarray:
    """Concatenate all feature families in the canonical segment order."""
    parts = [
        np.asarray(text_vector, dtype=np.float32),
        _one_hot(sector, space.sectors),
        _one_hot(country, space.countries),
        np.array([size_ordinal], dtype=np.float32),
        np.array([_log_norm(employee_count, space.max_employee_count)], dtype=np.float32),
        np.array([_log_norm(revenue, space.max_revenue)], dtype=np.float32),
        _multi_hot(certifications, space.certifications),
        _multi_hot(nace_codes, space.nace_codes),
        _multi_hot(partnership_types, space.partnership_types),
        _multi_hot(zones, space.zones),
    ]
    return np.concatenate(parts)


def _normalize_priorities(expectations: list[Any]) -> tuple[list[str], list[str]]:
    """Normalize priority notes via the shared C1/C2 priority-signals helpers.

    Reuses `pipeline/priority_signals.py` so the C4 soft-signal treatment can
    never drift from the one already validated for C1/C2. Falls back to a
    minimal local cleanup if the sibling module cannot be loaded.
    """
    try:
        import importlib.util
        import sys
        from pathlib import Path

        module_path = Path(__file__).resolve().parents[1] / "priority_signals.py"
        module_name = "c4_priority_signals"
        if module_name in sys.modules:
            helpers = sys.modules[module_name]
        else:
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load {module_path}")
            helpers = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = helpers
            spec.loader.exec_module(helpers)
        phrases = helpers.normalize_priority_phrases(expectations)
        tokens = helpers.extract_priority_tokens(expectations)
        return phrases, tokens
    except Exception:  # noqa: BLE001 - degraded but safe fallback
        logger.warning("priority_signals helpers unavailable; using local cleanup")
        phrases = []
        seen: set[str] = set()
        for raw in expectations:
            cleaned = " ".join(str(raw or "").split()).strip()
            if cleaned and cleaned.casefold() not in seen:
                seen.add(cleaned.casefold())
                phrases.append(cleaned)
        tokens = sorted({t for p in phrases for t in p.lower().split() if len(t) >= 3})
        return phrases, tokens


def _one_hot(value: str, vocabulary: list[str]) -> np.ndarray:
    """Encode one value against a vocabulary (zeros when absent/unknown)."""
    vector = np.zeros(len(vocabulary), dtype=np.float32)
    key = value.casefold()
    for index, entry in enumerate(vocabulary):
        if entry.casefold() == key:
            vector[index] = 1.0
            break
    return vector


def _multi_hot(values: Sequence[str], vocabulary: list[str]) -> np.ndarray:
    """Encode a list of values against a vocabulary (unknowns ignored)."""
    vector = np.zeros(len(vocabulary), dtype=np.float32)
    keys = {str(value).casefold() for value in values if str(value).strip()}
    for index, entry in enumerate(vocabulary):
        if entry.casefold() in keys:
            vector[index] = 1.0
    return vector


def _log_norm(value: float, maximum: float) -> float:
    """Log-normalize a non-negative value into [0, 1] (modelisation section 3.3)."""
    if value <= 0 or maximum <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(maximum))


def _size_ordinal(category: str) -> float:
    """Map a size category label to its ordinal encoding (0 when unknown)."""
    return SIZE_CATEGORY_ORDINALS.get(category.strip().upper(), 0.0)


def _size_ordinal_from_entities(entites: Mapping[str, Any]) -> float:
    """Best-effort size ordinal from the offer's `taille` entities."""
    for raw in _all_entities(entites, "taille"):
        upper = raw.upper()
        for label, ordinal in SIZE_CATEGORY_ORDINALS.items():
            if label in upper:
                return ordinal
    return 0.0


def _first_entity(entites: Mapping[str, Any], key: str) -> str:
    """Return the first entity value for one family, mirroring C1's builder."""
    values = entites.get(key) or []
    if not values:
        return ""
    first = values[0]
    if isinstance(first, Mapping):
        return _clean(first.get("valeur"))
    return _clean(first)


def _all_entities(entites: Mapping[str, Any], key: str) -> list[str]:
    """Return all non-empty entity values for one family."""
    collected: list[str] = []
    for entry in entites.get(key) or []:
        value = _clean(entry.get("valeur")) if isinstance(entry, Mapping) else _clean(entry)
        if value:
            collected.append(value)
    return collected


def _clean(value: Any) -> str:
    """Collapse whitespace and stringify one raw field value."""
    return " ".join(str(value or "").split()).strip()


def _as_float(value: Any) -> float:
    """Coerce a numeric-ish value to float (0.0 when not parseable)."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return 0.0
