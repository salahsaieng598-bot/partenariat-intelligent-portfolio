"""Load and validate the staged C4 graph dataset.

Authoritative inputs under `data/matching/gnn/`:

- `profiles_fixtures_enriched.json` - enterprise profiles carrying the
  standard matching schema plus legacy enrichment fields such as `pays` and
  `partnered_with`
- `partnerships.json` - typed directed partnership observations
  (`distribution`, `sous_traitance`, `export`, `import`, `rd`)

For C4, `profiles[*].partnered_with` is intentionally ignored. The graph truth
comes only from `partnerships.json`, aggregated by canonical unordered company
pair. Each pair remains ONE positive training example even when it carries
multiple typed directional relations.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_DEFAULT_EDGE_CONFIDENCE = 1.0


def _load_config_module() -> Any:
    """Load the sibling config module without relying on package imports."""
    path = Path(__file__).resolve().with_name("config.py")
    name = "c4_gnn_config"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


config_module = _load_config_module()


@dataclass(frozen=True)
class DirectionalRelation:
    """One typed directional relation attached to a canonical company pair."""

    relation_type: str
    direction: str
    confidence: float = _DEFAULT_EDGE_CONFIDENCE
    justification: str = ""


@dataclass(frozen=True)
class CanonicalPair:
    """One unordered company pair carrying one or more typed relations."""

    company_a_id: str
    company_b_id: str
    relations: tuple[DirectionalRelation, ...]

    @property
    def pair_key(self) -> tuple[str, str]:
        """Return the canonical pair identifier used for splits and lookups."""
        return (self.company_a_id, self.company_b_id)


@dataclass
class C4Dataset:
    """The validated staged dataset: profiles plus canonical positive pairs."""

    profiles: list[dict[str, Any]]
    pairs: list[CanonicalPair]
    issues: list[str] = field(default_factory=list)

    @property
    def profile_ids(self) -> list[str]:
        """Return the profile identifiers in file order (node order)."""
        return [str(profile["profil_id"]) for profile in self.profiles]

    @property
    def directed_relation_count(self) -> int:
        """Return how many directional typed relations the pairs carry in total."""
        return sum(len(pair.relations) for pair in self.pairs)

    def profiles_by_id(self) -> dict[str, dict[str, Any]]:
        """Return a profil_id -> profile lookup table."""
        return {str(profile["profil_id"]): profile for profile in self.profiles}


def load_dataset(
    profiles_path: str | Path,
    partnerships_path: str | Path,
    strict: bool = True,
) -> C4Dataset:
    """Load profiles + typed partnerships and build canonical positive pairs.

    Args:
        profiles_path: Path to the enriched profiles JSON array.
        partnerships_path: Path to the typed partnerships JSON array.
        strict: When True, identifier / schema problems raise; otherwise they
            are collected in `issues` and the offending rows are skipped.
    Returns:
        A validated `C4Dataset` whose `pairs` are the canonical unordered
        company pairs consumed by C4.
    Raises:
        ValueError: On malformed payloads, or identifier issues in strict mode.
        FileNotFoundError: When either input file is missing.
    """
    with Path(profiles_path).open("r", encoding="utf-8") as handle:
        profiles_payload = json.load(handle)
    with Path(partnerships_path).open("r", encoding="utf-8") as handle:
        partnerships_payload = json.load(handle)

    profiles = _validate_profiles(profiles_payload)
    known_ids = {str(profile["profil_id"]) for profile in profiles}
    issues: list[str] = []
    pairs = _collect_canonical_pairs(partnerships_payload, known_ids, issues, strict)

    logger.info(
        "C4 dataset loaded: %s profiles, %s canonical pairs, %s typed relations (%s issues)",
        len(profiles),
        len(pairs),
        sum(len(pair.relations) for pair in pairs),
        len(issues),
    )
    return C4Dataset(profiles=profiles, pairs=pairs, issues=issues)


def _validate_profiles(payload: Any) -> list[dict[str, Any]]:
    """Validate the profiles payload shape and identifier uniqueness."""
    if not isinstance(payload, list) or not payload:
        raise ValueError("C4 profiles file must be a non-empty JSON array")

    seen: set[str] = set()
    profiles: list[dict[str, Any]] = []
    for entry in payload:
        if not isinstance(entry, dict):
            raise ValueError("Each C4 profile must be a JSON object")
        profil_id = str(entry.get("profil_id") or "").strip()
        if not profil_id:
            raise ValueError("Each C4 profile must carry a non-empty profil_id")
        if profil_id in seen:
            raise ValueError(f"Duplicate profil_id in C4 profiles: {profil_id}")
        seen.add(profil_id)
        profiles.append(entry)
    return profiles


def _collect_canonical_pairs(
    payload: Any,
    known_ids: set[str],
    issues: list[str],
    strict: bool,
) -> list[CanonicalPair]:
    """Validate partnerships and aggregate them by canonical unordered pair."""
    if not isinstance(payload, list):
        raise ValueError("C4 partnerships file must be a JSON array")

    aggregated: dict[tuple[str, str], dict[tuple[str, str], DirectionalRelation]] = {}
    for entry in payload:
        if not isinstance(entry, Mapping):
            raise ValueError("Each C4 partnership must be a JSON object")

        source_id = str(entry.get("source_profil_id") or "").strip()
        target_id = str(entry.get("target_profil_id") or "").strip()
        raw_relation_type = str(
            entry.get("relation_type") or entry.get("relationship_type") or ""
        ).strip()
        if not raw_relation_type:
            message = f"partnership without relation_type: {source_id} -> {target_id}"
            if strict:
                raise ValueError(message)
            issues.append(message)
            continue

        relation_type = _normalize_relation_type(raw_relation_type)
        if relation_type is None:
            message = (
                f"unsupported relation_type '{raw_relation_type}': "
                f"{source_id} -> {target_id}"
            )
            if strict:
                raise ValueError(message)
            issues.append(message)
            continue

        problem = _edge_problem(source_id, target_id, known_ids)
        if problem is not None:
            if strict:
                raise ValueError(f"typed relation invalid: {problem}")
            issues.append(problem)
            continue

        company_a_id, company_b_id, direction = _canonicalize_pair(source_id, target_id)
        raw_confidence = entry.get("edge_confidence", _DEFAULT_EDGE_CONFIDENCE)
        try:
            confidence = float(raw_confidence)
        except (TypeError, ValueError):
            confidence = _DEFAULT_EDGE_CONFIDENCE
        relation = DirectionalRelation(
            relation_type=relation_type,
            direction=direction,
            confidence=max(0.0, min(1.0, confidence)),
            justification=str(entry.get("justification") or "").strip(),
        )

        pair_key = (company_a_id, company_b_id)
        relation_key = (relation.relation_type, relation.direction)
        bucket = aggregated.setdefault(pair_key, {})
        current = bucket.get(relation_key)
        if current is None or relation.confidence >= current.confidence:
            bucket[relation_key] = relation

    pairs: list[CanonicalPair] = []
    for pair_key in sorted(aggregated):
        company_a_id, company_b_id = pair_key
        relations = tuple(
            sorted(
                aggregated[pair_key].values(),
                key=lambda item: (item.relation_type, item.direction),
            )
        )
        pairs.append(
            CanonicalPair(
                company_a_id=company_a_id,
                company_b_id=company_b_id,
                relations=relations,
            )
        )
    return pairs


def _canonicalize_pair(source_id: str, target_id: str) -> tuple[str, str, str]:
    """Return the canonical unordered pair plus the source->target direction."""
    company_a_id, company_b_id = sorted((source_id, target_id))
    direction = (
        config_module.DIRECTION_A_TO_B
        if source_id == company_a_id
        else config_module.DIRECTION_B_TO_A
    )
    return company_a_id, company_b_id, direction


def _normalize_relation_type(raw_relation_type: str) -> str | None:
    """Normalize one relation type and reject unsupported families."""
    cleaned = str(raw_relation_type or "").strip()
    return cleaned if cleaned in set(config_module.TYPED_RELATIONS) else None


def _edge_problem(source_id: str, target_id: str, known_ids: set[str]) -> str | None:
    """Return a description of what is wrong with an edge, or None when valid."""
    if not source_id or not target_id:
        return f"edge with empty endpoint: '{source_id}' -> '{target_id}'"
    if source_id == target_id:
        return f"self-loop edge on {source_id}"
    if source_id not in known_ids:
        return f"edge source not in profiles: {source_id}"
    if target_id not in known_ids:
        return f"edge target not in profiles: {target_id}"
    return None
