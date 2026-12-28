"""Versioned, deterministic resolution of known zone labels to city centroids."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .schemas import GeoPoint


DEFAULT_GAZETTEER_PATH = (
    Path(__file__).resolve().parent / "config" / "geographic_gazetteer_v1.yaml"
)
IGNORED_REMAINDER_TOKENS = {
    "and",
    "de",
    "des",
    "du",
    "et",
    "la",
    "le",
    "les",
    "ou",
    "region",
    "regions",
    "zone",
    "zones",
}


class GazetteerPlace(BaseModel):
    """One versioned place entry and its normalized aliases."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    country_code: str = Field(min_length=2, max_length=2)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    aliases: list[str] = Field(min_length=1)


class GazetteerConfig(BaseModel):
    """Validated on-disk contract for deterministic geographic resolution."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    places: list[GazetteerPlace] = Field(min_length=1)


@dataclass(frozen=True)
class GazetteerResolution:
    """Resolved points plus enough context to audit unresolved input labels."""

    points: tuple[GeoPoint, ...]
    matched_places: tuple[str, ...]
    unresolved_labels: tuple[str, ...]
    version: str


class GeographicGazetteer:
    """Resolve city names from free-form zone labels without network access."""

    def __init__(self, config: GazetteerConfig) -> None:
        """Build deterministic whole-token patterns from a validated config."""
        self.config = config
        self._patterns = [
            (
                place,
                tuple(
                    (
                        _normalize_label(alias),
                        re.compile(
                            r"(?<![a-z0-9])"
                            + re.escape(_normalize_label(alias)).replace(
                                r"\ ", r"\s+"
                            )
                            + r"(?![a-z0-9])"
                        ),
                    )
                    for alias in place.aliases
                    if _normalize_label(alias)
                ),
            )
            for place in config.places
        ]

    @property
    def version(self) -> str:
        """Return the version persisted in feature provenance."""
        return self.config.version

    def resolve(self, labels: list[str]) -> GazetteerResolution:
        """Resolve every recognized city contained in the provided labels."""
        resolved: dict[str, GeoPoint] = {}
        unresolved: list[str] = []
        for raw_label in labels:
            normalized = _normalize_label(raw_label)
            if not normalized:
                continue
            matched_current_label = False
            remaining = normalized
            for place, patterns in self._patterns:
                matched_aliases = [
                    (alias, pattern)
                    for alias, pattern in patterns
                    if pattern.search(normalized)
                ]
                if matched_aliases:
                    resolved.setdefault(
                        place.name,
                        GeoPoint(
                            name=place.name,
                            latitude=place.latitude,
                            longitude=place.longitude,
                        ),
                    )
                    matched_current_label = True
                    for _alias, pattern in matched_aliases:
                        remaining = pattern.sub(" ", remaining)

            remainder_tokens = [
                token
                for token in _normalize_label(remaining).split()
                if token not in IGNORED_REMAINDER_TOKENS
            ]
            if remainder_tokens:
                unresolved.append(" ".join(remainder_tokens))
            elif not matched_current_label:
                unresolved.append(str(raw_label).strip())

        return GazetteerResolution(
            points=tuple(resolved.values()),
            matched_places=tuple(resolved),
            unresolved_labels=tuple(dict.fromkeys(unresolved)),
            version=self.version,
        )


def load_geographic_gazetteer(
    path: str | Path | None = None,
) -> GeographicGazetteer:
    """Load and validate the local geographic reference."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load the geographic gazetteer.") from exc

    config_path = Path(path) if path is not None else DEFAULT_GAZETTEER_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"Geographic gazetteer not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    return GeographicGazetteer(GazetteerConfig.model_validate(payload))


def _normalize_label(value: object) -> str:
    """Create an accent-insensitive token sequence for place matching."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
