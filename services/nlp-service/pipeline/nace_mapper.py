"""Sector to NACE enrichment helpers for the French NER pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NACECandidate:
    """One candidate NACE code inferred from sector vocabulary."""

    code: str
    score: float


class NACEMapper:
    """Map canonical French sector mentions to likely NACE codes."""

    def __init__(self) -> None:
        """Create the static mapping used in Phase 2 enrichment."""
        self._sector_mapping: dict[str, list[NACECandidate]] = {
            "agroalimentaire": [NACECandidate("10.89", 0.81)],
            "automobile": [NACECandidate("29.10", 0.82)],
            "btp": [NACECandidate("41.20", 0.79)],
            "construction": [NACECandidate("41.20", 0.82)],
            "cybersecurite": [NACECandidate("62.02", 0.78)],
            "distribution": [NACECandidate("46.90", 0.76)],
            "education": [NACECandidate("85.59", 0.76)],
            "energie": [NACECandidate("35.11", 0.81)],
            "fintech": [NACECandidate("62.01", 0.78)],
            "industrie": [NACECandidate("25.99", 0.74)],
            "informatique": [NACECandidate("62.01", 0.83)],
            "logistique": [NACECandidate("52.29", 0.86)],
            "manufacture": [NACECandidate("32.99", 0.74)],
            "pharmaceutique": [NACECandidate("21.20", 0.84)],
            "sante": [NACECandidate("86.90", 0.78)],
            "tourisme": [NACECandidate("79.90", 0.81)],
        }

    def map_sector_to_nace(self, sector_text: str) -> list[NACECandidate]:
        """Return likely NACE candidates for the provided sector text."""
        normalized = sector_text.strip().lower()
        return list(self._sector_mapping.get(normalized, []))
