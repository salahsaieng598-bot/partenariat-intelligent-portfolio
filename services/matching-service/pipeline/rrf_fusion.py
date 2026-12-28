"""Fuse C1 and C2 retrieval results with Reciprocal Rank Fusion after C3 filtering.

This module implements Step 6 of the Matching specification:
- receive the C1 semantic candidates
- receive the C2 lexical candidates
- keep only candidates that passed the C3 hard filters
- compute the RRF score with the fixed k=60 constant
- return a final fused ranking ready for the orchestration layer

C4 extension (additive, per `gnn_c4_modelisation.md` section 7.3): when the
orchestration provides C4 graph ranks for the C3-surviving candidates, the
fusion becomes the documented 3-way RRF

    score_RRF(v) = 1/(k + r_C1) + 1/(k + r_C2) + 1/(k + r_C4)

with k = 60 unchanged and absent ranks contributing 0. Candidates without a C4
rank (no graph node mapping) keep the exact 2-way behavior, so the extension
can never penalize anyone - it only lifts relationally supported candidates.

The implementation is intentionally explicit because the fusion logic is one of the
core ranking rules of the project and should remain easy to review and debug.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final, Mapping

DEFAULT_RRF_K: Final[int] = 60
DEFAULT_TOP_N: Final[int] = 10


@dataclass(slots=True)
class FusedCandidate:
    """One candidate produced by the RRF fusion layer.

    `rang_c4` / `score_c4` stay at their neutral defaults when the C4 layer did
    not score the candidate. `contributions` exposes each layer's exact RRF
    term so the final score is auditable: rrf_score == sum(contributions).
    """

    profil_id: str
    org: str
    rrf_score: float
    rang_c1: int
    rang_c2: int
    passed_c3: bool
    score_c1_cosinus: float
    score_c2_bm25: float
    raison_c3: str
    rang_c4: int = 0
    score_c4: float = 0.0
    contributions: dict[str, float] = field(default_factory=dict)


class MatchingRRFFusion:
    """Fuse the Matching retrieval layers with Reciprocal Rank Fusion."""

    def rrf_score(self, rank_c1: int, rank_c2: int, k: int = DEFAULT_RRF_K) -> float:
        """Compute the exact Reciprocal Rank Fusion score from C1 and C2 ranks.

        Args:
            rank_c1: 1-indexed semantic rank, or 0 when absent from C1.
            rank_c2: 1-indexed lexical rank, or 0 when absent from C2.
            k: Fusion constant fixed to 60 by the specification.
        Returns:
            The rounded RRF score.
        """
        score = 0.0
        if rank_c1 > 0:
            score += 1.0 / (k + rank_c1)
        if rank_c2 > 0:
            score += 1.0 / (k + rank_c2)
        return round(score, 6)

    @staticmethod
    def _layer_contribution(rank: int, k: int) -> float:
        """One layer's RRF term: 1/(k + rank) for a 1-indexed rank, else 0."""
        return 1.0 / (k + rank) if rank > 0 else 0.0

    def fuse(
        self,
        c1_candidates: list[Any],
        c2_candidates: list[Any],
        c3_decisions: list[Any],
        top_n: int = DEFAULT_TOP_N,
        k: int = DEFAULT_RRF_K,
        c4_scores: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> list[FusedCandidate]:
        """Fuse C1 and C2 (and optionally C4) after the C3 elimination decisions.

        Args:
            c1_candidates: Semantic candidates returned by C1.
            c2_candidates: Lexical candidates returned by C2.
            c3_decisions: Hard-filter decisions returned by C3.
            top_n: Maximum number of fused candidates to keep.
            k: RRF constant fixed to 60 in the specification.
            c4_scores: Optional per-profil_id C4 entries carrying `rang_c4`
                (1-indexed rank within the C3-surviving set) and `c4_score`.
                When omitted, behavior is exactly the historical 2-way fusion.
        Returns:
            A sorted list of fused candidates limited to the requested top-N.
        """
        c3_by_profile = {
            self._read_field(decision, "profil_id"): decision
            for decision in c3_decisions
            if self._read_field(decision, "profil_id")
        }
        c1_by_profile = {
            self._read_field(candidate, "profil_id"): candidate
            for candidate in c1_candidates
            if self._read_field(candidate, "profil_id")
        }
        c2_by_profile = {
            self._read_field(candidate, "profil_id"): candidate
            for candidate in c2_candidates
            if self._read_field(candidate, "profil_id")
        }

        # We fuse over the union of retrieval candidates because RRF explicitly allows
        # a candidate to contribute from one list even when it is absent from the other.
        candidate_ids = set(c1_by_profile) | set(c2_by_profile)
        fused_candidates: list[FusedCandidate] = []

        for profil_id in candidate_ids:
            c3_decision = c3_by_profile.get(profil_id)
            if c3_decision is None:
                # If C3 did not evaluate a candidate, we do not guess. The orchestration
                # layer should always run C3 before fusion, so skipping is safer here.
                continue

            if not bool(self._read_field(c3_decision, "passed_c3", default=False)):
                continue

            c1_candidate = c1_by_profile.get(profil_id)
            c2_candidate = c2_by_profile.get(profil_id)

            rang_c1 = int(self._read_field(c1_candidate, "rang_c1", default=0))
            rang_c2 = int(self._read_field(c2_candidate, "rang_c2", default=0))

            # Only candidates present in at least one retrieval list should survive to fusion.
            if rang_c1 <= 0 and rang_c2 <= 0:
                continue

            c4_entry = (c4_scores or {}).get(profil_id) or {}
            rang_c4 = int(c4_entry.get("rang_c4", 0) or 0)
            score_c4 = float(c4_entry.get("c4_score", 0.0) or 0.0)

            raw_contributions = {
                "c1": self._layer_contribution(rang_c1, k),
                "c2": self._layer_contribution(rang_c2, k),
                "c4": self._layer_contribution(rang_c4, k),
            }
            contributions = {
                layer: round(value, 6) for layer, value in raw_contributions.items()
            }
            org = self._resolve_org(c1_candidate, c2_candidate, c3_decision)
            fused_candidates.append(
                FusedCandidate(
                    profil_id=profil_id,
                    org=org,
                    rrf_score=round(sum(raw_contributions.values()), 6),
                    rang_c1=rang_c1,
                    rang_c2=rang_c2,
                    passed_c3=True,
                    score_c1_cosinus=float(
                        self._read_field(c1_candidate, "score_c1_cosinus", default=0.0)
                    ),
                    score_c2_bm25=float(
                        self._read_field(c2_candidate, "score_c2_bm25", default=0.0)
                    ),
                    raison_c3=str(self._read_field(c3_decision, "raison_c3", default="ok")),
                    rang_c4=rang_c4,
                    score_c4=score_c4,
                    contributions=contributions,
                )
            )

        # The sort is made deterministic so unit tests and downstream debugging stay stable.
        fused_candidates.sort(
            key=lambda candidate: (
                -candidate.rrf_score,
                self._best_rank(candidate),
                candidate.profil_id,
            )
        )
        return fused_candidates[:top_n]

    @staticmethod
    def _read_field(item: Any, field_name: str, default: Any = "") -> Any:
        """Read one field from either a dataclass-like object or a plain dictionary."""
        if item is None:
            return default
        if isinstance(item, dict):
            return item.get(field_name, default)
        return getattr(item, field_name, default)

    @staticmethod
    def _resolve_org(c1_candidate: Any, c2_candidate: Any, c3_decision: Any) -> str:
        """Resolve the organization label from the richest available source."""
        for source in (c1_candidate, c2_candidate, c3_decision):
            org = MatchingRRFFusion._read_field(source, "org", default="")
            if org:
                return str(org)
        return ""

    @staticmethod
    def _best_rank(candidate: FusedCandidate) -> int:
        """Return the best non-zero rank for deterministic tie-breaking."""
        available_ranks = [rank for rank in (candidate.rang_c1, candidate.rang_c2) if rank > 0]
        if not available_ranks:
            return 10_000
        return min(available_ranks)
