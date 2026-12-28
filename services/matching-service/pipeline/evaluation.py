"""Evaluate Matching v1 against the section 11 acceptance criteria.

This module groups the metric logic used to validate the Matching pipeline after the
core implementation is complete. The goal is to keep acceptance checks explicit and
reviewable instead of scattering metric formulas across ad hoc scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import quantiles
from typing import Any, Final

DEFAULT_TOP_K: Final[int] = 50
DEFAULT_TOP_N: Final[int] = 10
DEFAULT_RRF_K: Final[int] = 60


@dataclass(slots=True)
class AcceptanceCase:
    """One labeled acceptance case used for Matching evaluation."""

    case_id: str
    payload: dict[str, Any]
    relevant_profile_ids: list[str]
    expected_c3_pass_ids: list[str] | None = None
    notes: str = ""


@dataclass(slots=True)
class AcceptanceCaseResult:
    """Evaluation outcome for one acceptance case."""

    case_id: str
    precision_at_10: float
    recall_at_50: float
    latency_ms: int
    c3_correct: bool | None
    rrf_monotonic: bool
    final_ids: list[str]
    retrieved_ids_before_c3: list[str]
    passed_c3_ids: list[str]


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = DEFAULT_TOP_N) -> float:
    """Compute Precision@K for one ranked result list.

    Args:
        ranked_ids: Ranked candidate identifiers from the final fused output.
        relevant_ids: Gold relevant profile identifiers for the case.
        k: Depth at which precision is measured.
    Returns:
        Precision value in the [0, 1] interval.
    """
    if k <= 0:
        return 0.0

    top_ids = ranked_ids[:k]
    if not top_ids:
        return 0.0

    hits = sum(1 for profil_id in top_ids if profil_id in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = DEFAULT_TOP_K) -> float:
    """Compute Recall@K over the pre-C3 retrieval candidate set.

    Args:
        retrieved_ids: Candidate identifiers returned before hard filtering.
        relevant_ids: Gold relevant profile identifiers for the case.
        k: Retrieval depth at which recall is measured.
    Returns:
        Recall value in the [0, 1] interval.
    """
    if not relevant_ids:
        return 0.0

    top_ids = set(retrieved_ids[:k])
    hits = len(top_ids & relevant_ids)
    return hits / len(relevant_ids)


def is_rrf_monotonic(top_results: list[dict[str, Any]], k: int = DEFAULT_RRF_K) -> bool:
    """Verify that RRF scores are sorted and match the formula for every result.

    Args:
        top_results: Final `top_N` records returned by the Matching service.
        k: Reciprocal Rank Fusion constant fixed by the specification.
    Returns:
        True when scores are non-increasing and match the expected formula.
    """
    previous_score = float("inf")
    for item in top_results:
        rank_c1 = int(item.get("rang_c1", 0) or 0)
        rank_c2 = int(item.get("rang_c2", 0) or 0)
        expected_score = compute_rrf_score(rank_c1=rank_c1, rank_c2=rank_c2, k=k)
        actual_score = round(float(item.get("rrf_score", 0.0) or 0.0), 6)

        if actual_score != expected_score:
            return False
        if actual_score > previous_score:
            return False

        previous_score = actual_score

    return True


def compute_rrf_score(rank_c1: int, rank_c2: int, k: int = DEFAULT_RRF_K) -> float:
    """Recompute the exact RRF score used by the Matching fusion layer.

    Args:
        rank_c1: 1-indexed C1 rank, or 0 when absent from C1.
        rank_c2: 1-indexed C2 rank, or 0 when absent from C2.
        k: Reciprocal Rank Fusion constant.
    Returns:
        Rounded RRF score.
    """
    score = 0.0
    if rank_c1 > 0:
        score += 1.0 / (k + rank_c1)
    if rank_c2 > 0:
        score += 1.0 / (k + rank_c2)
    return round(score, 6)


def percentile_95(latencies_ms: list[int]) -> int:
    """Compute an integer p95 latency from a list of millisecond timings.

    Args:
        latencies_ms: Per-case matching latencies in milliseconds.
    Returns:
        Rounded p95 latency. Returns 0 for an empty input.
    """
    if not latencies_ms:
        return 0
    if len(latencies_ms) == 1:
        return int(latencies_ms[0])

    # Python's inclusive quantile method is stable for small acceptance sets.
    return int(round(quantiles(latencies_ms, n=100, method="inclusive")[94]))


def summarize_acceptance(results: list[AcceptanceCaseResult]) -> dict[str, Any]:
    """Aggregate per-case outcomes into the section 11 summary view.

    Args:
        results: Per-case acceptance outcomes.
    Returns:
        A summary dictionary with the main acceptance metrics and thresholds.
    """
    if not results:
        return {
            "cases": 0,
            "precision_at_10_avg": 0.0,
            "recall_at_50_avg": 0.0,
            "latency_p95_ms": 0,
            "c3_filter_correctness": None,
            "c3_labeled_cases": 0,
            "rrf_monotonic_rate": 0.0,
        }

    precision_avg = sum(result.precision_at_10 for result in results) / len(results)
    recall_avg = sum(result.recall_at_50 for result in results) / len(results)
    labeled_c3_results = [
        result for result in results if result.c3_correct is not None
    ]
    c3_correct_count = sum(1 for result in labeled_c3_results if result.c3_correct)
    rrf_monotonic_count = sum(1 for result in results if result.rrf_monotonic)

    c3_filter_correctness: float | None = None
    if labeled_c3_results:
        c3_filter_correctness = round(
            c3_correct_count / len(labeled_c3_results),
            4,
        )

    return {
        "cases": len(results),
        "precision_at_10_avg": round(precision_avg, 4),
        "recall_at_50_avg": round(recall_avg, 4),
        "latency_p95_ms": percentile_95([result.latency_ms for result in results]),
        "c3_filter_correctness": c3_filter_correctness,
        "c3_labeled_cases": len(labeled_c3_results),
        "rrf_monotonic_rate": round(rrf_monotonic_count / len(results), 4),
    }
