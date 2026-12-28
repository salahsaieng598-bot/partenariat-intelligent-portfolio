"""Unit tests for the Matching acceptance evaluation helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "evaluation.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_evaluation", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching evaluation module from {MODULE_PATH}")
matching_evaluation = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_evaluation
MODULE_SPEC.loader.exec_module(matching_evaluation)

AcceptanceCaseResult = matching_evaluation.AcceptanceCaseResult
compute_rrf_score = matching_evaluation.compute_rrf_score
is_rrf_monotonic = matching_evaluation.is_rrf_monotonic
percentile_95 = matching_evaluation.percentile_95
precision_at_k = matching_evaluation.precision_at_k
recall_at_k = matching_evaluation.recall_at_k
summarize_acceptance = matching_evaluation.summarize_acceptance


class TestMatchingEvaluation(unittest.TestCase):
    """Validate the acceptance metrics used to close the Matching specification."""

    def test_precision_at_k_counts_hits_in_the_top_k_window(self) -> None:
        """Precision@K should divide top-K hits by K."""
        score = precision_at_k(
            ranked_ids=["id_1", "id_2", "id_3", "id_4"],
            relevant_ids={"id_2", "id_3", "id_9"},
            k=4,
        )

        self.assertEqual(score, 0.5)

    def test_recall_at_k_uses_the_relevant_set_size(self) -> None:
        """Recall@K should measure how many relevant items were retrieved."""
        score = recall_at_k(
            retrieved_ids=["id_1", "id_2", "id_5", "id_3"],
            relevant_ids={"id_2", "id_3", "id_9", "id_10"},
            k=4,
        )

        self.assertEqual(score, 0.5)

    def test_rrf_monotonic_check_accepts_sorted_formula_consistent_results(self) -> None:
        """A valid fused list should pass both formula and sorting checks."""
        top_results = [
            {"rang_c1": 1, "rang_c2": 2, "rrf_score": compute_rrf_score(1, 2)},
            {"rang_c1": 4, "rang_c2": 5, "rrf_score": compute_rrf_score(4, 5)},
            {"rang_c1": 8, "rang_c2": 0, "rrf_score": compute_rrf_score(8, 0)},
        ]

        self.assertTrue(is_rrf_monotonic(top_results))

    def test_rrf_monotonic_check_rejects_formula_mismatches(self) -> None:
        """Any RRF value that does not match the spec formula should fail the check."""
        top_results = [
            {"rang_c1": 1, "rang_c2": 2, "rrf_score": 0.999999},
        ]

        self.assertFalse(is_rrf_monotonic(top_results))

    def test_percentile_95_returns_the_expected_small_sample_value(self) -> None:
        """The p95 helper should stay deterministic for a small acceptance batch."""
        self.assertEqual(percentile_95([80, 100, 150, 220, 300]), 284)

    def test_summarize_acceptance_aggregates_case_results(self) -> None:
        """The summary should average the main metrics across all cases."""
        results = [
            AcceptanceCaseResult(
                case_id="a",
                precision_at_10=0.8,
                recall_at_50=1.0,
                latency_ms=100,
                c3_correct=True,
                rrf_monotonic=True,
                final_ids=["id_1"],
                retrieved_ids_before_c3=["id_1"],
                passed_c3_ids=["id_1"],
            ),
            AcceptanceCaseResult(
                case_id="b",
                precision_at_10=0.6,
                recall_at_50=0.8,
                latency_ms=200,
                c3_correct=False,
                rrf_monotonic=True,
                final_ids=["id_2"],
                retrieved_ids_before_c3=["id_2"],
                passed_c3_ids=["id_2"],
            ),
        ]

        summary = summarize_acceptance(results)

        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["precision_at_10_avg"], 0.7)
        self.assertEqual(summary["recall_at_50_avg"], 0.9)
        self.assertEqual(summary["c3_filter_correctness"], 0.5)
        self.assertEqual(summary["c3_labeled_cases"], 2)
        self.assertEqual(summary["rrf_monotonic_rate"], 1.0)

    def test_summarize_acceptance_excludes_unlabeled_c3_cases(self) -> None:
        """Unlabeled C3 cases should not silently count as passing cases."""
        results = [
            AcceptanceCaseResult(
                case_id="a",
                precision_at_10=0.8,
                recall_at_50=1.0,
                latency_ms=100,
                c3_correct=None,
                rrf_monotonic=True,
                final_ids=["id_1"],
                retrieved_ids_before_c3=["id_1"],
                passed_c3_ids=["id_1"],
            ),
            AcceptanceCaseResult(
                case_id="b",
                precision_at_10=0.6,
                recall_at_50=0.8,
                latency_ms=200,
                c3_correct=True,
                rrf_monotonic=True,
                final_ids=["id_2"],
                retrieved_ids_before_c3=["id_2"],
                passed_c3_ids=["id_2"],
            ),
        ]

        summary = summarize_acceptance(results)

        self.assertEqual(summary["c3_filter_correctness"], 1.0)
        self.assertEqual(summary["c3_labeled_cases"], 1)


if __name__ == "__main__":
    unittest.main()
