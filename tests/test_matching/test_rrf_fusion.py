"""Unit tests for the Matching Step 6 RRF fusion layer."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "rrf_fusion.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_rrf_fusion", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching RRF module from {MODULE_PATH}")
matching_rrf_fusion = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_rrf_fusion
MODULE_SPEC.loader.exec_module(matching_rrf_fusion)

FusedCandidate = matching_rrf_fusion.FusedCandidate
MatchingRRFFusion = matching_rrf_fusion.MatchingRRFFusion


class TestMatchingRRFFusion(unittest.TestCase):
    """Validate RRF scoring and post-C3 candidate fusion."""

    def setUp(self) -> None:
        """Create one fusion instance reused across the tests."""
        self.fusion = MatchingRRFFusion()

    def test_rrf_score_matches_the_spec_formula(self) -> None:
        """The fusion score should follow the exact 1 / (60 + rank) formula."""
        score = self.fusion.rrf_score(rank_c1=1, rank_c2=3)

        self.assertEqual(score, round((1 / 61) + (1 / 63), 6))

    def test_fuse_keeps_only_candidates_that_passed_c3(self) -> None:
        """Candidates eliminated by C3 must not survive into the fused ranking."""
        c1_candidates = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rang_c1": 1,
                "score_c1_cosinus": 0.92,
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "rang_c1": 2,
                "score_c1_cosinus": 0.87,
            },
        ]
        c2_candidates = [
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "rang_c2": 1,
                "score_c2_bm25": 8.4,
            },
            {
                "profil_id": "id_3",
                "org": "Canal Marché Exemple",
                "rang_c2": 2,
                "score_c2_bm25": 7.1,
            },
        ]
        c3_decisions = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "passed_c3": True,
                "raison_c3": "ok",
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "passed_c3": False,
                "raison_c3": "zone_incompatible",
            },
            {
                "profil_id": "id_3",
                "org": "Canal Marché Exemple",
                "passed_c3": True,
                "raison_c3": "ok",
            },
        ]

        fused = self.fusion.fuse(c1_candidates, c2_candidates, c3_decisions, top_n=10)

        self.assertEqual([candidate.profil_id for candidate in fused], ["id_1", "id_3"])
        self.assertTrue(all(candidate.passed_c3 for candidate in fused))

    def test_fuse_supports_candidates_present_in_only_one_retrieval_list(self) -> None:
        """A candidate should still contribute to fusion even if present in only one layer."""
        c1_candidates = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rang_c1": 2,
                "score_c1_cosinus": 0.88,
            }
        ]
        c2_candidates = [
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "rang_c2": 1,
                "score_c2_bm25": 9.2,
            }
        ]
        c3_decisions = [
            {"profil_id": "id_1", "org": "Atlas Flux Exemple", "passed_c3": True, "raison_c3": "ok"},
            {"profil_id": "id_2", "org": "Nexa Digital Exemple", "passed_c3": True, "raison_c3": "ok"},
        ]

        fused = self.fusion.fuse(c1_candidates, c2_candidates, c3_decisions, top_n=10)

        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0].profil_id, "id_2")
        self.assertEqual(fused[0].rang_c1, 0)
        self.assertEqual(fused[0].rang_c2, 1)
        self.assertEqual(fused[1].profil_id, "id_1")
        self.assertEqual(fused[1].rang_c1, 2)
        self.assertEqual(fused[1].rang_c2, 0)

    def test_fuse_sorts_by_rrf_score_and_preserves_debug_fields(self) -> None:
        """The fused output should expose the scores and ranks needed downstream."""
        c1_candidates = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rang_c1": 4,
                "score_c1_cosinus": 0.81,
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "rang_c1": 1,
                "score_c1_cosinus": 0.93,
            },
        ]
        c2_candidates = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rang_c2": 2,
                "score_c2_bm25": 7.2,
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "rang_c2": 6,
                "score_c2_bm25": 4.8,
            },
        ]
        c3_decisions = [
            {"profil_id": "id_1", "org": "Atlas Flux Exemple", "passed_c3": True, "raison_c3": "ok"},
            {"profil_id": "id_2", "org": "Nexa Digital Exemple", "passed_c3": True, "raison_c3": "ok"},
        ]

        fused = self.fusion.fuse(c1_candidates, c2_candidates, c3_decisions, top_n=10)

        self.assertEqual(len(fused), 2)
        self.assertIsInstance(fused[0], FusedCandidate)
        self.assertEqual(fused[0].profil_id, "id_1")
        self.assertEqual(fused[1].profil_id, "id_2")
        self.assertEqual(fused[1].score_c1_cosinus, 0.93)
        self.assertEqual(fused[0].score_c2_bm25, 7.2)
        self.assertGreater(fused[0].rrf_score, fused[1].rrf_score)


if __name__ == "__main__":
    unittest.main()
