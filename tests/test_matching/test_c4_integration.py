"""Tests for the C4 -> live matching integration (alignment, fusion, fail-safe).

Covers the integration contract end to end without heavy models:

- universe alignment between the live pool and the C4 graph (deterministic ids)
- artifact staleness refusal
- 3-way RRF math and per-layer contributions
- orchestration: C4 scores only C3 survivors, priorities forwarded, metadata
- graceful fallback when C4 is unavailable or fails at request time
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIPELINE = PROJECT_ROOT / "services" / "matching-service" / "pipeline"
C4_DIR = PIPELINE / "c4_gnn"
GNN_DATA = PROJECT_ROOT / "data" / "matching" / "gnn"


def _load(path: Path, name: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Consistent cache names with the c4_gnn package's own loader.
dataset_module = _load(C4_DIR / "dataset.py", "c4_gnn_dataset")
alignment_module = _load(C4_DIR / "alignment.py", "c4_gnn_alignment")
train_module = _load(C4_DIR / "train.py", "c4_gnn_train")
infer_module = _load(C4_DIR / "infer.py", "c4_gnn_infer")
rrf_module = _load(PIPELINE / "rrf_fusion.py", "it_rrf_fusion")
service_module = _load(PIPELINE / "matching_service.py", "it_matching_service")

MatchingService = service_module.MatchingService
MatchingRRFFusion = rrf_module.MatchingRRFFusion
TEXT_DIM = 32


def _staged_dataset() -> Any:
    return dataset_module.load_dataset(
        GNN_DATA / "profiles_fixtures_enriched.json", GNN_DATA / "partnerships.json"
    )


def _live_only_profile(profil_id: str = "account:owner-1") -> dict[str, Any]:
    """A live-pool-only enterprise, shaped like the DB matching projection."""
    return {
        "profil_id": profil_id,
        "org": "Maghreb Industrial Integrators",
        "statut": "actif",
        "secteur": "integration industrielle et systemes MES/ERP",
        "nace_codes": [],
        "certifications": ["ISO 9001"],
        "zones": ["Rabat", "Casablanca"],
        "taille": {},
        "types_partenariat": ["integration industrielle"],
        "description": "Integration de systemes MES et ERP sur sites industriels.",
        "keywords": ["mes", "erp", "integration"],
    }


class UniverseAlignment(unittest.TestCase):
    """The aligned universe must be deterministic and fully explained."""

    def test_shared_ids_are_not_duplicated(self) -> None:
        staged = _staged_dataset()
        # Live pool = 2 staged candidates (shared) + 1 live-only owner.
        live = [dict(staged.profiles[0]), dict(staged.profiles[1]), _live_only_profile()]
        aligned, report = alignment_module.build_aligned_dataset(staged, live)

        self.assertEqual(report["staged_nodes"], 90)
        self.assertEqual(report["shared_nodes"], 2)
        self.assertEqual(report["live_only_nodes"], 1)
        self.assertEqual(report["total_nodes"], 91)
        # Staged nodes keep their exact order (edge indices stay valid).
        self.assertEqual(aligned.profile_ids[:90], staged.profile_ids)
        self.assertEqual(aligned.profile_ids[90], "account:owner-1")
        # Canonical pairs are untouched by alignment.
        self.assertEqual(len(aligned.pairs), len(staged.pairs))

    def test_staged_only_nodes_are_reported_not_dropped(self) -> None:
        staged = _staged_dataset()
        aligned, report = alignment_module.build_aligned_dataset(staged, [])
        self.assertEqual(report["staged_only_nodes"], 90)
        self.assertEqual(report["live_pool_available"], False)
        self.assertEqual(len(aligned.profiles), 90)

    def test_fingerprint_is_order_sensitive(self) -> None:
        ids = ["a", "b", "c"]
        self.assertNotEqual(
            alignment_module.node_ids_fingerprint(ids),
            alignment_module.node_ids_fingerprint(list(reversed(ids))),
        )


class ArtifactCompatibility(unittest.TestCase):
    """Stale or inconsistent artifacts must be refused, never silently used."""

    def test_ranker_refuses_tampered_node_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = dataclasses.replace(
                _load(C4_DIR / "config.py", "c4_gnn_config").C4Config(),
                artifacts_dir=Path(temp_dir),
            )
            train_module.run_training(
                cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=2,
                include_live_pool=False,
            )
            # Tamper with the persisted universe: swap two node ids.
            import json

            node_ids_path = Path(temp_dir) / "node_ids.json"
            node_ids = json.loads(node_ids_path.read_text(encoding="utf-8"))
            node_ids[0], node_ids[1] = node_ids[1], node_ids[0]
            node_ids_path.write_text(json.dumps(node_ids), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "stale|align"):
                infer_module.C4Ranker(
                    artifacts_dir=temp_dir,
                    text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                )

    def test_live_only_node_is_scoreable_after_aligned_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg = dataclasses.replace(
                _load(C4_DIR / "config.py", "c4_gnn_config").C4Config(),
                artifacts_dir=Path(temp_dir),
            )
            summary = train_module.run_training(
                cfg,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
                text_dimension=TEXT_DIM,
                epochs_override=2,
                live_profiles=[_live_only_profile()],
            )
            self.assertEqual(summary["nodes"], 91)
            self.assertEqual(summary["data_snapshot"]["live_only_nodes"], 1)

            ranker = infer_module.C4Ranker(
                artifacts_dir=temp_dir,
                text_embedder=train_module.HashTextEmbedder(TEXT_DIM),
            )
            staged_id = _staged_dataset().profile_ids[0]
            result = ranker.score_candidates(
                {"offre_id": "o-1", "entites": {"secteur": [{"valeur": "informatique"}]}},
                [staged_id, "account:owner-1", "ghost-id"],
            )
            scored_ids = {entry["profil_id"] for entry in result["scored"]}
            self.assertEqual(scored_ids, {staged_id, "account:owner-1"})
            self.assertEqual(result["unscored_ids"], ["ghost-id"])
            # Ranks are dense within the provided candidate set.
            self.assertEqual(
                sorted(entry["rang_c4"] for entry in result["scored"]), [1, 2]
            )


class ThreeWayFusionMath(unittest.TestCase):
    """The documented 3-way RRF math must hold exactly."""

    C1 = [{"profil_id": "id_1", "org": "A", "rang_c1": 1, "score_c1_cosinus": 0.9},
          {"profil_id": "id_2", "org": "B", "rang_c1": 2, "score_c1_cosinus": 0.8}]
    C2 = [{"profil_id": "id_1", "org": "A", "rang_c2": 2, "score_c2_bm25": 5.0},
          {"profil_id": "id_2", "org": "B", "rang_c2": 1, "score_c2_bm25": 6.0}]
    C3 = [{"profil_id": "id_1", "org": "A", "passed_c3": True, "raison_c3": "ok"},
          {"profil_id": "id_2", "org": "B", "passed_c3": True, "raison_c3": "ok"}]

    def test_without_c4_behavior_is_unchanged(self) -> None:
        fused = MatchingRRFFusion().fuse(self.C1, self.C2, self.C3, top_n=10)
        for candidate in fused:
            self.assertEqual(
                candidate.rrf_score,
                round(1 / (60 + candidate.rang_c1) + 1 / (60 + candidate.rang_c2), 6),
            )
            self.assertEqual(candidate.rang_c4, 0)
            self.assertEqual(candidate.contributions["c4"], 0.0)

    def test_c4_rank_adds_the_third_rrf_term(self) -> None:
        c4_scores = {"id_2": {"rang_c4": 1, "c4_score": 0.83}}
        fused = MatchingRRFFusion().fuse(
            self.C1, self.C2, self.C3, top_n=10, c4_scores=c4_scores
        )
        by_id = {candidate.profil_id: candidate for candidate in fused}
        # id_2: 1/62 + 1/61 + 1/61 ; id_1: 1/61 + 1/62 (no C4 term).
        self.assertEqual(
            by_id["id_2"].rrf_score, round(1 / 62 + 1 / 61 + 1 / 61, 6)
        )
        self.assertEqual(by_id["id_1"].rrf_score, round(1 / 61 + 1 / 62, 6))
        self.assertEqual(by_id["id_2"].rang_c4, 1)
        self.assertEqual(by_id["id_2"].score_c4, 0.83)
        # The C4 boost flips the tie: id_2 now leads.
        self.assertEqual(fused[0].profil_id, "id_2")
        # Contributions are auditable and sum to the final score.
        self.assertAlmostEqual(
            sum(by_id["id_2"].contributions.values()), by_id["id_2"].rrf_score, places=5
        )


class _FakeC4Scorer:
    """C4 scorer stub capturing the integration payload."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.last_payload: dict[str, Any] | None = None
        self.last_candidates: list[str] | None = None

    def score_candidates(self, payload: dict[str, Any], candidate_ids: list[str]) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("boom")
        self.last_payload = payload
        self.last_candidates = candidate_ids
        scored = [
            {"profil_id": profil_id, "c4_score": 0.9 - 0.1 * index,
             "rang_c4": index + 1, "graph_support": 1, "priority_matches": ["erp"]}
            for index, profil_id in enumerate(candidate_ids)
        ]
        return {"scored": scored, "unscored_ids": [], "priority_phrases": ["interfacage ERP"]}

    def describe_artifacts(self) -> dict[str, Any]:
        return {"nodes": 91, "node_ids_sha256": "abc123def456"}


class _StubIndexer:
    def load_profiles(self) -> list[dict[str, Any]]:
        return [
            {"profil_id": "id_1", "org": "A", "statut": "actif"},
            {"profil_id": "id_2", "org": "B", "statut": "actif"},
        ]


class _StubC1:
    def search(self, entites: dict, top_k: int, **kwargs: Any) -> list[dict]:
        return [{"profil_id": "id_1", "org": "A", "rang_c1": 1, "score_c1_cosinus": 0.9},
                {"profil_id": "id_2", "org": "B", "rang_c1": 2, "score_c1_cosinus": 0.8}]


class _StubC2:
    def search(self, entites: dict, top_k: int, **kwargs: Any) -> list[dict]:
        return [{"profil_id": "id_2", "org": "B", "rang_c2": 1, "score_c2_bm25": 6.0}]


class _StubC3:
    """id_1 passes, id_2 is eliminated: C4 must only see id_1."""

    def filter_profiles(self, profiles: list[dict], entites: dict) -> list[dict]:
        return [
            {"profil_id": "id_1", "org": "A", "passed_c3": True, "raison_c3": "ok"},
            {"profil_id": "id_2", "org": "B", "passed_c3": False, "raison_c3": "zone"},
        ]


class OrchestrationIntegration(unittest.TestCase):
    """The live orchestration uses C4 on C3 survivors with full observability."""

    def _service(self, scorer: Any) -> MatchingService:
        return MatchingService(
            indexer=_StubIndexer(),
            c1_search=_StubC1(),
            c2_search=_StubC2(),
            c3_rules=_StubC3(),
            rrf_fusion=MatchingRRFFusion(),
            c4_scorer=scorer,
            c4_mode="auto",
        )

    def test_c4_scores_only_c3_survivors_and_enriches_response(self) -> None:
        scorer = _FakeC4Scorer()
        response = self._service(scorer).match(
            {
                "offre_id": "offre-int",
                "entites": {"secteur": [{"valeur": "informatique", "score": 0.9}]},
                "partner_expectations": ["interfacage ERP/MES"],
            }
        )

        # C4 saw only the C3 survivor, with priorities forwarded (soft signals).
        self.assertEqual(scorer.last_candidates, ["id_1"])
        self.assertEqual(scorer.last_payload["partner_expectations"], ["interfacage ERP/MES"])

        c4_meta = response["metadata"]["c4"]
        self.assertTrue(c4_meta["used"])
        self.assertEqual(c4_meta["candidates_after_c3"], 1)
        self.assertEqual(c4_meta["candidates_scored"], 1)
        self.assertEqual(c4_meta["fusion"]["strategy"], "rrf_3way")
        self.assertEqual(c4_meta["artifacts"]["nodes"], 91)

        top = response["top_N"][0]
        self.assertEqual(top["profil_id"], "id_1")
        self.assertEqual(top["rang_c4"], 1)
        # final score = c1 + c2 + c4 contributions, all exposed.
        self.assertEqual(top["rrf_score"], round(1 / 61 + 1 / 61, 6))
        self.assertEqual(top["contributions"]["c2"], 0.0)
        self.assertEqual(top["c4_explanation"]["priority_matches"], ["erp"])
        self.assertTrue(top["passed_c3"])

    def test_request_time_c4_failure_falls_back_to_two_way(self) -> None:
        response = self._service(_FakeC4Scorer(fail=True)).match(
            {"offre_id": "offre-fb", "entites": {"secteur": [{"valeur": "informatique"}]}}
        )
        c4_meta = response["metadata"]["c4"]
        self.assertFalse(c4_meta["used"])
        self.assertIn("C4 scoring failed", c4_meta["fallback_reason"])
        # The classic ranking still comes back (2-way RRF).
        self.assertEqual(len(response["top_N"]), 1)
        self.assertEqual(response["top_N"][0]["rang_c4"], 0)

    def test_missing_artifacts_fall_back_with_reason(self) -> None:
        service = MatchingService(
            indexer=_StubIndexer(),
            c1_search=_StubC1(),
            c2_search=_StubC2(),
            c3_rules=_StubC3(),
            rrf_fusion=MatchingRRFFusion(),
            c4_mode="auto",
        )
        # Simulate a cached load failure (as _get_c4_scorer would set it).
        service._c4_load_error = "FileNotFoundError: C4 artifacts not found"
        response = service.match(
            {"offre_id": "offre-miss", "entites": {"secteur": [{"valeur": "it"}]}}
        )
        c4_meta = response["metadata"]["c4"]
        self.assertFalse(c4_meta["used"])
        self.assertIn("artifacts not found", c4_meta["fallback_reason"])
        self.assertEqual(len(response["top_N"]), 1)

    def test_mode_off_keeps_historical_behavior(self) -> None:
        service = MatchingService(
            indexer=_StubIndexer(),
            c1_search=_StubC1(),
            c2_search=_StubC2(),
            c3_rules=_StubC3(),
            rrf_fusion=MatchingRRFFusion(),
            c4_scorer=_FakeC4Scorer(),
            c4_mode="off",
        )
        response = service.match(
            {"offre_id": "offre-off", "entites": {"secteur": [{"valeur": "it"}]}}
        )
        self.assertEqual(response["metadata"]["c4"], {"used": False, "mode": "off"})
        # id_1 only ranks in C1 (rank 1); C2 missed it and C4 is off.
        self.assertEqual(response["top_N"][0]["rrf_score"], round(1 / 61, 6))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
