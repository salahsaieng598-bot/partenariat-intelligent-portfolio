"""Unit tests for the Matching Step 7 orchestration service."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT / "services" / "matching-service" / "pipeline" / "matching_service.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location("matching_service_module", MODULE_PATH)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Matching service module from {MODULE_PATH}")
matching_service_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = matching_service_module
MODULE_SPEC.loader.exec_module(matching_service_module)

MatchingService = matching_service_module.MatchingService


class FakeIndexer:
    """Indexer stub returning a fixed profile fixture set for orchestration tests."""

    def __init__(self) -> None:
        """Store a deterministic profile list for the service to query."""
        self.profiles = [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "statut": "actif",
                "zones": ["Tanger"],
                "taille": {"effectif": 100, "ca_mad": 20_000_000, "categorie": "PME"},
                "types_partenariat": ["sous-traitant"],
            },
            {
                "profil_id": "id_2",
                "org": "Nexa Digital Exemple",
                "statut": "actif",
                "zones": ["Rabat"],
                "taille": {"effectif": 40, "ca_mad": 10_000_000, "categorie": "PME"},
                "types_partenariat": ["partenaire technologique"],
            },
            {
                "profil_id": "id_3",
                "org": "Canal Marché Exemple",
                "statut": "actif",
                "zones": ["Casablanca"],
                "taille": {"effectif": 75, "ca_mad": 30_000_000, "categorie": "PME"},
                "types_partenariat": ["distributeur"],
            },
        ]

    def load_profiles(self) -> list[dict[str, object]]:
        """Return the fixed profile fixtures."""
        return self.profiles

    def index_profiles_from_path(self, profiles_path: str | Path | None = None) -> dict[str, object]:
        """Return a small fake indexing summary."""
        return {
            "profiles_indexed": len(self.profiles),
            "profiles_path": str(profiles_path or "default"),
        }


class FakeC1Search:
    """C1 stub returning deterministic semantic candidates."""

    def __init__(self) -> None:
        """Keep the last call arguments for assertions."""
        self.last_entites: dict[str, list[dict[str, object]]] | None = None
        self.last_top_k: int | None = None

    def search(self, entites: dict[str, list[dict[str, object]]], top_k: int) -> list[dict[str, object]]:
        """Return a small fixed semantic candidate list."""
        self.last_entites = entites
        self.last_top_k = top_k
        return [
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
                "score_c1_cosinus": 0.85,
            },
        ]


class FakeC2Search:
    """C2 stub returning deterministic lexical candidates."""

    def __init__(self) -> None:
        """Keep the last call arguments for assertions."""
        self.last_entites: dict[str, list[dict[str, object]]] | None = None
        self.last_top_k: int | None = None

    def search(self, entites: dict[str, list[dict[str, object]]], top_k: int) -> list[dict[str, object]]:
        """Return a small fixed lexical candidate list."""
        self.last_entites = entites
        self.last_top_k = top_k
        return [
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


class FakeC3Rules:
    """C3 stub returning deterministic business-filter decisions."""

    def __init__(self) -> None:
        """Capture the evaluated profiles for assertions."""
        self.last_profiles: list[dict[str, object]] | None = None
        self.last_entites: dict[str, list[dict[str, object]]] | None = None

    def filter_profiles(
        self,
        profiles: list[dict[str, object]],
        entites_offre: dict[str, list[dict[str, object]]],
    ) -> list[dict[str, object]]:
        """Return decisions where one candidate is eliminated by C3."""
        self.last_profiles = profiles
        self.last_entites = entites_offre
        return [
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


class FakeRRFFusion:
    """RRF stub returning a deterministic fused ranking."""

    def __init__(self) -> None:
        """Capture the inputs received from the orchestration layer."""
        self.last_payload: dict[str, object] | None = None

    def fuse(
        self,
        c1_candidates: list[dict[str, object]],
        c2_candidates: list[dict[str, object]],
        c3_decisions: list[dict[str, object]],
        top_n: int,
    ) -> list[dict[str, object]]:
        """Return a fixed fused result while recording the orchestration inputs."""
        self.last_payload = {
            "c1_candidates": c1_candidates,
            "c2_candidates": c2_candidates,
            "c3_decisions": c3_decisions,
            "top_n": top_n,
        }
        return [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rrf_score": 0.016393,
                "rang_c1": 1,
                "rang_c2": 0,
                "passed_c3": True,
                "score_c1_cosinus": 0.92,
                "score_c2_bm25": 0.0,
                "raison_c3": "ok",
            },
            {
                "profil_id": "id_3",
                "org": "Canal Marché Exemple",
                "rrf_score": 0.016129,
                "rang_c1": 0,
                "rang_c2": 2,
                "passed_c3": True,
                "score_c1_cosinus": 0.0,
                "score_c2_bm25": 7.1,
                "raison_c3": "ok",
            },
        ]


class FakeC1SearchWithMissingProfile(FakeC1Search):
    """C1 stub that references one profile not present in the fixtures."""

    def search(self, entites: dict[str, list[dict[str, object]]], top_k: int) -> list[dict[str, object]]:
        """Return one known profile and one missing profile identifier."""
        self.last_entites = entites
        self.last_top_k = top_k
        return [
            {
                "profil_id": "id_1",
                "org": "Atlas Flux Exemple",
                "rang_c1": 1,
                "score_c1_cosinus": 0.92,
            },
            {
                "profil_id": "id_missing",
                "org": "Ghost Profile Exemple",
                "rang_c1": 2,
                "score_c1_cosinus": 0.80,
            },
        ]


class TestMatchingService(unittest.TestCase):
    """Validate the high-level Matching orchestration flow."""

    def build_service(self) -> MatchingService:
        """Create one service instance with fully stubbed dependencies.

        C4 is pinned off here: these tests validate the historical C1/C2/C3
        orchestration; the C4 integration has its own dedicated test module.
        """
        return MatchingService(
            indexer=FakeIndexer(),
            c1_search=FakeC1Search(),
            c2_search=FakeC2Search(),
            c3_rules=FakeC3Rules(),
            rrf_fusion=FakeRRFFusion(),
            c4_mode="off",
        )

    def test_match_runs_the_pipeline_and_returns_contract_fields(self) -> None:
        """The service should orchestrate all layers into the expected response shape."""
        service = self.build_service()
        ner_output = {
            "offre_id": "offre-123",
            "entites": {
                "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
                "zone": [{"valeur": "Rabat", "score": 0.91}],
            },
        }

        response = service.match(ner_output, top_n=5)

        self.assertEqual(response["offre_id"], "offre-123")
        self.assertEqual(response["nb_candidats_c1"], 2)
        self.assertEqual(response["nb_candidats_c2"], 2)
        self.assertEqual(response["nb_apres_filtres_c3"], 2)
        self.assertEqual(response["nb_final"], 2)
        self.assertEqual(len(response["top_N"]), 2)
        self.assertEqual(response["top_N"][0]["profil_id"], "id_1")
        self.assertEqual(response["metadata"]["model_version"], "intfloat/multilingual-e5-base")
        self.assertIn("timestamp", response["metadata"])
        self.assertIsInstance(response["metadata"]["processing_time_ms"], int)

    def test_match_evaluates_the_union_of_c1_and_c2_candidate_profiles(self) -> None:
        """C3 should receive the deduplicated union of retrieval candidates."""
        service = self.build_service()
        ner_output = {
            "offre_id": "offre-456",
            "entites": {"secteur": [{"valeur": "logistique industrielle", "score": 0.95}]},
        }

        service.match(ner_output)

        c3_profiles = service.c3_rules.last_profiles
        self.assertIsNotNone(c3_profiles)
        self.assertEqual(
            [profile["profil_id"] for profile in c3_profiles],
            ["id_1", "id_2", "id_3"],
        )
        self.assertEqual(service.rrf_fusion.last_payload["top_n"], 10)

    def test_match_excludes_offer_owner_before_rrf(self) -> None:
        """An offer issuer must never be returned as its own partner candidate."""
        service = self.build_service()
        service.rrf_fusion = service._load_local_symbol(
            "rrf_fusion.py", "MatchingRRFFusion"
        )()
        payload = {
            "offre_id": "offre-self-match",
            "requester_enterprise_id": "id_1",
            "entites": {
                "partenaire": [{"valeur": "distributeur", "score": 0.95}],
            },
        }

        response = service.match(payload)

        self.assertNotIn("id_1", [item["profil_id"] for item in response["top_N"]])
        self.assertEqual(response["nb_apres_filtres_c3"], 1)
        self.assertEqual(response["nb_final"], 1)
        self.assertEqual(response["top_N"][0]["profil_id"], "id_3")
        self.assertEqual(
            response["metadata"]["requester_exclusion"],
            {
                "applied": True,
                "requester_enterprise_id": "id_1",
                "excluded": True,
            },
        )

    def test_match_without_requester_id_keeps_legacy_behavior(self) -> None:
        """Legacy callers without owner context keep their historical ranking."""
        service = self.build_service()

        response = service.match(
            {"offre_id": "offre-legacy", "entites": {"secteur": []}}
        )

        self.assertEqual(response["nb_final"], 2)
        self.assertEqual(
            response["metadata"]["requester_exclusion"],
            {
                "applied": False,
                "requester_enterprise_id": None,
                "excluded": False,
            },
        )

    def test_match_rejects_missing_offer_id(self) -> None:
        """The service should fail fast when the input contract is incomplete."""
        service = self.build_service()

        with self.assertRaisesRegex(ValueError, "offre_id"):
            service.match({"entites": {}})

    def test_match_rejects_missing_entities_object(self) -> None:
        """The service should fail fast when `entites` is not a JSON object."""
        service = self.build_service()

        with self.assertRaisesRegex(ValueError, "entites"):
            service.match({"offre_id": "offre-789"})

    def test_index_profiles_delegates_to_the_indexer(self) -> None:
        """The orchestration layer should expose indexing for the API layer later on."""
        service = self.build_service()

        summary = service.index_profiles()

        self.assertEqual(summary["profiles_indexed"], 3)

    def test_match_passes_the_requested_top_n_to_rrf(self) -> None:
        """The orchestration layer should propagate the final top-N override to fusion."""
        service = self.build_service()
        ner_output = {
            "offre_id": "offre-topn",
            "entites": {"secteur": [{"valeur": "commerce et distribution", "score": 0.95}]},
        }

        service.match(ner_output, top_n=3)

        self.assertEqual(service.rrf_fusion.last_payload["top_n"], 3)

    def test_match_skips_candidates_missing_from_profile_fixtures(self) -> None:
        """Retrieval candidates absent from fixtures should not break the service flow."""
        service = MatchingService(
            indexer=FakeIndexer(),
            c1_search=FakeC1SearchWithMissingProfile(),
            c2_search=FakeC2Search(),
            c3_rules=FakeC3Rules(),
            rrf_fusion=FakeRRFFusion(),
            c4_mode="off",
        )
        ner_output = {
            "offre_id": "offre-missing-profile",
            "entites": {"secteur": [{"valeur": "logistique industrielle", "score": 0.95}]},
        }

        response = service.match(ner_output)

        c3_profiles = service.c3_rules.last_profiles
        self.assertIsNotNone(c3_profiles)
        self.assertEqual(
            [profile["profil_id"] for profile in c3_profiles],
            ["id_1", "id_2", "id_3"],
        )
        self.assertEqual(response["offre_id"], "offre-missing-profile")


if __name__ == "__main__":
    unittest.main()
