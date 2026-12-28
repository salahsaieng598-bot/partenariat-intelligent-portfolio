"""Unit tests for the Matching FastAPI entrypoint."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover - depends on local environment
    TestClient = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TestClient is not None:
    MODULE_PATH = PROJECT_ROOT / "services" / "matching-service" / "main.py"
    MODULE_SPEC = importlib.util.spec_from_file_location("matching_main_module", MODULE_PATH)
    if MODULE_SPEC is None or MODULE_SPEC.loader is None:
        raise ImportError(f"Unable to load Matching main module from {MODULE_PATH}")
    matching_main_module = importlib.util.module_from_spec(MODULE_SPEC)
    sys.modules[MODULE_SPEC.name] = matching_main_module
    MODULE_SPEC.loader.exec_module(matching_main_module)

    create_app = matching_main_module.create_app
else:  # pragma: no cover - depends on local environment
    create_app = None


class FakeCollection:
    """Tiny Chroma-like collection stub for the health endpoint."""

    def count(self) -> int:
        """Return a deterministic indexed profile count."""
        return 55


class FakeIndexer:
    """Indexer stub exposing only the behaviors needed by the API tests."""

    def _get_collection(self) -> FakeCollection:
        """Return the fake collection used by `/health`."""
        return FakeCollection()


class FakeMatchingService:
    """Service stub used to test the FastAPI layer in isolation."""

    def __init__(self) -> None:
        """Store lightweight API-facing state."""
        self.indexer = FakeIndexer()
        self.model_version = "intfloat/multilingual-e5-base"
        self.last_match_payload: dict[str, object] | None = None
        self.last_index_payload: str | None = None

    def match(self, payload: dict[str, object]) -> dict[str, object]:
        """Record the payload and return a small fake matching response."""
        self.last_match_payload = payload
        return {
            "offre_id": payload["offre_id"],
            "top_N": [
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
                }
            ],
            "nb_candidats_c1": 1,
            "nb_candidats_c2": 1,
            "nb_apres_filtres_c3": 1,
            "nb_final": 1,
            "metadata": {
                "model_version": self.model_version,
                "processing_time_ms": 12,
                "timestamp": "2026-04-25T00:00:00Z",
            },
        }

    def index_profiles(self, profiles_path: str | None = None) -> dict[str, object]:
        """Record the index request and return a fake indexing summary."""
        self.last_index_payload = profiles_path
        return {
            "profiles_indexed": 55,
            "profiles_path": profiles_path or "default",
        }


@unittest.skipIf(TestClient is None, "fastapi is not installed in the local test environment")
class TestMatchingMain(unittest.TestCase):
    """Validate the HTTP contract of the Matching FastAPI app."""

    def build_client(self) -> tuple[TestClient, FakeMatchingService]:
        """Create one test client with an injected fake service."""
        fake_service = FakeMatchingService()
        app = create_app(matching_service=fake_service)
        return TestClient(app), fake_service

    def test_post_matching_returns_pipeline_response(self) -> None:
        """`POST /api/matching` should delegate to the orchestration service."""
        client, service = self.build_client()

        response = client.post(
            "/api/matching",
            json={
                "offre_id": "offre-123",
                "entites": {
                    "secteur": [{"valeur": "informatique et IT", "score": 0.95}],
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["offre_id"], "offre-123")
        self.assertEqual(service.last_match_payload["offre_id"], "offre-123")

    def test_post_matching_forwards_partner_expectations(self) -> None:
        """Offer priorities must survive the HTTP boundary and reach the service.

        Without the `partner_expectations` field on the request model, Pydantic
        would silently drop them before `match()` could use them as soft signals.
        """
        client, service = self.build_client()

        response = client.post(
            "/api/matching",
            json={
                "offre_id": "offre-prio",
                "entites": {"secteur": [{"valeur": "solutions logicielles", "score": 0.95}]},
                "partner_expectations": ["interfacage ERP/MES", "automobile"],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            service.last_match_payload["partner_expectations"],
            ["interfacage ERP/MES", "automobile"],
        )

    def test_post_matching_forwards_requester_enterprise_id(self) -> None:
        """The stable offer-owner identity must survive the HTTP boundary."""
        client, service = self.build_client()

        response = client.post(
            "/api/matching",
            json={
                "offre_id": "offre-owner",
                "requester_enterprise_id": "account:nexaflow",
                "entites": {"partenaire": [{"valeur": "revendeur", "score": 0.95}]},
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            service.last_match_payload["requester_enterprise_id"],
            "account:nexaflow",
        )

    def test_post_matching_rejects_invalid_body(self) -> None:
        """FastAPI validation should reject malformed request bodies."""
        client, _ = self.build_client()

        response = client.post("/api/matching", json={"entites": {}})

        self.assertEqual(response.status_code, 422)

    def test_post_index_returns_indexing_summary(self) -> None:
        """`POST /api/matching/index` should delegate to the indexer helper."""
        client, service = self.build_client()

        response = client.post(
            "/api/matching/index",
            json={"profiles_path": "data/matching/profiles_fixtures.json"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["profiles_indexed"], 55)
        self.assertEqual(service.last_index_payload, "data/matching/profiles_fixtures.json")

    def test_post_c4_infer_delegates_to_injected_ranker(self) -> None:
        """`POST /api/matching/c4/infer` should use the isolated C4 ranker."""

        class FakeC4Ranker:
            def __init__(self) -> None:
                self.last_payload: dict[str, object] | None = None
                self.last_top_n: int | None = None

            def rank_offer(self, payload: dict[str, object], top_n: int = 10) -> dict[str, object]:
                self.last_payload = payload
                self.last_top_n = top_n
                return {
                    "offre_id": payload["offre_id"],
                    "layer": "C4",
                    "top_N": [{"profil_id": "id_1", "org": "Atlas", "c4_score": 0.9, "rank": 1}],
                }

        fake_ranker = FakeC4Ranker()
        app = create_app(
            matching_service=FakeMatchingService(),
            c4_ranker_factory=lambda: fake_ranker,
        )
        client = TestClient(app)

        response = client.post(
            "/api/matching/c4/infer",
            json={
                "offre_id": "offre-c4",
                "entites": {"secteur": [{"valeur": "informatique et IT", "score": 0.9}]},
                "partner_expectations": ["interfacage ERP/MES"],
                "top_n": 5,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["layer"], "C4")
        self.assertEqual(fake_ranker.last_top_n, 5)
        # Priorities reach the ranker as part of the offer payload (soft signal).
        self.assertEqual(
            fake_ranker.last_payload["partner_expectations"], ["interfacage ERP/MES"]
        )

    def test_post_c4_infer_returns_503_when_artifacts_missing(self) -> None:
        """A missing C4 model must degrade to 503, never break the live stack."""

        def broken_factory() -> object:
            raise FileNotFoundError("C4 artifacts not found")

        app = create_app(
            matching_service=FakeMatchingService(), c4_ranker_factory=broken_factory
        )
        client = TestClient(app)

        response = client.post(
            "/api/matching/c4/infer",
            json={"offre_id": "offre-x", "entites": {}},
        )

        self.assertEqual(response.status_code, 503)
        # The classic matching endpoint keeps working regardless of C4 state.
        classic = client.post(
            "/api/matching",
            json={"offre_id": "offre-y", "entites": {}},
        )
        self.assertEqual(classic.status_code, 200)

    def test_health_returns_service_status(self) -> None:
        """`GET /health` should expose the model name and indexed profile count."""
        client, _ = self.build_client()

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "profiles_indexed": 55,
                "model": "intfloat/multilingual-e5-base",
            },
        )


if __name__ == "__main__":
    unittest.main()
