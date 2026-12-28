"""Tests for the product layer: rich registration, profile, directory, matching history."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load(module_name: str, source_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load("pl_state_manager", PIPELINE_DIR / "state_manager.py")
auth_store_module = _load("pl_auth_store", PIPELINE_DIR / "auth_store.py")
main_module = _load("pl_main", PROJECT_ROOT / "services" / "dialogue-service" / "main.py")

SQLiteStateManager = state_manager_module.SQLiteStateManager
SQLiteAuthStore = auth_store_module.SQLiteAuthStore
create_app = main_module.create_app

FULL_SIGNUP = {
    "email": "owner@example.com",
    "password": "password123",
    "company_name": "Atlas Logistique SARL",
    "legal_form": "SARL",
    "country": "Maroc",
    "city_region": "Casablanca",
    "primary_sector": "logistique industrielle",
    "representative_name": "Utilisateur Demo",
    "short_activity_description": "Operateur logistique B2B au Maroc.",
}


class ProductLayerApi(unittest.TestCase):
    """End-to-end product-layer API behavior over real SQLite stores."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "product.sqlite3"
        self.manager = SQLiteStateManager(db_path=db_path)
        self.auth = SQLiteAuthStore(
            db_path=db_path, token_secret="test-secret", token_ttl_seconds=3600
        )
        self.service = type(
            "FakeDialogueService",
            (),
            {
                "state_manager": self.manager,
                "nli_validator": type("V", (), {"model_name": "fake"})(),
            },
        )()
        self.advisory = type(
            "FakeAdvisory",
            (),
            {"process_turn": staticmethod(lambda **_: {}), "warm_index": staticmethod(lambda: 0)},
        )()
        self.client = TestClient(create_app(self.service, self.advisory, self.auth))

    def tearDown(self) -> None:
        self.manager.close()
        self.auth.close()
        self._tmp.cleanup()

    def _register(self, **overrides: Any) -> dict[str, Any]:
        body = {**FULL_SIGNUP, **overrides}
        response = self.client.post("/api/auth/register", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_registration_requires_company_info(self) -> None:
        response = self.client.post(
            "/api/auth/register",
            json={"email": "x@e.com", "password": "password123", "company_name": "X"},
        )
        # Missing the required company identity fields -> validation error.
        self.assertEqual(response.status_code, 422)

    def test_registration_creates_usable_enterprise_profile(self) -> None:
        registered = self._register()
        token = registered["access_token"]
        profile = self.client.get("/api/enterprises/me", headers=self._auth(token)).json()
        self.assertEqual(profile["display_name"], "Atlas Logistique SARL")
        self.assertEqual(profile["sector"], "logistique industrielle")
        self.assertEqual(profile["country"], "Maroc")
        self.assertEqual(profile["region"], "Casablanca")
        self.assertEqual(profile["legal_form"], "SARL")
        self.assertTrue(profile["is_owner"])
        self.assertIn("completeness", profile)
        self.assertGreater(profile["completeness"]["score"], 0)

    def test_profile_completion_increases_completeness(self) -> None:
        registered = self._register()
        token = registered["access_token"]
        before = self.client.get("/api/enterprises/me", headers=self._auth(token)).json()
        patch = self.client.patch(
            "/api/enterprises/me",
            json={
                "website": "https://atlas.ma",
                "phone": "+212500000000",
                "employee_count": 140,
                "annual_revenue_text": "12 000 000 MAD",
                "registration_number": "ICE0001",
                "certifications": ["ISO 9001"],
                "zones": ["Casablanca", "Rabat"],
                "partnership_types": ["distributeur"],
            },
            headers=self._auth(token),
        )
        self.assertEqual(patch.status_code, 200, patch.text)
        after = patch.json()
        self.assertEqual(after["website"], "https://atlas.ma")
        self.assertEqual(after["size_category"], "PME")  # auto from headcount
        self.assertEqual(after["annual_revenue_text"], "12 000 000 MAD")
        self.assertEqual(after["annual_revenue_amount"], 12_000_000.0)
        self.assertNotIn("Chiffre d'affaires", after["completeness"]["missing"])
        self.assertEqual(after["certifications"], ["ISO 9001"])
        self.assertIn("iso 9001", after["derived_keywords"])
        self.assertGreater(
            after["completeness"]["score"], before["completeness"]["score"]
        )

    def test_profile_update_removes_contaminated_certification_keyword(self) -> None:
        registered = self._register()
        token = registered["access_token"]
        response = self.client.patch(
            "/api/enterprises/me",
            json={
                "certifications": [
                    "Aucune Confidentialite : oui, informations sensibles partagees"
                ]
            },
            headers=self._auth(token),
        )
        self.assertEqual(response.status_code, 200, response.text)
        profile = response.json()
        self.assertFalse(
            any("confidential" in item.casefold() for item in profile["derived_keywords"])
        )

    def test_directory_search_and_filter(self) -> None:
        owner = self._register()
        self._register(email="agro@example.com", company_name="Beta Agro", primary_sector="agroalimentaire")
        headers = self._auth(owner["access_token"])

        by_name = self.client.get("/api/directory/enterprises?q=atlas", headers=headers).json()
        self.assertEqual(by_name["total"], 1)
        self.assertEqual(by_name["items"][0]["display_name"], "Atlas Logistique SARL")

        by_sector = self.client.get(
            "/api/directory/enterprises?sector=agro", headers=headers
        ).json()
        self.assertEqual([i["display_name"] for i in by_sector["items"]], ["Beta Agro"])

        all_companies = self.client.get("/api/directory/enterprises", headers=headers).json()
        self.assertGreaterEqual(all_companies["total"], 2)
        self.assertIn("limit", all_companies)

    def test_view_other_company_profile(self) -> None:
        owner = self._register()
        other = self._register(email="other@example.com", company_name="Other Co")
        # Owner views the other company's profile.
        profile = self.client.get(
            f"/api/enterprises/{other['user']['enterprise_id']}",
            headers=self._auth(owner["access_token"]),
        ).json()
        self.assertEqual(profile["display_name"], "Other Co")
        self.assertFalse(profile["is_owner"])

    def test_directory_requires_authentication(self) -> None:
        self.assertEqual(self.client.get("/api/directory/enterprises").status_code, 401)

    def test_matching_run_history_persists_and_reopens(self) -> None:
        owner = self._register()
        user_id = owner["user"]["user_id"]
        enterprise_id = owner["user"]["enterprise_id"]
        offre_id = str(uuid4())
        # Seed a started, owned offer (stands in for a completed dialogue turn).
        session_id = str(uuid4())
        self.manager.create_session(
            session_id=session_id,
            offre_id=offre_id,
            owner_user_id=user_id,
            owner_enterprise_id=enterprise_id,
            owner_company_name="Atlas Logistique SARL",
            owner_email="owner@example.com",
        )
        self.manager.update_session(
            session_id,
            {
                "conversation_turns": 2,
                "state": "offer_review",
                "dialogue_state": {"org_name": {"value": "Atlas Logistique SARL"}},
            },
        )
        # Record two matching runs (history).
        self.manager.record_matching_run(
            offre_id,
            {"top_N": [{"profil_id": "p1", "org": "P1", "rrf_score": 0.03, "rang_c1": 1}], "nb_final": 1},
            session_id=session_id,
            requester_enterprise_id=enterprise_id,
        )
        self.manager.record_matching_run(
            offre_id,
            {"top_N": [{"profil_id": "p2", "org": "P2", "rrf_score": 0.05, "rang_c1": 1, "passed_c3": True}], "nb_final": 1},
            session_id=session_id,
        )
        headers = self._auth(owner["access_token"])

        runs = self.client.get(
            f"/api/dialogue/offers/{offre_id}/matching-runs", headers=headers
        )
        self.assertEqual(runs.status_code, 200, runs.text)
        self.assertEqual(len(runs.json()), 2)  # both runs reopenable

        run_id = runs.json()[0]["run_id"]
        detail = self.client.get(f"/api/dialogue/matching-runs/{run_id}", headers=headers).json()
        self.assertIn("candidates", detail)
        self.assertEqual(len(detail["candidates"]), 1)
        self.assertEqual(detail["candidates"][0]["rank"], 1)

    def test_offer_close_lifecycle_and_owner_link(self) -> None:
        owner = self._register()
        applicant = self._register(email="cand@example.com", company_name="Cand Co")
        offre_id = str(uuid4())
        session_id = str(uuid4())
        self.manager.create_session(
            session_id=session_id, offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
            owner_company_name="Atlas Logistique SARL", owner_email="owner@example.com",
        )
        self.manager.update_session(
            session_id, {"conversation_turns": 1, "dialogue_state": {"org_name": {"value": "Atlas"}}}
        )
        self.client.post(
            f"/api/dialogue/offers/{offre_id}/publish", json={}, headers=self._auth(owner["access_token"])
        )

        # The marketplace offer exposes the owner enterprise id (for the fiche link).
        market = self.client.get(
            "/api/dialogue/marketplace/offers", headers=self._auth(applicant["access_token"])
        ).json()
        self.assertEqual(market[0]["requester_enterprise_id"], owner["user"]["enterprise_id"])

        # Closing removes it from the marketplace; intruders cannot close it.
        forbidden = self.client.post(
            f"/api/dialogue/offers/{offre_id}/close", headers=self._auth(applicant["access_token"])
        )
        self.assertEqual(forbidden.status_code, 403)
        closed = self.client.post(
            f"/api/dialogue/offers/{offre_id}/close", headers=self._auth(owner["access_token"])
        ).json()
        self.assertEqual(closed["publication_status"], "closed")
        market_after = self.client.get(
            "/api/dialogue/marketplace/offers", headers=self._auth(applicant["access_token"])
        ).json()
        self.assertEqual(market_after, [])

    def test_matching_run_owner_only(self) -> None:
        owner = self._register()
        intruder = self._register(email="intruder@example.com", company_name="Intruder Co")
        offre_id = str(uuid4())
        session_id = str(uuid4())
        self.manager.create_session(
            session_id=session_id, offre_id=offre_id,
            owner_user_id=owner["user"]["user_id"],
            owner_enterprise_id=owner["user"]["enterprise_id"],
            owner_company_name="Atlas", owner_email="owner@example.com",
        )
        self.manager.update_session(
            session_id, {"conversation_turns": 1, "dialogue_state": {"org_name": {"value": "Atlas"}}}
        )
        forbidden = self.client.get(
            f"/api/dialogue/offers/{offre_id}/matching-runs",
            headers=self._auth(intruder["access_token"]),
        )
        self.assertEqual(forbidden.status_code, 403)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
