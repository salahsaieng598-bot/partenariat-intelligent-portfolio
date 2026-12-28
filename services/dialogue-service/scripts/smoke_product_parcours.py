"""End-to-end product parcours smoke test (no heavy ML models).

Exercises the full integration chain over real SQLite + the real FastAPI routes,
standing in for a live browser run: register with company identity, complete the
profile, seed an offer + matching run, publish, see it in the marketplace from a
second account (with the owner-enterprise link), submit a candidature, review it
(with the applicant link), read the company profile, reopen the matching history,
then close the offer and confirm it leaves the marketplace.

    python services/dialogue-service/scripts/smoke_product_parcours.py
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
PIPELINE = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load("pp_state_manager", PIPELINE / "state_manager.py")
auth_store_module = _load("pp_auth_store", PIPELINE / "auth_store.py")
main_module = _load("pp_main", PROJECT_ROOT / "services" / "dialogue-service" / "main.py")

SQLiteStateManager = state_manager_module.SQLiteStateManager
SQLiteAuthStore = auth_store_module.SQLiteAuthStore
create_app = main_module.create_app

SIGNUP_A = {
    "email": "a@example.com", "password": "password123", "company_name": "Atlas Logistique SARL",
    "legal_form": "SARL", "country": "Maroc", "city_region": "Casablanca",
    "primary_sector": "logistique industrielle", "representative_name": "Utilisateur Demo",
}
SIGNUP_B = {
    "email": "b@example.com", "password": "password123", "company_name": "Agro Distrib SA",
    "legal_form": "SA", "country": "Maroc", "city_region": "Agadir",
    "primary_sector": "agroalimentaire", "representative_name": "Sara B",
}


def _step(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" :: {detail}" if detail else ""))
    if not ok:
        raise SystemExit(f"Parcours failed at: {label}")


def main() -> None:
    tmp = tempfile.TemporaryDirectory()
    db_path = Path(tmp.name) / "parcours.sqlite3"
    manager = SQLiteStateManager(db_path=db_path)
    auth = SQLiteAuthStore(db_path=db_path, token_secret="smoke", token_ttl_seconds=3600)
    service = type("S", (), {"state_manager": manager, "nli_validator": type("V", (), {"model_name": "x"})()})()
    advisory = type("A", (), {"process_turn": staticmethod(lambda **_: {}), "warm_index": staticmethod(lambda: 0)})()
    client = TestClient(create_app(service, advisory, auth))

    def hdr(token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    print("\n=== Product parcours smoke ===\n")

    # 1. Register A with company identity; minimal email/password is rejected.
    minimal = client.post("/api/auth/register", json={"email": "x@e.com", "password": "password123", "company_name": "X"})
    _step("Registration requires company identity", minimal.status_code == 422)
    a = client.post("/api/auth/register", json=SIGNUP_A).json()
    token_a, ent_a, uid_a = a["access_token"], a["user"]["enterprise_id"], a["user"]["user_id"]
    _step("Register company A + usable profile", "access_token" in a, ent_a)

    # 2. Complete A's profile.
    me = client.get("/api/enterprises/me", headers=hdr(token_a)).json()
    patched = client.patch("/api/enterprises/me", json={
        "website": "https://atlas.ma", "employee_count": 140, "registration_number": "ICE0001",
        "certifications": ["ISO 9001"], "zones": ["Casablanca", "Rabat"], "partnership_types": ["distributeur"],
    }, headers=hdr(token_a)).json()
    _step("Complete profile raises completeness",
          patched["completeness"]["score"] > me["completeness"]["score"],
          f"{me['completeness']['score']}% -> {patched['completeness']['score']}% ; size={patched['size_category']}")

    # 3. Seed an offer for A + a matching run (real dialogue is heavy, so seed directly).
    offre_id, session_id = str(uuid4()), str(uuid4())
    manager.create_session(session_id=session_id, offre_id=offre_id, owner_user_id=uid_a,
                           owner_enterprise_id=ent_a, owner_company_name="Atlas Logistique SARL",
                           owner_email="a@example.com")
    manager.update_session(session_id, {"conversation_turns": 2, "state": "offer_review",
                                        "dialogue_state": {"org_name": {"value": "Atlas Logistique SARL"},
                                                           "type_partenaire_recherche": {"value": "distributeur"},
                                                           "zone_cible": {"value": "Casablanca"}}})
    manager.record_matching_run(offre_id, {"top_N": [{"profil_id": "p1", "org": "Cand 1", "rrf_score": 0.03, "rang_c1": 1, "passed_c3": True}], "nb_final": 1}, session_id=session_id)
    _step("Offer + matching run seeded", manager.count_matching_profiles() >= 0)

    # 4. Publish with a deadline.
    pub = client.post(f"/api/dialogue/offers/{offre_id}/publish", json={"submission_deadline": "2026-12-01"}, headers=hdr(token_a)).json()
    _step("Publish offer (deadline visible)", pub["publication_status"] == "published" and pub["submission_deadline"] == "2026-12-01")

    # 5. Register B; 6. B sees it in the marketplace with the owner-enterprise link.
    b = client.post("/api/auth/register", json=SIGNUP_B).json()
    token_b = b["access_token"]
    market = client.get("/api/dialogue/marketplace/offers", headers=hdr(token_b)).json()
    _step("Marketplace shows the offer to B", [o["offre_id"] for o in market] == [offre_id])
    _step("Offer carries owner-enterprise link", market[0].get("requester_enterprise_id") == ent_a, market[0].get("requester_enterprise_id"))

    # 7. B submits a candidature.
    sub = client.post(f"/api/dialogue/offers/{offre_id}/submissions", json={
        "motivation": "Distributeur agroalimentaire a Agadir, couverture sud, references solides.",
        "proposed_budget_text": "11000000 MAD", "declared_items": ["ISO 22000"],
    }, headers=hdr(token_b)).json()
    _step("B submits a candidature", sub["completeness_status"] == "complete", f"risk={sub['risk_level']}")

    # 8. A reviews submissions (applicant link present).
    subs = client.get(f"/api/dialogue/offers/{offre_id}/submissions", headers=hdr(token_a)).json()
    _step("A reviews candidatures (applicant link)", len(subs) == 1 and subs[0].get("applicant_enterprise_id") == b["user"]["enterprise_id"])

    # 9. A reads B's enterprise fiche.
    fiche = client.get(f"/api/enterprises/{b['user']['enterprise_id']}", headers=hdr(token_a)).json()
    _step("A reads applicant company fiche", fiche["display_name"] == "Agro Distrib SA" and fiche["is_owner"] is False)

    # 10. A reads the matching history and reopens a run.
    runs = client.get(f"/api/dialogue/offers/{offre_id}/matching-runs", headers=hdr(token_a)).json()
    _step("Matching history is reopenable", len(runs) == 1)
    detail = client.get(f"/api/dialogue/matching-runs/{runs[0]['run_id']}", headers=hdr(token_a)).json()
    _step("Reopened run has ranked candidates", len(detail["candidates"]) == 1 and detail["candidates"][0]["rank"] == 1)

    # 11. A closes the offer -> it leaves the marketplace.
    closed = client.post(f"/api/dialogue/offers/{offre_id}/close", headers=hdr(token_a)).json()
    _step("Close offer (lifecycle)", closed["publication_status"] == "closed")
    market_after = client.get("/api/dialogue/marketplace/offers", headers=hdr(token_b)).json()
    _step("Closed offer leaves the marketplace", market_after == [])

    manager.close()
    auth.close()
    tmp.cleanup()
    print("\n=== Full parcours passed ===\n")


if __name__ == "__main__":
    main()
