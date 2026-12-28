"""Local smoke test for the publish + partner-submission workflow.

This script exercises the real FastAPI endpoints over a real SQLite database
and the real deterministic screening, without loading the heavy NLI / Ollama
dialogue stack. It seeds one offer the way a completed operational dialogue
turn would persist it, then runs the full A -> Z flow and prints each step.

Run from the repository root:
    python services/dialogue-service/scripts/smoke_publish_submission.py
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

PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load(module_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load("smoke_state_manager", PIPELINE_DIR / "state_manager.py")
auth_store_module = _load("smoke_auth_store", PIPELINE_DIR / "auth_store.py")
main_module = _load("smoke_main", PROJECT_ROOT / "services" / "dialogue-service" / "main.py")

SQLiteStateManager = state_manager_module.SQLiteStateManager
SQLiteAuthStore = auth_store_module.SQLiteAuthStore
create_app = main_module.create_app


def _step(label: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f" :: {detail}" if detail else ""))
    if not ok:
        raise SystemExit(f"Smoke test failed at: {label}")


def main() -> None:
    tmp = tempfile.TemporaryDirectory()
    db_path = Path(tmp.name) / "smoke.sqlite3"
    manager = SQLiteStateManager(db_path=db_path)
    auth = SQLiteAuthStore(db_path=db_path, token_secret="smoke-secret", token_ttl_seconds=3600)

    service = type(
        "FakeDialogueService",
        (),
        {"state_manager": manager, "nli_validator": type("V", (), {"model_name": "smoke"})()},
    )()
    advisory = type(
        "FakeAdvisory",
        (),
        {"process_turn": staticmethod(lambda **_: {}), "warm_index": staticmethod(lambda: 0)},
    )()
    client = TestClient(create_app(service, advisory, auth))

    print("\n=== Publish / Submission smoke test ===\n")

    # A. Register company A (offer owner).
    company_a = client.post(
        "/api/auth/register",
        json={"email": "a@example.com", "password": "password123", "company_name": "Company A"},
    ).json()
    token_a = company_a["access_token"]
    _step("Register company A", "access_token" in company_a, company_a["user"]["enterprise_id"])

    # B. Seed a completed offer for company A (stands in for a dialogue turn).
    offre_id = str(uuid4())
    session_id = str(uuid4())
    manager.create_session(
        session_id=session_id,
        offre_id=offre_id,
        owner_user_id=company_a["user"]["user_id"],
        owner_enterprise_id=company_a["user"]["enterprise_id"],
        owner_company_name="Company A",
        owner_email="a@example.com",
    )
    manager.update_session(
        session_id,
        {
            "conversation_turns": 2,
            "state": "offer_review",
            "description_brute": "Recherche d'un distributeur agroalimentaire a Casablanca.",
            "dialogue_state": {
                "org_name": {"value": "Company A SARL"},
                "secteur_activite": {"value": "logistique industrielle"},
                "type_partenaire_recherche": {"value": "distributeur"},
                "zone_cible": {"value": "Casablanca"},
                "budget_partenariat_mad": {"value": "12000000 MAD"},
                "certifications_requises_partenaire": {"value": ["ISO 22000"]},
            },
        },
    )
    offers = client.get("/api/dialogue/offers/full", headers={"Authorization": f"Bearer {token_a}"}).json()
    _step("Offer persisted for company A", len(offers) == 1, offers[0]["title"])

    # C. Publish the offer with a deadline.
    publish = client.post(
        f"/api/dialogue/offers/{offre_id}/publish",
        json={"submission_deadline": "2026-12-31"},
        headers={"Authorization": f"Bearer {token_a}"},
    ).json()
    _step(
        "Publish offer with deadline",
        publish["publication_status"] == "published" and publish["submission_deadline"] == "2026-12-31",
        f"published_at={publish['published_at']}",
    )

    # D. Register company B (applicant).
    company_b = client.post(
        "/api/auth/register",
        json={"email": "b@example.com", "password": "password123", "company_name": "Company B"},
    ).json()
    token_b = company_b["access_token"]
    _step("Register company B", "access_token" in company_b, company_b["user"]["enterprise_id"])

    # E. Company B browses the marketplace.
    marketplace = client.get(
        "/api/dialogue/marketplace/offers", headers={"Authorization": f"Bearer {token_b}"}
    ).json()
    _step(
        "Marketplace shows the published offer to company B",
        [item["offre_id"] for item in marketplace] == [offre_id],
    )

    # F. Company A must NOT see its own offer in the marketplace.
    own_marketplace = client.get(
        "/api/dialogue/marketplace/offers", headers={"Authorization": f"Bearer {token_a}"}
    ).json()
    _step("Marketplace excludes company A's own offer", own_marketplace == [])

    # G. Company B submits a candidature.
    submission = client.post(
        f"/api/dialogue/offers/{offre_id}/submissions",
        json={
            "motivation": "Distributeur agroalimentaire a Casablanca, couverture regionale et references solides.",
            "proposed_budget_text": "11000000 MAD",
            "declared_items": ["ISO 22000"],
        },
        headers={"Authorization": f"Bearer {token_b}"},
    ).json()
    _step(
        "Company B submits a candidature",
        submission["completeness_status"] == "complete"
        and submission["risk_level"] == "low"
        and submission["bass_score"] is None,
        f"completeness={submission['completeness_status']} risk={submission['risk_level']} "
        f"risk_score={submission['risk_score']} bass_score={submission['bass_score']}",
    )

    # H. A weak/suspicious candidature should be flagged.
    weak = client.post(
        f"/api/dialogue/offers/{offre_id}/submissions",
        json={"motivation": "100% garanti argent rapide western union cliquez ici http://scam.example"},
        headers={"Authorization": f"Bearer {token_b}"},
    ).json()
    _step(
        "Weak candidature flagged with elevated risk",
        weak["risk_level"] in {"medium", "high"} and "suspicious_language" in weak["risk_flags"],
        f"risk={weak['risk_level']} flags={weak['risk_flags']}",
    )

    # I. Owner (company A) reviews submissions; applicant (B) is forbidden.
    owner_list = client.get(
        f"/api/dialogue/offers/{offre_id}/submissions",
        headers={"Authorization": f"Bearer {token_a}"},
    )
    _step("Owner lists submissions", owner_list.status_code == 200 and len(owner_list.json()) == 2)

    forbidden = client.get(
        f"/api/dialogue/offers/{offre_id}/submissions",
        headers={"Authorization": f"Bearer {token_b}"},
    )
    _step("Applicant cannot list owner's submissions", forbidden.status_code == 403)

    # J. Both owner and applicant can read the submission detail.
    submission_id = submission["submission_id"]
    owner_detail = client.get(
        f"/api/dialogue/submissions/{submission_id}", headers={"Authorization": f"Bearer {token_a}"}
    )
    applicant_detail = client.get(
        f"/api/dialogue/submissions/{submission_id}", headers={"Authorization": f"Bearer {token_b}"}
    )
    _step("Owner reads submission detail", owner_detail.status_code == 200)
    _step("Applicant reads own submission detail", applicant_detail.status_code == 200)

    # K. Unauthenticated submission is rejected.
    anon = client.post(f"/api/dialogue/offers/{offre_id}/submissions", json={"motivation": "x"})
    _step("Unauthenticated submission rejected (401)", anon.status_code == 401)

    manager.close()
    auth.close()
    tmp.cleanup()
    print("\n=== All smoke steps passed ===\n")


if __name__ == "__main__":
    main()
