"""HTTP contract tests for the isolated BASS shadow service."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORING_SERVICE_ROOT = PROJECT_ROOT / "services" / "scoring-service"
if str(SCORING_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORING_SERVICE_ROOT))

MODULE_PATH = SCORING_SERVICE_ROOT / "main.py"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "bass_scoring_service_main_tests",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load BASS scoring main module from {MODULE_PATH}")
scoring_main = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = scoring_main
MODULE_SPEC.loader.exec_module(scoring_main)
create_app = scoring_main.create_app


def _payload(partnership_type: str = "sous-traitant technique") -> dict:
    return {
        "feature_request": {
            "offer": {
                "offer_id": "offer-1",
                "nace_codes": ["62.01"],
                "required_certifications": ["ISO 9001"],
                "target_zones": ["Rabat"],
                "partnership_type": partnership_type,
            },
            "requester": {
                "enterprise_id": "requester-1",
                "nace_codes": ["62.01"],
                "employee_count": 30,
                "annual_revenue_mad": 8_000_000,
            },
            "candidate": {
                "enterprise_id": "candidate-1",
                "nace_codes": ["62.01"],
                "certifications": ["ISO 9001"],
                "certifications_declared": True,
                "employee_count": 24,
                "annual_revenue_mad": 6_000_000,
            },
            "precomputed_semantic_similarity": 0.82,
        }
    }


def test_shadow_endpoint_returns_features_and_non_calibrated_inference() -> None:
    response = TestClient(create_app()).post(
        "/api/scoring/bass/shadow",
        json=_payload(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "scored"
    assert body["shadow_mode"] is True
    assert body["ranking_affected"] is False
    assert body["feature_vector"]["observed_count"] == 4
    assert body["inference"]["calibrated"] is False
    assert 0.0 <= body["inference"]["expert_fit_probability"] <= 1.0


def test_shadow_endpoint_separates_non_applicable_from_missing_evidence() -> None:
    payload = _payload()
    payload["feature_request"]["offer"]["required_certifications"] = ["Aucune"]
    payload["feature_request"]["candidate"]["zones"] = ["Rabat"]

    response = TestClient(create_app()).post(
        "/api/scoring/bass/shadow",
        json=payload,
    )

    assert response.status_code == 200, response.text
    feature_vector = response.json()["feature_vector"]
    assert feature_vector["applicable_count"] == 6
    assert feature_vector["not_applicable_variables"] == [
        "X2_certification_coverage"
    ]
    assert "X2_certification_coverage" not in feature_vector["unknown_variables"]
    assert feature_vector["features"]["X4_geographic_proximity"]["status"] == (
        "observed"
    )


def test_shadow_endpoint_rejects_unsupported_model_without_fallback() -> None:
    response = TestClient(create_app()).post(
        "/api/scoring/bass/shadow",
        json=_payload("franchise"),
    )

    assert response.status_code == 422
    assert "no silent fallback" in response.json()["detail"]


@pytest.mark.parametrize(
    ("partnership_type", "expected_model"),
    [
        ("revendeur", "revendeur"),
        ("distributeur exclusif", "distributeur"),
        ("intégrateur logiciel", "integrateur"),
        ("fournisseur industriel", "fournisseur"),
    ],
)
def test_shadow_endpoint_supports_additional_expert_models(
    partnership_type: str,
    expected_model: str,
) -> None:
    response = TestClient(create_app()).post(
        "/api/scoring/bass/shadow",
        json=_payload(partnership_type),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["inference"]["partnership_model"] == expected_model
    assert body["ranking_affected"] is False


def test_health_discloses_shadow_and_non_ranking_status() -> None:
    response = TestClient(create_app()).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "mode": "shadow",
        "model_version": "bass-expert-bn-v2.1",
        "calibrated": False,
        "ranking_affected": False,
        "partnership_models": [
            "distributeur",
            "fournisseur",
            "integrateur",
            "revendeur",
            "sous_traitance",
        ],
    }
