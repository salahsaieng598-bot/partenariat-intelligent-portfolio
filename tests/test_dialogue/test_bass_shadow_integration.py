"""BASS shadow handoff and separate matching-run persistence tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIALOGUE_ROOT = PROJECT_ROOT / "services" / "dialogue-service"


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dialogue_main = _load("bass_shadow_dialogue_main", DIALOGUE_ROOT / "main.py")
state_module = _load(
    "bass_shadow_state_manager",
    DIALOGUE_ROOT / "pipeline" / "state_manager.py",
)


class FakeBusinessState:
    """Resolve one offer, requester, and two candidate profiles."""

    def get_business_offer(self, offre_id: str) -> dict[str, Any]:
        return {
            "offre_id": offre_id,
            "source_sector": "solutions logicielles industrielles",
            "partner_type": "sous-traitant technique",
            "target_zone": "Rabat",
            "required_partner_certifications": ["ISO 9001"],
            "summary": "Developpement et integration ERP.",
        }

    def get_business_enterprise(self, enterprise_id: str) -> dict[str, Any]:
        return {
            "enterprise_id": enterprise_id,
            "display_name": enterprise_id,
            "sector": "informatique et IT",
            "nace_codes": ["62.01"],
            "certifications": ["ISO 9001"],
            "zones": ["Rabat"],
            "employee_count": 30,
            "annual_revenue_amount": 7_000_000,
            "activity_description": "Integration ERP et API REST.",
        }


class FakeBassClient:
    """Return deterministic shadow evidence and record mapped inputs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(payload))
        candidate_id = payload["feature_request"]["candidate"]["enterprise_id"]
        probability = 0.81 if candidate_id == "candidate-1" else 0.62
        return {
            "status": "scored",
            "shadow_mode": True,
            "ranking_affected": False,
            "feature_vector": {"observed_count": 4, "unknown_variables": []},
            "inference": {
                "model_version": "bass-expert-bn-v1",
                "expert_fit_probability": probability,
                "calibrated": False,
                "contributions": [],
                "warnings": ["Expert prior only."],
            },
        }


def test_post_ranking_enrichment_keeps_rrf_order_and_scores() -> None:
    original = {
        "offre_id": "offer-1",
        "top_N": [
            {
                "profil_id": "candidate-1",
                "rrf_score": 0.031,
                "rang_c1": 1,
                "score_c1_cosinus": 0.83,
            },
            {
                "profil_id": "candidate-2",
                "rrf_score": 0.027,
                "rang_c1": 2,
                "score_c1_cosinus": 0.77,
            },
        ],
        "metadata": {"rrf_k": 60},
    }
    client = FakeBassClient()

    enriched = dialogue_main._enrich_matching_result_with_bass_shadow(
        state_manager=FakeBusinessState(),
        matching_result=original,
        matching_payload={
            "entites": {
                "partenaire": [
                    {"valeur": "sous-traitant technique", "score": 0.95}
                ],
                "nace": [{"valeur": "62.01", "score": 0.90}],
            }
        },
        offre_id="offer-1",
        requester_enterprise_id="requester-1",
        bass_client=client,
    )

    assert [item["profil_id"] for item in enriched["top_N"]] == [
        "candidate-1",
        "candidate-2",
    ]
    assert [item["rrf_score"] for item in enriched["top_N"]] == [0.031, 0.027]
    assert enriched["metadata"]["rrf_k"] == 60
    assert enriched["metadata"]["bass"] == {
        "mode": "shadow",
        "status": "scored",
        "candidates_requested": 2,
        "candidates_scored": 2,
        "ranking_affected": False,
        "calibrated": False,
        "model_version": "bass-expert-bn-v1",
    }
    assert enriched["top_N"][0]["bass_shadow"]["inference"][
        "expert_fit_probability"
    ] == 0.81
    assert len(client.calls) == 2


def test_bass_shadow_is_persisted_separately_and_rejoined_on_read() -> None:
    shadow = {
        "status": "scored",
        "shadow_mode": True,
        "ranking_affected": False,
        "feature_vector": {"observed_count": 4},
        "inference": {
            "model_version": "bass-expert-bn-v1",
            "expert_fit_probability": 0.81,
            "calibrated": False,
            "contributions": [],
        },
    }
    with TemporaryDirectory() as directory:
        manager = state_module.SQLiteStateManager(
            db_path=Path(directory) / "dialogue.sqlite3"
        )
        run = manager.record_matching_run(
            offre_id="offer-1",
            matching_result={
                "top_N": [
                    {
                        "profil_id": "candidate-1",
                        "org": "Candidate One",
                        "rrf_score": 0.031,
                        "bass_shadow": shadow,
                    }
                ],
                "nb_final": 1,
            },
        )

        stored = manager.list_bass_shadow_results(run["run_id"])
        reopened = manager.get_matching_run(run["run_id"])
        manager.close()

    assert len(stored) == 1
    assert stored[0]["expert_fit_probability"] == 0.81
    assert stored[0]["ranking_affected"] is False
    assert stored[0]["result"] == shadow
    assert reopened is not None
    assert reopened["candidates"][0]["bass_shadow"] == shadow
    assert "bass_shadow" not in reopened["candidates"][0]["payload"]
