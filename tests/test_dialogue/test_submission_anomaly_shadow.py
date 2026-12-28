"""Tests for the submission Isolation Forest strict shadow integration."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"
ARTIFACT_PATH = (
    PROJECT_ROOT
    / "isolation_forest_outputs"
    / "isolation_forest_submission_v2.pkl"
)


def _load_module(module_name: str, source_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


anomaly_module = _load_module(
    "dialogue_submission_anomaly_tests", PIPELINE_DIR / "submission_anomaly.py"
)
screening_module = _load_module(
    "dialogue_submission_screening_shadow_tests",
    PIPELINE_DIR / "submission_screening.py",
)


PROFILE = {
    "enterprise_id": "account:test",
    "sector": "solutions logicielles industrielles",
    "activity_description": "Integration ERP MES et support industriel.",
    "zones": ["Rabat", "Casablanca"],
    "partnership_types": ["integration", "sous-traitance"],
    "nace_codes": ["62.01"],
    "employee_count": 18,
    "annual_revenue_amount": 3_500_000,
    "size_category": "PME",
    "certifications": ["ISO 9001"],
    "user_keywords": ["ERP", "MES", "API REST"],
}
OFFER = {
    "offre_id": "offer-test",
    "source_sector": "solutions logicielles industrielles",
    "partner_type": "sous-traitance",
    "target_zone": "Rabat",
    "summary": "Integration ERP MES et deploiement logiciel industriel",
    "budget_amount": 750_000,
    "required_partner_certifications": ["ISO 9001"],
    "rfp_required_documents": [
        "Presentation de entreprise",
        "Fichiers de certification",
    ],
}
ATTACHMENTS = [
    {
        "category": "Presentation de entreprise",
        "name": "presentation.pdf",
        "storage_path": "test/presentation.pdf",
    },
    {
        "category": "Fichiers de certification",
        "name": "iso.pdf",
        "storage_path": "test/iso.pdf",
    },
]


def _score_kwargs() -> dict[str, Any]:
    return {
        "applicant_profile": PROFILE,
        "applicant_name": "FlowPilot Systems",
        "motivation": (
            "Notre equipe integre des solutions ERP et MES et assure le support sur site."
        ),
        "proposed_budget_amount": 720_000,
        "declared_certifications": ["ISO 9001"],
        "offer": OFFER,
        "contact_email": "contact@flowpilot.ma",
        "contact_phone": None,
        "attachments": ATTACHMENTS,
    }


class SubmissionAnomalyShadowTests(unittest.TestCase):
    """Protect the optional, neutral and explainable shadow contract."""

    def test_disabled_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SUBMISSION_ANOMALY_MODE", None)
            result = anomaly_module.score_submission_anomaly(**_score_kwargs())

        self.assertEqual(result["status"], "disabled")
        self.assertEqual(result["decision_effect"], "none")
        self.assertFalse(result["automatic_decision"])

    def test_missing_artifact_is_a_neutral_fallback(self) -> None:
        anomaly_module._load_artifact.cache_clear()
        with patch.dict(
            os.environ,
            {
                "SUBMISSION_ANOMALY_MODE": "shadow",
                "SUBMISSION_ANOMALY_ARTIFACT_PATH": "missing/model.pkl",
            },
        ):
            result = anomaly_module.score_submission_anomaly(**_score_kwargs())

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "artifact_missing")
        self.assertEqual(result["decision_effect"], "none")

    @unittest.skipUnless(ARTIFACT_PATH.is_file(), "Final shadow artifact is absent")
    def test_final_artifact_scores_and_explains_without_deciding(self) -> None:
        anomaly_module._load_artifact.cache_clear()
        with patch.dict(
            os.environ,
            {
                "SUBMISSION_ANOMALY_MODE": "shadow",
                "SUBMISSION_ANOMALY_ARTIFACT_PATH": str(ARTIFACT_PATH),
            },
        ):
            result = anomaly_module.score_submission_anomaly(**_score_kwargs())

        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["model_schema"], anomaly_module.EXPECTED_SCHEMA)
        self.assertGreaterEqual(result["calibrated_probability"], 0.0)
        self.assertLessEqual(result["calibrated_probability"], 1.0)
        self.assertEqual(result["decision_effect"], "none")
        self.assertFalse(result["automatic_decision"])
        self.assertEqual(len(result["top_factors"]), 3)

    def test_shadow_signal_never_changes_deterministic_risk(self) -> None:
        shadow_result = {
            "mode": "shadow",
            "status": "scored",
            "calibrated_probability": 0.99,
            "flagged_for_review": True,
            "decision_effect": "none",
            "automatic_decision": False,
        }
        with patch.object(
            screening_module,
            "_score_submission_anomaly",
            return_value=shadow_result,
        ):
            result = screening_module.screen_submission(
                applicant_name="FlowPilot Systems",
                motivation=(
                    "Notre equipe integre des solutions ERP et MES et assure le support sur site."
                ),
                proposed_budget_text="720000 MAD",
                proposed_budget_amount=720_000,
                declared_items=["ISO 9001"],
                offer=OFFER,
                contact_email="contact@flowpilot.ma",
                attachments=ATTACHMENTS,
                applicant_profile=PROFILE,
            )

        self.assertEqual(result.risk_score, 0.0)
        self.assertEqual(result.risk_level, "low")
        self.assertNotIn("model_anomaly", result.risk_flags)
        self.assertEqual(result.anomaly_shadow, shadow_result)


if __name__ == "__main__":
    unittest.main()
