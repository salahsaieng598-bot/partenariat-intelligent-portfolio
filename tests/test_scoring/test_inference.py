"""Tests for BASS exact shadow-mode inference and explanations."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORING_SERVICE_ROOT = PROJECT_ROOT / "services" / "scoring-service"
if str(SCORING_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORING_SERVICE_ROOT))

from bass_pipeline import (  # noqa: E402
    BassFeatureEvidence,
    BassFeatureVector,
    BassInferenceConfig,
    BassInferenceEngine,
    BassLevel,
    BassVariable,
    FeatureStatus,
    UnsupportedPartnershipTypeError,
    load_bass_inference_config,
)
from bass_pipeline.schemas import FeatureProvenance  # noqa: E402


def _feature_vector(
    levels: dict[BassVariable, BassLevel],
    *,
    partnership_type: str = "sous-traitant technique",
) -> BassFeatureVector:
    features = {}
    for variable in BassVariable:
        level = levels.get(variable, BassLevel.UNKNOWN)
        status = (
            FeatureStatus.OBSERVED
            if level is not BassLevel.UNKNOWN
            else FeatureStatus.MISSING
        )
        features[variable] = BassFeatureEvidence(
            variable=variable,
            raw_value=0.5 if status is FeatureStatus.OBSERVED else None,
            level=level,
            status=status,
            provenance=FeatureProvenance(method="test_fixture"),
        )
    unknown = [
        variable
        for variable, evidence in features.items()
        if evidence.level is BassLevel.UNKNOWN
    ]
    return BassFeatureVector(
        contract_version="bass-feature-contract-v1",
        offer_id="offer-1",
        requester_enterprise_id="requester-1",
        candidate_enterprise_id="candidate-1",
        partnership_type=partnership_type,
        features=features,
        observed_count=7 - len(unknown),
        unknown_variables=unknown,
    )


def test_complete_inference_returns_shadow_expert_fit_and_not_shap() -> None:
    levels = {variable: BassLevel.HIGH for variable in BassVariable}

    result = BassInferenceEngine().infer(_feature_vector(levels))

    assert result.expert_fit_probability > 0.80
    assert result.outcome_distribution["FIT"] == pytest.approx(
        result.expert_fit_probability
    )
    assert sum(result.outcome_distribution.values()) == pytest.approx(1.0)
    assert result.shadow_mode is True
    assert result.calibrated is False
    assert result.marginalized_variables == []
    assert len(result.contributions) == 7
    assert result.metadata["outcome_cpt_columns"] == 2187
    assert any("not SHAP" in warning for warning in result.warnings)


def test_unknown_history_and_reputation_are_marginalized_not_mapped_to_low() -> None:
    common_levels = {
        variable: BassLevel.HIGH
        for variable in BassVariable
        if variable
        not in {
            BassVariable.VERIFIED_HISTORY,
            BassVariable.VERIFIED_REPUTATION,
        }
    }
    engine = BassInferenceEngine()
    missing_result = engine.infer(_feature_vector(common_levels))
    low_result = engine.infer(
        _feature_vector(
            {
                **common_levels,
                BassVariable.VERIFIED_HISTORY: BassLevel.LOW,
                BassVariable.VERIFIED_REPUTATION: BassLevel.LOW,
            }
        )
    )
    high_result = engine.infer(
        _feature_vector(
            {
                **common_levels,
                BassVariable.VERIFIED_HISTORY: BassLevel.HIGH,
                BassVariable.VERIFIED_REPUTATION: BassLevel.HIGH,
            }
        )
    )

    assert missing_result.marginalized_variables == [
        BassVariable.VERIFIED_HISTORY,
        BassVariable.VERIFIED_REPUTATION,
    ]
    assert low_result.expert_fit_probability < missing_result.expert_fit_probability
    assert missing_result.expert_fit_probability < high_result.expert_fit_probability


def test_local_sensitivity_explanation_is_deterministic() -> None:
    levels = {
        variable: (
            BassLevel.HIGH
            if index % 2 == 0
            else BassLevel.MEDIUM
        )
        for index, variable in enumerate(BassVariable)
    }
    vector = _feature_vector(levels)
    engine = BassInferenceEngine()

    first = engine.infer(vector)
    second = engine.infer(vector)

    assert first == second
    assert [item.variable for item in first.contributions] == list(BassVariable)
    assert all(
        item.leave_one_out_probability_delta > 0.0
        for item in first.contributions
    )


def test_unsupported_partnership_type_has_no_silent_fallback() -> None:
    vector = _feature_vector(
        {variable: BassLevel.MEDIUM for variable in BassVariable},
        partnership_type="franchise",
    )

    with pytest.raises(UnsupportedPartnershipTypeError, match="no silent fallback"):
        BassInferenceEngine().infer(vector)


def test_contract_version_mismatch_is_rejected() -> None:
    vector = _feature_vector({variable: BassLevel.MEDIUM for variable in BassVariable})
    invalid_vector = vector.model_copy(update={"contract_version": "legacy-contract"})

    with pytest.raises(ValueError, match="contract mismatch"):
        BassInferenceEngine().infer(invalid_vector)


@pytest.mark.parametrize(
    ("partnership_type", "expected_model", "expected_label"),
    [
        ("revendeur", "revendeur", "Revendeur"),
        ("revendeur exclusif", "revendeur", "Revendeur"),
        ("distributeur agréé", "distributeur", "Distributeur"),
        ("distributeur régional", "distributeur", "Distributeur"),
        ("intégrateur industriel", "integrateur", "Integrateur"),
        ("integrateur logiciel industriel", "integrateur", "Integrateur"),
        ("fournisseur industriel", "fournisseur", "Fournisseur"),
        ("fournisseur régional", "fournisseur", "Fournisseur"),
        ("supplier", "fournisseur", "Fournisseur"),
    ],
)
def test_supported_aliases_resolve_to_explicit_expert_model(
    partnership_type: str,
    expected_model: str,
    expected_label: str,
) -> None:
    vector = _feature_vector(
        {variable: BassLevel.MEDIUM for variable in BassVariable},
        partnership_type=partnership_type,
    )

    result = BassInferenceEngine().infer(vector)

    assert result.partnership_model == expected_model
    assert result.metadata["partnership_model_label"] == expected_label
    assert "not_empirically_calibrated" in result.metadata[
        "partnership_parameter_source"
    ]


def test_expert_models_encode_distinct_business_sensitivities() -> None:
    config = load_bass_inference_config()
    revendeur = config.partnership_models["revendeur"].expert_fit_parameters
    distributeur = config.partnership_models["distributeur"].expert_fit_parameters
    integrateur = config.partnership_models["integrateur"].expert_fit_parameters
    fournisseur = config.partnership_models["fournisseur"].expert_fit_parameters

    def spread(parameters, variable: BassVariable) -> float:
        values = parameters[variable]
        return values.HIGH - values.LOW

    assert spread(revendeur, BassVariable.GEOGRAPHIC_PROXIMITY) > spread(
        revendeur,
        BassVariable.CERTIFICATION_COVERAGE,
    )
    assert spread(distributeur, BassVariable.SIZE_BALANCE) > spread(
        revendeur,
        BassVariable.SIZE_BALANCE,
    )
    assert spread(integrateur, BassVariable.SEMANTIC_SIMILARITY) > spread(
        integrateur,
        BassVariable.GEOGRAPHIC_PROXIMITY,
    )
    assert spread(integrateur, BassVariable.SECTOR_COMPATIBILITY) > spread(
        revendeur,
        BassVariable.SECTOR_COMPATIBILITY,
    )
    assert spread(fournisseur, BassVariable.CERTIFICATION_COVERAGE) > spread(
        fournisseur,
        BassVariable.SEMANTIC_SIMILARITY,
    )
    assert spread(fournisseur, BassVariable.VERIFIED_REPUTATION) > spread(
        revendeur,
        BassVariable.VERIFIED_REPUTATION,
    )


def test_cross_model_alias_collision_is_rejected() -> None:
    payload = load_bass_inference_config().model_dump(mode="json")
    payload["partnership_models"]["revendeur"]["aliases"].append("distributeur")

    with pytest.raises(ValueError, match="alias collision"):
        BassInferenceConfig.model_validate(payload)
