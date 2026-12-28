"""Unit tests for the BASS v1 feature contract and deterministic evidence builder."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORING_SERVICE_ROOT = PROJECT_ROOT / "services" / "scoring-service"
if str(SCORING_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORING_SERVICE_ROOT))

from bass_pipeline import (  # noqa: E402
    BassEnterpriseProfile,
    BassFeatureEngineer,
    BassFeatureRequest,
    BassLevel,
    BassOfferContext,
    BassVariable,
    FeatureStatus,
    GeoPoint,
    PartnershipOutcome,
    ReputationEvidence,
    load_bass_config,
)


def _profile(
    enterprise_id: str,
    *,
    nace_codes: list[str] | None = None,
    certifications: list[str] | None = None,
    certifications_declared: bool | None = True,
    employee_count: float | None = 50,
    annual_revenue_mad: float | None = 10_000_000,
    zones: list[str] | None = None,
    locations: list[GeoPoint] | None = None,
    reputation: ReputationEvidence | None = None,
) -> BassEnterpriseProfile:
    return BassEnterpriseProfile(
        enterprise_id=enterprise_id,
        organization=enterprise_id,
        nace_codes=nace_codes or [],
        certifications=certifications or [],
        certifications_declared=certifications_declared,
        employee_count=employee_count,
        annual_revenue_mad=annual_revenue_mad,
        zones=zones or [],
        locations=locations or [],
        reputation=reputation,
    )


def _request(**overrides: object) -> BassFeatureRequest:
    rabat = GeoPoint(name="Rabat", latitude=34.0209, longitude=-6.8416)
    payload: dict[str, object] = {
        "offer": BassOfferContext(
            offer_id="offer-1",
            nace_codes=["62.01"],
            required_certifications=["ISO 9001", "ISO 27001"],
            target_zones=["Rabat"],
            target_locations=[rabat],
            partnership_type="integrateur",
            description="Integration ERP et MES sur site.",
        ),
        "requester": _profile(
            "requester-1",
            nace_codes=["62.01"],
            certifications=["ISO 9001"],
            annual_revenue_mad=10_000_000,
            locations=[rabat],
        ),
        "candidate": _profile(
            "candidate-1",
            nace_codes=["62.01", "62.02"],
            certifications=["ISO 9001", "ISO 27001"],
            annual_revenue_mad=6_000_000,
            locations=[rabat],
            reputation=ReputationEvidence(
                average_rating=4.5,
                on_time_rate=0.9,
                quality_rating=4.0,
                verified_reviews=8,
                verified=True,
                source="verified-platform-reviews",
            ),
        ),
        "pair_history": [
            PartnershipOutcome(
                success=True,
                age_months=0,
                verified=True,
                source="closed-partnership-1",
            ),
            PartnershipOutcome(
                success=False,
                age_months=12,
                verified=True,
                source="closed-partnership-2",
            ),
        ],
        "precomputed_semantic_similarity": 0.78,
    }
    payload.update(overrides)
    return BassFeatureRequest.model_validate(payload)


def test_config_declares_seven_features_and_isolated_shadow_inference() -> None:
    config = load_bass_config()

    assert set(config.variables) == set(BassVariable)
    assert config.runtime_status == "feature_contract_only"
    assert config.integration_mode == "isolated_not_live"
    assert config.inference_status == {
        "bayesian_network": "implemented_isolated_shadow",
        "conditional_probability_tables": "implemented_isolated_shadow",
        "final_probability": "expert_fit_only_not_calibrated",
        "shap": "not_implemented",
    }


def test_complete_evidence_builds_seven_observed_features_without_score() -> None:
    result = BassFeatureEngineer().build(_request())

    assert result.observed_count == 7
    assert result.applicable_count == 7
    assert result.unknown_variables == []
    assert result.not_applicable_variables == []
    assert len(result.features) == 7
    assert result.metadata["final_score_computed"] is False
    assert result.metadata["bayesian_inference_computed"] is False
    assert "score" not in result.model_dump()

    sector = result.features[BassVariable.SECTOR_COMPATIBILITY]
    assert sector.raw_value == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-6)
    assert sector.level is BassLevel.HIGH

    certification = result.features[BassVariable.CERTIFICATION_COVERAGE]
    assert certification.raw_value == 1.0
    assert certification.level is BassLevel.HIGH

    size = result.features[BassVariable.SIZE_BALANCE]
    assert size.raw_value == 0.6
    assert size.level is BassLevel.HIGH

    geography = result.features[BassVariable.GEOGRAPHIC_PROXIMITY]
    assert geography.raw_value == 0.0
    assert geography.level is BassLevel.HIGH

    history = result.features[BassVariable.VERIFIED_HISTORY]
    assert history.raw_value == pytest.approx(0.645656, abs=1e-6)
    assert history.level is BassLevel.MEDIUM

    semantic = result.features[BassVariable.SEMANTIC_SIMILARITY]
    assert semantic.raw_value == 0.78
    assert semantic.level is BassLevel.HIGH

    reputation = result.features[BassVariable.VERIFIED_REPUTATION]
    assert reputation.raw_value == 4.4
    assert reputation.level is BassLevel.HIGH


def test_cold_start_is_unknown_and_never_low() -> None:
    request = BassFeatureRequest(
        offer=BassOfferContext(offer_id="offer-cold-start"),
        requester=_profile(
            "requester",
            employee_count=None,
            annual_revenue_mad=None,
            certifications_declared=None,
        ),
        candidate=_profile(
            "candidate",
            employee_count=None,
            annual_revenue_mad=None,
            certifications_declared=None,
        ),
    )

    result = BassFeatureEngineer().build(request)

    assert result.observed_count == 0
    assert result.applicable_count == 6
    assert set(result.unknown_variables) == set(BassVariable) - {
        BassVariable.CERTIFICATION_COVERAGE
    }
    assert result.not_applicable_variables == [
        BassVariable.CERTIFICATION_COVERAGE
    ]
    assert all(
        evidence.level is BassLevel.UNKNOWN
        for evidence in result.features.values()
    )
    assert (
        result.features[BassVariable.CERTIFICATION_COVERAGE].status
        is FeatureStatus.NOT_APPLICABLE
    )


def test_certification_feature_uses_offer_requirement_not_common_certifications() -> None:
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-certification",
            required_certifications=["ISO 27001"],
        ),
        requester=_profile(
            "requester",
            certifications=["ISO 9001"],
        ),
        candidate=_profile(
            "candidate",
            certifications=["ISO 9001"],
            certifications_declared=True,
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.CERTIFICATION_COVERAGE
    ]

    assert evidence.raw_value == 0.0
    assert evidence.level is BassLevel.LOW
    assert "requirement coverage" in " ".join(evidence.provenance.notes).lower()


def test_contaminated_no_certification_label_is_not_used_as_evidence() -> None:
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-certification-cleaning",
            required_certifications=["ISO 9001"],
        ),
        candidate=_profile(
            "candidate",
            certifications=[
                "aucune Confidentialite : oui, des informations sensibles seront partagees"
            ],
            certifications_declared=None,
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.CERTIFICATION_COVERAGE
    ]

    assert evidence.raw_value is None
    assert evidence.status is FeatureStatus.MISSING
    assert evidence.level is BassLevel.UNKNOWN


def test_contaminated_offer_requirement_preserves_iso_certification() -> None:
    """BASS X2 must observe ISO evidence even in a reopened legacy offer."""
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-certification-legacy",
            required_certifications=[
                "ISO 9001. Confidentialité : oui, partage commercial sensible"
            ],
        ),
        candidate=_profile(
            "candidate",
            certifications=["ISO 9001"],
            certifications_declared=True,
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.CERTIFICATION_COVERAGE
    ]

    assert evidence.raw_value == 1.0
    assert evidence.level is BassLevel.HIGH
    assert evidence.status is FeatureStatus.OBSERVED


def test_size_feature_falls_back_to_employee_count() -> None:
    request = _request(
        requester=_profile(
            "requester",
            employee_count=100,
            annual_revenue_mad=None,
        ),
        candidate=_profile(
            "candidate",
            employee_count=40,
            annual_revenue_mad=5_000_000,
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[BassVariable.SIZE_BALANCE]

    assert evidence.raw_value == 0.4
    assert evidence.level is BassLevel.MEDIUM
    assert evidence.provenance.source_fields == [
        "requester.employee_count",
        "candidate.employee_count",
    ]


def test_recognized_textual_zone_uses_versioned_city_centroid() -> None:
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-zone",
            target_zones=["Rabat"],
        ),
        candidate=_profile(
            "candidate",
            zones=["Rabat"],
            locations=[],
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.GEOGRAPHIC_PROXIMITY
    ]

    assert evidence.raw_value == 0.0
    assert evidence.level is BassLevel.HIGH
    assert evidence.status is FeatureStatus.OBSERVED
    assert evidence.provenance.method == "gazetteer_city_centroid_haversine"
    assert "bass-geographic-gazetteer-v1" in " ".join(
        evidence.provenance.notes
    )


def test_unrecognized_textual_zone_remains_unknown() -> None:
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-zone-unknown",
            target_zones=["Zone industrielle non referencee"],
        ),
        candidate=_profile(
            "candidate",
            zones=["Autre zone non referencee"],
            locations=[],
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.GEOGRAPHIC_PROXIMITY
    ]

    assert evidence.raw_value is None
    assert evidence.level is BassLevel.UNKNOWN
    assert evidence.status is FeatureStatus.MISSING
    assert "Unresolved offer" in " ".join(evidence.provenance.notes)


def test_combined_zone_labels_use_minimum_resolved_distance() -> None:
    request = _request(
        offer=BassOfferContext(
            offer_id="offer-multiple-zones",
            target_zones=["Rabat et Casablanca"],
        ),
        candidate=_profile(
            "candidate",
            zones=["Tanger, Maghreb"],
            locations=[],
        ),
    )

    evidence = BassFeatureEngineer().build(request).features[
        BassVariable.GEOGRAPHIC_PROXIMITY
    ]

    assert evidence.raw_value is not None
    assert 100.0 < evidence.raw_value < 500.0
    assert evidence.level is BassLevel.MEDIUM
    assert "maghreb" in " ".join(evidence.provenance.notes)


@pytest.mark.parametrize(
    ("semantic_value", "expected_level"),
    [
        (0.399999, BassLevel.LOW),
        (0.4, BassLevel.MEDIUM),
        (0.699999, BassLevel.MEDIUM),
        (0.7, BassLevel.HIGH),
    ],
)
def test_higher_is_better_boundaries(
    semantic_value: float,
    expected_level: BassLevel,
) -> None:
    evidence = BassFeatureEngineer().build(
        _request(precomputed_semantic_similarity=semantic_value)
    ).features[BassVariable.SEMANTIC_SIMILARITY]

    assert evidence.level is expected_level


@pytest.mark.parametrize(
    ("distance", "expected_level"),
    [
        (100.0, BassLevel.HIGH),
        (100.001, BassLevel.MEDIUM),
        (500.0, BassLevel.MEDIUM),
        (500.001, BassLevel.LOW),
    ],
)
def test_lower_is_better_boundaries(
    distance: float,
    expected_level: BassLevel,
) -> None:
    evidence = BassFeatureEngineer().build(
        _request(precomputed_geographic_distance_km=distance)
    ).features[BassVariable.GEOGRAPHIC_PROXIMITY]

    assert evidence.level is expected_level


def test_invalid_precomputed_value_is_flagged_unknown() -> None:
    evidence = BassFeatureEngineer().build(
        _request(precomputed_semantic_similarity=1.2)
    ).features[BassVariable.SEMANTIC_SIMILARITY]

    assert evidence.raw_value is None
    assert evidence.level is BassLevel.UNKNOWN
    assert evidence.status is FeatureStatus.INVALID


def test_unverified_history_and_reputation_are_ignored() -> None:
    request = _request(
        pair_history=[
            PartnershipOutcome(success=True, age_months=0, verified=False),
        ],
        candidate=_profile(
            "candidate",
            reputation=ReputationEvidence(
                average_rating=5.0,
                on_time_rate=1.0,
                quality_rating=5.0,
                verified_reviews=20,
                verified=False,
            ),
        ),
    )

    result = BassFeatureEngineer().build(request)

    assert result.features[BassVariable.VERIFIED_HISTORY].level is BassLevel.UNKNOWN
    assert result.features[BassVariable.VERIFIED_REPUTATION].level is BassLevel.UNKNOWN


def test_matching_fixture_aliases_are_accepted() -> None:
    profile = BassEnterpriseProfile.model_validate(
        {
            "profil_id": "fixture-profile",
            "org": "Fixture Company",
            "secteur": "informatique et IT",
            "taille": {
                "effectif": 72,
                "ca_mad": 8_000_000,
                "categorie": "PME",
            },
        }
    )

    assert profile.enterprise_id == "fixture-profile"
    assert profile.organization == "Fixture Company"
    assert profile.sector == "informatique et IT"
    assert profile.employee_count == 72
    assert profile.annual_revenue_mad == 8_000_000
    assert profile.size_category == "PME"


def test_feature_build_is_deterministic() -> None:
    engineer = BassFeatureEngineer()
    request = _request()

    first = engineer.build(request).model_dump(mode="json")
    second = engineer.build(request).model_dump(mode="json")

    assert first == second
