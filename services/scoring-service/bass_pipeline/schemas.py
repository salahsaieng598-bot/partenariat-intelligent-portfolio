"""Versioned input and output contracts for BASS feature engineering."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
)


class BassLevel(str, Enum):
    """Symbolic state assigned to an observed BASS variable."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    UNKNOWN = "UNKNOWN"


class FeatureStatus(str, Enum):
    """Evidence status kept separately from the symbolic variable level."""

    OBSERVED = "observed"
    MISSING = "missing"
    INVALID = "invalid"
    NOT_APPLICABLE = "not_applicable"


class BassVariable(str, Enum):
    """Stable identifiers for the seven proposed BASS variables."""

    SECTOR_COMPATIBILITY = "X1_sector_compatibility"
    CERTIFICATION_COVERAGE = "X2_certification_coverage"
    SIZE_BALANCE = "X3_size_balance"
    GEOGRAPHIC_PROXIMITY = "X4_geographic_proximity"
    VERIFIED_HISTORY = "X5_verified_history"
    SEMANTIC_SIMILARITY = "X6_semantic_similarity"
    VERIFIED_REPUTATION = "X7_verified_reputation"


class GeoPoint(BaseModel):
    """Named geographic point used for an auditable distance calculation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)


class PartnershipOutcome(BaseModel):
    """One verified historical partnership outcome for the scored pair."""

    model_config = ConfigDict(extra="forbid")

    success: bool
    age_months: int = Field(ge=0)
    verified: bool = False
    relationship_type: str | None = None
    source: str | None = None


class ReputationEvidence(BaseModel):
    """Verified reputation inputs normalized to compatible scales."""

    model_config = ConfigDict(extra="forbid")

    average_rating: float = Field(ge=0.0, le=5.0)
    on_time_rate: float = Field(ge=0.0, le=1.0)
    quality_rating: float = Field(ge=0.0, le=5.0)
    verified_reviews: int = Field(ge=0)
    verified: bool = False
    source: str | None = None


class BassEnterpriseProfile(BaseModel):
    """Company profile subset needed to build BASS feature evidence.

    Validation aliases accept both the Matching fixture shape and the persisted
    account-owner projection without changing either upstream contract.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    enterprise_id: str = Field(
        min_length=1,
        validation_alias=AliasChoices("enterprise_id", "profil_id", "profile_id"),
    )
    organization: str | None = Field(
        default=None,
        validation_alias=AliasChoices("organization", "org", "display_name"),
    )
    sector: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sector", "secteur"),
    )
    nace_codes: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    certifications_declared: bool | None = None
    zones: list[str] = Field(default_factory=list)
    locations: list[GeoPoint] = Field(default_factory=list)
    employee_count: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "employee_count",
            AliasPath("taille", "effectif"),
        ),
    )
    annual_revenue_mad: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "annual_revenue_mad",
            "annual_revenue_amount",
            AliasPath("taille", "ca_mad"),
        ),
    )
    size_category: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "size_category",
            AliasPath("taille", "categorie"),
        ),
    )
    description: str | None = Field(
        default=None,
        validation_alias=AliasChoices("description", "activity_description"),
    )
    reputation: ReputationEvidence | None = None


class BassOfferContext(BaseModel):
    """Offer-side requirements used instead of relying on company similarity alone."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    offer_id: str = Field(
        min_length=1,
        validation_alias=AliasChoices("offer_id", "offre_id"),
    )
    sector: str | None = Field(
        default=None,
        validation_alias=AliasChoices("sector", "secteur"),
    )
    nace_codes: list[str] = Field(default_factory=list)
    required_certifications: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "required_certifications",
            "required_partner_certifications",
            "certifications_required",
        ),
    )
    target_zones: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("target_zones", "zones", "zone"),
    )
    target_locations: list[GeoPoint] = Field(default_factory=list)
    partnership_type: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "partnership_type",
            "partenaire",
            "partner_type",
        ),
    )
    description: str | None = None


class BassFeatureRequest(BaseModel):
    """Complete evidence request for one offer/requester/candidate triplet."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    offer: BassOfferContext
    requester: BassEnterpriseProfile
    candidate: BassEnterpriseProfile
    pair_history: list[PartnershipOutcome] = Field(default_factory=list)
    precomputed_sector_similarity: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "precomputed_sector_similarity",
            "nace_similarity",
        ),
    )
    precomputed_semantic_similarity: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "precomputed_semantic_similarity",
            "semantic_similarity",
            "score_c1_cosinus",
        ),
    )
    precomputed_geographic_distance_km: float | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "precomputed_geographic_distance_km",
            "distance_km",
        ),
    )


class FeatureProvenance(BaseModel):
    """Auditable description of how one raw feature was produced."""

    model_config = ConfigDict(extra="forbid")

    method: str
    source_fields: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class BassFeatureEvidence(BaseModel):
    """Raw and symbolic evidence for one BASS variable, without a final score."""

    model_config = ConfigDict(extra="forbid")

    variable: BassVariable
    raw_value: float | None = None
    level: BassLevel
    status: FeatureStatus
    provenance: FeatureProvenance


class BassFeatureVector(BaseModel):
    """Versioned seven-variable evidence vector produced before Bayesian inference."""

    model_config = ConfigDict(extra="forbid")

    contract_version: str
    offer_id: str
    requester_enterprise_id: str
    candidate_enterprise_id: str
    partnership_type: str | None = None
    features: dict[BassVariable, BassFeatureEvidence]
    observed_count: int = Field(ge=0, le=7)
    applicable_count: int = Field(default=7, ge=0, le=7)
    unknown_variables: list[BassVariable] = Field(default_factory=list)
    not_applicable_variables: list[BassVariable] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
