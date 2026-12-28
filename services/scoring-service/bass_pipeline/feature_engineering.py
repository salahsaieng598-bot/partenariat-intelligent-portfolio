"""Deterministic and auditable feature engineering for BASS variables X1-X7."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Iterable

from .config_loader import BassContractConfig, DiscretizationRule, load_bass_config
from .geography import (
    GazetteerResolution,
    GeographicGazetteer,
    load_geographic_gazetteer,
)
from .schemas import (
    BassEnterpriseProfile,
    BassFeatureEvidence,
    BassFeatureRequest,
    BassFeatureVector,
    BassLevel,
    BassVariable,
    FeatureProvenance,
    FeatureStatus,
    GeoPoint,
)

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6_371.0
ROUND_DIGITS = 6


class BassFeatureEngineer:
    """Build a seven-variable evidence vector without producing a final score."""

    def __init__(
        self,
        config: BassContractConfig | None = None,
        geographic_gazetteer: GeographicGazetteer | None = None,
    ) -> None:
        """Store a validated feature-contract configuration."""
        self.config = config or load_bass_config()
        self.geographic_gazetteer = (
            geographic_gazetteer or load_geographic_gazetteer()
        )

    def build(self, request: BassFeatureRequest) -> BassFeatureVector:
        """Compute all seven raw features, symbolic levels, and provenance."""
        features = {
            BassVariable.SECTOR_COMPATIBILITY: self._sector_compatibility(request),
            BassVariable.CERTIFICATION_COVERAGE: self._certification_coverage(request),
            BassVariable.SIZE_BALANCE: self._size_balance(request),
            BassVariable.GEOGRAPHIC_PROXIMITY: self._geographic_proximity(request),
            BassVariable.VERIFIED_HISTORY: self._verified_history(request),
            BassVariable.SEMANTIC_SIMILARITY: self._semantic_similarity(request),
            BassVariable.VERIFIED_REPUTATION: self._verified_reputation(request),
        }
        observed_count = sum(
            evidence.status is FeatureStatus.OBSERVED
            for evidence in features.values()
        )
        not_applicable_variables = [
            variable
            for variable, evidence in features.items()
            if evidence.status is FeatureStatus.NOT_APPLICABLE
        ]
        unknown_variables = [
            variable
            for variable, evidence in features.items()
            if evidence.status in {FeatureStatus.MISSING, FeatureStatus.INVALID}
        ]
        applicable_count = len(features) - len(not_applicable_variables)
        logger.info(
            "Built BASS feature evidence for offer=%s candidate=%s observed=%s/%s not_applicable=%s",
            request.offer.offer_id,
            request.candidate.enterprise_id,
            observed_count,
            applicable_count,
            len(not_applicable_variables),
        )
        return BassFeatureVector(
            contract_version=self.config.contract_version,
            offer_id=request.offer.offer_id,
            requester_enterprise_id=request.requester.enterprise_id,
            candidate_enterprise_id=request.candidate.enterprise_id,
            partnership_type=request.offer.partnership_type,
            features=features,
            observed_count=observed_count,
            applicable_count=applicable_count,
            unknown_variables=unknown_variables,
            not_applicable_variables=not_applicable_variables,
            metadata={
                "runtime_status": self.config.runtime_status,
                "integration_mode": self.config.integration_mode,
                "target_semantics": self.config.target_semantics,
                "final_score_computed": False,
                "bayesian_inference_computed": False,
                "shap_computed": False,
                "geographic_gazetteer_version": self.geographic_gazetteer.version,
            },
        )

    def _sector_compatibility(
        self,
        request: BassFeatureRequest,
    ) -> BassFeatureEvidence:
        """Compute X1 from a precomputed score or a multi-hot NACE cosine."""
        variable = BassVariable.SECTOR_COMPATIBILITY
        if request.precomputed_sector_similarity is not None:
            return self._observed(
                variable=variable,
                raw_value=request.precomputed_sector_similarity,
                method="precomputed_sector_similarity",
                source_fields=["precomputed_sector_similarity"],
            )

        reference_codes = _normalize_nace_codes(request.offer.nace_codes)
        reference_source = "offer.nace_codes"
        notes: list[str] = []
        if not reference_codes:
            reference_codes = _normalize_nace_codes(request.requester.nace_codes)
            reference_source = "requester.nace_codes"
            if reference_codes:
                notes.append("Offer NACE codes missing; requester codes used as fallback.")

        candidate_codes = _normalize_nace_codes(request.candidate.nace_codes)
        if not reference_codes or not candidate_codes:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="multi_hot_nace_cosine",
                source_fields=[reference_source, "candidate.nace_codes"],
                notes=[*notes, "NACE evidence is missing on at least one side."],
            )

        intersection_size = len(reference_codes & candidate_codes)
        raw_value = intersection_size / math.sqrt(
            len(reference_codes) * len(candidate_codes)
        )
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method="multi_hot_nace_cosine",
            source_fields=[reference_source, "candidate.nace_codes"],
            notes=notes,
        )

    def _certification_coverage(
        self,
        request: BassFeatureRequest,
    ) -> BassFeatureEvidence:
        """Compute X2 as coverage of offer requirements by candidate evidence."""
        variable = BassVariable.CERTIFICATION_COVERAGE
        required = _normalize_certifications(request.offer.required_certifications)
        if not required:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.NOT_APPLICABLE,
                method="required_certification_coverage",
                source_fields=["offer.required_certifications"],
                notes=["The offer declares no usable certification requirement."],
            )

        candidate = _normalize_certifications(request.candidate.certifications)
        if not candidate and request.candidate.certifications_declared is not True:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="required_certification_coverage",
                source_fields=[
                    "offer.required_certifications",
                    "candidate.certifications",
                ],
                notes=["Candidate certification evidence is missing."],
            )

        raw_value = len(required & candidate) / len(required)
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method="required_certification_coverage",
            source_fields=[
                "offer.required_certifications",
                "candidate.certifications",
            ],
            notes=["This is requirement coverage, not requester-candidate overlap."],
        )

    def _size_balance(self, request: BassFeatureRequest) -> BassFeatureEvidence:
        """Compute X3 using revenue first, then employee count as fallback."""
        variable = BassVariable.SIZE_BALANCE
        metric = _select_size_metric(request.requester, request.candidate)
        if metric is None:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="requester_candidate_size_ratio",
                source_fields=[
                    "requester.annual_revenue_mad",
                    "candidate.annual_revenue_mad",
                    "requester.employee_count",
                    "candidate.employee_count",
                ],
                notes=["No positive size metric is available for both companies."],
            )

        metric_name, requester_value, candidate_value, notes = metric
        raw_value = min(requester_value, candidate_value) / max(
            requester_value,
            candidate_value,
        )
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method="requester_candidate_size_ratio",
            source_fields=[
                f"requester.{metric_name}",
                f"candidate.{metric_name}",
            ],
            notes=notes,
        )

    def _geographic_proximity(
        self,
        request: BassFeatureRequest,
    ) -> BassFeatureEvidence:
        """Compute X4 from explicit coordinates or versioned city centroids."""
        variable = BassVariable.GEOGRAPHIC_PROXIMITY
        if request.precomputed_geographic_distance_km is not None:
            return self._observed(
                variable=variable,
                raw_value=request.precomputed_geographic_distance_km,
                method="precomputed_geographic_distance_km",
                source_fields=["precomputed_geographic_distance_km"],
            )

        target_locations = list(request.offer.target_locations)
        candidate_locations = list(request.candidate.locations)
        source_fields: list[str] = []
        notes: list[str] = []
        gazetteer_used = False

        if target_locations:
            source_fields.append("offer.target_locations")
        elif request.offer.target_zones:
            target_resolution = self.geographic_gazetteer.resolve(
                request.offer.target_zones
            )
            target_locations.extend(target_resolution.points)
            source_fields.append("offer.target_zones")
            gazetteer_used = bool(target_resolution.points)
            notes.extend(_resolution_notes("offer", target_resolution))

        if candidate_locations:
            source_fields.append("candidate.locations")
        elif request.candidate.zones:
            candidate_resolution = self.geographic_gazetteer.resolve(
                request.candidate.zones
            )
            candidate_locations.extend(candidate_resolution.points)
            source_fields.append("candidate.zones")
            gazetteer_used = gazetteer_used or bool(candidate_resolution.points)
            notes.extend(_resolution_notes("candidate", candidate_resolution))

        if not target_locations or not candidate_locations:
            notes.append(
                "A distance was not computed because at least one side has no explicit or resolvable city location."
            )
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="minimum_haversine_distance_with_gazetteer_fallback",
                source_fields=source_fields
                or ["offer.target_locations", "candidate.locations"],
                notes=notes,
            )

        raw_value = min(
            _haversine_km(target, candidate)
            for target in target_locations
            for candidate in candidate_locations
        )
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method=(
                "gazetteer_city_centroid_haversine"
                if gazetteer_used
                else "minimum_haversine_distance"
            ),
            source_fields=source_fields,
            notes=notes,
        )

    def _verified_history(self, request: BassFeatureRequest) -> BassFeatureEvidence:
        """Compute X5 from verified outcomes with exponential time decay."""
        variable = BassVariable.VERIFIED_HISTORY
        verified_history = [event for event in request.pair_history if event.verified]
        if not verified_history:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="time_decayed_verified_success_rate",
                source_fields=["pair_history"],
                notes=[
                    "No verified outcome is available; cold start remains UNKNOWN, not LOW."
                ],
            )

        decay_lambda = self.config.history_decay_lambda
        weights = [
            math.exp(-decay_lambda * event.age_months)
            for event in verified_history
        ]
        denominator = sum(weights)
        if denominator <= 0.0:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.INVALID,
                method="time_decayed_verified_success_rate",
                source_fields=["pair_history"],
                notes=["History weights produced an invalid denominator."],
            )
        raw_value = sum(
            float(event.success) * weight
            for event, weight in zip(verified_history, weights)
        ) / denominator
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method="time_decayed_verified_success_rate",
            source_fields=["pair_history.success", "pair_history.age_months"],
            notes=[
                f"Used {len(verified_history)} verified outcomes with lambda={decay_lambda}."
            ],
        )

    def _semantic_similarity(
        self,
        request: BassFeatureRequest,
    ) -> BassFeatureEvidence:
        """Use the precomputed E5 offer-candidate cosine as X6."""
        variable = BassVariable.SEMANTIC_SIMILARITY
        if request.precomputed_semantic_similarity is None:
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="precomputed_e5_offer_candidate_cosine",
                source_fields=["precomputed_semantic_similarity"],
                notes=["The feature layer does not reload the E5 model."],
            )
        return self._observed(
            variable=variable,
            raw_value=request.precomputed_semantic_similarity,
            method="precomputed_e5_offer_candidate_cosine",
            source_fields=["precomputed_semantic_similarity"],
        )

    def _verified_reputation(
        self,
        request: BassFeatureRequest,
    ) -> BassFeatureEvidence:
        """Compute X7 from verified ratings on a common 0-5 scale."""
        variable = BassVariable.VERIFIED_REPUTATION
        reputation = request.candidate.reputation
        if (
            reputation is None
            or not reputation.verified
            or reputation.verified_reviews <= 0
        ):
            return self._unknown(
                variable=variable,
                status=FeatureStatus.MISSING,
                method="weighted_verified_reputation",
                source_fields=["candidate.reputation"],
                notes=["No verified reputation evidence is available."],
            )

        weights = self.config.reputation_weights
        on_time_rating = reputation.on_time_rate * 5.0
        raw_value = (
            weights.average_rating * reputation.average_rating
            + weights.on_time_rate * on_time_rating
            + weights.quality_rating * reputation.quality_rating
        )
        return self._observed(
            variable=variable,
            raw_value=raw_value,
            method="weighted_verified_reputation",
            source_fields=[
                "candidate.reputation.average_rating",
                "candidate.reputation.on_time_rate",
                "candidate.reputation.quality_rating",
                "candidate.reputation.verified_reviews",
            ],
            notes=["The on-time rate is rescaled from [0,1] to [0,5]."],
        )

    def _observed(
        self,
        *,
        variable: BassVariable,
        raw_value: float,
        method: str,
        source_fields: list[str],
        notes: list[str] | None = None,
    ) -> BassFeatureEvidence:
        """Validate and discretize one raw feature value."""
        rule = self.config.variables[variable]
        if not math.isfinite(raw_value) or not _is_in_raw_range(raw_value, rule):
            return self._unknown(
                variable=variable,
                status=FeatureStatus.INVALID,
                method=method,
                source_fields=source_fields,
                notes=[*(notes or []), f"Raw value {raw_value!r} is outside the configured range."],
            )
        return BassFeatureEvidence(
            variable=variable,
            raw_value=round(float(raw_value), ROUND_DIGITS),
            level=_discretize(raw_value, rule),
            status=FeatureStatus.OBSERVED,
            provenance=FeatureProvenance(
                method=method,
                source_fields=source_fields,
                notes=notes or [],
            ),
        )

    @staticmethod
    def _unknown(
        *,
        variable: BassVariable,
        status: FeatureStatus,
        method: str,
        source_fields: list[str],
        notes: list[str] | None = None,
    ) -> BassFeatureEvidence:
        """Return explicit unknown evidence without converting it to LOW."""
        return BassFeatureEvidence(
            variable=variable,
            raw_value=None,
            level=BassLevel.UNKNOWN,
            status=status,
            provenance=FeatureProvenance(
                method=method,
                source_fields=source_fields,
                notes=notes or [],
            ),
        )


def _discretize(raw_value: float, rule: DiscretizationRule) -> BassLevel:
    """Apply the exact two-boundary semantics from the BASS specification."""
    first, second = rule.boundaries
    if rule.direction == "higher_is_better":
        if raw_value < first:
            return BassLevel.LOW
        if raw_value < second:
            return BassLevel.MEDIUM
        return BassLevel.HIGH

    if raw_value <= first:
        return BassLevel.HIGH
    if raw_value <= second:
        return BassLevel.MEDIUM
    return BassLevel.LOW


def _is_in_raw_range(raw_value: float, rule: DiscretizationRule) -> bool:
    """Return whether one raw value respects its configured domain."""
    if rule.raw_min is not None and raw_value < rule.raw_min:
        return False
    if rule.raw_max is not None and raw_value > rule.raw_max:
        return False
    return True


def _normalize_nace_codes(values: Iterable[str]) -> set[str]:
    """Normalize NACE labels while preserving their hierarchical punctuation."""
    normalized: set[str] = set()
    for value in values:
        compact = re.sub(r"[^0-9A-Za-z.]", "", str(value)).upper()
        if compact:
            normalized.add(compact)
    return normalized


def _normalize_certifications(values: Iterable[str]) -> set[str]:
    """Normalize labels while salvaging requirements followed by unrelated prose."""
    normalized: set[str] = set()
    for value in values:
        raw_value = re.split(
            r"\bconfidentialit",
            str(value or ""),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" \t\r\n,.;:-")
        label = _normalize_text(raw_value)
        if not label:
            continue
        if label.startswith(("aucune", "none", "sans certification")):
            continue
        iso_labels = re.findall(
            r"\bISO(?:\s*/\s*IEC)?\s*[-:]?\s*\d{4,5}(?::\d{4})?\b",
            raw_value,
            flags=re.IGNORECASE,
        )
        if iso_labels:
            normalized.update(_normalize_text(item) for item in iso_labels)
        else:
            normalized.add(label)
    return normalized


def _normalize_text(value: object) -> str:
    """Create a case- and accent-insensitive comparison key."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _resolution_notes(
    side: str,
    resolution: GazetteerResolution,
) -> list[str]:
    """Describe one gazetteer resolution without hiding unmatched labels."""
    notes = [
        f"{side.capitalize()} city centroids resolved with {resolution.version}: "
        f"{', '.join(resolution.matched_places) or 'none'}."
    ]
    if resolution.unresolved_labels:
        notes.append(
            f"Unresolved {side} zone labels were ignored: "
            f"{', '.join(resolution.unresolved_labels)}."
        )
    notes.append("Centroid distance is approximate and intended for shadow analysis only.")
    return notes


def _select_size_metric(
    requester: BassEnterpriseProfile,
    candidate: BassEnterpriseProfile,
) -> tuple[str, float, float, list[str]] | None:
    """Select the strongest positive size evidence shared by both profiles."""
    requester_revenue = requester.annual_revenue_mad
    candidate_revenue = candidate.annual_revenue_mad
    if (
        requester_revenue is not None
        and candidate_revenue is not None
        and requester_revenue > 0
        and candidate_revenue > 0
    ):
        return (
            "annual_revenue_mad",
            requester_revenue,
            candidate_revenue,
            ["Annual revenue was preferred over employee count."],
        )

    requester_employees = requester.employee_count
    candidate_employees = candidate.employee_count
    if (
        requester_employees is not None
        and candidate_employees is not None
        and requester_employees > 0
        and candidate_employees > 0
    ):
        notes = ["Employee count was used because comparable revenue was unavailable."]
        if (
            requester_revenue is not None
            or candidate_revenue is not None
        ):
            notes.append("Incomplete or invalid revenue evidence was ignored.")
        return (
            "employee_count",
            requester_employees,
            candidate_employees,
            notes,
        )
    return None


def _haversine_km(first: GeoPoint, second: GeoPoint) -> float:
    """Return the great-circle distance between two WGS84 points."""
    latitude_delta = math.radians(second.latitude - first.latitude)
    longitude_delta = math.radians(second.longitude - first.longitude)
    first_latitude = math.radians(first.latitude)
    second_latitude = math.radians(second.latitude)
    haversine = (
        math.sin(latitude_delta / 2.0) ** 2
        + math.cos(first_latitude)
        * math.cos(second_latitude)
        * math.sin(longitude_delta / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(haversine)))
