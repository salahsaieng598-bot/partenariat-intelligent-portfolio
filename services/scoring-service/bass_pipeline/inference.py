"""Public BASS expert-inference facade and auditable shadow-mode output."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .bayesian_model import BassBayesianModel
from .cpt_builder import OutcomeCpt, build_outcome_cpt
from .inference_config import (
    BassInferenceConfig,
    PartnershipInferenceModel,
    load_bass_inference_config,
    normalize_partnership_label,
)
from .schemas import BassFeatureVector, BassLevel, BassVariable, FeatureStatus


logger = logging.getLogger(__name__)


class BassContribution(BaseModel):
    """Local sensitivity evidence for one observed BASS variable."""

    model_config = ConfigDict(extra="forbid")

    variable: BassVariable
    level: BassLevel
    expert_parameter: float = Field(ge=0.0, le=1.0)
    centered_parameter: float
    logit_contribution: float
    leave_one_out_probability_delta: float


class BassInferenceResult(BaseModel):
    """Non-calibrated expert fit estimate produced in strict shadow mode."""

    model_config = ConfigDict(extra="forbid")

    model_version: str
    feature_contract_version: str
    offer_id: str
    requester_enterprise_id: str
    candidate_enterprise_id: str
    partnership_model: str
    expert_fit_probability: float = Field(ge=0.0, le=1.0)
    outcome_distribution: dict[str, float]
    observed_evidence: dict[BassVariable, BassLevel]
    marginalized_variables: list[BassVariable]
    contributions: list[BassContribution]
    shadow_mode: bool
    calibrated: bool
    target_semantics: str
    warnings: list[str]
    metadata: dict[str, Any]


class UnsupportedPartnershipTypeError(ValueError):
    """Raised when no explicit expert CPT exists for a partnership type."""


class BassInferenceEngine:
    """Resolve one expert model and infer BASS fit without affecting ranking."""

    def __init__(self, config: BassInferenceConfig | None = None) -> None:
        """Load the versioned inference assumptions and cache generated CPTs."""
        self.config = config or load_bass_inference_config()
        self._cpt_cache: dict[str, OutcomeCpt] = {}

    def infer(
        self,
        feature_vector: BassFeatureVector,
        *,
        partnership_model: str | None = None,
    ) -> BassInferenceResult:
        """Infer an expert fit estimate and deterministic local sensitivities."""
        if feature_vector.contract_version != self.config.feature_contract_version:
            raise ValueError(
                "BASS feature/inference contract mismatch: "
                f"{feature_vector.contract_version!r} != "
                f"{self.config.feature_contract_version!r}."
            )
        model_key, model_config = self._resolve_model(
            partnership_model or feature_vector.partnership_type
        )
        outcome_cpt = self._cpt_cache.setdefault(
            model_key,
            build_outcome_cpt(self.config, model_config),
        )
        bayesian_model = BassBayesianModel(self.config, outcome_cpt)
        evidence = {
            variable: feature.level
            for variable, feature in feature_vector.features.items()
            if feature.status is FeatureStatus.OBSERVED
            and feature.level is not BassLevel.UNKNOWN
        }
        probability = bayesian_model.infer_fit_probability(evidence)
        contributions = self._build_contributions(
            model_config=model_config,
            bayesian_model=bayesian_model,
            evidence=evidence,
            full_probability=probability,
        )
        marginalized = [
            variable for variable in BassVariable if variable not in evidence
        ]
        logger.info(
            "BASS shadow inference offer=%s candidate=%s model=%s observed=%s/%s not_applicable=%s",
            feature_vector.offer_id,
            feature_vector.candidate_enterprise_id,
            model_key,
            len(evidence),
            feature_vector.applicable_count,
            len(feature_vector.not_applicable_variables),
        )
        return BassInferenceResult(
            model_version=self.config.model_version,
            feature_contract_version=self.config.feature_contract_version,
            offer_id=feature_vector.offer_id,
            requester_enterprise_id=feature_vector.requester_enterprise_id,
            candidate_enterprise_id=feature_vector.candidate_enterprise_id,
            partnership_model=model_key,
            expert_fit_probability=probability,
            outcome_distribution={
                "NOT_FIT": 1.0 - probability,
                "FIT": probability,
            },
            observed_evidence=evidence,
            marginalized_variables=marginalized,
            contributions=contributions,
            shadow_mode=True,
            calibrated=self.config.calibrated,
            target_semantics=self.config.target_semantics,
            warnings=[
                "Expert prior only: no real outcome-labelled calibration dataset is available.",
                "This shadow result must not change matching ranks or automate a decision.",
                "Contributions are local sensitivities, not SHAP values.",
            ],
            metadata={
                "inference_method": "exact_enumeration_variable_elimination",
                "outcome_cpt_columns": len(outcome_cpt),
                "root_prior_source": "explicit_uniform_cold_start_assumption",
                "reputation_dependency": "X5_verified_history_to_X7_verified_reputation",
                "partnership_model_label": model_config.label,
                "partnership_model_rationale": model_config.rationale,
                "partnership_parameter_source": model_config.parameter_source,
            },
        )

    def _build_contributions(
        self,
        *,
        model_config: PartnershipInferenceModel,
        bayesian_model: BassBayesianModel,
        evidence: dict[BassVariable, BassLevel],
        full_probability: float,
    ) -> list[BassContribution]:
        """Compute configured logit terms and leave-one-evidence-out sensitivity."""
        contributions: list[BassContribution] = []
        for variable in BassVariable:
            level = evidence.get(variable)
            if level is None:
                continue
            expert_parameter = model_config.expert_fit_parameters[
                variable
            ].value_for(level)
            reduced_evidence = dict(evidence)
            reduced_evidence.pop(variable)
            reduced_probability = bayesian_model.infer_fit_probability(reduced_evidence)
            centered_parameter = expert_parameter - self.config.baseline
            contributions.append(
                BassContribution(
                    variable=variable,
                    level=level,
                    expert_parameter=expert_parameter,
                    centered_parameter=centered_parameter,
                    logit_contribution=self.config.sigmoid_scale
                    * centered_parameter,
                    leave_one_out_probability_delta=full_probability
                    - reduced_probability,
                )
            )
        return contributions

    def _resolve_model(
        self,
        partnership_type: str | None,
    ) -> tuple[str, PartnershipInferenceModel]:
        """Resolve only explicitly configured partnership aliases."""
        normalized = normalize_partnership_label(partnership_type)
        for model_key, model in self.config.partnership_models.items():
            accepted = {
                normalize_partnership_label(model_key),
                *map(normalize_partnership_label, model.aliases),
            }
            if normalized in accepted:
                return model_key, model
        raise UnsupportedPartnershipTypeError(
            "No BASS expert model is configured for partnership type "
            f"{partnership_type!r}; no silent fallback was applied."
        )
