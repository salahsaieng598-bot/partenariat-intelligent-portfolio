"""Load and validate the isolated BASS expert-inference configuration."""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import BassLevel, BassVariable


DEFAULT_INFERENCE_CONFIG_PATH = (
    Path(__file__).resolve().parent / "config" / "bass_inference_v2.yaml"
)
INFERENCE_STATES = (BassLevel.LOW, BassLevel.MEDIUM, BassLevel.HIGH)
ROOT_VARIABLES = tuple(
    variable
    for variable in BassVariable
    if variable is not BassVariable.VERIFIED_REPUTATION
)


class StateDistribution(BaseModel):
    """Probability distribution over the three observed BASS levels."""

    model_config = ConfigDict(extra="forbid")

    LOW: float = Field(ge=0.0, le=1.0)
    MEDIUM: float = Field(ge=0.0, le=1.0)
    HIGH: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> "StateDistribution":
        """Require a normalized categorical distribution."""
        if not math.isclose(sum(self.as_mapping().values()), 1.0, abs_tol=1e-9):
            raise ValueError("BASS state probabilities must sum to 1.0.")
        return self

    def as_mapping(self) -> dict[BassLevel, float]:
        """Return the distribution with enum keys in stable state order."""
        return {
            BassLevel.LOW: self.LOW,
            BassLevel.MEDIUM: self.MEDIUM,
            BassLevel.HIGH: self.HIGH,
        }


class ExpertStateParameters(BaseModel):
    """Ordered expert fit parameters for one BASS variable."""

    model_config = ConfigDict(extra="forbid")

    LOW: float = Field(ge=0.0, le=1.0)
    MEDIUM: float = Field(ge=0.0, le=1.0)
    HIGH: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_monotonicity(self) -> "ExpertStateParameters":
        """Require LOW < MEDIUM < HIGH by construction."""
        if not self.LOW < self.MEDIUM < self.HIGH:
            raise ValueError("Expert fit parameters must be strictly increasing.")
        return self

    def value_for(self, level: BassLevel) -> float:
        """Return the parameter associated with an observed symbolic level."""
        if level is BassLevel.UNKNOWN:
            raise ValueError("UNKNOWN has no expert fit parameter.")
        return float(getattr(self, level.value))


class PartnershipInferenceModel(BaseModel):
    """Expert parameter table for one partnership family."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    parameter_source: str = Field(
        default="expert_assumption_not_empirically_calibrated",
        min_length=1,
    )
    rationale: str = Field(
        default="Versioned expert assumptions for shadow analysis.",
        min_length=1,
    )
    expert_fit_parameters: dict[BassVariable, ExpertStateParameters]

    @model_validator(mode="after")
    def validate_variable_set(self) -> "PartnershipInferenceModel":
        """Require an expert parameter row for every BASS variable."""
        if set(self.expert_fit_parameters) != set(BassVariable):
            raise ValueError("Each partnership model must configure all BASS variables.")
        return self


class BassInferenceConfig(BaseModel):
    """Validated assumptions for the isolated expert Bayesian network."""

    model_config = ConfigDict(extra="forbid")

    model_version: str = Field(min_length=1)
    feature_contract_version: str = Field(min_length=1)
    runtime_status: str = Field(pattern="^shadow_experimental$")
    integration_mode: str = Field(pattern="^isolated_not_live$")
    target_semantics: str = Field(min_length=1)
    calibrated: bool
    state_order: tuple[BassLevel, BassLevel, BassLevel]
    baseline: float = Field(ge=0.0, le=1.0)
    sigmoid_scale: float = Field(gt=0.0)
    root_priors: dict[BassVariable, StateDistribution]
    reputation_given_history: dict[BassLevel, StateDistribution]
    partnership_models: dict[str, PartnershipInferenceModel]

    @model_validator(mode="after")
    def validate_structure(self) -> "BassInferenceConfig":
        """Validate state ordering, priors, and supported partnership models."""
        if self.state_order != INFERENCE_STATES:
            raise ValueError("BASS inference state order must be LOW, MEDIUM, HIGH.")
        if set(self.root_priors) != set(ROOT_VARIABLES):
            raise ValueError("Root priors must cover X1-X6 exactly.")
        if set(self.reputation_given_history) != set(INFERENCE_STATES):
            raise ValueError("P(X7|X5) must define one row for each X5 state.")
        if not self.partnership_models:
            raise ValueError("At least one partnership model must be configured.")
        alias_owners: dict[str, str] = {}
        for model_key, model in self.partnership_models.items():
            for label in (model_key, *model.aliases):
                normalized = normalize_partnership_label(label)
                if not normalized:
                    raise ValueError(
                        f"Partnership model {model_key!r} contains an empty alias."
                    )
                owner = alias_owners.setdefault(normalized, model_key)
                if owner != model_key:
                    raise ValueError(
                        "Partnership alias collision after normalization: "
                        f"{label!r} belongs to both {owner!r} and {model_key!r}."
                    )
        if self.calibrated:
            raise ValueError("BASS v1 expert inference cannot claim empirical calibration.")
        return self


def load_bass_inference_config(
    path: str | Path | None = None,
) -> BassInferenceConfig:
    """Load one YAML BASS expert-inference configuration from disk."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load BASS inference config.") from exc

    config_path = Path(path) if path is not None else DEFAULT_INFERENCE_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"BASS inference configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("BASS inference configuration root must be a mapping.")
    return BassInferenceConfig.model_validate(payload)


def normalize_partnership_label(value: object) -> str:
    """Normalize aliases exactly as the runtime resolver does."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = re.sub(r"[^a-z0-9]+", " ", text.casefold())
    return re.sub(r"\s+", " ", text).strip()
