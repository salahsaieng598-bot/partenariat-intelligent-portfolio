"""Load and validate the versioned BASS feature-contract configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schemas import BassVariable


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "bass_v1.yaml"


class DiscretizationRule(BaseModel):
    """Two-boundary rule for one higher- or lower-is-better feature."""

    model_config = ConfigDict(extra="forbid")

    label: str
    direction: Literal["higher_is_better", "lower_is_better"]
    boundaries: tuple[float, float]
    raw_min: float | None = None
    raw_max: float | None = None

    @model_validator(mode="after")
    def validate_ranges(self) -> "DiscretizationRule":
        """Ensure boundaries and optional raw ranges are ordered."""
        first, second = self.boundaries
        if not first < second:
            raise ValueError("Discretization boundaries must be strictly increasing.")
        if self.raw_min is not None and first < self.raw_min:
            raise ValueError("The first boundary cannot be below raw_min.")
        if self.raw_max is not None and second > self.raw_max:
            raise ValueError("The second boundary cannot exceed raw_max.")
        return self


class ReputationWeights(BaseModel):
    """Weights used to combine verified reputation components on a 0-5 scale."""

    model_config = ConfigDict(extra="forbid")

    average_rating: float = Field(ge=0.0)
    on_time_rate: float = Field(ge=0.0)
    quality_rating: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_weight_sum(self) -> "ReputationWeights":
        """Require a convex combination so the reputation range stays interpretable."""
        total = self.average_rating + self.on_time_rate + self.quality_rating
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError("Reputation weights must sum to 1.0.")
        return self


class BassContractConfig(BaseModel):
    """Validated configuration for feature engineering only."""

    model_config = ConfigDict(extra="forbid")

    contract_version: str = Field(min_length=1)
    runtime_status: Literal["feature_contract_only"]
    integration_mode: Literal["isolated_not_live"]
    target_semantics: str
    missing_data_policy: Literal["unknown_never_low"]
    history_decay_lambda: float = Field(gt=0.0)
    reputation_weights: ReputationWeights
    variables: dict[BassVariable, DiscretizationRule]
    inference_status: dict[
        Literal[
            "bayesian_network",
            "conditional_probability_tables",
            "final_probability",
            "shap",
        ],
        Literal[
            "not_implemented",
            "implemented_isolated_shadow",
            "expert_fit_only_not_calibrated",
        ],
    ]

    @model_validator(mode="after")
    def validate_variable_set(self) -> "BassContractConfig":
        """Require exactly one discretization rule for each BASS variable."""
        expected = set(BassVariable)
        actual = set(self.variables)
        if actual != expected:
            missing = sorted(variable.value for variable in expected - actual)
            extra = sorted(str(variable) for variable in actual - expected)
            raise ValueError(
                f"BASS configuration variable mismatch; missing={missing}, extra={extra}."
            )
        return self


def load_bass_config(path: str | Path | None = None) -> BassContractConfig:
    """Load one YAML feature-contract configuration from disk."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load the BASS configuration.") from exc

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"BASS configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError("BASS configuration root must be a mapping.")
    return BassContractConfig.model_validate(payload)
