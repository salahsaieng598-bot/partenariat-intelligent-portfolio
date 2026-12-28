"""Tests for the generated BASS expert outcome CPT."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORING_SERVICE_ROOT = PROJECT_ROOT / "services" / "scoring-service"
if str(SCORING_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORING_SERVICE_ROOT))

from bass_pipeline.cpt_builder import build_outcome_cpt  # noqa: E402
from bass_pipeline.inference_config import load_bass_inference_config  # noqa: E402
from bass_pipeline.schemas import BassLevel, BassVariable  # noqa: E402

MODEL_KEYS = (
    "sous_traitance",
    "revendeur",
    "distributeur",
    "integrateur",
    "fournisseur",
)


def _model_and_cpt(model_key: str = "sous_traitance"):
    config = load_bass_inference_config()
    model = config.partnership_models[model_key]
    return config, model, build_outcome_cpt(config, model)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_outcome_cpt_contains_every_ternary_parent_configuration(
    model_key: str,
) -> None:
    _, _, cpt = _model_and_cpt(model_key)

    assert len(cpt) == 3**7 == 2187
    for row in cpt:
        assert 0.0 <= row.probability_fit <= 1.0
        assert 0.0 <= row.probability_not_fit <= 1.0
        assert row.probability_fit + row.probability_not_fit == pytest.approx(1.0)


def test_outcome_cpt_reproduces_documented_sigmoid_example() -> None:
    _, _, cpt = _model_and_cpt()
    levels = {
        BassVariable.SECTOR_COMPATIBILITY: BassLevel.HIGH,
        BassVariable.CERTIFICATION_COVERAGE: BassLevel.HIGH,
        BassVariable.SIZE_BALANCE: BassLevel.MEDIUM,
        BassVariable.GEOGRAPHIC_PROXIMITY: BassLevel.HIGH,
        BassVariable.VERIFIED_HISTORY: BassLevel.HIGH,
        BassVariable.SEMANTIC_SIMILARITY: BassLevel.HIGH,
        BassVariable.VERIFIED_REPUTATION: BassLevel.HIGH,
    }

    expected = 1.0 / (1.0 + math.exp(-2.0 * 2.34))

    assert cpt.probability_fit(levels) == pytest.approx(expected)


@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_extreme_configurations_satisfy_expert_boundary_axioms(
    model_key: str,
) -> None:
    _, _, cpt = _model_and_cpt(model_key)
    all_low = {variable: BassLevel.LOW for variable in BassVariable}
    all_high = {variable: BassLevel.HIGH for variable in BassVariable}

    assert cpt.probability_fit(all_low) < 0.20
    assert cpt.probability_fit(all_high) > 0.80


def test_prior_and_dependency_rows_are_normalized() -> None:
    config = load_bass_inference_config()

    for distribution in config.root_priors.values():
        assert sum(distribution.as_mapping().values()) == pytest.approx(1.0)
    for distribution in config.reputation_given_history.values():
        assert sum(distribution.as_mapping().values()) == pytest.approx(1.0)
