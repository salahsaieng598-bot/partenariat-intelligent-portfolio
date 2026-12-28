"""Exhaustive mathematical checks for the BASS expert CPT."""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORING_SERVICE_ROOT = PROJECT_ROOT / "services" / "scoring-service"
if str(SCORING_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SCORING_SERVICE_ROOT))

from bass_pipeline.cpt_builder import build_outcome_cpt  # noqa: E402
from bass_pipeline.inference_config import (  # noqa: E402
    INFERENCE_STATES,
    load_bass_inference_config,
)
from bass_pipeline.schemas import BassLevel, BassVariable  # noqa: E402


def test_outcome_cpt_is_monotone_for_every_variable_and_context() -> None:
    config = load_bass_inference_config()
    for model in config.partnership_models.values():
        cpt = build_outcome_cpt(config, model)

        for tested_variable in BassVariable:
            context_variables = [
                variable for variable in BassVariable if variable is not tested_variable
            ]
            for context_levels in product(
                INFERENCE_STATES,
                repeat=len(context_variables),
            ):
                context = dict(zip(context_variables, context_levels))
                probabilities = []
                for level in (BassLevel.LOW, BassLevel.MEDIUM, BassLevel.HIGH):
                    assignment = {**context, tested_variable: level}
                    probabilities.append(cpt.probability_fit(assignment))
                assert probabilities[0] < probabilities[1] < probabilities[2]


def test_history_conditioned_reputation_is_directionally_coherent() -> None:
    config = load_bass_inference_config()

    low_history = config.reputation_given_history[BassLevel.LOW].as_mapping()
    high_history = config.reputation_given_history[BassLevel.HIGH].as_mapping()

    assert high_history[BassLevel.HIGH] > low_history[BassLevel.HIGH]
    assert high_history[BassLevel.LOW] < low_history[BassLevel.LOW]
