"""Build and validate the full BASS outcome CPT from expert parameters."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import Iterator, Mapping

from .inference_config import (
    INFERENCE_STATES,
    BassInferenceConfig,
    PartnershipInferenceModel,
)
from .schemas import BassLevel, BassVariable


Assignment = tuple[BassLevel, ...]


@dataclass(frozen=True)
class OutcomeCptRow:
    """One P(Y|X1..X7) column in the generated binary outcome CPT."""

    assignment: Assignment
    probability_not_fit: float
    probability_fit: float


class OutcomeCpt:
    """Validated lookup table containing all 3^7 parent configurations."""

    def __init__(self, rows: list[OutcomeCptRow]) -> None:
        """Index rows after validating coverage and normalization."""
        expected_rows = len(INFERENCE_STATES) ** len(BassVariable)
        if len(rows) != expected_rows:
            raise ValueError(f"Outcome CPT requires {expected_rows} rows, got {len(rows)}.")
        self._rows = tuple(rows)
        self._by_assignment = {row.assignment: row for row in rows}
        if len(self._by_assignment) != expected_rows:
            raise ValueError("Outcome CPT contains duplicate parent assignments.")
        for row in rows:
            if not math.isclose(
                row.probability_not_fit + row.probability_fit,
                1.0,
                abs_tol=1e-12,
            ):
                raise ValueError("Each outcome CPT column must sum to 1.0.")
            if not 0.0 <= row.probability_fit <= 1.0:
                raise ValueError("Outcome CPT probabilities must stay in [0,1].")

    def __len__(self) -> int:
        """Return the number of parent configurations."""
        return len(self._rows)

    def __iter__(self) -> Iterator[OutcomeCptRow]:
        """Iterate over rows in deterministic lexicographic state order."""
        return iter(self._rows)

    def probability_fit(self, levels: Mapping[BassVariable, BassLevel]) -> float:
        """Look up P(Y=FIT) for one complete X1-X7 assignment."""
        assignment = tuple(levels[variable] for variable in BassVariable)
        return self._by_assignment[assignment].probability_fit


def build_outcome_cpt(
    config: BassInferenceConfig,
    model: PartnershipInferenceModel,
) -> OutcomeCpt:
    """Generate all 2187 CPT columns using the configured sigmoid heuristic."""
    rows: list[OutcomeCptRow] = []
    for assignment in product(INFERENCE_STATES, repeat=len(BassVariable)):
        levels = dict(zip(BassVariable, assignment))
        centered_score = sum(
            model.expert_fit_parameters[variable].value_for(level)
            - config.baseline
            for variable, level in levels.items()
        )
        probability_fit = _stable_sigmoid(config.sigmoid_scale * centered_score)
        rows.append(
            OutcomeCptRow(
                assignment=assignment,
                probability_not_fit=1.0 - probability_fit,
                probability_fit=probability_fit,
            )
        )
    return OutcomeCpt(rows)


def _stable_sigmoid(value: float) -> float:
    """Evaluate the logistic function without overflow."""
    if value >= 0.0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)

