"""Exact inference for the small BASS expert Bayesian network."""

from __future__ import annotations

import math
from itertools import product
from typing import Mapping

from .cpt_builder import OutcomeCpt
from .inference_config import INFERENCE_STATES, BassInferenceConfig
from .schemas import BassLevel, BassVariable


class BassBayesianModel:
    """Evaluate the BASS DAG exactly while marginalizing absent evidence."""

    def __init__(self, config: BassInferenceConfig, outcome_cpt: OutcomeCpt) -> None:
        """Store validated root, dependency, and outcome probability tables."""
        self.config = config
        self.outcome_cpt = outcome_cpt

    def infer_fit_probability(
        self,
        evidence: Mapping[BassVariable, BassLevel],
    ) -> float:
        """Return P(Y=FIT|evidence) by exact enumeration of hidden variables."""
        self._validate_evidence(evidence)
        hidden_variables = [
            variable for variable in BassVariable if variable not in evidence
        ]
        weighted_fit = 0.0
        evidence_mass = 0.0
        for hidden_levels in product(INFERENCE_STATES, repeat=len(hidden_variables)):
            assignment = dict(evidence)
            assignment.update(dict(zip(hidden_variables, hidden_levels)))
            assignment_mass = self._assignment_probability(assignment)
            evidence_mass += assignment_mass
            weighted_fit += assignment_mass * self.outcome_cpt.probability_fit(assignment)

        if evidence_mass <= 0.0 or not math.isfinite(evidence_mass):
            raise ValueError("Evidence has zero or invalid probability under BASS priors.")
        return weighted_fit / evidence_mass

    def _assignment_probability(
        self,
        assignment: Mapping[BassVariable, BassLevel],
    ) -> float:
        """Compute P(X1..X7) from root priors and P(X7|X5)."""
        probability = 1.0
        for variable, distribution in self.config.root_priors.items():
            probability *= distribution.as_mapping()[assignment[variable]]
        history_level = assignment[BassVariable.VERIFIED_HISTORY]
        reputation_level = assignment[BassVariable.VERIFIED_REPUTATION]
        probability *= self.config.reputation_given_history[
            history_level
        ].as_mapping()[reputation_level]
        return probability

    @staticmethod
    def _validate_evidence(evidence: Mapping[BassVariable, BassLevel]) -> None:
        """Reject unsupported variables and UNKNOWN as observed evidence."""
        unknown_variables = set(evidence) - set(BassVariable)
        if unknown_variables:
            raise ValueError(f"Unsupported BASS evidence variables: {unknown_variables}")
        if any(level is BassLevel.UNKNOWN for level in evidence.values()):
            raise ValueError("UNKNOWN variables must be omitted and marginalized.")

