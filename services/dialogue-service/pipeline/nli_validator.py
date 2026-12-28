"""NLI-based coherence checks for the Dialogue Advisory Agent pipeline.

This module implements Step 5 of `dialogue_pipeline_spec.md`.
It validates whether the declared sector looks coherent with the assembled
offer description by running a local CPU-only NLI classifier.

The validator is intentionally warning-oriented in v1:
- it never blocks the pipeline irreversibly
- it returns a small structured payload
- it loads the model lazily so importing the module stays lightweight
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Final, Sequence

logger = logging.getLogger(__name__)

DEFAULT_NLI_MODEL: Final[str] = "cross-encoder/nli-MiniLM2-L6-H768"
DEFAULT_ENTAILMENT_THRESHOLD: Final[float] = 0.60
CPU_DEVICE: Final[int] = -1


@dataclass(slots=True)
class NLIValidationResult:
    """Structured output returned by the dialogue NLI coherence validator."""

    coherent: bool
    entailment_score: float
    alerte: str | None
    premise: str
    hypothesis: str
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the dataclass into the JSON-ready contract used downstream."""
        return {
            "coherent": self.coherent,
            "entailment_score": self.entailment_score,
            "alerte": self.alerte,
            "premise": self.premise,
            "hypothesis": self.hypothesis,
            "model_name": self.model_name,
        }


class NLIValidator:
    """Run local NLI coherence checks for dialogue-generated offer context."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
        classifier: Any | None = None,
    ) -> None:
        """Store validator configuration and defer classifier loading until needed."""
        configured_model_path = os.getenv("NLI_MODEL_PATH", "").strip()
        self.model_name = (
            configured_model_path
            if configured_model_path and model_name == DEFAULT_NLI_MODEL
            else model_name
        )
        self.entailment_threshold = entailment_threshold
        self._classifier = classifier

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        """Validate that the declared sector fits the assembled offer description.

        Args:
            secteur: Declared business sector collected during the dialogue.
            description: Final free-text offer description assembled so far.
        Returns:
            A JSON-ready payload with coherence status, entailment score, and
            an optional warning message.
        Raises:
            ValueError: If either input is blank.
        """
        normalized_secteur = _normalize_text(secteur)
        normalized_description = _normalize_text(description)

        if not normalized_secteur:
            raise ValueError("The declared sector is required for NLI validation.")
        if not normalized_description:
            raise ValueError("The offer description is required for NLI validation.")

        premise = f"Cette entreprise opère dans le secteur {normalized_secteur}."
        entailment_score = self._score_entailment(
            premise=premise,
            hypothesis=normalized_description,
        )
        coherent = entailment_score >= self.entailment_threshold

        result = NLIValidationResult(
            coherent=coherent,
            entailment_score=round(entailment_score, 3),
            alerte=(
                None
                if coherent
                else (
                    "Incohérence détectée entre le secteur "
                    f"'{normalized_secteur}' et la description fournie."
                )
            ),
            premise=premise,
            hypothesis=normalized_description,
            model_name=self.model_name,
        )
        return result.to_dict()

    def _score_entailment(self, premise: str, hypothesis: str) -> float:
        """Return the entailment score for one premise/hypothesis pair."""
        classifier = self._get_classifier()
        combined_input = f"{premise} [SEP] {hypothesis}"
        raw_result = classifier(combined_input)
        scores = _flatten_scores(raw_result)

        for score_item in scores:
            label = str(score_item.get("label", "")).lower()
            if "entailment" in label:
                return float(score_item.get("score", 0.0))

        logger.warning("No entailment label found in NLI output: %s", scores)
        return 0.0

    def _get_classifier(self) -> Any:
        """Load the Hugging Face text-classification pipeline lazily."""
        if self._classifier is None:
            try:
                from transformers import pipeline as hf_pipeline
            except ImportError as exc:
                logger.exception("transformers is required for dialogue NLI validation")
                raise ImportError(
                    "transformers is required for dialogue NLI validation"
                ) from exc

            logger.info("Loading dialogue NLI model %s on CPU", self.model_name)
            self._classifier = hf_pipeline(
                "text-classification",
                model=self.model_name,
                device=CPU_DEVICE,
                top_k=None,
            )

        return self._classifier


def valider_coherence_nli(secteur: str, description: str) -> dict[str, Any]:
    """Convenience wrapper aligned with the pipeline specification."""
    return NLIValidator().validate_coherence(secteur=secteur, description=description)


def _flatten_scores(raw_result: Any) -> list[dict[str, Any]]:
    """Normalize possible transformers outputs to a flat list of score dictionaries."""
    if isinstance(raw_result, dict):
        return [raw_result]

    if isinstance(raw_result, Sequence) and not isinstance(raw_result, (str, bytes)):
        flattened: list[dict[str, Any]] = []
        for item in raw_result:
            if isinstance(item, dict):
                flattened.append(item)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                flattened.extend(_flatten_scores(item))
        return flattened

    raise ValueError("Unsupported NLI classifier output format.")


def _normalize_text(value: str) -> str:
    """Trim and normalize whitespace before sending text to the NLI classifier."""
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()
