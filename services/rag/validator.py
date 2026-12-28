"""NLI-based coherence validation for generated documents."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Final, Sequence

logger = logging.getLogger(__name__)

# We use a public cross-encoder model that is accessible from Hugging Face
# and lighter than the larger DeBERTa variants, which helps local CPU tests.
DEFAULT_NLI_MODEL: Final[str] = "cross-encoder/nli-MiniLM2-L6-H768"
DEFAULT_CONTRADICTION_THRESHOLD: Final[float] = 0.85
MIN_CLAUSE_CHARACTERS: Final[int] = 40
MAX_CLAUSES_TO_COMPARE: Final[int] = 8


@dataclass(slots=True)
class ClauseWarning:
    """Warning raised when two document clauses appear contradictory."""

    clause_a: str
    clause_b: str
    contradiction_score: float
    message: str


@dataclass(slots=True)
class ValidationResult:
    """Structured output returned by the coherence validator."""

    coherence_ok: bool
    warnings: list[str]
    flagged_pairs: list[ClauseWarning]
    metadata: dict[str, Any]


class CoherenceValidator:
    """Validate generated documents with an NLI cross-encoder on CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        cross_encoder: Any | None = None,
    ) -> None:
        """Store validator configuration and defer model loading until needed."""
        configured_model_path = os.getenv("NLI_MODEL_PATH", "").strip()
        self.model_name = (
            configured_model_path
            if configured_model_path and model_name == DEFAULT_NLI_MODEL
            else model_name
        )
        self.contradiction_threshold = contradiction_threshold
        self._cross_encoder = cross_encoder

    def validate_document(self, document: str) -> ValidationResult:
        """Validate one generated document and return contradiction warnings."""
        clauses = self.extract_clauses(document)
        clauses = self._select_clauses_for_validation(clauses)

        # The validator is intentionally lightweight:
        # 1. split the document into meaningful clauses/paragraphs,
        # 2. compare neighboring clauses with the NLI model,
        # 3. return warnings instead of blocking the generation pipeline.
        if len(clauses) < 2:
            return ValidationResult(
                coherence_ok=True,
                warnings=[],
                flagged_pairs=[],
                metadata={
                    "model_name": self.model_name,
                    "clauses_checked": len(clauses),
                    "pairs_checked": 0,
                },
            )

        flagged_pairs: list[ClauseWarning] = []
        pair_count = 0

        # Adjacent-clause comparison is a good MVP compromise:
        # it catches local contradictions while staying fast on CPU.
        for left_clause, right_clause in zip(clauses, clauses[1:]):
            pair_count += 1
            contradiction_score = self.score_contradiction(left_clause, right_clause)

            if contradiction_score >= self.contradiction_threshold:
                flagged_pairs.append(
                    ClauseWarning(
                        clause_a=left_clause,
                        clause_b=right_clause,
                        contradiction_score=contradiction_score,
                        message=(
                            "Contradiction potentielle detectee entre deux clauses adjacentes."
                        ),
                    )
                )

        warnings = [
            (
                "Revision requise: contradiction potentielle detectee "
                f"(score={warning.contradiction_score:.2f})."
            )
            for warning in flagged_pairs
        ]

        return ValidationResult(
            coherence_ok=not flagged_pairs,
            warnings=warnings,
            flagged_pairs=flagged_pairs,
            metadata={
                "model_name": self.model_name,
                "clauses_checked": len(clauses),
                "pairs_checked": pair_count,
                "contradiction_threshold": self.contradiction_threshold,
            },
        )

    def extract_clauses(self, document: str) -> list[str]:
        """Extract meaningful clauses from the generated document text."""
        # We first split by paragraph because generated legal/business documents
        # are usually structured section by section rather than sentence by sentence.
        raw_chunks = re.split(r"\n\s*\n+", document)
        clauses = [self._normalize_text(chunk) for chunk in raw_chunks]
        clauses = [clause for clause in clauses if len(clause) >= MIN_CLAUSE_CHARACTERS]

        # If the document is too compact and contains no blank lines, fall back to
        # a sentence-like split so the validator still has something to compare.
        if len(clauses) < 2:
            sentence_chunks = re.split(r"(?<=[\.\!\?])\s+", document)
            clauses = [self._normalize_text(chunk) for chunk in sentence_chunks]
            clauses = [clause for clause in clauses if len(clause) >= MIN_CLAUSE_CHARACTERS]

        return clauses

    def _select_clauses_for_validation(self, clauses: list[str]) -> list[str]:
        """Keep validation lightweight and reduce noise on very long outputs.

        Generated legal documents can contain many small adjacent paragraphs that
        are not true logical contradictions. Limiting validation to a smaller,
        evenly sampled subset reduces false positives while keeping the safety
        signal useful for the MVP.
        """
        if len(clauses) <= MAX_CLAUSES_TO_COMPARE:
            return clauses

        step = max(len(clauses) // MAX_CLAUSES_TO_COMPARE, 1)
        sampled_clauses = clauses[::step][:MAX_CLAUSES_TO_COMPARE]
        if clauses[-1] not in sampled_clauses:
            sampled_clauses[-1] = clauses[-1]
        return sampled_clauses

    def score_contradiction(self, clause_a: str, clause_b: str) -> float:
        """Return the contradiction probability for one pair of clauses."""
        model = self._get_cross_encoder()

        # We request probabilities so we can compare directly to the threshold.
        predictions = model.predict([(clause_a, clause_b)], apply_softmax=True)
        prediction = predictions[0]

        # Many NLI models return a list like [contradiction, entailment, neutral].
        # Instead of assuming the order, we read labels from the model config when possible.
        contradiction_index = self._get_contradiction_index(model, prediction)
        normalized_prediction = self._normalize_prediction(prediction)

        if isinstance(normalized_prediction, list):
            return float(normalized_prediction[contradiction_index])

        return float(normalized_prediction)

    def _get_cross_encoder(self) -> Any:
        """Load the NLI cross-encoder lazily."""
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                logger.exception("sentence-transformers is required for NLI validation")
                raise ImportError(
                    "sentence-transformers is required for NLI validation"
                ) from exc

            logger.info("Loading NLI validator model %s", self.model_name)
            self._cross_encoder = CrossEncoder(self.model_name, device="cpu")

        return self._cross_encoder

    def _get_contradiction_index(self, model: Any, prediction: Any) -> int:
        """Find the contradiction label index from model metadata when available."""
        normalized_prediction = self._normalize_prediction(prediction)
        if not isinstance(normalized_prediction, list):
            return 0

        config = getattr(getattr(model, "model", None), "config", None)
        id2label = getattr(config, "id2label", None)
        if isinstance(id2label, dict):
            for index, label in id2label.items():
                if "contradiction" in str(label).lower():
                    return int(index)

        # Fallback for common cross-encoder NLI ordering.
        return 0

    def _normalize_prediction(self, prediction: Any) -> list[float] | float:
        """Convert model outputs to a plain Python shape before reading scores.

        Sentence-transformers may return:
        - a Python list,
        - a tuple,
        - a numpy array,
        - or a scalar-like value.
        Normalizing here keeps the score extraction logic predictable.
        """
        if isinstance(prediction, Sequence) and not isinstance(prediction, (str, bytes)):
            return [float(item) for item in prediction]

        tolist = getattr(prediction, "tolist", None)
        if callable(tolist):
            converted = tolist()
            if isinstance(converted, list):
                return [float(item) for item in converted]
            return float(converted)

        item = getattr(prediction, "item", None)
        if callable(item):
            return float(item())

        return float(prediction)

    def _normalize_text(self, text: str) -> str:
        """Normalize whitespace before validation."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()


def validate_document(document: str) -> ValidationResult:
    """Convenience wrapper for validating one generated document."""
    return CoherenceValidator().validate_document(document)


