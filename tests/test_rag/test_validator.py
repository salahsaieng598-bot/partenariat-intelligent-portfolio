"""Unit tests for the NLI coherence validator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.rag.validator import CoherenceValidator, validate_document


class FakeCrossEncoder:
    """Small NLI stub returning deterministic contradiction scores."""

    class _FakeModel:
        """Expose a config object similar to sentence-transformers models."""

        class _FakeConfig:
            id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}

        config = _FakeConfig()

    model = _FakeModel()

    def __init__(self, outputs: list[list[float]]) -> None:
        self.outputs = outputs
        self.calls: list[list[tuple[str, str]]] = []

    def predict(self, pairs: list[tuple[str, str]], apply_softmax: bool = True) -> list[list[float]]:
        """Return queued predictions and record the requested pairs."""
        self.calls.append(pairs)
        return self.outputs[: len(pairs)]


class FakeArrayPrediction:
    """Minimal array-like object exposing `tolist()` like numpy arrays do."""

    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        """Return the underlying values as a plain Python list."""
        return self.values


class TestCoherenceValidator(unittest.TestCase):
    """Validate clause extraction and contradiction flagging."""

    def test_extract_clauses_prefers_meaningful_paragraphs(self) -> None:
        """Paragraph-sized clauses should be extracted from structured text."""
        document = (
            "Clause 1 : Les parties conviennent de proteger strictement les informations confidentielles "
            "pendant toute la duree de la relation commerciale.\n\n"
            "Clause 2 : Toute divulgation doit etre autorisee prealablement par ecrit et respecter le droit marocain."
        )
        validator = CoherenceValidator(cross_encoder=FakeCrossEncoder([[0.1, 0.8, 0.1]]))

        clauses = validator.extract_clauses(document)

        self.assertEqual(len(clauses), 2)
        self.assertIn("Clause 1", clauses[0])
        self.assertIn("Clause 2", clauses[1])

    def test_validate_document_flags_contradictions_above_threshold(self) -> None:
        """A contradiction score above the threshold should create a warning."""
        document = (
            "Le paiement doit intervenir sous 30 jours a compter de la facture emise par le fournisseur.\n\n"
            "Le paiement ne peut intervenir qu'apres 120 jours, sans aucune exception ni accord complementaire."
        )
        fake_model = FakeCrossEncoder([[0.92, 0.04, 0.04]])
        validator = CoherenceValidator(cross_encoder=fake_model, contradiction_threshold=0.65)

        result = validator.validate_document(document)

        self.assertFalse(result.coherence_ok)
        self.assertEqual(len(result.flagged_pairs), 1)
        self.assertEqual(len(result.warnings), 1)
        self.assertGreaterEqual(result.flagged_pairs[0].contradiction_score, 0.65)

    def test_validate_document_keeps_generation_non_blocking_when_ok(self) -> None:
        """A low contradiction score should keep coherence_ok true and warnings empty."""
        document = (
            "La relation est soumise au droit marocain et les parties cooperent de bonne foi.\n\n"
            "Les parties s'engagent egalement a proteger les donnees et a respecter leurs obligations contractuelles."
        )
        validator = CoherenceValidator(
            cross_encoder=FakeCrossEncoder([[0.10, 0.75, 0.15]]),
            contradiction_threshold=0.65,
        )

        result = validator.validate_document(document)

        self.assertTrue(result.coherence_ok)
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.flagged_pairs, [])

    def test_convenience_function_uses_default_validator_shape(self) -> None:
        """The module-level helper should return the expected result structure."""
        # We patch the class method lightly by using a subclass-like instance path:
        original_get_model = CoherenceValidator._get_cross_encoder

        fake_model = FakeCrossEncoder([[0.05, 0.80, 0.15]])

        def _fake_get_model(self: CoherenceValidator) -> FakeCrossEncoder:
            return fake_model

        CoherenceValidator._get_cross_encoder = _fake_get_model
        try:
            result = validate_document(
                "Premiere clause suffisamment longue pour etre validee.\n\n"
                "Deuxieme clause suffisamment longue pour etre comparee."
            )
        finally:
            CoherenceValidator._get_cross_encoder = original_get_model

        self.assertTrue(hasattr(result, "coherence_ok"))
        self.assertTrue(hasattr(result, "warnings"))
        self.assertTrue(hasattr(result, "metadata"))

    def test_score_contradiction_accepts_array_like_predictions(self) -> None:
        """Array-like model outputs should be normalized before score extraction."""
        validator = CoherenceValidator(
            cross_encoder=FakeCrossEncoder([FakeArrayPrediction([0.82, 0.10, 0.08])]),
            contradiction_threshold=0.65,
        )

        score = validator.score_contradiction("Clause A", "Clause B")

        self.assertAlmostEqual(score, 0.82)


if __name__ == "__main__":
    unittest.main()
