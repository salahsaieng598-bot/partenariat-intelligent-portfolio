"""Unit tests for the Dialogue Step 5 NLI validator."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "nli_validator.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_nli_validator",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue NLI validator module from {MODULE_PATH}")
dialogue_nli_validator = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_nli_validator
MODULE_SPEC.loader.exec_module(dialogue_nli_validator)

DEFAULT_ENTAILMENT_THRESHOLD = dialogue_nli_validator.DEFAULT_ENTAILMENT_THRESHOLD
NLIValidator = dialogue_nli_validator.NLIValidator
valider_coherence_nli = dialogue_nli_validator.valider_coherence_nli


class FakeClassifier:
    """Small fake classifier used to test NLI parsing without loading a model."""

    def __init__(self, result: object) -> None:
        """Store the fake output returned for every call."""
        self.result = result
        self.calls: list[str] = []

    def __call__(self, combined_input: str) -> object:
        """Record the input and return the preconfigured fake result."""
        self.calls.append(combined_input)
        return self.result


class TestDialogueNLIValidator(unittest.TestCase):
    """Validate warning-oriented coherence checks for dialogue offers."""

    def test_validate_coherence_returns_no_alert_when_entailment_is_high(self) -> None:
        """Coherent offers should produce a positive result without warning text."""
        classifier = FakeClassifier(
            [
                {"label": "neutral", "score": 0.05},
                {"label": "entailment", "score": 0.84},
                {"label": "contradiction", "score": 0.11},
            ]
        )
        validator = NLIValidator(classifier=classifier)

        result = validator.validate_coherence(
            secteur="logistique industrielle",
            description="Nous recherchons un distributeur pour nos services logistiques à Tanger.",
        )

        self.assertTrue(result["coherent"])
        self.assertEqual(result["entailment_score"], 0.84)
        self.assertIsNone(result["alerte"])
        self.assertIn("secteur logistique industrielle", result["premise"])
        self.assertEqual(len(classifier.calls), 1)

    def test_validate_coherence_returns_warning_when_entailment_is_below_threshold(self) -> None:
        """Incoherent offers should surface a clarification warning instead of crashing."""
        classifier = FakeClassifier(
            [
                {"label": "contradiction", "score": 0.58},
                {"label": "entailment", "score": 0.21},
                {"label": "neutral", "score": 0.21},
            ]
        )
        validator = NLIValidator(classifier=classifier)

        result = validator.validate_coherence(
            secteur="agroalimentaire",
            description="Nous developpons une plateforme ERP SaaS pour la gestion de production.",
        )

        self.assertFalse(result["coherent"])
        self.assertEqual(result["entailment_score"], 0.21)
        self.assertIn("Incohérence détectée", result["alerte"])
        self.assertEqual(result["model_name"], dialogue_nli_validator.DEFAULT_NLI_MODEL)

    def test_validator_accepts_nested_transformers_output_shape(self) -> None:
        """The parser should support nested list outputs returned by some pipelines."""
        classifier = FakeClassifier(
            [[
                {"label": "LABEL_0", "score": 0.12},
                {"label": "ENTAILMENT", "score": 0.73},
                {"label": "LABEL_2", "score": 0.15},
            ]]
        )
        validator = NLIValidator(classifier=classifier)

        result = validator.validate_coherence(
            secteur="informatique et IT",
            description="Nous cherchons un integrateur logiciel et un partenaire ERP.",
        )

        self.assertTrue(result["coherent"])
        self.assertEqual(result["entailment_score"], 0.73)

    def test_blank_inputs_raise_clear_validation_errors(self) -> None:
        """The validator should reject empty sector or description values."""
        validator = NLIValidator(classifier=FakeClassifier([]))

        with self.assertRaisesRegex(ValueError, "declared sector"):
            validator.validate_coherence(secteur="   ", description="description valide")

        with self.assertRaisesRegex(ValueError, "offer description"):
            validator.validate_coherence(secteur="industrie metallique", description="   ")

    def test_convenience_wrapper_uses_the_same_contract(self) -> None:
        """The free function should mirror the class-level validation contract."""
        original_validator_class = dialogue_nli_validator.NLIValidator

        class StubValidator:
            """Simple stub injected temporarily into the module wrapper."""

            def validate_coherence(self, secteur: str, description: str) -> dict[str, object]:
                return {
                    "coherent": True,
                    "entailment_score": DEFAULT_ENTAILMENT_THRESHOLD,
                    "alerte": None,
                    "premise": f"premise:{secteur}",
                    "hypothesis": description,
                    "model_name": "stub-model",
                }

        try:
            dialogue_nli_validator.NLIValidator = StubValidator
            result = valider_coherence_nli("textile", "description test")
        finally:
            dialogue_nli_validator.NLIValidator = original_validator_class

        self.assertEqual(result["premise"], "premise:textile")
        self.assertEqual(result["model_name"], "stub-model")


if __name__ == "__main__":
    unittest.main()
