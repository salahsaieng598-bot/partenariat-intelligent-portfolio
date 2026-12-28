"""Unit tests for the Dialogue hybrid intent router."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "intent_router.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_intent_router",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue intent router module from {MODULE_PATH}")
dialogue_intent_router = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_intent_router
MODULE_SPEC.loader.exec_module(dialogue_intent_router)

IntentRouter = dialogue_intent_router.IntentRouter


class FakeOllamaClient:
    """Tiny fake Ollama client used to exercise ambiguous classification."""

    def __init__(self, content: str, typed: bool = False) -> None:
        """Store the fake response text and whether it should be typed."""
        self.content = content
        self.typed = typed
        self.calls: list[dict[str, object]] = []

    def chat(self, model: str, messages: list[dict[str, str]]) -> object:
        """Record one call and return a dict-like or typed fake response."""
        self.calls.append({"model": model, "messages": messages})
        if self.typed:
            return SimpleNamespace(message=SimpleNamespace(content=self.content))
        return {"message": {"content": self.content}}


class FailingOllamaClient:
    """Small fake client that forces the router to use its fallback path."""

    def chat(self, model: str, messages: list[dict[str, str]]) -> object:
        """Raise a runtime error for every attempted LLM classification."""
        raise RuntimeError("Local intent model unavailable")


class TestDialogueIntentRouter(unittest.TestCase):
    """Validate rule-based and LLM-assisted intent classification."""

    def test_legal_franchise_question_stays_in_advisory(self) -> None:
        """Partner-topic legal questions should not be mistaken for offer collection."""
        router = IntentRouter()

        decision = router.classify_intent(
            message="quel est cadre juridique du franchise au maroc",
            previous_state="init",
            extracted_entities={
                "partenaire": [{"valeur": "franchise", "score": 0.82, "source": "chat"}],
            },
        )

        self.assertEqual(decision["intent"], "advisory_legal")
        self.assertEqual(decision["source"], "rule")

    def test_offer_request_routes_to_offer_building(self) -> None:
        """Direct partner-search prompts should enter the offer-building branch."""
        router = IntentRouter()

        decision = router.classify_intent(
            message="Je cherche un distributeur a Tanger.",
            previous_state="init",
            extracted_entities={
                "partenaire": [{"valeur": "distributeur", "score": 0.82, "source": "chat"}],
                "zone": [{"valeur": "Tanger", "score": 0.82, "source": "chat"}],
            },
        )

        self.assertEqual(decision["intent"], "offer_building")
        self.assertEqual(decision["source"], "rule")

    def test_confirmation_yes_is_detected_in_confirmation_state(self) -> None:
        """Explicit yes replies should be classified as confirmation acknowledgements."""
        router = IntentRouter()

        decision = router.classify_intent(
            message="Oui, je confirme.",
            previous_state="confirming",
        )

        self.assertEqual(decision["intent"], "confirm_yes")
        self.assertGreaterEqual(decision["confidence"], 0.99)

    def test_generate_doc_action_is_detected_after_complete_state(self) -> None:
        """Post-matching document requests should still route as review actions."""
        router = IntentRouter()

        decision = router.classify_intent(
            message="je veux generer un document",
            previous_state="complete",
        )

        self.assertEqual(decision["intent"], "generate_doc")
        self.assertEqual(decision["source"], "rule")

    def test_mixed_prompt_is_detected_before_the_offer_branch(self) -> None:
        """Messages combining advice and offer-building should surface as mixed intent."""
        router = IntentRouter()

        decision = router.classify_intent(
            message="Expliquez-moi un NDA et aidez-moi a trouver un distributeur a Tanger.",
            previous_state="init",
            extracted_entities={
                "partenaire": [{"valeur": "distributeur", "score": 0.82, "source": "chat"}],
                "zone": [{"valeur": "Tanger", "score": 0.82, "source": "chat"}],
            },
        )

        self.assertEqual(decision["intent"], "mixed")
        self.assertEqual(decision["source"], "rule")

    def test_complex_nda_advisory_question_stays_in_advisory(self) -> None:
        """Contract-advice questions should not be mistaken for offer building."""
        router = IntentRouter()

        decision = router.classify_intent(
            message=(
                "Je vais partager un savoir-faire technique avec un partenaire potentiel. "
                "Est-ce qu'un NDA suffit ou faut-il prévoir d'autres protections contractuelles ?"
            ),
            previous_state="init",
        )

        self.assertEqual(decision["intent"], "advisory_legal")
        self.assertEqual(decision["source"], "rule")

    def test_ambiguous_prompt_can_use_llm_fallback(self) -> None:
        """Ambiguous prompts should use the local classifier when rules are inconclusive."""
        fake_client = FakeOllamaClient(
            '{"intent":"advisory_legal","confidence":0.77,"reason":"Question de conseil general."}',
            typed=True,
        )
        router = IntentRouter(
            ollama_client=fake_client,
            enable_llm_fallback=True,
        )

        decision = router.classify_intent(
            message="j'ai un doute sur la suite",
            previous_state="init",
        )

        self.assertEqual(decision["intent"], "advisory_legal")
        self.assertEqual(decision["source"], "llm")
        self.assertEqual(len(fake_client.calls), 1)

    def test_unknown_fallback_is_returned_when_no_signal_is_strong_enough(self) -> None:
        """Messages without strong signals should remain explicit unknowns."""
        router = IntentRouter(
            ollama_client=FailingOllamaClient(),
            enable_llm_fallback=True,
        )

        decision = router.classify_intent(
            message="bonjour",
            previous_state="init",
        )

        self.assertEqual(decision["intent"], "unknown")
        self.assertEqual(decision["source"], "fallback")

    def test_freeform_refinement_in_review_routes_to_offer_building(self) -> None:
        """Free-form 'oriente/ajoute/precise...' on an active offer must patch it."""
        router = IntentRouter()
        for message in (
            "Je veux que cette offre soit orientee vers l'agroalimentaire bio",
            "Ajoute une priorite pour la rapidite de livraison",
            "Precise que le partenaire doit etre certifie ISO 22000",
            "Mets l'accent sur la couverture nationale",
        ):
            decision = router.classify_intent(message=message, previous_state="offer_review")
            self.assertEqual(
                decision["intent"], "offer_building", msg=f"message={message!r}"
            )
            self.assertEqual(decision["source"], "rule")

    def test_internal_question_marks_do_not_turn_refinements_into_advisory(self) -> None:
        """Mojibake-like replacement chars inside words must not look like legal questions."""
        router = IntentRouter()
        decision = router.classify_intent(
            message=(
                "Ajoute une priorit? pour les partenaires capables d?assurer "
                "l?int?gration sur site, la formation initiale et le support post-d?ploiement."
            ),
            previous_state="offer_review",
        )
        self.assertEqual(decision["intent"], "offer_building")
        self.assertEqual(decision["source"], "rule")

    def test_bare_modify_shortcut_still_opens_guided_modify(self) -> None:
        """The bare 'modifier l'offre' keyword keeps the guided field-selection flow."""
        router = IntentRouter()
        decision = router.classify_intent(
            message="modifier l'offre",
            previous_state="offer_review",
        )
        self.assertEqual(decision["intent"], "modify_offer")
        self.assertEqual(decision["source"], "rule")

    def test_launch_and_affirmative_in_review_still_launch_matching(self) -> None:
        """Refinement routing must not steal the search-launch / affirmative path."""
        router = IntentRouter()
        for message in (
            "lancer la recherche",
            "relance le matching",
            "relancer la recherche",
            "oui",
        ):
            decision = router.classify_intent(message=message, previous_state="offer_review")
            self.assertEqual(decision["intent"], "launch_matching", msg=f"message={message!r}")


if __name__ == "__main__":
    unittest.main()
