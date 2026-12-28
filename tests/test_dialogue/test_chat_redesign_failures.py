"""Regression tests for the chat-behavior redesign (handoff doc Failures 1-6).

These tests target the real product failures documented in
`chat_redesign_handoff_prompt.md`. They use deterministic fakes for retrieval
and LLM transport so the suite stays CPU-only and offline-friendly.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ADVISORY_PATH = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "advisory_service.py"
)
SLOT_FILLER_PATH = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "slot_filler.py"
)


def _load_module(module_name: str, source_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


advisory_module = _load_module(
    "dialogue_advisory_service_failures", ADVISORY_PATH
)
slot_filler_module = _load_module(
    "dialogue_slot_filler_failures", SLOT_FILLER_PATH
)

AdvisoryService = advisory_module.AdvisoryService
AdvisoryPassage = advisory_module.AdvisoryPassage
extract_org_candidates = slot_filler_module.extract_org_candidates
SlotFiller = slot_filler_module.SlotFiller


class RecordingResponseGenerator:
    """Capture every generate_response call to assert on the routing path."""

    def __init__(self, *, grounded_reply: str = "", meta_reply: str = "") -> None:
        self.calls: list[dict[str, Any]] = []
        self.grounded_reply = grounded_reply
        self.meta_reply = meta_reply

    def generate_response(self, **kwargs: Any) -> str:
        self.calls.append(dict(kwargs))
        mode = kwargs.get("mode")
        if mode == "assistant_meta":
            return self.meta_reply
        if mode == "advising_grounded":
            return self.grounded_reply
        if mode == "advising":
            return ""
        return ""

    def get_last_llm_diagnostic(self) -> None:
        return None


class FakeRetriever:
    """Retriever stub that returns a single predictable passage."""

    def __init__(self) -> None:
        self.retrieve_calls: list[str] = []

    def retrieve_bundle(self, question: str, top_k: int = 3) -> Any:
        self.retrieve_calls.append(question)
        return type(
            "FakeRetrievalResult",
            (),
            {
                "passages": (
                    AdvisoryPassage(
                        title="Distribution au Maroc",
                        excerpt="Le contrat de distribution repose sur la liberte contractuelle.",
                        source="seed_distribution",
                        topic="distribution",
                    ),
                ),
                "source_mode": "local_seed",
                "best_score": 1.5,
            },
        )()

    def ensure_index(self, *, force_rebuild: bool = False) -> int:
        return 1


class MetaQuestionsBypassRetrieval(unittest.TestCase):
    """Failure 1 & 2 — meta and capability questions never hit retrieval."""

    def _process(self, message: str) -> tuple[dict[str, Any], FakeRetriever, RecordingResponseGenerator]:
        retriever = FakeRetriever()
        generator = RecordingResponseGenerator(
            meta_reply="Je suis un assistant de conseil pour vos partenariats B2B."
        )
        service = AdvisoryService(retriever=retriever, response_generator=generator)
        result = service.process_turn("session-meta", message)
        return result, retriever, generator

    def test_french_role_question_bypasses_retrieval(self) -> None:
        result, retriever, generator = self._process("Quel est ton role exactement ?")
        self.assertEqual(result["source_mode"], "assistant_meta_llm")
        self.assertEqual(len(retriever.retrieve_calls), 0)
        self.assertTrue(
            any(call.get("mode") == "assistant_meta" for call in generator.calls)
        )

    def test_english_capability_question_bypasses_retrieval(self) -> None:
        result, retriever, generator = self._process(
            "how can u help me exactly what are u're utilities?"
        )
        self.assertEqual(result["source_mode"], "assistant_meta_llm")
        self.assertEqual(len(retriever.retrieve_calls), 0)
        self.assertTrue(
            any(call.get("mode") == "assistant_meta" for call in generator.calls)
        )

    def test_short_capability_question_does_not_dump_legal_corpus(self) -> None:
        result, retriever, _ = self._process("what can u do")
        self.assertEqual(result["source_mode"], "assistant_meta_llm")
        self.assertEqual(len(retriever.retrieve_calls), 0)


class BroadConcernTriggersClarification(unittest.TestCase):
    """Failure 3 — broad partnership concerns ask for clarification, no corpus dump."""

    def test_french_concern_produces_clarification(self) -> None:
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=RecordingResponseGenerator(),
        )
        result = service.process_turn(
            "session-concern",
            "j'ai des concerns a propos un partenariat prevu",
        )
        self.assertEqual(result["source_mode"], "clarification")
        self.assertEqual(len(retriever.retrieve_calls), 0)
        self.assertIn("confidentialite", result["reply"].lower())


class GreetingsRobustToTypos(unittest.TestCase):
    """Failure (screenshot) — 'comment ca passe' must not retrieve legal corpus."""

    def test_typo_greeting_is_treated_as_smalltalk(self) -> None:
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=RecordingResponseGenerator(),
        )
        result = service.process_turn(
            "session-greet",
            "Bonjour comment ca passe aujourd'hui",
        )
        self.assertEqual(result["source_mode"], "smalltalk")
        self.assertEqual(len(retriever.retrieve_calls), 0)

    def test_english_greeting_is_treated_as_smalltalk(self) -> None:
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=RecordingResponseGenerator(),
        )
        result = service.process_turn("session-greet-en", "hey, how are you ?")
        self.assertEqual(result["source_mode"], "smalltalk")
        self.assertEqual(len(retriever.retrieve_calls), 0)


class GroundedLLMIsPrimaryAdvisoryPath(unittest.TestCase):
    """Failure 4 & 5 — when LLM is available, grounded synthesis is the answer."""

    def test_grounded_llm_reply_wins_over_template(self) -> None:
        """When the LLM produces a reply, the deterministic template is never used."""
        retriever = FakeRetriever()
        natural_reply = (
            "Au Maroc, le contrat de distribution n'a pas de regime unique : "
            "il combine le droit commun des contrats et le Code de commerce."
        )
        generator = RecordingResponseGenerator(grounded_reply=natural_reply)
        service = AdvisoryService(retriever=retriever, response_generator=generator)

        result = service.process_turn(
            "session-grounded",
            "Quel est le cadre juridique de la distribution au Maroc ?",
        )

        self.assertEqual(result["reply"], natural_reply)
        self.assertEqual(result["source_mode"], "local_seed_llm")
        # The deterministic template would emit "En bref" / "Points cles".
        self.assertNotIn("**En bref**", result["reply"])
        self.assertNotIn("**Points cles**", result["reply"])

    def test_template_only_used_when_llm_returns_empty(self) -> None:
        """If the LLM cannot answer, fall through to the template as last resort."""
        retriever = FakeRetriever()
        generator = RecordingResponseGenerator(grounded_reply="")  # LLM silent
        service = AdvisoryService(retriever=retriever, response_generator=generator)

        result = service.process_turn(
            "session-grounded-empty",
            "Quel est le cadre juridique de la distribution au Maroc ?",
        )
        # The reply still exists and is sourced from the deterministic template.
        self.assertTrue(result["reply"])
        self.assertEqual(result["source_mode"], "deterministic_template")


class OperationalSlotExtractionImprovements(unittest.TestCase):
    """Failure 6 — assistant must extract obvious info already in the message."""

    def test_brand_followed_by_legal_form_is_extracted(self) -> None:
        candidates = extract_org_candidates(
            "TransAtlas Logistics SARL recherche un distributeur agroalimentaire."
        )
        self.assertTrue(
            any("TransAtlas Logistics" in candidate for candidate in candidates),
            f"Expected the brand to be extracted, got: {candidates}",
        )

    def test_brand_in_natural_pitch_is_extracted(self) -> None:
        candidates = extract_org_candidates(
            "TransAtlas Logistics est une PME marocaine de transport routier."
        )
        self.assertTrue(
            any("TransAtlas Logistics" in candidate for candidate in candidates),
            f"Expected the brand to be extracted, got: {candidates}",
        )

    def test_rich_message_extracts_multiple_entities(self) -> None:
        filler = SlotFiller()
        result = filler.fill_slots(
            message=(
                "TransAtlas Logistics SARL, une PME basee a Tanger, cherche un "
                "distributeur agroalimentaire pour 3 ans avec un budget de 12000000 MAD."
            )
        )
        entities = result["entites_validees"]
        self.assertTrue(entities.get("org"), "org should be extracted")
        self.assertTrue(entities.get("zone"), "zone should be extracted")
        self.assertTrue(entities.get("partenaire"), "partenaire should be extracted")
        self.assertTrue(entities.get("duree"), "duree should be extracted")
        self.assertTrue(entities.get("montant"), "montant should be extracted")


if __name__ == "__main__":  # pragma: no cover - manual entry point
    unittest.main()
