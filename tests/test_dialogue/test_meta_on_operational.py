"""Operational pipeline must answer meta questions naturally, not slot-fill.

Failure 4 in the chat-redesign handoff doc says the Operational assistant
should not re-ask the user for known information. Sibling failure: when the
user asks the Assistant Offre 'what can you do', the assistant must not
trigger slot-fill ('Quel est le nom de votre entreprise ?'). It must answer
naturally and leave the offer state untouched.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "dialogue_service.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_meta_on_operational", MODULE_PATH
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue service module from {MODULE_PATH}")
dialogue_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_module
MODULE_SPEC.loader.exec_module(dialogue_module)

DialogueService = dialogue_module.DialogueService


class CapturingResponseGenerator:
    """Capture every generate_response call so we can assert the chosen mode."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_response(
        self,
        mode: str,
        message_utilisateur: str = "",
        contexte_offre: Any = None,
        champs_manquants: Any = None,
        pending_question: str | None = None,
        alerts: Any = None,
        validation_nli: Any = None,
        signaux_contractuels: Any = None,
    ) -> str:
        self.calls.append(
            {
                "mode": mode,
                "message_utilisateur": message_utilisateur,
                "champs_manquants": list(champs_manquants or []),
                "pending_question": pending_question,
            }
        )
        if mode == "assistant_meta":
            return "Je peux vous aider a clarifier vos questions de partenariat B2B."
        if mode in {"collecting", "clarifying"} and pending_question:
            return pending_question
        if mode in {"collecting", "clarifying"} and champs_manquants:
            return f"Question ciblee sur {list(champs_manquants)[0]}."
        if mode == "confirming":
            return "Votre offre semble complete. Voulez-vous confirmer cette offre ?"
        return "Reponse generique."


class StaticNLIValidator:
    """Always-coherent NLI validator stub."""

    model_name = "fake-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        return {
            "coherent": True,
            "entailment_score": 0.85,
            "alerte": None,
            "model_name": self.model_name,
        }


class MetaQuestionsOnOperationalChannel(unittest.TestCase):
    """The Operational Assistant Offre handles meta naturally."""

    def _service(self) -> tuple[DialogueService, CapturingResponseGenerator]:
        generator = CapturingResponseGenerator()
        service = DialogueService(
            nli_validator=StaticNLIValidator(),
            response_generator=generator,
        )
        return service, generator

    def test_what_can_you_do_routes_to_meta_not_slot_fill(self) -> None:
        service, generator = self._service()

        result = service.process_turn(
            session_id="op-meta-en",
            message="what can you do",
        )

        self.assertEqual(result["state"], "assistant_meta")
        # No slot-fill question was asked.
        self.assertNotIn("Quel est le nom", result["reply"])
        # The generator was invoked in meta mode.
        self.assertEqual(generator.calls[-1]["mode"], "assistant_meta")
        # No downstream triggers.
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])

    def test_french_role_question_routes_to_meta(self) -> None:
        service, generator = self._service()

        result = service.process_turn(
            session_id="op-meta-fr",
            message="quel est ton role exactement",
        )

        self.assertEqual(result["state"], "assistant_meta")
        self.assertEqual(generator.calls[-1]["mode"], "assistant_meta")

    def test_meta_does_not_collect_slot_fields(self) -> None:
        """Meta turn must leave the offer dialogue_state untouched."""
        service, generator = self._service()

        result = service.process_turn(
            session_id="op-meta-untouched",
            message="how can u help me exactly",
        )

        # No champs_manquants computed because we skipped the offer flow.
        self.assertEqual(result["champs_manquants"], [])

    def test_pending_field_reply_is_not_hijacked_by_meta(self) -> None:
        """If we're already awaiting a slot answer, do NOT treat the reply as meta."""
        service, generator = self._service()

        # First turn: trigger offer collection so a pending field exists.
        service.process_turn(
            session_id="op-pending",
            message="je cherche un distributeur agroalimentaire",
        )

        # Second turn: a short reply that COULD look like meta if we were
        # careless. Because there is a pending field, the meta detector must
        # stay silent so the reply lands on the awaited slot.
        result = service.process_turn(
            session_id="op-pending",
            message="logistique",
        )

        self.assertNotEqual(result["state"], "assistant_meta")

    def test_meta_does_not_fire_when_form_payload_is_present(self) -> None:
        """A structured form submission is never meta, even with a meta-shaped text."""
        service, generator = self._service()

        result = service.process_turn(
            session_id="op-meta-form",
            message="what can you do",
            form_payload={
                "org": "Acme SARL",
                "secteur": "logistique",
                "partenaire": "distributeur",
            },
        )

        self.assertNotEqual(result["state"], "assistant_meta")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
