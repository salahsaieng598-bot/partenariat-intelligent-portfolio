"""Unit tests for the Dialogue Step 7 response generator."""

from __future__ import annotations

import importlib.util
import os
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
    / "response_generator.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_response_generator",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue response generator module from {MODULE_PATH}")
dialogue_response_generator = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_response_generator
MODULE_SPEC.loader.exec_module(dialogue_response_generator)

DEFAULT_QUESTIONS_BANK_PATH = dialogue_response_generator.DEFAULT_QUESTIONS_BANK_PATH
ResponseGenerator = dialogue_response_generator.ResponseGenerator


class FakeOllamaClient:
    """Small fake Ollama client used to validate prompt-based replies."""

    def __init__(self, content: str) -> None:
        """Store the content returned by the fake `chat` method."""
        self.content = content
        self.calls: list[dict[str, object]] = []

    def chat(self, model: str, messages: list[dict[str, str]]) -> dict[str, object]:
        """Record the call and return a simple Ollama-like payload."""
        self.calls.append({"model": model, "messages": messages})
        return {"message": {"content": self.content}}


class FailingOllamaClient:
    """Fake Ollama client that raises to exercise fallback behavior."""

    def chat(self, model: str, messages: list[dict[str, str]]) -> dict[str, object]:
        """Raise a runtime error every time the generator calls the client."""
        raise RuntimeError("Ollama indisponible")


class FakeTypedOllamaClient:
    """Fake Ollama client that mimics the attribute-based runtime response shape."""

    def __init__(self, content: str) -> None:
        """Store the content returned by the fake typed response."""
        self.content = content

    def chat(self, model: str, messages: list[dict[str, str]]) -> object:
        """Return a typed object with `message.content` instead of a dict."""
        return SimpleNamespace(
            model=model,
            message=SimpleNamespace(content=self.content),
        )


class TestDialogueResponseGenerator(unittest.TestCase):
    """Validate response generation for the current dialogue context."""

    def setUp(self) -> None:
        """Create one generator instance with the real local question bank."""
        self.generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
        )

    def test_generator_reads_model_name_from_environment_at_instantiation_time(self) -> None:
        """The runtime model should honor env vars present when the service starts."""
        env_names = ["DIALOGUE_LLM_MODEL", "LLM_MODEL", "DIALOGUE_OLLAMA_MODEL"]
        original_values = {name: os.environ.get(name) for name in env_names}

        try:
            os.environ.pop("DIALOGUE_LLM_MODEL", None)
            os.environ.pop("DIALOGUE_OLLAMA_MODEL", None)
            os.environ["LLM_MODEL"] = "meta/llama-3.1-8b-instruct"

            generator = ResponseGenerator(
                questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
                ollama_client=FakeOllamaClient("Reponse de test."),
            )

            self.assertEqual(generator.model_name, "meta/llama-3.1-8b-instruct")
        finally:
            for name, value in original_values.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_get_question_for_field_reads_the_static_question_bank(self) -> None:
        """A missing field should map to its predefined French question."""
        question = self.generator.get_question_for_field("secteur")

        self.assertIn("secteur", question.lower())
        self.assertTrue(question.endswith("?"))

    def test_collecting_mode_uses_the_first_missing_field_question(self) -> None:
        """Collection turns should ask exactly one targeted follow-up question."""
        reply = self.generator.generate_response(
            mode="collecting",
            champs_manquants=["zone", "partenaire"],
        )

        self.assertIn("zone", reply.lower())
        self.assertNotIn("partenaire recherchez-vous", reply.lower())

    def test_clarifying_mode_can_prefix_alerts_before_the_question(self) -> None:
        """Warnings should appear as a short prefix before the next question."""
        reply = self.generator.generate_response(
            mode="clarifying",
            champs_manquants=["taille"],
            alerts=["La taille fournie semble imprécise."],
        )

        self.assertIn("Point à clarifier", reply)
        self.assertIn("taille approximative", reply)

    def test_confirming_mode_includes_nli_warning_when_present(self) -> None:
        """Confirmation replies should surface a coherence warning if needed."""
        reply = self.generator.generate_response(
            mode="confirming",
            validation_nli={
                "coherent": False,
                "alerte": "Incohérence détectée entre le secteur et la description.",
            },
        )

        self.assertIn("Incohérence détectée", reply)
        self.assertIn("Voulez-vous confirmer", reply)

    def test_nda_mode_proposes_nda_when_confidentiality_is_detected(self) -> None:
        """NDA proposal replies should explicitly offer NDA preparation."""
        reply = self.generator.generate_response(
            mode="nda_proposed",
            signaux_contractuels={"nda_required": True},
        )

        self.assertIn("NDA", reply)
        self.assertIn("préparer", reply)

    def test_advising_mode_uses_the_injected_ollama_client(self) -> None:
        """Non-glossary advisory turns should call Ollama and return its content."""
        fake_client = FakeOllamaClient(
            "Les principaux risques sont la confidentialité, les responsabilités et la gouvernance."
        )
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="Quels risques faut-il anticiper dans un partenariat ?",
            contexte_offre={"entites_validees": {}},
        )

        self.assertIn("principaux risques", reply)
        self.assertEqual(len(fake_client.calls), 1)
        self.assertEqual(fake_client.calls[0]["model"], dialogue_response_generator.DEFAULT_OLLAMA_MODEL)

    def test_advising_mode_prompt_answers_before_collecting(self) -> None:
        """Advisory prompts should forbid offer-building assumptions by default."""
        fake_client = FakeOllamaClient("Une exclusivité réserve certains droits à une partie.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=True,
        )

        generator.generate_response(
            mode="advising",
            message_utilisateur="Quels risques faut-il anticiper dans un partenariat ?",
            contexte_offre={"entites_validees": {}},
        )

        self.assertEqual(len(fake_client.calls), 1)
        messages = fake_client.calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Réponds d'abord directement à la question posée", messages[1]["content"])
        self.assertIn("Ne suppose pas que l'utilisateur est déjà en train de préparer une offre", messages[1]["content"])
        self.assertIn("Ne pose pas de question de suivi par défaut", messages[1]["content"])
        self.assertIn("Ne fais jamais référence à des clés techniques", messages[1]["content"])
        self.assertIn("Quels risques faut-il anticiper dans un partenariat ?", messages[1]["content"])

    def test_advising_mode_uses_direct_nda_definition_without_ollama(self) -> None:
        """Common NDA definition questions should return a deterministic local answer."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="C'est quoi un NDA ?",
        )

        self.assertIn("accord de confidentialité", reply)
        self.assertNotIn("nda_required", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_requests_context_for_ambiguous_sigles(self) -> None:
        """Ambiguous acronym comparisons should not trigger invented legal definitions."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="quelle est la difference entre cps et cdc",
        )

        self.assertIn("sigles", reply.lower())
        self.assertIn("contexte", reply.lower())
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_uses_direct_distribution_legal_framework_reply(self) -> None:
        """Common Moroccan distribution-law questions should avoid unrelated NDA drift."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="quel est le cadre juridique d'un contrat de distribution au maroc",
        )

        self.assertIn("Code des obligations", reply)
        self.assertIn("Code de commerce", reply)
        self.assertNotIn("NDA", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_uses_direct_subcontracting_legal_framework_reply(self) -> None:
        """Common Moroccan subcontracting-law questions should stay broad and prudent."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="quel est cadre juridique du sous traitance au maroc",
        )

        self.assertIn("Code des obligations", reply)
        self.assertNotIn("loi n", reply.lower())
        self.assertNotIn("NDA", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_uses_direct_franchise_legal_framework_reply(self) -> None:
        """Common Moroccan franchise-law questions should stay broad and deterministic."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="quel est cadre juridique du franchise au maroc",
        )

        self.assertIn("Code des obligations", reply)
        self.assertIn("marque", reply)
        self.assertNotIn("NDA", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_uses_direct_nda_sufficiency_reply(self) -> None:
        """Common NDA-sufficiency questions should return a deterministic legal warning."""
        fake_client = FakeOllamaClient("Réponse LLM inutile ici.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur=(
                "Je vais partager un savoir-faire technique avec un partenaire potentiel. "
                "Est-ce qu'un NDA suffit ou faut-il prévoir d'autres protections contractuelles ?"
            ),
        )

        self.assertIn("souvent insuffisant", reply)
        self.assertIn("propriété intellectuelle", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_falls_back_cleanly_if_ollama_fails(self) -> None:
        """The generator should still return a usable advisory reply on local failure."""
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=FailingOllamaClient(),
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="Pouvez-vous m'aider sur une clause d'exclusivité ?",
        )

        self.assertIn("partenariats", reply)
        self.assertIn("offre", reply)
        self.assertEqual(
            generator.get_last_llm_diagnostic(),
            {
                "error": "Ollama indisponible",
                "model": dialogue_response_generator.DEFAULT_OLLAMA_MODEL,
            },
        )

    def test_advising_mode_accepts_typed_ollama_responses(self) -> None:
        """Typed Ollama responses should be parsed without falling back."""
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=FakeTypedOllamaClient(
                "Une clause de gouvernance définit les règles de pilotage du partenariat."
            ),
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="Comment organiser la gouvernance d'un partenariat ?",
        )

        self.assertIn("gouvernance", reply)

    def test_advising_mode_defaults_to_fast_local_fallback_when_llm_is_disabled(self) -> None:
        """Broad advisory turns should stay instant unless LLM mode is explicitly enabled."""
        fake_client = FakeOllamaClient("Réponse LLM qui ne devrait pas être appelée.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=False,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="Quels risques faut-il anticiper dans un partenariat ?",
        )

        self.assertIn("partenariats", reply)
        self.assertEqual(len(fake_client.calls), 0)


    def test_advising_mode_prefers_curated_answer_for_high_value_questions(self) -> None:
        """For NDA / distribution / franchise / etc., the curated glossary wins.

        Rationale (post chat-redesign): the curated entries are hand-authored,
        controlled, and on-message. The LLM is preferred only for questions
        that fall outside this small curated set. This matches the handoff
        doc's Failure 4: the assistant must not let the LLM hijack high-value
        questions with rigid templates or off-message content.
        """
        fake_client = FakeOllamaClient(
            "Réponse LLM moins fiable que la formule maison."
        )
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="C'est quoi un NDA ?",
        )

        # The curated glossary entry mentions "accord de confidentialité".
        self.assertIn("accord de confidentialit", reply.lower())
        # The LLM must NOT have been called for a curated-set question.
        self.assertEqual(len(fake_client.calls), 0)

    def test_advising_mode_uses_llm_for_uncurated_question(self) -> None:
        """When the question is outside the curated set, the LLM is the answer path."""
        fake_client = FakeOllamaClient(
            "Pour cadrer la gouvernance d'un partenariat, definissez les decisions partagees."
        )
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="Comment organiser la gouvernance d'un partenariat ?",
        )

        self.assertIn("gouvernance", reply.lower())
        self.assertEqual(len(fake_client.calls), 1)

    def test_advising_mode_falls_back_to_direct_legal_answer_if_llm_fails(self) -> None:
        """If the provider fails, a deterministic legal answer should still be used."""
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=FailingOllamaClient(),
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="C'est quoi un NDA ?",
        )

        self.assertIn("accord de confidentialit", reply)
        self.assertNotIn("prÃ©paration de votre offre", reply)


    def test_advising_mode_uses_direct_greeting_reply_before_the_llm(self) -> None:
        """Short greetings should stay deterministic even when advisory LLM mode is enabled."""
        fake_client = FakeOllamaClient("RÃ©ponse LLM qui ne devrait pas Ãªtre appelÃ©e.")
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
            enable_advisory_llm=True,
        )

        reply = generator.generate_response(
            mode="advising",
            message_utilisateur="hy habibi",
        )

        self.assertIn("Bonjour", reply)
        self.assertIn("NDA", reply)
        self.assertEqual(len(fake_client.calls), 0)

    def test_assistant_meta_mode_uses_llm_prompt(self) -> None:
        """Meta questions about the assistant should use a natural LLM response path."""
        fake_client = FakeOllamaClient(
            "Je suis la pour vous conseiller sur les questions juridiques, contractuelles et business autour des partenariats B2B, sans declencher d'action operationnelle depuis ce canal."
        )
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="assistant_meta",
            message_utilisateur="Quel est ton role exactement ?",
            contexte_offre={
                "assistant_role": "pedagogique",
                "assistant_meta_intent": "role",
            },
        )

        self.assertIn("partenariats b2b", reply.lower())
        self.assertEqual(len(fake_client.calls), 1)
        prompt = fake_client.calls[0]["messages"][1]["content"]
        self.assertIn("assistant_meta", prompt)
        self.assertIn("Réponds naturellement", prompt)
        self.assertIn("rôle, tes capacités ou tes limites", prompt)

    def test_complete_mode_is_action_aware_for_matching(self) -> None:
        """After a matching run the completion reply must point to the Matching space."""
        reply = self.generator.generate_response(
            mode="complete",
            contexte_offre={"matching_ran": True},
        )

        self.assertIn("Recherche lancee", reply)
        self.assertIn("espace Matching", reply)
        self.assertNotIn("prete pour la suite", reply)

    def test_complete_mode_is_action_aware_for_document(self) -> None:
        """After a document generation the reply must point to the Documents space."""
        reply = self.generator.generate_response(
            mode="complete",
            contexte_offre={"docgen_ran": True, "docgen_doc_type": "RFP"},
        )

        self.assertIn("RFP", reply)
        self.assertIn("espace Documents", reply)
        self.assertNotIn("prete pour la suite", reply)

    def test_complete_mode_combines_matching_and_document_actions(self) -> None:
        """Both a search and a document produced should each be surfaced."""
        reply = self.generator.generate_response(
            mode="complete",
            contexte_offre={"matching_ran": True, "docgen_ran": True},
        )

        self.assertIn("espace Matching", reply)
        self.assertIn("espace Documents", reply)

    def test_complete_mode_falls_back_when_no_action_ran(self) -> None:
        """With no downstream action, keep the neutral completion message."""
        reply = self.generator.generate_response(mode="complete")

        self.assertIn("prete pour la suite", reply)

    def test_advising_grounded_mode_uses_retrieved_passages_in_prompt(self) -> None:
        """Grounded advisory mode should prompt the LLM from retrieved passages."""
        fake_client = FakeOllamaClient(
            "Au vu des passages retrouves, il faut surtout cadrer les informations protegees, leur usage et la duree de l'obligation."
        )
        generator = ResponseGenerator(
            questions_bank_path=DEFAULT_QUESTIONS_BANK_PATH,
            ollama_client=fake_client,
        )

        reply = generator.generate_response(
            mode="advising_grounded",
            message_utilisateur="Que faut-il prevoir dans un NDA ?",
            contexte_offre={
                "assistant_role": "pedagogique",
                "advisory_passages": [
                    {
                        "title": "Clause de confidentialite et accords cadres",
                        "excerpt": "Une clause de confidentialite impose une obligation de discretion sur les informations partagees.",
                        "source": "confidentialite/confidentialite__clauses_et_accords_cadres.pdf#page=1",
                        "topic": "confidentialite",
                    }
                ],
            },
        )

        self.assertIn("informations protegees", reply.lower())
        self.assertEqual(len(fake_client.calls), 1)
        prompt = fake_client.calls[0]["messages"][1]["content"]
        self.assertIn("advising_grounded", prompt)
        self.assertIn("passages récupérés", prompt)
        self.assertIn("Clause de confidentialite", prompt)


if __name__ == "__main__":
    unittest.main()
