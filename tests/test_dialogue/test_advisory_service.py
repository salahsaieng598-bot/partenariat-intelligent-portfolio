"""Unit tests for the read-only pedagogical advisory service."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "advisory_service.py"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_advisory_service",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Advisory service module from {MODULE_PATH}")
advisory_service_module = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = advisory_service_module
MODULE_SPEC.loader.exec_module(advisory_service_module)

AdvisoryService = advisory_service_module.AdvisoryService
AdvisoryPassage = advisory_service_module.AdvisoryPassage


class FakeRetriever:
    """Small fake retriever that returns deterministic advisory passages."""

    def __init__(self) -> None:
        """Track warm-up calls for assertions."""
        self.ensure_index_calls: list[bool] = []
        self.retrieve_calls: list[tuple[str, int]] = []

    def retrieve_bundle(self, question: str, top_k: int = 3) -> Any:
        """Return a deterministic retrieval bundle for one advisory question."""
        self.retrieve_calls.append((question, top_k))
        return type(
            "FakeRetrievalResult",
            (),
            {
                "passages": (
                    AdvisoryPassage(
                        title="Quand recommander un NDA",
                        excerpt="Un NDA est utile avant l'echange d'informations sensibles.",
                        source="seed_nda",
                        topic="nda",
                    ),
                ),
                "source_mode": "local_seed",
                "best_score": 1.8,
            },
        )()

    def ensure_index(self, *, force_rebuild: bool = False) -> int:
        """Return a deterministic chunk count for warm-up tests."""
        self.ensure_index_calls.append(force_rebuild)
        return 7


class FakeResponseGenerator:
    """Small fake response generator that avoids LLM dependencies."""

    def __init__(
        self,
        grounded_reply: str = "",
        advising_reply: str = "",
    ) -> None:
        """Store the last generation kwargs for assertions.

        Args:
            grounded_reply: What the LLM returns for mode="advising_grounded".
            advising_reply: What the LLM returns for the generic mode="advising"
                fallback. Defaults to empty so the deterministic template path
                is exercised by tests that assert on template wording. Tests
                that specifically want to validate the llm_fallback branch
                should pass a non-empty value.
        """
        self.calls: list[dict[str, Any]] = []
        self.grounded_reply = grounded_reply
        self.advising_reply = advising_reply

    def generate_response(self, **kwargs: Any) -> str:
        """Return a deterministic advisory reply."""
        self.calls.append(dict(kwargs))
        if kwargs.get("mode") == "assistant_meta":
            return "Je peux vous aider a comprendre les partenariats B2B et a clarifier vos questions avant de passer a l'action."
        if kwargs.get("mode") == "advising_grounded":
            return self.grounded_reply
        return self.advising_reply

    def get_last_llm_diagnostic(self) -> dict[str, Any]:
        """Return a deterministic diagnostics payload."""
        return {"provider": "fake", "mode": "advising"}


class TestAdvisoryService(unittest.TestCase):
    """Validate the read-only pedagogical advisory service."""

    def test_process_turn_returns_advisory_shape(self) -> None:
        """The service should return reply, sources, and a recommended next step."""
        response_generator = FakeResponseGenerator()
        service = AdvisoryService(
            retriever=FakeRetriever(),
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-1",
            message="Faut-il un NDA avant une LOI ?",
        )

        self.assertEqual(response["session_id"], "advisory-session-1")
        self.assertEqual(response["mode"], "advising")
        self.assertEqual(response["source_mode"], "local_seed_scenario_guided")
        self.assertIn("NDA", response["reply"])
        self.assertIn("LOI", response["reply"])
        self.assertIn("**En bref**", response["reply"])
        self.assertIn("**Sequence conseillee**", response["reply"])
        self.assertEqual(response["sources"][0]["topic"], "nda")
        self.assertIn("Assistant Offre", response["recommended_next_step"])
        self.assertEqual(len(response_generator.calls), 0)

    def test_process_turn_rejects_blank_inputs(self) -> None:
        """Blank session ids and questions should fail fast."""
        service = AdvisoryService(
            retriever=FakeRetriever(),
            response_generator=FakeResponseGenerator(),
        )

        with self.assertRaisesRegex(ValueError, "session_id"):
            service.process_turn(session_id="   ", message="Bonjour")
        with self.assertRaisesRegex(ValueError, "advisory message"):
            service.process_turn(session_id="advisory-session-2", message="   ")

    def test_process_turn_uses_llm_fallback_when_retrieval_has_no_passages(self) -> None:
        """The service should fall back to the LLM path when retrieval finds nothing useful."""
        empty_retriever = type(
            "EmptyRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "EmptyRetrievalResult",
                        (),
                        {
                            "passages": (),
                            "source_mode": "none",
                            "best_score": 0.0,
                        },
                    )()
                )
            },
        )()
        response_generator = FakeResponseGenerator(
            advising_reply="Pour cadrer la gouvernance, definissez clairement le pilotage, les decisions partagees et les indicateurs."
        )
        service = AdvisoryService(
            retriever=empty_retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-3",
            message="Comment organiser la gouvernance d'un partenariat ?",
        )

        self.assertEqual(response["source_mode"], "llm_fallback")
        self.assertEqual(len(response_generator.calls), 1)

    def test_process_turn_prefers_grounded_llm_when_retrieval_returns_passages(self) -> None:
        """The normal RAG path should be retrieval followed by a grounded LLM answer."""
        distribution_retriever = type(
            "DistributionRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "DistributionRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Le cadre juridique du contrat de distribution au Maroc",
                                    excerpt="Le contrat de distribution repose sur la liberte contractuelle et le droit commercial.",
                                    source="partenariats/distribution__contrat_cadre_juridique_maroc.pdf#page=2",
                                    topic="distribution",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 8.8,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 1),
            },
        )()
        response_generator = FakeResponseGenerator(
            grounded_reply="Au Maroc, le contrat de distribution repose surtout sur le droit commun des contrats, le droit commercial et les clauses negociees entre les parties."
        )
        service = AdvisoryService(
            retriever=distribution_retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-grounded-llm",
            message="Quel est le cadre juridique d'un contrat de distribution au Maroc ?",
        )

        self.assertEqual(response["source_mode"], "local_rag_llm")
        self.assertIn("distribution", response["reply"].lower())
        self.assertEqual(response_generator.calls[0]["mode"], "advising_grounded")
        self.assertIn("advisory_passages", response_generator.calls[0]["contexte_offre"])
        self.assertTrue(response_generator.calls[0]["contexte_offre"]["advisory_passages"])

    def test_warm_index_delegates_to_the_retriever(self) -> None:
        """Warm-up should preload the advisory retriever before user traffic."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        chunk_count = service.warm_index(force_rebuild=True)

        self.assertEqual(chunk_count, 7)
        self.assertEqual(retriever.ensure_index_calls, [True])

    def test_process_turn_builds_thematic_nda_answer_without_llm(self) -> None:
        """NDA questions should return a synthesized legal checklist instead of a raw excerpt."""
        nda_retriever = type(
            "NDARetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "NdaRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Clause de confidentialite et accords cadres",
                                    excerpt="1- LA CLAUSE DE CONFIDENTIALITE Une clause de confidentialite impose une obligation de discretion.",
                                    source="confidentialite/confidentialite__clauses_et_accords_cadres.pdf#page=1",
                                    topic="confidentialite",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 9.4,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 3),
            },
        )()
        response_generator = FakeResponseGenerator()
        service = AdvisoryService(
            retriever=nda_retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-nda",
            message="Que faut-il prevoir dans un NDA ?",
        )

        self.assertIn("definition des informations confidentielles", response["reply"].lower())
        self.assertIn("restitution ou destruction", response["reply"].lower())
        self.assertIn("**Points cles**", response["reply"])
        # Cascade: grounded LLM → advising LLM → deterministic template.
        self.assertEqual(len(response_generator.calls), 2)
        self.assertEqual(response_generator.calls[0]["mode"], "advising_grounded")
        self.assertEqual(response_generator.calls[1]["mode"], "advising")

    def test_process_turn_builds_thematic_secret_affaires_answer(self) -> None:
        """Secret des affaires questions should return a practical protection answer."""
        secret_retriever = type(
            "SecretRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "SecretRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="La protection penale du secret des affaires",
                                    excerpt="المجلة الإلكترونية ... secret des affaires ...",
                                    source="confidentialite/secret_affaires__protection_penale_maroc.pdf#page=1",
                                    topic="secret_affaires",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 8.7,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 2),
            },
        )()
        service = AdvisoryService(
            retriever=secret_retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-secret",
            message="Comment proteger le secret des affaires lors de negociations avec un partenaire ?",
        )

        self.assertIn("signer un nda", response["reply"].lower())
        self.assertIn("marquer les documents confidentiels", response["reply"].lower())
        self.assertIn("**Vigilance**", response["reply"])

    def test_process_turn_builds_comparison_answer_for_nda_vs_clause(self) -> None:
        """Comparison questions should explain the distinction, not restate only one concept."""
        comparison_retriever = type(
            "ComparisonRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "ComparisonRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Clause de confidentialite et accords cadres",
                                    excerpt="Une clause de confidentialite peut etre integree dans un contrat plus large.",
                                    source="confidentialite/confidentialite__clauses_et_accords_cadres.pdf#page=1",
                                    topic="confidentialite",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 8.3,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 1),
            },
        )()
        service = AdvisoryService(
            retriever=comparison_retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-comparison",
            message="Quelle difference entre une clause de confidentialite et un NDA ?",
        )

        self.assertIn("accord autonome", response["reply"].lower())
        self.assertIn("contrat plus large", response["reply"].lower())
        self.assertIn("**Difference principale**", response["reply"])
        self.assertEqual(response["source_mode"], "local_rag_comparison_guided")

    def test_process_turn_builds_comparison_answer_for_offer_vs_pourparlers_vs_accord(self) -> None:
        """Precontractual comparison questions should be answered explicitly, not clarified away."""
        precontractual_retriever = type(
            "PrecontractualRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "PrecontractualRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Les obligations precontractuelles et contractuelles au Maroc",
                                    excerpt="La phase precontractuelle couvre les pourparlers, l'offre et certains accords preparatoires.",
                                    source="guides/precontractuel__obligations_precontractuelles_contractuelles_maroc_2009.txt#section=1",
                                    topic="precontractuel",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 8.1,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 1),
            },
        )()
        service = AdvisoryService(
            retriever=precontractual_retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-precontractual-comparison",
            message="Quelle difference entre offre, invitation a entrer en pourparlers et accord de principe ?",
        )

        self.assertEqual(response["source_mode"], "local_rag_comparison_guided")
        self.assertIn("pourparlers", response["reply"].lower())
        self.assertIn("accord de principe", response["reply"].lower())
        self.assertIn("**Difference principale**", response["reply"])

    def test_process_turn_builds_scenario_guidance_for_nda_refusal(self) -> None:
        """A refusal to sign an NDA should trigger a cautious scenario-guided answer."""
        service = AdvisoryService(
            retriever=FakeRetriever(),
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-nda-refusal",
            message="Mon partenaire refuse de signer un NDA, que faire ?",
        )

        self.assertEqual(response["source_mode"], "local_seed_scenario_guided")
        self.assertIn("ralentir l'echange", response["reply"].lower())
        self.assertIn("version plus ciblee", response["reply"].lower())
        self.assertIn("**Que faire**", response["reply"])

    def test_process_turn_builds_scenario_guidance_for_sensitive_specs_to_subcontractor(self) -> None:
        """Sensitive technical specs sent to a subcontractor need a layered protection answer."""
        subcontractor_retriever = type(
            "SubcontractorRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "SubcontractorRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Sous-traitance au Maroc - types et clauses essentielles",
                                    excerpt="Le contrat de sous-traitance doit cadrer le cahier des charges, la confidentialite et la responsabilite.",
                                    source="partenariats/sous_traitance__types_et_clauses_essentielles_2024.txt#section=2",
                                    topic="sous_traitance",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 7.9,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 1),
            },
        )()
        service = AdvisoryService(
            retriever=subcontractor_retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-specs-subcontractor",
            message="Comment proteger des specs sensibles envoyees a un sous-traitant ?",
        )

        self.assertEqual(response["source_mode"], "local_rag_scenario_guided")
        self.assertIn("usage des specifications", response["reply"].lower())
        self.assertIn("propriete intellectuelle", response["reply"].lower())
        self.assertIn("**Protections a prevoir**", response["reply"])

    def test_process_turn_builds_when_to_use_answer_for_exclusivite(self) -> None:
        """When-to-use questions should produce practical use cases for exclusivity."""
        exclusivite_retriever = type(
            "ExclusiviteRetriever",
            (),
            {
                "retrieve_bundle": staticmethod(
                    lambda question, top_k=3: type(
                        "ExclusiviteRetrievalResult",
                        (),
                        {
                            "passages": (
                                AdvisoryPassage(
                                    title="Distribution exclusive et droit de la concurrence",
                                    excerpt="Le contrat d'exclusivite d'approvisionnement est caracterise par la duree de la clause d'exclusivite.",
                                    source="partenariats/distribution__distribution_exclusive_cadre_juridique.pdf#page=1",
                                    topic="distribution",
                                ),
                            ),
                            "source_mode": "local_rag",
                            "best_score": 7.9,
                        },
                    )()
                ),
                "ensure_index": staticmethod(lambda force_rebuild=False: 1),
            },
        )()
        service = AdvisoryService(
            retriever=exclusivite_retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-exclusivite",
            message="Quand utiliser une exclusivite territoriale ?",
        )

        self.assertIn("**Cas typiques**", response["reply"])
        self.assertIn("zone precise", response["reply"].lower())
        self.assertIn("objectifs minimaux", response["reply"].lower())

    def test_process_turn_bypasses_retrieval_for_smalltalk(self) -> None:
        """A greeting should not trigger the legal corpus and should return a clean intro."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-greeting",
            message="Bonjour comment ca se passe aujourd'hui ?",
        )

        self.assertEqual(response["source_mode"], "smalltalk")
        self.assertEqual(response["sources"], [])
        self.assertIn("ca va bien merci", response["reply"].lower())
        self.assertIn("questions juridiques", response["reply"].lower())
        self.assertIn("assistant offre", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])

    def test_process_turn_treats_casual_slang_greeting_as_smalltalk(self) -> None:
        """Casual greetings should stay conversational and not hit retrieval."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-greeting-slang",
            message="Wech frere",
        )

        self.assertEqual(response["source_mode"], "smalltalk")
        self.assertEqual(response["sources"], [])
        self.assertIn("je vous ecoute", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])

    def test_process_turn_answers_role_question_without_retrieval(self) -> None:
        """Meta questions about the assistant role should bypass retrieval and use the meta reply path."""
        retriever = FakeRetriever()
        response_generator = FakeResponseGenerator()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-role",
            message="Quel est ton role exactement ?",
        )

        self.assertEqual(response["source_mode"], "assistant_meta_llm")
        self.assertEqual(response["sources"], [])
        self.assertIn("partenariats b2b", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])
        self.assertEqual(response_generator.calls[0]["mode"], "assistant_meta")

    def test_process_turn_answers_capability_question_without_retrieval(self) -> None:
        """Meta capability questions should bypass retrieval and use the meta reply path."""
        retriever = FakeRetriever()
        response_generator = FakeResponseGenerator()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-capabilities",
            message="Quels types de question vous pouvez repondre ?",
        )

        self.assertEqual(response["source_mode"], "assistant_meta_llm")
        self.assertEqual(response["sources"], [])
        self.assertIn("partenariats b2b", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])
        self.assertEqual(response_generator.calls[0]["mode"], "assistant_meta")

    def test_process_turn_answers_english_capability_question_without_retrieval(self) -> None:
        """English meta capability questions should also bypass retrieval."""
        retriever = FakeRetriever()
        response_generator = FakeResponseGenerator()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=response_generator,
        )

        response = service.process_turn(
            session_id="advisory-session-capabilities-en",
            message="how can u help me exactly what are u're utilities?",
        )

        self.assertEqual(response["source_mode"], "assistant_meta_llm")
        self.assertEqual(response["sources"], [])
        self.assertIn("partenariats b2b", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])
        self.assertEqual(response_generator.calls[0]["mode"], "assistant_meta")

    def test_process_turn_requests_clarification_for_vague_help_message(self) -> None:
        """A conversational bridge should ask for the real subject instead of retrieving law excerpts."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-clarification-1",
            message="J'ai une question qui me gene",
        )

        self.assertEqual(response["source_mode"], "clarification")
        self.assertEqual(response["sources"], [])
        self.assertIn("dites-moi simplement", response["reply"].lower())
        self.assertIn("nda", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])

    def test_process_turn_requests_empathic_clarification_for_broad_partnership_concern(self) -> None:
        """A broad concern about a partnership should invite the user to open up instead of retrieving corpus passages."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-clarification-concern",
            message="j'ai des concerns a propos une partenariat prevu",
        )

        self.assertEqual(response["source_mode"], "clarification")
        self.assertEqual(response["sources"], [])
        self.assertIn("je comprends", response["reply"].lower())
        self.assertIn("confidentialite des echanges", response["reply"].lower())
        self.assertIn("fiabilite du partenaire", response["reply"].lower())
        self.assertIn("sortie du partenariat", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])

    def test_process_turn_uses_contextual_follow_up_after_broad_partnership_concern(self) -> None:
        """A short follow-up after a broad concern should use the pending scenario instead of retrieval."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        first_response = service.process_turn(
            session_id="advisory-session-concern-follow-up",
            message="j'ai des concerns a propos une partenariat prevu",
        )
        second_response = service.process_turn(
            session_id="advisory-session-concern-follow-up",
            message="la confidentialite surtout",
        )

        self.assertEqual(first_response["source_mode"], "clarification")
        self.assertEqual(second_response["source_mode"], "contextual_follow_up")
        self.assertEqual(second_response["sources"], [])
        self.assertIn("confidentialite", second_response["reply"].lower())
        self.assertIn("avant d'echanger des documents", second_response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])

    def test_process_turn_requests_clarification_for_underspecified_question(self) -> None:
        """An incomplete legal question should ask for the target document or clause."""
        retriever = FakeRetriever()
        service = AdvisoryService(
            retriever=retriever,
            response_generator=FakeResponseGenerator(),
        )

        response = service.process_turn(
            session_id="advisory-session-clarification-2",
            message="Que faut-il prevoir ?",
        )

        self.assertEqual(response["source_mode"], "clarification")
        self.assertEqual(response["sources"], [])
        self.assertIn("dans quel document", response["reply"].lower())
        self.assertEqual(retriever.retrieve_calls, [])


if __name__ == "__main__":
    unittest.main()
