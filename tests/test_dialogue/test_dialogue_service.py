"""Unit tests for the Dialogue Step 8 LangGraph orchestration service."""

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
    "dialogue_dialogue_service",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue service module from {MODULE_PATH}")
dialogue_dialogue_service = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_dialogue_service
MODULE_SPEC.loader.exec_module(dialogue_dialogue_service)

DialogueService = dialogue_dialogue_service.DialogueService
ResponseGenerator = dialogue_dialogue_service.ResponseGenerator
IntentRouter = dialogue_dialogue_service.IntentRouter


class TestStructuredOfferFieldExtraction(unittest.TestCase):
    """Compact briefs must preserve certification/confidentiality boundaries."""

    def test_certification_stops_before_confidentiality_field(self) -> None:
        updates = dialogue_dialogue_service._extract_structured_dialogue_field_updates(
            "Certifications requises : ISO 9001. Confidentialité : oui, partage technique"
        )

        self.assertEqual(updates["certifications_requises_partenaire"], "ISO 9001")
        self.assertEqual(
            updates["confidentialite_partagee"],
            "oui, partage technique",
        )


class TestPendingDocgenFieldCapture(unittest.TestCase):
    """Long free-form answers to guided docgen questions must be captured.

    Regression for the RFP publication loop: the assistant asked "Quels
    documents les candidats doivent-ils fournir obligatoirement ?" and the
    user's full sentence (a ~27-word enumeration) was rejected by the 10-word
    direct-answer cap, so the same question repeated forever.
    """

    DOCUMENTS_ANSWER = (
        "une presentation de l'entreprise, une proposition technique, une "
        "proposition financiere, des references de projets similaires en "
        "integration ERP/MES, ainsi que les coordonnees du responsable du projet"
    )

    def _capture(self, pending_field: str, message: str) -> dict[str, str]:
        return dialogue_dialogue_service._build_pending_field_updates(
            pending_field=pending_field,
            message=message,
            form_payload=None,
            entites_validees={},
        )

    def test_long_documents_enumeration_is_captured(self) -> None:
        updates = self._capture("required_candidate_documents", self.DOCUMENTS_ANSWER)
        self.assertEqual(updates, {"required_candidate_documents": self.DOCUMENTS_ANSWER})

    def test_documents_answer_with_polite_echo_is_captured(self) -> None:
        echoed = "Les candidats doivent fournir obligatoirement : " + self.DOCUMENTS_ANSWER
        updates = self._capture("required_candidate_documents", echoed)
        self.assertEqual(updates.get("required_candidate_documents"), echoed)

    def test_prose_deadline_sentence_is_captured(self) -> None:
        message = "La date limite de soumission des candidatures est le 30 septembre 2026."
        updates = self._capture("submission_deadline", message)
        self.assertEqual(updates.get("submission_deadline"), message)

    def test_long_answer_still_rejected_for_short_identity_fields(self) -> None:
        # The 10-word protection stays in place for non-docgen scalar slots.
        rambling = " ".join(["zone"] * 25)
        updates = self._capture("zone_cible", rambling)
        self.assertEqual(updates, {})

    def test_question_replies_are_still_ignored(self) -> None:
        updates = self._capture(
            "required_candidate_documents",
            "Quels documents recommandez-vous d'exiger ?",
        )
        self.assertEqual(updates, {})


class FakeNLIValidator:
    """Small fake NLI validator that returns deterministic coherence results."""

    model_name = "fake-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        """Return a coherent result unless the description asks for incoherence."""
        if "erp" in description.lower():
            return {
                "coherent": False,
                "entailment_score": 0.21,
                "alerte": "Incohérence détectée entre le secteur et la description fournie.",
                "model_name": self.model_name,
            }

        return {
            "coherent": True,
            "entailment_score": 0.84,
            "alerte": None,
            "model_name": self.model_name,
        }


class FailingNLIValidator:
    """Fake NLI validator that simulates a local runtime failure."""

    model_name = "failing-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        """Raise a runtime error every time validation is requested."""
        raise RuntimeError("Local NLI runtime unavailable")


class FakeResponseGenerator:
    """Small fake response generator used to keep service tests offline."""

    def generate_response(
        self,
        mode: str,
        message_utilisateur: str = "",
        contexte_offre: dict[str, Any] | None = None,
        champs_manquants: list[str] | None = None,
        pending_question: str | None = None,
        alerts: list[str] | None = None,
        validation_nli: dict[str, Any] | None = None,
        signaux_contractuels: dict[str, Any] | None = None,
    ) -> str:
        """Return a deterministic short reply for each dialogue mode."""
        missing_fields = list(champs_manquants or [])
        alert_messages = list(alerts or [])
        contractual_signals = dict(signaux_contractuels or {})

        if mode == "advising":
            return "Réponse de conseil général."
        if mode in {"collecting", "clarifying"} and pending_question:
            return pending_question
        if mode in {"collecting", "clarifying"} and missing_fields:
            return f"Question ciblée sur {missing_fields[0]}."
        if mode == "clarifying" and alert_messages:
            return alert_messages[0]
        if mode == "confirming":
            return "Votre offre semble complète. Voulez-vous confirmer cette offre ?"
        if mode == "offer_review":
            return (
                "Voici le resume de votre offre. Repondez par lancer la recherche, "
                "generer un document ou modifier l'offre."
            )
        if mode == "nda_proposed":
            if contractual_signals.get("nda_required"):
                return "Des informations confidentielles ont été détectées. Souhaitez-vous préparer un NDA ?"
            return "Je peux vous aider sur les aspects contractuels sensibles."
        if mode == "complete":
            parts: list[str] = list(alert_messages)
            if contexte_offre and contexte_offre.get("matching_ran"):
                parts.append("Recherche lancee. Consultez les resultats dans l'espace Matching.")
            elif contexte_offre and contexte_offre.get("docgen_ran"):
                doc_type = str(contexte_offre.get("docgen_doc_type") or "").strip().upper()
                label = "Le document" if not doc_type else f"Le document {doc_type}"
                parts.append(f"{label} a ete genere. Retrouvez-le dans votre espace Documents.")
            else:
                parts.append("Votre offre est prête pour l'étape suivante.")
            return " ".join(parts)
        return "Pouvez-vous préciser votre besoin ?"


class FakeNERClient:
    """Small fake NER client that converts prepared context into the canonical contract."""

    def __init__(self) -> None:
        """Track calls for assertion in tests."""
        self.calls: list[tuple[str, str]] = []

    def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
        """Return a minimal canonical payload used by downstream Matching."""
        self.calls.append((offre_id, description))
        return {
            "offre_id": offre_id,
            "entites": {
                "secteur": [{"valeur": "logistique industrielle", "score": 0.91}],
                "zone": [{"valeur": "Tanger", "score": 0.92}],
                "partenaire": [{"valeur": "distributeur", "score": 0.89}],
            },
        }


class FakeMatchingClient:
    """Small fake Matching client that records the payload it receives."""

    def __init__(self) -> None:
        """Track each downstream Matching invocation."""
        self.calls: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a tiny downstream result for assertions."""
        self.calls.append(payload)
        return {"offre_id": payload["offre_id"], "nb_final": 1}


class StrictLengthNERClient:
    """Fake NER client that enforces the real service minimum text-length contract."""

    def __init__(self) -> None:
        """Track the actual description passed by the dialogue service."""
        self.calls: list[tuple[str, str]] = []

    def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
        """Reject short descriptions and return a minimal canonical payload otherwise."""
        self.calls.append((offre_id, description))
        if len(description.strip()) < 50:
            raise RuntimeError("String should have at least 50 characters")

        return {
            "offre_id": offre_id,
            "entites": {
                "secteur": [{"valeur": "industrie generale", "score": 0.91}],
                "zone": [{"valeur": "Tanger", "score": 0.92}],
                "partenaire": [{"valeur": "distributeur", "score": 0.89}],
            },
        }


class FakeDocgenClient:
    """Small fake DocGen client that records NDA context calls."""

    def __init__(self) -> None:
        """Track each downstream DocGen invocation."""
        self.calls: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Return a tiny downstream result for assertions."""
        self.calls.append(payload)
        return {"offre_id": payload["offre_id"], "doc_type": payload.get("doc_type")}


class FailingDocgenClient:
    """Fake DocGen client that simulates the local service being unavailable."""

    def __init__(self) -> None:
        """Track attempted downstream calls."""
        self.calls: list[dict[str, Any]] = []

    def __call__(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Record the payload, then fail like an unavailable local endpoint."""
        self.calls.append(payload)
        raise RuntimeError("Local request failed for Dialogue downstream endpoint")


class MisclassifyingPendingAnswerIntentRouter:
    """Wrap the real router but force one NDA follow-up answer into advisory intent."""

    def __init__(self) -> None:
        """Reuse the production rules for every turn except the targeted edge case."""
        self._delegate = IntentRouter(enable_llm_fallback=False)

    def classify_intent(
        self,
        message: str | None = None,
        form_payload: dict[str, Any] | None = None,
        previous_state: str | None = None,
        extracted_entities: dict[str, list[dict[str, Any]]] | None = None,
        known_entities: dict[str, list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Misclassify the final NDA top-up answer to validate pending-field override logic."""
        normalized_message = str(message or "").strip().lower()
        if normalized_message == "restitution ou destruction sous 15 jours":
            return {
                "intent": "advisory_legal",
                "confidence": 0.91,
                "source": "fake",
                "reason": "Forced legal-advisory misclassification for regression coverage.",
            }

        return self._delegate.classify_intent(
            message=message,
            form_payload=form_payload,
            previous_state=previous_state,
            extracted_entities=extracted_entities,
            known_entities=known_entities,
        )


class TestDialogueService(unittest.TestCase):
    """Validate LangGraph dialogue orchestration behavior for core v1 flows."""

    def test_matching_action_preempts_stuck_rfp_questionnaire(self) -> None:
        """An explicit search command must escape a paused legacy RFP flow."""
        ner_client = FakeNERClient()
        matching_client = FakeMatchingClient()
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
            docgen_client=docgen_client,
        )
        session_id = "session-rfp-preempted-by-matching"
        service.process_turn(
            session_id=session_id,
            form_payload={
                "org": "Atlas Bridge Distribution",
                "secteur": "distribution B2B de fournitures industrielles",
                "zone": "Casablanca",
                "partenaire": "fournisseur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "meme secteur",
                "certifications_requises_partenaire": "ISO 9001",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "1500000 MAD",
            },
        )
        service.state_manager.update_session(
            session_id,
            {
                "state": "clarifying",
                "pending_field": "required_candidate_documents",
                "requested_doc_type": "RFP",
                "requested_doc_mode": "OFFER_BASED",
                "docgen_pending_fields": ["required_candidate_documents"],
            },
        )

        result = service.process_turn(
            session_id=session_id,
            message="lancer la recherche",
        )
        persisted = service.state_manager.read_session(session_id)

        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_ner"])
        self.assertTrue(result["should_call_matching"])
        self.assertIsNotNone(result["matching_result"])
        self.assertFalse(result["should_call_docgen"])
        self.assertEqual(len(ner_client.calls), 1)
        self.assertEqual(len(matching_client.calls), 1)
        self.assertEqual(docgen_client.calls, [])
        self.assertIsNotNone(persisted)
        assert persisted is not None
        self.assertIsNone(persisted["pending_field"])
        self.assertIsNone(persisted["requested_doc_type"])
        self.assertIsNone(persisted["requested_doc_mode"])
        self.assertEqual(persisted["docgen_pending_fields"], [])

    def test_advisory_turn_routes_to_advising_without_downstream_triggers(self) -> None:
        """A general advisory question should stay in advisory mode."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-advice",
            message="Qu'est-ce qu'un NDA ?",
        )

        self.assertEqual(result["state"], "advising")
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])
        self.assertEqual(result["champs_manquants"], [])

    def test_partner_topic_legal_question_stays_in_advising(self) -> None:
        """A legal question about a partner model must not be misread as offer collection."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-franchise-advisory",
            message="quel est cadre juridique du franchise au maroc",
        )

        self.assertEqual(result["state"], "advising")
        self.assertEqual(result["champs_manquants"], [])
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])

    def test_complex_nda_contract_advice_stays_in_advising(self) -> None:
        """A legal advisory question about NDA sufficiency should not start offer collection."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-nda-advice",
            message=(
                "Je vais partager un savoir-faire technique avec un partenaire potentiel. "
                "Est-ce qu'un NDA suffit ou faut-il prévoir d'autres protections contractuelles ?"
            ),
        )

        self.assertEqual(result["state"], "advising")
        self.assertEqual(result["champs_manquants"], [])
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])

    def test_general_greeting_question_does_not_trigger_offer_collection(self) -> None:
        """A casual question must not become an offer because of the token `it`."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-greeting-question",
            message="Hy how is it going today?",
        )

        self.assertEqual(result["state"], "advising")
        self.assertEqual(result["champs_manquants"], [])
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])

    def test_complete_offer_in_one_message_reaches_offer_review(self) -> None:
        """A rich one-shot offer should move directly to the review-and-action step."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-one-shot",
            message=(
                "Nous sommes une entreprise de logistique industrielle a Tanger "
                "et nous recherchons un distributeur."
            ),
            form_payload={
                "org": "SARL Atlas Logistique",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )

        self.assertEqual(result["state"], "offer_review")
        self.assertEqual(result["champs_manquants"], [])
        self.assertFalse(result["should_call_ner"])
        self.assertIsNone(result["matching_payload"])
        self.assertIn("launch_matching", result["suggested_actions"])

    def test_rich_matching_brief_reaches_review_with_correct_target_zone(self) -> None:
        """A realistic matching brief should preserve the target zone and avoid extra enrichment loops."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        session_id = "session-rich-matching-brief"
        result = service.process_turn(
            session_id=session_id,
            message=(
                "Je suis Smart Automation Technology, entreprise marocaine du secteur "
                "informatique et IT basee a Tanger. Nous recherchons un distributeur "
                "B2B pour developper la commercialisation de nos solutions sur "
                "Casablanca et plus largement la region du Grand Casablanca. Nous "
                "souhaitons un partenaire actif en distribution commerciale, "
                "idealement dans le meme secteur ou un secteur proche, avec une "
                "taille moyenne a importante. La collaboration porte sur un "
                "partenariat commercial de 24 mois, avec un budget de 800 000 MAD. "
                "Aucune certification obligatoire."
            ),
        )
        snapshot = service.state_manager.read_session(session_id)
        dialogue_state = snapshot["dialogue_state"]

        self.assertEqual(result["state"], "offer_review")
        self.assertIn("Casablanca", result["review_summary"])
        self.assertIn("24 mois", result["review_summary"])
        self.assertIn("800 000 MAD", result["review_summary"])
        self.assertIn("Aucune certification obligatoire", result["review_summary"])
        self.assertEqual(dialogue_state["zone_implantation"]["value"], "Tanger")
        self.assertEqual(dialogue_state["zone_cible"]["value"], "Casablanca")
        self.assertEqual(
            dialogue_state["exigences_sectorielles_partenaire"]["value"],
            "Meme secteur ou secteur proche",
        )
        self.assertEqual(
            dialogue_state["certifications_requises_partenaire"]["value"],
            ["Aucune certification requise"],
        )
        self.assertEqual(
            dialogue_state["preference_taille_partenaire"]["value"],
            "Taille moyenne a importante",
        )
        self.assertIsNone(dialogue_state["counterparty_name"]["value"])

    def test_rich_matching_brief_can_launch_matching_after_review(self) -> None:
        """The rich brief should remain launchable and feed Matching with the corrected target zone."""
        class CasablancaNERClient:
            """Fake NER client that mirrors the corrected summary back into the contract."""

            def __init__(self) -> None:
                self.calls: list[tuple[str, str]] = []

            def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
                self.calls.append((offre_id, description))
                return {
                    "offre_id": offre_id,
                    "entites": {
                        "secteur": [{"valeur": "informatique et IT", "score": 0.91}],
                        "zone": [{"valeur": "Casablanca", "score": 0.92}],
                        "partenaire": [{"valeur": "distributeur", "score": 0.89}],
                        "certif": [],
                    },
                }

        ner_client = CasablancaNERClient()
        matching_client = FakeMatchingClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
        )

        session_id = "session-rich-matching-launch"
        first_turn = service.process_turn(
            session_id=session_id,
            message=(
                "Je suis Smart Automation Technology, entreprise marocaine du secteur "
                "informatique et IT basee a Tanger. Nous recherchons un distributeur "
                "B2B pour developper la commercialisation de nos solutions sur "
                "Casablanca et plus largement la region du Grand Casablanca. Nous "
                "souhaitons un partenaire actif en distribution commerciale, "
                "idealement dans le meme secteur ou un secteur proche, avec une "
                "taille moyenne a importante. La collaboration porte sur un "
                "partenariat commercial de 24 mois, avec un budget de 800 000 MAD. "
                "Aucune certification obligatoire."
            ),
        )
        launch_turn = service.process_turn(
            session_id=session_id,
            message="lancer la recherche",
        )

        self.assertEqual(first_turn["state"], "offer_review")
        self.assertEqual(launch_turn["state"], "complete")
        self.assertTrue(launch_turn["should_call_matching"])
        self.assertEqual(
            launch_turn["matching_payload"]["entites"]["zone"][0]["valeur"],
            "Casablanca",
        )
        self.assertEqual(
            launch_turn["matching_payload"]["entites"]["partenaire"][0]["valeur"],
            "distributeur",
        )
        self.assertEqual(launch_turn["matching_payload"]["entites"]["certif"], [])
        self.assertIn("dans la zone Casablanca", ner_client.calls[0][1])
        self.assertEqual(len(ner_client.calls), 1)
        self.assertEqual(len(matching_client.calls), 1)

    def test_offer_request_with_partial_data_routes_to_offer_collection(self) -> None:
        """An offer request with only partner type and zone should ask for the missing sector."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-offer-intent",
            message="Je cherche un distributeur a Tanger.",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertEqual(result["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertFalse(result["should_call_ner"])
        self.assertFalse(result["should_call_matching"])
        self.assertIn("nom de votre entreprise", result["reply"].lower())

    def test_offer_request_with_question_mark_still_routes_to_offer_collection(self) -> None:
        """A real partner search framed as a question must still enter collection."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-offer-question-mark",
            message="Je cherche un distributeur a Tanger ?",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertEqual(result["champs_manquants"], ["org_name", "secteur_activite"])

    def test_offer_preparation_request_routes_to_offer_collection(self) -> None:
        """A direct request to prepare a partnership offer must stay operational."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-offer-preparation",
            message="Je veux preparer une offre de partenariat",
        )

        self.assertIn(result["state"], {"collecting", "clarifying"})
        self.assertNotEqual(result["state"], "advising")
        self.assertIn("nom de votre entreprise", result["reply"].lower())
        self.assertFalse(result["should_call_matching"])

    def test_offer_request_with_inline_company_name_does_not_reask_org(self) -> None:
        """A first operational turn containing the company name should ask for sector, not org."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-inline-org",
            message=(
                "Je suis Smart Automation Technology, entreprise marocaine basee a Tanger. "
                "Nous recherchons un distributeur pour Casablanca."
            ),
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertEqual(result["champs_manquants"], ["secteur_activite"])
        self.assertNotIn("org_name", result["champs_manquants"])
        self.assertIn("secteur", result["reply"].lower())

    def test_plain_company_name_reply_fills_org_pending_field(self) -> None:
        """A direct company-name answer should not be asked twice."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-org-follow-up",
            message="Je cherche un distributeur a Tanger.",
        )
        second_turn = service.process_turn(
            session_id="session-org-follow-up",
            message="GMD Metal",
        )

        self.assertEqual(first_turn["state"], "clarifying")
        self.assertEqual(first_turn["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertEqual(second_turn["state"], "clarifying")
        self.assertEqual(second_turn["champs_manquants"], ["secteur_activite"])
        self.assertIn("secteur", second_turn["reply"].lower())

    def test_short_sector_follow_up_completes_the_missing_slot(self) -> None:
        """A short answer like `industriel` should resolve a missing sector without looping."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-short-sector",
            message="Je cherche un distributeur a Tanger.",
        )
        second_turn = service.process_turn(
            session_id="session-short-sector",
            message="industriel",
        )
        third_turn = service.process_turn(
            session_id="session-short-sector",
            form_payload={"org": "SARL Atlas Industrie"},
        )

        self.assertEqual(first_turn["state"], "clarifying")
        self.assertEqual(first_turn["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertEqual(second_turn["state"], "clarifying")
        self.assertEqual(second_turn["champs_manquants"], ["org_name"])
        self.assertEqual(third_turn["state"], "clarifying")
        self.assertEqual(third_turn["champs_manquants"], [])
        self.assertIn("certification", third_turn["reply"].lower())

    def test_typo_sector_follow_up_still_completes_the_missing_slot(self) -> None:
        """A short typo like `indusruel` should still be normalized as the sector answer."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-typo-sector",
            message="Je cherche un distributeur a Tanger.",
        )
        second_turn = service.process_turn(
            session_id="session-typo-sector",
            message="indusruel",
        )
        third_turn = service.process_turn(
            session_id="session-typo-sector",
            form_payload={"org": "SARL Atlas Industrie"},
        )

        self.assertEqual(first_turn["state"], "clarifying")
        self.assertEqual(first_turn["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertEqual(second_turn["state"], "clarifying")
        self.assertEqual(second_turn["champs_manquants"], ["org_name"])
        self.assertEqual(third_turn["state"], "clarifying")
        self.assertEqual(third_turn["champs_manquants"], [])
        self.assertIn("certification", third_turn["reply"].lower())

    def test_franchisseur_request_keeps_partner_type_after_sector_follow_up(self) -> None:
        """A franchise-partner request should not ask for partner type again after sector is given."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-franchisseur-flow",
            message="Je cherche un franchisseur a Tanger.",
        )
        second_turn = service.process_turn(
            session_id="session-franchisseur-flow",
            message="industriel",
        )
        third_turn = service.process_turn(
            session_id="session-franchisseur-flow",
            form_payload={"org": "SARL Atlas Franchise"},
        )

        self.assertEqual(first_turn["state"], "clarifying")
        self.assertEqual(first_turn["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertEqual(second_turn["state"], "clarifying")
        self.assertEqual(second_turn["champs_manquants"], ["org_name"])
        self.assertEqual(third_turn["state"], "clarifying")
        self.assertEqual(third_turn["champs_manquants"], [])
        self.assertIn("certification", third_turn["reply"].lower())

    def test_mixed_advisory_and_offer_message_prioritizes_offer_collection(self) -> None:
        """A mixed request should enter offer-building without inventing an NDA need."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-mixed-intent",
            message="Expliquez-moi un NDA et ensuite aidez-moi a trouver un distributeur a Tanger.",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertEqual(result["champs_manquants"], ["org_name", "secteur_activite"])
        self.assertFalse(result["signaux_contractuels"]["nda_required"])
        self.assertFalse(result["should_call_ner"])

    def test_progressive_collection_reuses_session_memory_and_starts_layer2_guidance(self) -> None:
        """Once Layer 1 is complete, the agent should start a small Layer 2 enrichment step."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-progressive",
            message="Nous sommes dans la logistique industrielle a Tanger.",
        )
        second_turn = service.process_turn(
            session_id="session-progressive",
            message="Nous recherchons un distributeur.",
        )
        third_turn = service.process_turn(
            session_id="session-progressive",
            form_payload={"org": "SARL Atlas Logistique"},
        )

        self.assertIn(first_turn["state"], {"collecting", "clarifying"})
        self.assertEqual(first_turn["champs_manquants"], ["org_name", "type_partenaire_recherche"])
        self.assertEqual(second_turn["state"], "clarifying")
        self.assertEqual(second_turn["champs_manquants"], ["org_name"])
        self.assertEqual(third_turn["state"], "clarifying")
        self.assertEqual(third_turn["champs_manquants"], [])
        self.assertIn("certification", third_turn["reply"].lower())

    def test_nli_incoherence_warning_does_not_block_confirmation(self) -> None:
        """NLI incoherence should surface as an alert while keeping the flow confirmable."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-incoherence",
            message=(
                "Nous sommes une entreprise agroalimentaire a Tanger et nous "
                "recherchons un distributeur pour un logiciel ERP."
            ),
            form_payload={
                "org": "SARL Agro Atlas",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "90 employes",
                "chiffre_affaires_annuel_mad": "3000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "300000 MAD",
            },
        )

        self.assertEqual(result["state"], "offer_review")
        self.assertFalse(result["validation_nli"]["coherent"])
        self.assertTrue(any("incoh" in alert.lower() for alert in result["alerts"]))

    def test_nli_runtime_failure_does_not_surface_a_technical_user_alert(self) -> None:
        """A local NLI failure should not leak infrastructure noise into the reply flow."""
        service = DialogueService(
            nli_validator=FailingNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-nli-runtime-failure",
            message="Nous sommes une entreprise de logistique industrielle a Tanger et nous recherchons un distributeur.",
            form_payload={
                "org": "SARL Atlas Logistique",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )

        self.assertEqual(result["state"], "offer_review")
        self.assertTrue(result["validation_nli"]["coherent"])
        self.assertEqual(result["alerts"], [])

    def test_exclusivity_signal_is_exposed_during_offer_review(self) -> None:
        """Exclusivity wording should be flagged before final confirmation."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        result = service.process_turn(
            session_id="session-exclusivity",
            message=(
                "Nous sommes une entreprise de logistique industrielle a Tanger et "
                "nous recherchons un distributeur avec exclusivite territoriale "
                "sur le Maghreb."
            ),
            form_payload={
                "org": "SARL Atlas Logistique",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )

        self.assertEqual(result["state"], "offer_review")
        self.assertTrue(result["signaux_contractuels"]["exclusivity_detected"])
        self.assertTrue(any("exclus" in alert.lower() for alert in result["alerts"]))

    def test_confirmation_runs_canonical_ner_and_prepares_matching_payload(self) -> None:
        """A confirmed ready offer should prepare the canonical Matching handoff."""
        ner_client = FakeNERClient()
        matching_client = FakeMatchingClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
        )

        service.process_turn(
            session_id="session-complete",
            form_payload={
                "org": "SARL Atlas Logistique",
                "secteur": "logistique industrielle",
                "zone": "Tanger",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        result = service.process_turn(
            session_id="session-complete",
            message="lancer la recherche",
        )

        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_ner"])
        self.assertTrue(result["should_call_matching"])
        self.assertIsNotNone(result["matching_payload"])
        self.assertEqual(result["matching_payload"]["offre_id"], result["offre_id"])
        self.assertEqual(result["matching_result"]["nb_final"], 1)
        self.assertIsNotNone(result["offre_json"])
        self.assertIn("dialogue_state", result["offre_json"])
        self.assertIn("priority_status", result["offre_json"])
        self.assertEqual(
            result["offre_json"]["dialogue_state"]["type_partenaire_recherche"]["value"],
            "distributeur",
        )
        self.assertEqual(len(ner_client.calls), 1)
        self.assertEqual(len(matching_client.calls), 1)

    def test_short_confirmed_offer_is_expanded_before_ner_handoff(self) -> None:
        """Short confirmed offers should build a requirement-focused NER summary."""
        ner_client = StrictLengthNERClient()
        matching_client = FakeMatchingClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
        )

        service.process_turn(
            session_id="session-short-ner-text",
            message="Je cherche un distributeur a Tanger.",
        )
        service.process_turn(
            session_id="session-short-ner-text",
            message="industriel",
        )
        service.process_turn(
            session_id="session-short-ner-text",
            form_payload={"org": "SARL Atlas Industrie"},
        )
        service.process_turn(
            session_id="session-short-ner-text",
            form_payload={
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "50 employes",
                "chiffre_affaires_annuel_mad": "2000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "200000 MAD",
            },
        )
        result = service.process_turn(
            session_id="session-short-ner-text",
            message="lancer la recherche",
        )

        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_ner"])
        self.assertTrue(result["should_call_matching"])
        self.assertIsNotNone(result["matching_result"])
        self.assertEqual(len(ner_client.calls), 1)
        ner_description = ner_client.calls[0][1]
        self.assertGreaterEqual(len(ner_description.strip()), 50)
        self.assertIn("l'entreprise sarl atlas industrie", ner_description.lower())
        self.assertIn("secteur industrie generale", ner_description.lower())
        self.assertNotIn("je cherche un distributeur", ner_description.lower())
        self.assertNotIn("iso 9001", ner_description.lower())
        self.assertNotIn("50 employes", ner_description.lower())
        self.assertNotIn("2000000 mad", ner_description.lower())

    def test_chat_only_layer2_answers_cover_both_buckets_before_review(self) -> None:
        """Chat-only Layer 2 guidance should ask about both the company and the desired partnership."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-chat-only-layer2",
            message="Je cherche un distributeur a Tanger pour mon entreprise.",
        )
        service.process_turn(
            session_id="session-chat-only-layer2",
            message="Renauld Manufactory",
        )
        service.process_turn(
            session_id="session-chat-only-layer2",
            message="Industriel",
        )
        after_company_certifications = service.process_turn(
            session_id="session-chat-only-layer2",
            message="ISO 9001",
        )
        after_partner_sector = service.process_turn(
            session_id="session-chat-only-layer2",
            message="Aucune exigence sectorielle specifique",
        )
        after_partner_certifications = service.process_turn(
            session_id="session-chat-only-layer2",
            message="Aucune certification requise",
        )
        after_duration = service.process_turn(
            session_id="session-chat-only-layer2",
            message="12 mois",
        )
        after_budget = service.process_turn(
            session_id="session-chat-only-layer2",
            message="500 000 MAD",
        )
        launch_attempt = service.process_turn(
            session_id="session-chat-only-layer2",
            message="lancer la recherche",
        )

        self.assertIn("secteur", after_company_certifications["reply"].lower())
        self.assertIn("certification", after_partner_sector["reply"].lower())
        self.assertIn("duree", after_partner_certifications["reply"].lower())
        self.assertIn("budget", after_duration["reply"].lower())
        self.assertEqual(after_budget["state"], "offer_review")
        self.assertIn("lancer la recherche", after_budget["reply"].lower())
        self.assertEqual(launch_attempt["state"], "complete")
        self.assertTrue(launch_attempt["should_call_ner"])

    def test_chat_only_layer2_accepts_euro_budget_answer(self) -> None:
        """A short pending budget answer in EUR should be accepted without re-asking the question."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="Je cherche un distributeur a Casablanca pour mon entreprise.",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="Trans-Logistics Maroc",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="logistique et transport",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="ISO 9001, ISO 14001",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="Dans le meme secteur",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="ISO 22000 requise",
        )
        service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="24 mois renouvelable",
        )

        after_budget = service.process_turn(
            session_id="session-chat-only-layer2-eur",
            message="800 000 EUR",
        )

        self.assertEqual(after_budget["state"], "offer_review")
        self.assertIn("800 000 EUR", after_budget["review_summary"])
        self.assertIn("ISO 9001, ISO 14001", after_budget["review_summary"])
        self.assertNotIn("ISO 9001, ISO 14001, ISO 9001", after_budget["review_summary"])

    def test_europe_target_zone_is_not_reasked_after_company_sector(self) -> None:
        """A target zone already stated as Europe should not be asked again later."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_turn = service.process_turn(
            session_id="session-europe-zone",
            message="Je cherche un distributeur en Europe pour mon entreprise.",
        )
        second_turn = service.process_turn(
            session_id="session-europe-zone",
            message="Trans-Logistics Maroc",
        )
        third_turn = service.process_turn(
            session_id="session-europe-zone",
            message="logistique et transport",
        )

        self.assertEqual(first_turn["state"], "clarifying")
        self.assertIn("nom", first_turn["reply"].lower())
        self.assertIn("secteur", second_turn["reply"].lower())
        self.assertIn("certification", third_turn["reply"].lower())

    def test_modify_offer_can_reselect_field_then_update_it(self) -> None:
        """Review-mode edits should let the user select one field and overwrite its value."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-modify-review",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )

        edit_prompt = service.process_turn(
            session_id="session-modify-review",
            message="modifier l'offre",
        )
        duration_prompt = service.process_turn(
            session_id="session-modify-review",
            message="Duree souhaitee",
        )
        updated_review = service.process_turn(
            session_id="session-modify-review",
            message="12 mois",
        )

        self.assertEqual(edit_prompt["state"], "clarifying")
        self.assertIn("quel element", edit_prompt["reply"].lower())
        self.assertIn("duree", duration_prompt["reply"].lower())
        self.assertEqual(updated_review["state"], "offer_review")
        self.assertIn("12 mois", updated_review["review_summary"])

    def test_modify_offer_accepts_natural_language_field_selection(self) -> None:
        """Natural edit phrases should reopen the targeted field question."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-modify-natural",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(
            session_id="session-modify-natural",
            message="modifier l'offre",
        )

        duration_prompt = service.process_turn(
            session_id="session-modify-natural",
            message="Je veux changer la Duree souhaitee",
        )

        self.assertEqual(duration_prompt["state"], "clarifying")
        self.assertIn("duree", duration_prompt["reply"].lower())

    def test_generate_doc_asks_for_specific_document_type(self) -> None:
        """A review-time doc action should ask explicitly which document is needed."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-generate-doc",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )

        result = service.process_turn(
            session_id="session-generate-doc",
            message="generer un document",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertIn("quel document", result["reply"].lower())
        self.assertIn("nda", result["reply"].lower())

    def test_generate_doc_then_choose_nda_template_collects_doc_fields_then_triggers_docgen(self) -> None:
        """NDA generation should ask for a mode, then collect NDA-specific fields."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-generate-nda",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        prompt = service.process_turn(
            session_id="session-generate-nda",
            message="generer un document",
        )
        doc_choice = service.process_turn(
            session_id="session-generate-nda",
            message="NDA",
        )
        mode_choice = service.process_turn(
            session_id="session-generate-nda",
            message="un modele standard a completer plus tard",
        )
        result = service.process_turn(
            session_id="session-generate-nda",
            form_payload={
                "nda_type": "mutuel",
                "nda_purpose": "evaluation d'un partenariat de distribution",
                "nda_confidential_scope": "documents techniques et projections commerciales",
                "nda_duration": "24 mois",
                "nda_return_destroy_obligation": "restitution ou destruction sous 15 jours",
            },
        )

        self.assertEqual(prompt["state"], "clarifying")
        self.assertIn("quel document", prompt["reply"].lower())
        self.assertEqual(doc_choice["state"], "clarifying")
        self.assertIn("mode", doc_choice["reply"].lower())
        self.assertEqual(mode_choice["state"], "clarifying")
        self.assertIn("nda", mode_choice["reply"].lower())
        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        self.assertEqual(result["docgen_result"]["doc_type"], "NDA")
        self.assertEqual(len(docgen_client.calls), 1)
        docgen_payload = docgen_client.calls[0]
        self.assertNotIn("partnership_requirements", docgen_payload["context"])

    def test_failed_docgen_call_does_not_claim_document_generated(self) -> None:
        """A failed downstream call should only surface the alert, not a success action."""
        docgen_client = FailingDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-failed-docgen-wording",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(
            session_id="session-failed-docgen-wording",
            message="generer un document",
        )
        service.process_turn(
            session_id="session-failed-docgen-wording",
            message="NDA",
        )
        service.process_turn(
            session_id="session-failed-docgen-wording",
            message="un modele standard a completer plus tard",
        )
        result = service.process_turn(
            session_id="session-failed-docgen-wording",
            form_payload={
                "nda_type": "mutuel",
                "nda_purpose": "evaluation d'un partenariat de distribution",
                "nda_confidential_scope": "documents techniques et projections commerciales",
                "nda_duration": "24 mois",
                "nda_return_destroy_obligation": "restitution ou destruction sous 15 jours",
            },
        )

        self.assertEqual(len(docgen_client.calls), 1)
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNone(result["docgen_result"])
        self.assertIn("DocGen local est indisponible", result["reply"])
        self.assertNotIn("a ete genere", result["reply"])
        self.assertNotIn("espace Documents", result["reply"])

    def test_pending_nda_answer_completes_even_if_intent_router_misclassifies_it(self) -> None:
        """A direct reply to the final NDA field must stay in doc collection despite intent drift."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            intent_router=MisclassifyingPendingAnswerIntentRouter(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-nda-pending-override",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="generer un document",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="NDA",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="un modele standard a completer plus tard",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="mutuel",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="evaluation d'un partenariat de distribution",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="documents techniques et projections commerciales",
        )
        service.process_turn(
            session_id="session-nda-pending-override",
            message="24 mois",
        )

        result = service.process_turn(
            session_id="session-nda-pending-override",
            message="restitution ou destruction sous 15 jours",
        )

        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        self.assertEqual(result["docgen_result"]["doc_type"], "NDA")
        self.assertEqual(len(docgen_client.calls), 1)

    def test_rfp_flow_not_hijacked_by_incidental_nda_substring_in_answers(self) -> None:
        """A guided RFP flow must stay an RFP flow, whatever the answers contain.

        Regression for the FlowPilot transcript: the eligibility-criteria answer
        contained "peNDAnt la duree du partenariat"; the doc-type extractor's
        bare substring test read "nda" inside "pendant", silently flipped
        `requested_doc_type` to NDA, and the assistant generated an NDA at the
        end of an RFP publication flow.
        """
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )
        session_id = "session-rfp-pendant-hijack"

        service.process_turn(
            session_id=session_id,
            form_payload={
                "org": "FlowPilot Systems",
                "secteur": "solutions logicielles industrielles",
                "zone": "Rabat-Sale-Kenitra",
                "partenaire": "integrateur logiciel industriel",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 9001 souhaitee",
                "duree_partenariat": "9 mois",
                "budget_partenariat_mad": "420000 MAD",
            },
        )
        scripted_answers = (
            "je veux generer un rfp",
            "La date limite de soumission des candidatures est le 30 septembre 2026.",
            "smart business partnership website",
            "contact@example.com",
            # Long free-form answers, one of which contains the 'pendant' trap.
            "une presentation de l'entreprise, une proposition technique, une "
            "proposition financiere, des references de projets similaires en "
            "integration ERP/MES, ainsi que les coordonnees du responsable du projet.",
            "etre une entreprise legalement constituee, avoir une experience "
            "demontrable en integration ERP ou MES, et pouvoir intervenir dans la "
            "zone Rabat-Sale-Kenitra pendant la duree du partenariat.",
            "experience ERP/MES, qualite de la proposition technique, prix et delais.",
        )

        result = None
        for answer in scripted_answers:
            result = service.process_turn(session_id=session_id, message=answer)
            if result["should_call_docgen"]:
                break

        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        # The generated document is the requested RFP, never a hijacked NDA.
        self.assertEqual(result["docgen_result"]["doc_type"], "RFP")
        self.assertEqual([call["doc_type"] for call in docgen_client.calls], ["RFP"])

    def test_doc_type_extractor_requires_word_boundaries(self) -> None:
        """Acronym detection must not fire inside ordinary French words."""
        module = dialogue_dialogue_service
        for text in (
            "pendant la duree du partenariat",
            "une recommandation ecrite",
            "en attendant votre retour",
            "les candidats repondant aux criteres",
        ):
            self.assertIsNone(module._extract_requested_doc_type(text), text)
        self.assertEqual(module._extract_requested_doc_type("genere un NDA"), "NDA")
        self.assertEqual(
            module._extract_requested_doc_type("prepare un accord de confidentialite"),
            "NDA",
        )
        self.assertEqual(module._extract_requested_doc_type("je veux generer un rfp"), "RFP")

    def test_generate_doc_then_choose_rfp_collects_publication_fields_then_triggers_docgen(self) -> None:
        """RFP generation should use the offer and then ask only publication-specific fields."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-generate-rfp",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(
            session_id="session-generate-rfp",
            message="generer un document",
        )
        doc_choice = service.process_turn(
            session_id="session-generate-rfp",
            message="Je veux generer un RFP",
        )
        result = service.process_turn(
            session_id="session-generate-rfp",
            form_payload={
                "submission_deadline": "31 juillet 2026",
                "submission_channel": "email",
                "contact_email_or_point": "partenariats@example.ma",
                "required_candidate_documents": [
                    "presentation generale de l'entreprise",
                    "references clients comparables",
                ],
                "eligibility_criteria_required": [
                    "activite compatible avec la distribution",
                    "capacite operationnelle suffisante",
                ],
                "evaluation_criteria": [
                    "adequation technique",
                    "viabilite financiere",
                ],
            },
        )

        self.assertEqual(doc_choice["state"], "clarifying")
        self.assertIn("rfp", doc_choice["reply"].lower())
        self.assertIn("date limite", doc_choice["reply"].lower())
        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        self.assertEqual(result["docgen_result"]["doc_type"], "RFP")
        self.assertEqual(len(docgen_client.calls), 1)
        docgen_payload = docgen_client.calls[0]
        self.assertIn("context", docgen_payload)
        self.assertNotIn("offre_json", docgen_payload["context"])
        self.assertNotIn("signaux_contractuels", docgen_payload["context"])
        self.assertEqual(docgen_payload["context"]["entreprise_a"], "Trans-Logistics Maroc")
        self.assertEqual(docgen_payload["context"]["type_partenariat"], "distributeur")
        self.assertEqual(docgen_payload["context"]["zone"], "Europe")
        self.assertEqual(docgen_payload["mode"], "OFFER_BASED")

    def test_generate_nda_template_after_offer_based_rfp_still_completes_docgen(self) -> None:
        """Preparing an RFP first must not break a later NDA template flow in the same session."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=ResponseGenerator(enable_advisory_llm=False),
            docgen_client=docgen_client,
        )

        session_id = "session-rfp-then-nda"
        scripted_turns = (
            "Je cherche un distributeur en Europe pour mon entreprise.",
            "Trans-Logistics Maroc",
            "logistique et transport",
            "ISO 9001, ISO 14001",
            "meme secteur",
            "ISO 22000 requise",
            "24 mois",
            "800 000 EUR",
            "generer un document",
            "RFP",
            "31 juillet 2026",
            "par email",
            "partenariats@translogistics.ma",
            "presentation generale de l'entreprise, references clients, proposition de partenariat",
            "activite compatible avec la logistique, capacite operationnelle suffisante",
            "adequation technique, viabilite financiere",
            "je veuxgenerer un document",
            "NDA",
            "un modele standard a completer plus tard",
            "mutuel",
            "evaluation d'un partenariat de distribution",
            "documents techniques et projections commerciales",
            "24 mois",
            "restitution ou destruction sous 15 jours",
        )

        last_result: dict[str, Any] | None = None
        for turn in scripted_turns:
            last_result = service.process_turn(session_id=session_id, message=turn)

        self.assertIsNotNone(last_result)
        assert last_result is not None
        self.assertEqual(last_result["state"], "complete")
        self.assertTrue(last_result["should_call_docgen"])
        # Action-aware confirmation (spec P2): once a document is generated the
        # completion reply points the user to the Documents workspace instead of
        # the previous vague "prete pour la suite" wording.
        self.assertIn("NDA", last_result["reply"])
        self.assertIn("espace Documents", last_result["reply"])
        self.assertIsNotNone(last_result["docgen_context"])
        self.assertEqual(last_result["docgen_context"]["doc_type"], "NDA")
        self.assertEqual(last_result["docgen_context"]["mode"], "TEMPLATE")
        self.assertIsNotNone(last_result["docgen_result"])
        self.assertEqual(last_result["docgen_result"]["doc_type"], "NDA")
        self.assertEqual(len(docgen_client.calls), 2)

    def test_generic_generate_doc_after_completed_nda_asks_for_doc_type_again(self) -> None:
        """After an NDA is generated, a new generic doc request must not auto-lock back onto NDA."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=ResponseGenerator(enable_advisory_llm=False),
            docgen_client=docgen_client,
        )

        session_id = "session-generate-again-after-nda"
        scripted_turns = (
            "je veux generer un NDA",
            "un modele a completer plus tard",
            "Smart Automation Technology",
            "mutuel",
            "evaluation d'un partenariat technologique",
            "documents techniques, informations commerciales et projections financieres",
            "24 mois",
            "restitution ou destruction sous 15 jours",
        )
        for turn in scripted_turns:
            service.process_turn(session_id=session_id, message=turn)

        result = service.process_turn(
            session_id=session_id,
            message="generer un document",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertIn("quel document", result["reply"].lower())
        self.assertNotIn("quel mode", result["reply"].lower())

    def test_follow_up_yes_delay_after_completed_nda_does_not_repropose_nda(self) -> None:
        """A stray yes-style delay answer after NDA completion must not reopen NDA proposal flow."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        session_id = "session-nda-stray-yes-delay"
        scripted_turns = (
            "je veux generer un NDA",
            "un modele a completer plus tard",
            "Smart Automation Technology",
            "mutuel",
            "evaluation d'un partenariat technologique",
            "documents techniques, informations commerciales et projections financieres",
            "24 mois",
            "restitution ou destruction sous 15 jours",
        )
        for turn in scripted_turns:
            service.process_turn(session_id=session_id, message=turn)

        result = service.process_turn(
            session_id=session_id,
            message="oui sous 15 jours",
        )

        self.assertNotEqual(result["state"], "nda_proposed")
        self.assertFalse(result["should_propose_nda"])
        self.assertNotIn("preparer un nda", result["reply"].lower())
        self.assertEqual(len(docgen_client.calls), 1)

    def test_generate_doc_then_choose_loi_external_mode_triggers_docgen(self) -> None:
        """A LOI should ask for a mode and then collect only the missing external-party fields."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-generate-loi",
            form_payload={
                "org": "Trans-Logistics Maroc",
                "secteur": "logistique industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 22000 requise",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(
            session_id="session-generate-loi",
            message="generer un document",
        )
        doc_choice = service.process_turn(
            session_id="session-generate-loi",
            message="Je veux une lettre d'intention",
        )
        mode_choice = service.process_turn(
            session_id="session-generate-loi",
            message="un document avec un partenaire deja identifie",
        )
        result = service.process_turn(
            session_id="session-generate-loi",
            form_payload={
                "counterparty_name": "EuroFrost Distribution",
                "loi_object": "ouvrir une cooperation commerciale sur l'Europe",
                "binding_scope": "non contraignante sauf confidentialite",
                "loi_validity_period": "30 jours",
            },
        )

        self.assertEqual(doc_choice["state"], "clarifying")
        self.assertIn("mode", doc_choice["reply"].lower())
        self.assertEqual(mode_choice["state"], "clarifying")
        self.assertIn("lettre d'intention", mode_choice["reply"].lower())
        self.assertEqual(result["state"], "complete")
        self.assertTrue(result["should_call_docgen"])
        self.assertIsNotNone(result["docgen_result"])
        self.assertEqual(result["docgen_result"]["doc_type"], "LOI")
        self.assertEqual(len(docgen_client.calls), 1)

    def test_generate_loi_template_collects_missing_fields_before_docgen(self) -> None:
        """LOI template mode should collect only the document-specific fields before DocGen."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-generate-loi-missing-fields",
            form_payload={
                "org": "Atlas Meca",
                "secteur": "fabrication mecanique",
                "zone": "Casablanca",
                "partenaire": "sous-traitant",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "Aucune certification requise",
                "duree_partenariat": "18 mois",
                "budget_partenariat_mad": "3 500 000 MAD",
            },
        )
        doc_prompt = service.process_turn(
            session_id="session-generate-loi-missing-fields",
            message="generer un document",
        )
        first_follow_up = service.process_turn(
            session_id="session-generate-loi-missing-fields",
            message="LOI",
        )
        second_follow_up = service.process_turn(
            session_id="session-generate-loi-missing-fields",
            message="un modele a completer plus tard",
        )
        final_result = service.process_turn(
            session_id="session-generate-loi-missing-fields",
            form_payload={
                "loi_object": "cadrer une cooperation de sous-traitance",
                "binding_scope": "non contraignante sauf confidentialite",
                "loi_validity_period": "45 jours",
            },
        )

        self.assertEqual(doc_prompt["state"], "clarifying")
        self.assertIn("quel document", doc_prompt["reply"].lower())
        self.assertEqual(first_follow_up["state"], "clarifying")
        self.assertIn("mode", first_follow_up["reply"].lower())
        self.assertEqual(second_follow_up["state"], "clarifying")
        self.assertIn("lettre d'intention", second_follow_up["reply"].lower())
        self.assertEqual(final_result["state"], "complete")
        self.assertTrue(final_result["should_call_docgen"])
        self.assertIsNotNone(final_result["docgen_result"])
        self.assertEqual(final_result["docgen_result"]["doc_type"], "LOI")
        self.assertEqual(len(docgen_client.calls), 1)

    def test_loi_external_rejects_generic_counterparty_label_and_reasks_name(self) -> None:
        """A generic label like `un partenaire existant` must not be stored as a counterparty name."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        session_id = "session-generic-counterparty-name"
        service.process_turn(
            session_id=session_id,
            form_payload={
                "org": "Smart Automation Technology",
                "secteur": "technologie industrielle",
                "zone": "Europe",
                "partenaire": "distributeur",
                "duree_partenariat": "24 mois",
                "budget_partenariat_mad": "800000 EUR",
            },
        )
        service.process_turn(session_id=session_id, message="generer un document")
        service.process_turn(session_id=session_id, message="LOI")
        service.process_turn(
            session_id=session_id,
            message="un document avec un partenaire deja identifie",
        )

        result = service.process_turn(
            session_id=session_id,
            message="un partenaire existant",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertIn("nom exact", result["reply"].lower())
        self.assertFalse(result["should_call_docgen"])
        self.assertEqual(len(docgen_client.calls), 0)

    def test_direct_loi_request_from_review_asks_for_mode_first(self) -> None:
        """A direct LOI generation request should enter the document flow and ask for a mode."""
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-direct-loi",
            form_payload={
                "org": "Atlas Meca",
                "secteur": "fabrication mecanique",
                "zone": "Casablanca",
                "partenaire": "sous-traitant",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Dans le meme secteur",
                "certifications_requises_partenaire": "ISO 9001 requise",
                "duree_partenariat": "18 mois",
                "budget_partenariat_mad": "3 500 000 MAD",
            },
        )
        result = service.process_turn(
            session_id="session-direct-loi",
            message="Je veux generer un LOI",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertIn("mode", result["reply"].lower())
        self.assertEqual(len(docgen_client.calls), 0)

    def test_confidential_offer_can_launch_matching_without_blocking_on_nda(self) -> None:
        """Launching matching must not be blocked by a recommended NDA step."""
        ner_client = FakeNERClient()
        matching_client = FakeMatchingClient()
        docgen_client = FakeDocgenClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
            docgen_client=docgen_client,
        )

        service.process_turn(
            session_id="session-nda",
            message=(
                "Nous sommes dans la logistique industrielle a Tanger et nous "
                "recherchons un distributeur exclusif. Des projections financieres "
                "confidentielles seront partagees."
            ),
            form_payload={
                "org": "SARL Atlas Logistique",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        nda_proposal = service.process_turn(
            session_id="session-nda",
            message="lancer la recherche",
        )

        self.assertEqual(nda_proposal["state"], "complete")
        self.assertTrue(nda_proposal["should_call_ner"])
        self.assertTrue(nda_proposal["should_call_matching"])
        self.assertFalse(nda_proposal["should_propose_nda"])
        self.assertFalse(nda_proposal["should_call_docgen"])
        self.assertIn("NDA", nda_proposal["reply"])
        self.assertIn("Recherche lancee", nda_proposal["reply"])
        self.assertEqual(len(matching_client.calls), 1)
        self.assertEqual(len(docgen_client.calls), 0)

    def test_form_driven_flow_can_reach_matching_after_confirmation(self) -> None:
        """Structured form input should follow the same confirmation and handoff path."""
        ner_client = FakeNERClient()
        matching_client = FakeMatchingClient()
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=ner_client,
            matching_client=matching_client,
        )

        first_turn = service.process_turn(
            session_id="session-form-flow",
            form_payload={
                "org": "SARL Atlas Logistique",
                "secteur": "logistique industrielle",
                "zone": "Tanger",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        confirmed_turn = service.process_turn(
            session_id="session-form-flow",
            message="lancer la recherche",
        )

        self.assertEqual(first_turn["state"], "offer_review")
        self.assertEqual(confirmed_turn["state"], "complete")
        self.assertTrue(confirmed_turn["should_call_matching"])
        self.assertIsNotNone(confirmed_turn["matching_payload"])
        self.assertEqual(len(ner_client.calls), 1)
        self.assertEqual(len(matching_client.calls), 1)

    def test_negative_confirmation_returns_to_clarifying(self) -> None:
        """A rejection during confirmation should reopen clarification instead of completing."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        service.process_turn(
            session_id="session-reject",
            form_payload={
                "org": "SARL Atlas Logistique",
                "secteur": "logistique industrielle",
                "zone": "Tanger",
                "partenaire": "distributeur",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        result = service.process_turn(
            session_id="session-reject",
            message="modifier l'offre",
        )

        self.assertEqual(result["state"], "clarifying")
        self.assertIn("quel element", result["reply"].lower())
        self.assertFalse(result["should_call_matching"])

    def test_progressive_nexaflow_offer_keeps_company_and_partner_fields_separate(self) -> None:
        """Natural guided answers must stay canonical and perspective-aware."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )
        session_id = "session-progressive-nexaflow"
        turns = (
            "Je souhaite créer une nouvelle offre de partenariat pour NexaFlow "
            "Technologies. Notre secteur est celui des solutions logicielles B2B "
            "pour la traçabilité industrielle, la GMAO et l’intégration ERP/MES. "
            "Nous recherchons un intégrateur logiciel industriel.",
            "La zone cible est Casablanca-Settat et Kénitra.",
            "Aucune",
            "Dans un secteur complémentaire : intégration de systèmes industriels, "
            "ERP/MES et automatisation des processus de production.",
            "Non, aucune certification obligatoire.",
            "La collaboration est prévue pour une durée de 18 mois.",
            "Le budget indicatif de cette collaboration est de 1 200 000 MAD.",
            "Aucune certification n’est obligatoire. La certification ISO 9001 "
            "est seulement souhaitée.",
            "La confidentialité est requise. Un NDA devra être signé avant le "
            "partage des architectures, des API et des spécifications techniques sensibles.",
        )

        results = [service.process_turn(session_id=session_id, message=turn) for turn in turns]
        snapshot = service.state_manager.read_session(session_id)
        self.assertIsNotNone(snapshot)
        assert snapshot is not None
        dialogue_state = snapshot["dialogue_state"]

        self.assertEqual(results[0]["state"], "clarifying")
        self.assertEqual(results[0]["champs_manquants"], ["zone_cible"])
        self.assertEqual(results[-1]["state"], "offer_review")
        self.assertEqual(dialogue_state["org_name"]["value"], "NexaFlow Technologies")
        self.assertIn("traçabilité industrielle", dialogue_state["secteur_activite"]["value"])
        self.assertEqual(dialogue_state["certifications_entreprise"]["value"], ["Aucune certification"])
        self.assertEqual(
            dialogue_state["type_partenaire_recherche"]["value"],
            "intégrateur logiciel industriel",
        )
        self.assertEqual(dialogue_state["zone_cible"]["value"], "Casablanca-Settat et Kénitra")
        self.assertEqual(
            dialogue_state["exigences_sectorielles_partenaire"]["value"],
            "intégration de systèmes industriels, ERP/MES et automatisation des processus de production",
        )
        self.assertEqual(
            dialogue_state["certifications_requises_partenaire"]["value"],
            ["Aucune certification requise"],
        )
        self.assertEqual(dialogue_state["duree_partenariat"]["value"], "18 mois")
        self.assertEqual(dialogue_state["budget_partenariat_mad"]["value"], "1 200 000 MAD")
        self.assertIn("NDA", dialogue_state["confidentialite_partagee"]["value"])
        self.assertTrue(
            any(
                "ISO 9001" in expectation
                for expectation in dialogue_state["partner_expectations"]["value"]
            )
        )
        self.assertIsNone(snapshot["requested_doc_type"])

    def test_offer_modification_preempts_a_pending_nda_questionnaire(self) -> None:
        """A scoped edit must cancel stale DocGen state and ask for that field only."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )
        session_id = "session-modify-preempts-nda"
        service.process_turn(
            session_id=session_id,
            form_payload={
                "org": "NexaFlow Technologies",
                "secteur": "solutions logicielles B2B",
                "zone": "Casablanca",
                "partenaire": "integrateur logiciel industriel",
                "certifications_entreprise": "Aucune certification",
                "exigences_sectorielles_partenaire": "integration de systemes industriels",
                "certifications_requises_partenaire": "Aucune certification requise",
                "duree_partenariat": "18 mois",
                "budget_partenariat_mad": "1200000 MAD",
            },
        )
        service.state_manager.update_session(
            session_id,
            {
                "state": "clarifying",
                "pending_field": "nda_purpose",
                "requested_doc_type": "NDA",
                "requested_doc_mode": "TEMPLATE",
                "docgen_pending_fields": ["nda_purpose"],
            },
        )

        result = service.process_turn(
            session_id=session_id,
            message="Je veux modifier le secteur de mon entreprise.",
        )
        snapshot = service.state_manager.read_session(session_id)
        self.assertIsNotNone(snapshot)
        assert snapshot is not None

        self.assertEqual(result["state"], "clarifying")
        self.assertEqual(snapshot["pending_field"], "secteur_activite")
        self.assertIsNone(snapshot["requested_doc_type"])
        self.assertIsNone(snapshot["requested_doc_mode"])
        self.assertEqual(snapshot["docgen_pending_fields"], [])
        self.assertIn("secteur", result["reply"].lower())
        self.assertFalse(result["should_call_docgen"])

    def test_reset_session_starts_a_new_offer_without_reusing_previous_memory(self) -> None:
        """Reset should create a fresh offer id and clear prior collection memory."""
        service = DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
        )

        first_result = service.process_turn(
            session_id="session-reset",
            message=(
                "Nous sommes une entreprise de logistique industrielle a Tanger "
                "et nous recherchons un distributeur."
            ),
            form_payload={"org": "SARL Atlas Logistique"},
        )
        reset_result = service.reset_session("session-reset")
        next_result = service.process_turn(
            session_id="session-reset",
            message="Je cherche un fournisseur a Casablanca.",
        )

        self.assertNotEqual(reset_result["offre_id"], first_result["offre_id"])
        self.assertEqual(reset_result["state"], "init")
        self.assertEqual(next_result["offre_id"], reset_result["offre_id"])
        self.assertEqual(next_result["state"], "clarifying")
        self.assertEqual(next_result["champs_manquants"], ["org_name", "secteur_activite"])


if __name__ == "__main__":
    unittest.main()
