"""LangGraph orchestration for the Dialogue Advisory Agent pipeline.

This module implements Step 8 of `dialogue_pipeline_spec.md`.
It wires the previously built helpers into a LangGraph conversation flow that:

- loads or creates the session state
- classifies the current turn
- updates slot memory from chat or form input
- checks completeness for downstream readiness
- runs NLI and contractual signal checks when relevant
- prepares downstream payloads and readiness flags
- generates one final French reply
- persists the updated session snapshot

The orchestration source of truth lives in the graph itself. Imperative code in
`process_turn` only passes the initial input to the compiled graph and formats
the final result.
"""

from __future__ import annotations

import logging
import re
import sys
import unicodedata
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

try:
    from .advisory_service import detect_assistant_meta_intent
    from .completude_validator import champs_manquants
    from .contract_mapper import (
        DIALOGUE_TO_ENTITY_FIELD_MAP,
        build_dialogue_state_snapshot,
        build_matching_entites_from_dialogue_state,
    )
    from .downstream_clients import build_default_downstream_clients
    from .dialogue_schema import (
        ABSENCE_SENTINELS_BY_FIELD,
        get_blocking_missing_fields,
        get_dialogue_field_definition,
        is_absence_value,
        select_next_blocking_field,
    )
    from .intent_router import IntentRouter, wants_launch_matching, wants_modify_offer
    from .nda_detector import detecter_signaux_contractuels
    from .nli_validator import NLIValidator
    from .response_generator import ResponseGenerator
    from .slot_filler import MESSAGE_SCORE, SlotFiller, add_entity, merge_entity_payloads
    from .state_manager import ConversationState, InMemoryStateManager, StateManagerProtocol
except ImportError:
    MODULE_DIR = Path(__file__).resolve().parent
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))

    from advisory_service import detect_assistant_meta_intent  # type: ignore
    from completude_validator import champs_manquants  # type: ignore
    from contract_mapper import (  # type: ignore
        DIALOGUE_TO_ENTITY_FIELD_MAP,
        build_dialogue_state_snapshot,
        build_matching_entites_from_dialogue_state,
    )
    from downstream_clients import build_default_downstream_clients  # type: ignore
    from dialogue_schema import (  # type: ignore
        ABSENCE_SENTINELS_BY_FIELD,
        get_blocking_missing_fields,
        get_dialogue_field_definition,
        is_absence_value,
        select_next_blocking_field,
    )
    from intent_router import IntentRouter, wants_launch_matching, wants_modify_offer  # type: ignore
    from nda_detector import detecter_signaux_contractuels  # type: ignore
    from nli_validator import NLIValidator  # type: ignore
    from response_generator import ResponseGenerator  # type: ignore
    from slot_filler import MESSAGE_SCORE, SlotFiller, add_entity, merge_entity_payloads  # type: ignore
    from state_manager import ConversationState, InMemoryStateManager, StateManagerProtocol  # type: ignore

logger = logging.getLogger(__name__)

ADVISORY_KEYWORDS: tuple[str, ...] = (
    "qu'est-ce",
    "qu est ce",
    "quelle difference",
    "quelle diff",
    "quand faut-il",
    "comment fonctionne",
    "cadre juridique",
    "risques",
    "clause",
    "nda",
    "exclusivite",
)

OFFER_KEYWORDS: tuple[str, ...] = (
    "cherche",
    "partenaire",
    "partenariat",
    "recherche",
    "cherchons",
    "distributeur",
    "fournisseur",
    "sous-traitant",
    "joint venture",
    "zone",
    "secteur",
    "budget",
    "duree",
    "mad",
)

AFFIRMATIVE_KEYWORDS: tuple[str, ...] = (
    "oui",
    "d'accord",
    "d accord",
    "ok",
    "valider",
    "confirmer",
    "je confirme",
)

NEGATIVE_KEYWORDS: tuple[str, ...] = (
    "non",
    "pas maintenant",
    "je refuse",
    "je ne confirme pas",
    "a corriger",
    "à corriger",
)

GUIDED_LAYER2_FIELDS: tuple[str, ...] = (
    "certifications_entreprise",
    "exigences_sectorielles_partenaire",
    "certifications_requises_partenaire",
    "duree_partenariat",
    "budget_partenariat_mad",
)
MAX_GUIDED_LAYER2_QUESTIONS = 5
RICH_REVIEW_PARTNER_DETAIL_FIELDS: tuple[str, ...] = (
    "exigences_sectorielles_partenaire",
    "certifications_requises_partenaire",
    "preference_taille_partenaire",
    "obligations_particulieres",
    "exclusivite_partenariat",
    "confidentialite_partagee",
)
COUNTERPARTY_DOC_FIELDS: tuple[str, ...] = (
    "counterparty_name",
    "counterparty_zone",
    "counterparty_sector",
    "counterparty_registration",
    "counterparty_representative",
)
DEFAULT_REVIEW_ACTIONS: tuple[str, ...] = (
    "launch_matching",
    "generate_doc",
    "modify_offer",
)
DOC_TYPE_PENDING_FIELD = "__doc_type__"
DOC_MODE_PENDING_FIELD = "__doc_mode__"
DOCGEN_MODE_RULES: dict[str, dict[str, Any]] = {
    "RFP": {
        "default_mode": "OFFER_BASED",
        "allowed_modes": ("OFFER_BASED",),
        "required": {
            "OFFER_BASED": (
                "org_name",
                "secteur_activite",
                "type_partenaire_recherche",
                "zone_cible",
                "submission_deadline",
                "submission_channel",
                "contact_email_or_point",
                "required_candidate_documents",
                "eligibility_criteria_required",
                "evaluation_criteria",
            ),
        },
    },
    "NDA": {
        "default_mode": "TEMPLATE",
        "allowed_modes": ("TEMPLATE", "EXTERNAL", "FROM_MATCHING"),
        "required": {
            "TEMPLATE": (
                "org_name",
                "nda_type",
                "nda_purpose",
                "nda_confidential_scope",
                "nda_duration",
                "nda_return_destroy_obligation",
            ),
            "EXTERNAL": (
                "org_name",
                "counterparty_name",
                "nda_type",
                "nda_purpose",
                "nda_confidential_scope",
                "nda_duration",
                "nda_return_destroy_obligation",
            ),
            "FROM_MATCHING": (
                "org_name",
                "selected_candidate_id",
                "nda_type",
                "nda_purpose",
                "nda_confidential_scope",
                "nda_duration",
                "nda_return_destroy_obligation",
            ),
        },
    },
    "LOI": {
        "default_mode": "EXTERNAL",
        "allowed_modes": ("TEMPLATE", "EXTERNAL", "FROM_MATCHING"),
        "required": {
            "TEMPLATE": (
                "org_name",
                "type_partenaire_recherche",
                "zone_cible",
                "duree_partenariat",
                "budget_partenariat_mad",
                "loi_object",
                "binding_scope",
                "loi_validity_period",
            ),
            "EXTERNAL": (
                "org_name",
                "counterparty_name",
                "type_partenaire_recherche",
                "zone_cible",
                "duree_partenariat",
                "budget_partenariat_mad",
                "loi_object",
                "binding_scope",
                "loi_validity_period",
            ),
            "FROM_MATCHING": (
                "org_name",
                "selected_candidate_id",
                "type_partenaire_recherche",
                "zone_cible",
                "duree_partenariat",
                "budget_partenariat_mad",
                "loi_object",
                "binding_scope",
                "loi_validity_period",
            ),
        },
    },
}
DOCGEN_MODE_LABELS: dict[str, str] = {
    "OFFER_BASED": "base sur l'offre",
    "TEMPLATE": "modele a completer plus tard",
    "EXTERNAL": "document avec un partenaire deja identifie",
    "FROM_MATCHING": "document a partir d'un candidat issu du matching",
}
REVIEW_EDIT_FIELD_ALIASES: tuple[tuple[str, str], ...] = (
    ("secteur de mon entreprise", "secteur_activite"),
    ("secteur de l'entreprise", "secteur_activite"),
    ("secteur d'activite de mon entreprise", "secteur_activite"),
    ("certifications du partenaire", "certifications_requises_partenaire"),
    ("certifications requises", "certifications_requises_partenaire"),
    ("secteur partenaire", "exigences_sectorielles_partenaire"),
    ("zone cible", "zone_cible"),
    ("duree souhaitee", "duree_partenariat"),
    ("budget prevu", "budget_partenariat_mad"),
    ("type de partenaire", "type_partenaire_recherche"),
    ("certifications entreprise", "certifications_entreprise"),
    ("certifications", "certifications_entreprise"),
    ("secteur", "secteur_activite"),
    ("nom", "org_name"),
)
STRUCTURED_DIALOGUE_FIELD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "certifications_requises_partenaire",
        re.compile(
            r"\b(?:certifications?\s+requises?(?:\s+du\s+partenaire)?|"
            r"certifications?\s+obligatoires?)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications_entreprise",
        re.compile(
            r"\b(?:certifications?\s+entreprise|certifications?\s+de\s+votre\s+entreprise)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "type_partenaire_recherche",
        re.compile(
            r"\b(?:partenaire\s+recherch(?:e|ee|é|ée)|type\s+de\s+partenaire)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "zone_cible",
        re.compile(
            r"\b(?:zone\s+cible|zone\s+geographique\s+cible|zone\s+geographique)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "zone_implantation",
        re.compile(
            r"\b(?:zone\s+d[' ]implantation|zone\s+implantation|ville\s+siege|region\s+siege)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "org_name",
        re.compile(
            r"\b(?:nom\s+de\s+l[' ]entreprise|nom\s+entreprise|entreprise)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "secteur_activite",
        re.compile(
            r"\b(?:secteur(?:\s+d[' ]activite)?|activite\s+principale)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "duree_partenariat",
        re.compile(
            r"\b(?:duree|durée|duree\s+souhaitee|durée\s+souhaitee)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "budget_partenariat_mad",
        re.compile(
            r"\b(?:budget(?:\s+prevu)?|montant(?:\s+prevu)?|volume\s+d[' ]affaires)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "exigences_sectorielles_partenaire",
        re.compile(
            r"\b(?:secteur\s+partenaire|secteur\s+recherche|exigences?\s+sectorielles?)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "preference_taille_partenaire",
        re.compile(
            r"\b(?:taille\s+partenaire|preference\s+de\s+taille|taille\s+souhaitee)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "confidentialite_partagee",
        re.compile(
            r"\b(?:confidentialite|confidentialité)\s*[:\-]\s*",
            re.IGNORECASE,
        ),
    ),
)


class NERClient(Protocol):
    """Callable protocol for optional canonical NER extraction."""

    def __call__(self, offre_id: str, description: str) -> dict[str, Any]:
        """Return the NER-shaped payload for one confirmed offer."""


class MatchingClient(Protocol):
    """Callable protocol for optional Matching pipeline execution."""

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return the Matching pipeline result for one canonical payload."""


class DocgenClient(Protocol):
    """Callable protocol for optional DocGen execution."""

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return the DocGen result for one prepared context payload."""


class DialogueGraphState(TypedDict, total=False):
    """State passed between LangGraph nodes for one dialogue turn."""

    session_id: str
    offre_id: str | None
    message: str | None
    form_payload: dict[str, Any]
    session_snapshot: dict[str, Any]
    previous_state: str
    normalized_input: dict[str, Any]
    turn_update: dict[str, Any]
    pending_field_updates: dict[str, str]
    explicit_field_request: str | None
    explicit_field_updates: dict[str, str]
    requested_doc_type: str | None
    requested_doc_mode: str | None
    selected_candidate_id: str | None
    counterparty_profile: dict[str, Any]
    entites_validees: dict[str, list[dict[str, Any]]]
    dialogue_state: dict[str, dict[str, Any]]
    priority_status: dict[str, dict[str, Any]]
    layer2_questions_asked: list[str]
    description_brute: str
    conversation_turns: int
    intent_mode: str
    intent_details: dict[str, Any]
    missing_fields_matching: list[str]
    blocking_missing_fields: list[str]
    guided_layer2_missing_fields: list[str]
    missing_fields_bass: list[str]
    missing_fields_docgen: list[str]
    docgen_pending_fields: list[str]
    validation_nli: dict[str, Any] | None
    signaux_contractuels: dict[str, Any]
    alerts: list[str]
    response_alerts: list[str]
    conversation_state: str
    pending_field_key: str | None
    pending_question: str | None
    review_summary: str | None
    suggested_actions: list[str]
    llm_diagnostics: dict[str, Any] | None
    reply: str
    should_call_ner: bool
    should_call_matching: bool
    should_propose_nda: bool
    should_call_docgen: bool
    ner_output: dict[str, Any] | None
    matching_payload: dict[str, Any] | None
    docgen_context: dict[str, Any] | None
    matching_result: dict[str, Any] | None
    docgen_result: dict[str, Any] | None
    offre_json: dict[str, Any] | None
    draft_offre_json: dict[str, Any] | None


class DialogueService:
    """Orchestrate one dialogue turn through a LangGraph state machine."""

    def __init__(
        self,
        state_manager: StateManagerProtocol | None = None,
        slot_filler: SlotFiller | None = None,
        intent_router: IntentRouter | None = None,
        nli_validator: NLIValidator | None = None,
        response_generator: ResponseGenerator | None = None,
        ner_client: NERClient | None = None,
        matching_client: MatchingClient | None = None,
        docgen_client: DocgenClient | None = None,
    ) -> None:
        """Initialize reusable graph dependencies and compile the graph once."""
        default_ner_client = None
        default_matching_client = None
        default_docgen_client = None
        if ner_client is None or matching_client is None or docgen_client is None:
            default_ner_client, default_matching_client, default_docgen_client = (
                build_default_downstream_clients()
            )
        self.state_manager = state_manager or InMemoryStateManager()
        self.slot_filler = slot_filler or SlotFiller()
        self.intent_router = intent_router or IntentRouter()
        self.nli_validator = nli_validator or NLIValidator()
        self.response_generator = response_generator or ResponseGenerator()
        self.ner_client = ner_client or default_ner_client
        self.matching_client = matching_client or default_matching_client
        self.docgen_client = docgen_client or default_docgen_client
        self.graph = self._build_graph()

    def process_turn(
        self,
        session_id: str,
        message: str | None = None,
        form_payload: Mapping[str, Any] | None = None,
        offre_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one dialogue turn through the LangGraph orchestration flow."""
        initial_state: DialogueGraphState = {
            "session_id": session_id,
            "offre_id": offre_id,
            "message": message,
            "form_payload": dict(form_payload or {}),
        }
        final_state = self.graph.invoke(initial_state)
        return self._build_public_result(final_state)

    def reset_session(
        self,
        session_id: str,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> dict[str, Any]:
        """Reset one dialogue session through the shared in-memory state manager."""
        session_snapshot = self.state_manager.reset_session(
            session_id=session_id,
            offre_id=offre_id,
            owner_user_id=owner_user_id,
            owner_enterprise_id=owner_enterprise_id,
            owner_company_name=owner_company_name,
            owner_email=owner_email,
        )
        return {
            "session_id": session_snapshot["session_id"],
            "offre_id": session_snapshot["offre_id"],
            "state": session_snapshot["state"],
        }

    def list_offers(self, owner_user_id: str | None = None) -> list[dict[str, Any]]:
        """Expose the persisted operational offer registry when the state manager supports it."""
        return list(self.state_manager.list_offers(owner_user_id=owner_user_id))

    def _build_graph(self) -> Any:
        """Create and compile the LangGraph dialogue workflow."""
        builder = StateGraph(DialogueGraphState)

        builder.add_node("load_session", self._load_session_node)
        builder.add_node("normalize_turn", self._normalize_turn_node)
        builder.add_node("route_intent", self._route_intent_node)
        builder.add_node("prepare_advisory", self._prepare_advisory_node)
        builder.add_node("prepare_meta", self._prepare_meta_node)
        builder.add_node("merge_turn", self._merge_turn_node)
        builder.add_node("evaluate_completeness", self._evaluate_completeness_node)
        builder.add_node("validate_nli", self._validate_nli_node)
        builder.add_node("detect_contract_signals", self._detect_contract_signals_node)
        builder.add_node("decide_state", self._decide_state_node)
        builder.add_node("finalize_confirmation", self._finalize_confirmation_node)
        builder.add_node("prepare_doc_action", self._prepare_doc_action_node)
        builder.add_node("reject_confirmation", self._reject_confirmation_node)
        builder.add_node("prepare_downstream", self._prepare_downstream_node)
        builder.add_node("generate_response", self._generate_response_node)
        builder.add_node("persist_session", self._persist_session_node)

        builder.add_edge(START, "load_session")
        builder.add_edge("load_session", "normalize_turn")
        builder.add_edge("normalize_turn", "route_intent")

        builder.add_conditional_edges(
            "route_intent",
            self._route_after_intent,
            {
                "advisory_legal": "prepare_advisory",
                "assistant_meta": "prepare_meta",
                "offer_building": "merge_turn",
                "confirm_yes": "finalize_confirmation",
                "confirm_no": "reject_confirmation",
                "launch_matching": "finalize_confirmation",
                "generate_doc": "prepare_doc_action",
                "modify_offer": "reject_confirmation",
                "mixed": "merge_turn",
                "unknown": "prepare_advisory",
            },
        )

        builder.add_edge("prepare_advisory", "generate_response")
        builder.add_edge("prepare_meta", "generate_response")
        builder.add_edge("merge_turn", "evaluate_completeness")
        builder.add_conditional_edges(
            "evaluate_completeness",
            self._route_after_completeness,
            {
                "ready": "validate_nli",
                "incomplete": "detect_contract_signals",
            },
        )
        builder.add_edge("validate_nli", "detect_contract_signals")
        builder.add_edge("detect_contract_signals", "decide_state")
        builder.add_edge("decide_state", "prepare_downstream")
        builder.add_edge("finalize_confirmation", "prepare_downstream")
        builder.add_edge("prepare_doc_action", "prepare_downstream")
        builder.add_edge("reject_confirmation", "prepare_downstream")
        builder.add_edge("prepare_downstream", "generate_response")
        builder.add_edge("generate_response", "persist_session")
        builder.add_edge("persist_session", END)

        return builder.compile()

    def _load_session_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Load or create the session snapshot that anchors the current turn."""
        session_id = state["session_id"]
        session_snapshot = self.state_manager.read_session(session_id)
        if session_snapshot is None:
            session_snapshot = self.state_manager.create_session(
                session_id=session_id,
                offre_id=state.get("offre_id"),
            )

        return {
            "session_snapshot": session_snapshot,
            "previous_state": str(session_snapshot.get("state", ConversationState.INIT.value)),
            "offre_id": str(session_snapshot["offre_id"]),
            "entites_validees": deepcopy(session_snapshot.get("entites_validees", {})),
            "dialogue_state": deepcopy(session_snapshot.get("dialogue_state", {})),
            "priority_status": deepcopy(session_snapshot.get("priority_status", {})),
            "layer2_questions_asked": list(session_snapshot.get("layer2_questions_asked", [])),
            "description_brute": str(session_snapshot.get("description_brute", "")),
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)),
            "validation_nli": deepcopy(session_snapshot.get("validation_nli")),
            "signaux_contractuels": deepcopy(
                session_snapshot.get(
                    "signaux_contractuels",
                    {"nda_required": False, "exclusivity_detected": False},
                )
            ),
            "alerts": [],
            "response_alerts": [],
            "pending_field_key": None,
            "explicit_field_request": None,
            "explicit_field_updates": {},
            "missing_fields_matching": list(session_snapshot.get("champs_manquants", [])),
            "blocking_missing_fields": list(session_snapshot.get("champs_manquants", [])),
            "guided_layer2_missing_fields": [],
            "docgen_pending_fields": list(session_snapshot.get("docgen_pending_fields", [])),
            "should_call_ner": False,
            "should_call_matching": False,
            "should_propose_nda": False,
            "should_call_docgen": False,
            "suggested_actions": [],
            "review_summary": None,
            "matching_payload": None,
            "ner_output": None,
            "docgen_context": None,
            "matching_result": None,
            "docgen_result": None,
            "offre_json": None,
            "draft_offre_json": None,
            "requested_doc_type": str(session_snapshot.get("requested_doc_type") or "").strip() or None,
            "requested_doc_mode": str(session_snapshot.get("requested_doc_mode") or "").strip() or None,
            "selected_candidate_id": str(session_snapshot.get("selected_candidate_id") or "").strip() or None,
            "counterparty_profile": deepcopy(session_snapshot.get("counterparty_profile", {})),
        }

    def _normalize_turn_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Normalize the current chat or form input into the internal slot shape."""
        session_snapshot = state["session_snapshot"]
        pending_field_name = str(session_snapshot.get("pending_field") or "").strip()
        turn_update = self.slot_filler.fill_slots(
            message=state.get("message"),
            form_payload=state.get("form_payload", {}),
        )
        pending_field_updates = _build_pending_field_updates(
            pending_field=pending_field_name,
            message=turn_update["normalized_input"].get("message"),
            form_payload=state.get("form_payload", {}),
            entites_validees=turn_update["entites_validees"],
        )
        structured_field_matches = _find_structured_dialogue_field_matches(
            turn_update["normalized_input"].get("message"),
        )
        explicit_field_request, explicit_field_value = _extract_explicit_dialogue_field_reference(
            turn_update["normalized_input"].get("message"),
        )
        if len(structured_field_matches) >= 2:
            explicit_field_request, explicit_field_value = None, None
        structured_field_updates = (
            _extract_structured_dialogue_field_updates(
                turn_update["normalized_input"].get("message"),
            )
            if not pending_field_updates and not explicit_field_request
            else {}
        )
        message_field_updates = (
            _extract_dialogue_field_hints_from_message(
                turn_update["normalized_input"].get("message"),
            )
            if not pending_field_updates and not explicit_field_request
            else {}
        )
        explicit_field_updates = (
            {explicit_field_request: explicit_field_value}
            if explicit_field_request and explicit_field_value
            else {}
        )
        for field_name, field_value in structured_field_updates.items():
            explicit_field_updates.setdefault(field_name, field_value)
        for field_name, field_value in message_field_updates.items():
            explicit_field_updates.setdefault(field_name, field_value)
        _seed_entities_from_dialogue_field_updates(
            entites_validees=turn_update["entites_validees"],
            field_updates=explicit_field_updates,
        )
        normalized_message = _normalize_text(
            str(turn_update["normalized_input"].get("message") or "")
        )
        modification_preempts_document = wants_modify_offer(normalized_message)
        # A message captured as the answer to a pending CONTENT question is
        # consumed as that answer ONLY: re-scanning it for a document type let
        # incidental wording inside an answer hijack the active docgen flow
        # (same protection as the structured extractors above). The doc-type
        # and doc-mode prompts are the exception: their answers ("NDA", "un
        # modele standard"...) are precisely document-type/mode selections.
        suppress_doc_probe = bool(pending_field_updates) and pending_field_name not in {
            DOC_TYPE_PENDING_FIELD,
            DOC_MODE_PENDING_FIELD,
        }
        requested_doc_type = (
            None
            if suppress_doc_probe or modification_preempts_document
            else _extract_requested_doc_type(turn_update["normalized_input"].get("message"))
        )
        requested_doc_mode = (
            None
            if suppress_doc_probe or modification_preempts_document
            else _extract_requested_doc_mode(turn_update["normalized_input"].get("message"))
        )
        counterparty_name = None
        if (
            requested_doc_type
            or str(session_snapshot.get("requested_doc_type") or "").strip()
            or pending_field_name in {DOC_MODE_PENDING_FIELD, *COUNTERPARTY_DOC_FIELDS}
        ):
            counterparty_name = _extract_counterparty_name_from_doc_request(
                turn_update["normalized_input"].get("message"),
            )
        if counterparty_name:
            explicit_field_updates.setdefault("counterparty_name", counterparty_name)
        return {
            "turn_update": turn_update,
            "pending_field_updates": pending_field_updates,
            "normalized_input": turn_update["normalized_input"],
            "explicit_field_request": (
                explicit_field_request if explicit_field_request and not explicit_field_value else None
            ),
            "explicit_field_updates": explicit_field_updates,
            "requested_doc_type": (
                requested_doc_type
                or (
                    str(session_snapshot.get("requested_doc_type") or "").strip()
                    if not modification_preempts_document
                    else ""
                )
                or None
            ),
            "requested_doc_mode": (
                requested_doc_mode
                or (
                    str(session_snapshot.get("requested_doc_mode") or "").strip()
                    if not modification_preempts_document
                    else ""
                )
                or None
            ),
        }

    def _route_intent_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Classify the turn as advisory, offer-building, or confirmation handling."""
        normalized_input = state["normalized_input"]
        previous_state = state.get("previous_state", ConversationState.INIT.value)
        message = str(normalized_input.get("message") or "")
        form_payload = normalized_input.get("form_payload", {})
        turn_entities = state["turn_update"]["entites_validees"]
        session_snapshot = state["session_snapshot"]
        pending_field_name = str(session_snapshot.get("pending_field") or "").strip()

        # Fast path: meta questions like "what can you do" or "quel est ton role"
        # never trigger slot fill or matching. We only check this when the turn
        # is plain conversational text - if the user is answering a pending
        # slot question, confirming an offer, or submitting a form, we must
        # NOT hijack their reply into a meta answer.
        if (
            message
            and not form_payload
            and previous_state
            not in {
                ConversationState.CONFIRMING.value,
                ConversationState.NDA_PROPOSED.value,
                ConversationState.OFFER_REVIEW.value,
                ConversationState.COMPLETE.value,
            }
            and not pending_field_name
        ):
            meta_intent = detect_assistant_meta_intent(message)
            if meta_intent is not None:
                return {
                    "intent_mode": "assistant_meta",
                    "intent_details": {
                        "intent": "assistant_meta",
                        "confidence": 0.98,
                        "source": "rule",
                        "reason": (
                            f"Detected an assistant_meta question (sub-intent: {meta_intent})."
                        ),
                    },
                }

        intent_details = self.intent_router.classify_intent(
            message=message,
            form_payload=form_payload,
            previous_state=previous_state,
            extracted_entities=turn_entities,
            known_entities=session_snapshot.get("entites_validees", {}),
        )
        try:
            pending_docgen_question = bool(
                pending_field_name
                and get_dialogue_field_definition(pending_field_name).layer == "docgen"
            )
        except KeyError:
            pending_docgen_question = False
        active_document_flow = bool(
            state.get("requested_doc_type")
            or session_snapshot.get("requested_doc_type")
            or pending_field_name in {DOC_TYPE_PENDING_FIELD, DOC_MODE_PENDING_FIELD}
            or pending_docgen_question
        )
        normalized_message = _normalize_text(message)
        if not form_payload and wants_modify_offer(normalized_message):
            # Explicit offer edits always preempt a paused document questionnaire.
            # A value-bearing edit is merged immediately; a field-only request opens
            # one targeted clarification question.
            has_edit_value = bool(state.get("explicit_field_updates"))
            intent_details = {
                "intent": "offer_building" if has_edit_value else "modify_offer",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Explicit offer modification preempts the active workflow.",
            }
        elif state.get("explicit_field_updates") and previous_state in {
            ConversationState.CLARIFYING.value,
            ConversationState.OFFER_REVIEW.value,
            ConversationState.COMPLETE.value,
            ConversationState.NDA_PROPOSED.value,
        }:
            intent_details = {
                "intent": "offer_building",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Detected an explicit scoped update to the active offer.",
            }
        elif (
            active_document_flow
            and not form_payload
            and wants_launch_matching(normalized_message)
        ):
            # A downstream action must be able to preempt a paused document
            # questionnaire. Otherwise a legacy/incomplete RFP flow swallows
            # "lancer la recherche" and repeats its pending question forever.
            intent_details = {
                "intent": "launch_matching",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Explicit matching action preempts the active document questionnaire.",
            }
        elif (
            pending_field_name == DOC_TYPE_PENDING_FIELD
            and state.get("requested_doc_type")
        ):
            intent_details = {
                "intent": "generate_doc",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Detected explicit document-type selection after a document-generation prompt.",
            }
        elif (
            pending_field_name == DOC_MODE_PENDING_FIELD
            and state.get("requested_doc_mode")
        ):
            intent_details = {
                "intent": "generate_doc",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Detected explicit document-mode selection after a document-generation prompt.",
            }
        elif (
            pending_field_name
            and pending_field_name not in {DOC_TYPE_PENDING_FIELD, DOC_MODE_PENDING_FIELD}
            and _build_pending_field_updates(
                pending_field=pending_field_name,
                message=message,
                form_payload=form_payload,
                entites_validees={},
            )
        ):
            intent_details = {
                "intent": "offer_building",
                "confidence": 0.99,
                "source": "rule",
                "reason": "Detected a direct answer to the currently pending field.",
            }
        return {
            "intent_mode": str(intent_details["intent"]),
            "intent_details": intent_details,
        }

    def _prepare_advisory_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Prepare the state used by advisory-only turns."""
        session_snapshot = state["session_snapshot"]
        return {
            "conversation_state": ConversationState.ADVISING.value,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "response_alerts": [],
            "alerts": [],
            "pending_field_key": None,
            "pending_question": None,
            "missing_fields_matching": [],
            "blocking_missing_fields": [],
            "guided_layer2_missing_fields": [],
            "missing_fields_bass": [],
            "missing_fields_docgen": [],
            "suggested_actions": [],
            "review_summary": None,
            "draft_offre_json": None,
        }

    def _prepare_meta_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Prepare the state used by meta turns on the Operational channel.

        Meta questions ("what can you do", "quel est ton role") must produce a
        natural reply without going through slot-fill or matching readiness.
        We clear the same operational state as the advisory branch and tag the
        conversation_state so the response generator picks up the
        ``assistant_meta`` prompt that explicitly forbids rigid templates.
        """
        session_snapshot = state["session_snapshot"]
        return {
            "conversation_state": ConversationState.ASSISTANT_META.value,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "response_alerts": [],
            "alerts": [],
            "pending_field_key": None,
            "pending_question": None,
            "missing_fields_matching": [],
            "blocking_missing_fields": [],
            "guided_layer2_missing_fields": [],
            "missing_fields_bass": [],
            "missing_fields_docgen": [],
            "suggested_actions": [],
            "review_summary": None,
            "draft_offre_json": None,
        }

    def _merge_turn_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Merge the current turn entities and text into the session memory."""
        session_snapshot = state["session_snapshot"]
        previous_entities = session_snapshot.get("entites_validees", {})
        previous_dialogue_state = session_snapshot.get("dialogue_state", {})
        turn_update = state["turn_update"]
        combined_form_payload = dict(state.get("form_payload", {}))
        combined_form_payload.update(state.get("pending_field_updates", {}))
        combined_form_payload.update(state.get("explicit_field_updates", {}))
        scoped_turn_entities = _filter_turn_entities_for_scoped_updates(
            turn_update.get("entites_validees", {}),
            {
                **state.get("pending_field_updates", {}),
                **state.get("explicit_field_updates", {}),
            },
        )
        merged_entities = merge_entity_payloads(
            previous_entities,
            scoped_turn_entities,
        )
        dialogue_state, priority_status = build_dialogue_state_snapshot(
            current_state=previous_dialogue_state,
            entites_validees=merged_entities,
            raw_form_payload=combined_form_payload,
        )
        counterparty_profile = _build_counterparty_profile_from_dialogue_state(dialogue_state)

        merged_description = _append_description(
            existing=str(session_snapshot.get("description_brute", "")),
            new=str(turn_update.get("description_brute", "")),
        )

        # Preserve free-form refinements made on an already-active offer as internal
        # partner expectations, even when they do not map to a narrow NER slot. This
        # is the "internal offer memory" that the visible summary, docgen context and
        # (future) matching enrichment all read from.
        previous_state = str(state.get("previous_state") or "")
        scoped_updates = {
            **state.get("pending_field_updates", {}),
            **state.get("explicit_field_updates", {}),
        }
        if previous_state in {
            ConversationState.OFFER_REVIEW.value,
            ConversationState.COMPLETE.value,
        } and (
            not scoped_updates
            or _looks_like_soft_partner_preference(
                str((state.get("normalized_input") or {}).get("message") or "")
            )
        ):
            refinement_text = str(
                (state.get("normalized_input") or {}).get("message")
                or turn_update.get("description_brute")
                or ""
            ).strip()
            _append_partner_expectation(dialogue_state, refinement_text)

        return {
            "entites_validees": merged_entities,
            "dialogue_state": dialogue_state,
            "priority_status": priority_status,
            "description_brute": merged_description,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "counterparty_profile": counterparty_profile,
        }

    def _evaluate_completeness_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Compute missing fields for Matching, BASS, and DocGen readiness."""
        entities = state["entites_validees"]
        missing_matching = champs_manquants(entities, pipeline="matching")
        missing_bass = champs_manquants(entities, pipeline="bass")
        missing_docgen = champs_manquants(entities, pipeline="docgen")
        blocking_missing_fields = get_blocking_missing_fields(state.get("priority_status", {}))
        guided_layer2_missing_fields = _get_guided_layer2_missing_fields(
            state.get("priority_status", {}),
        )

        return {
            "missing_fields_matching": missing_matching,
            "blocking_missing_fields": blocking_missing_fields,
            "guided_layer2_missing_fields": guided_layer2_missing_fields,
            "missing_fields_bass": missing_bass,
            "missing_fields_docgen": missing_docgen,
        }

    def _validate_nli_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Run the NLI coherence check when the offer is ready for validation."""
        secteur = _get_primary_entity_value(state["entites_validees"], "secteur")
        description = state.get("description_brute", "")
        if not secteur or not description:
            return {
                "validation_nli": {
                    "coherent": True,
                    "entailment_score": 0.0,
                    "alerte": None,
                    "model_name": getattr(self.nli_validator, "model_name", "unknown"),
                }
            }

        try:
            validation = self.nli_validator.validate_coherence(
                secteur=secteur,
                description=description,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            logger.warning("NLI validation unavailable for this turn: %s", exc)
            validation = {
                "coherent": True,
                "entailment_score": 0.0,
                "alerte": None,
                "model_name": getattr(self.nli_validator, "model_name", "unknown"),
            }

        return {"validation_nli": validation}

    def _detect_contract_signals_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Detect NDA and exclusivity signals from the merged offer context."""
        signaux_contractuels = detecter_signaux_contractuels(
            texte=state.get("description_brute", ""),
            ner_output={"entites_validees": state.get("entites_validees", {})},
        )
        return {"signaux_contractuels": signaux_contractuels}

    def _decide_state_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Choose the next conversation state for non-confirmation offer turns."""
        session_snapshot = state["session_snapshot"]
        blocking_missing_fields = list(state.get("blocking_missing_fields", []))
        guided_layer2_missing_fields = list(state.get("guided_layer2_missing_fields", []))
        signaux_contractuels = dict(state.get("signaux_contractuels", {}))
        validation_nli = dict(state.get("validation_nli") or {})
        alerts = _collect_alerts(signaux_contractuels, validation_nli)
        layer2_questions_asked = list(state.get("layer2_questions_asked", []))
        previous_pending_field = str(session_snapshot.get("pending_field") or "").strip()
        explicit_field_request = str(state.get("explicit_field_request") or "").strip()
        active_doc_type = str(
            state.get("requested_doc_type")
            or session_snapshot.get("requested_doc_type")
            or ""
        ).strip()
        active_doc_mode = str(
            state.get("requested_doc_mode")
            or session_snapshot.get("requested_doc_mode")
            or ""
        ).strip()
        pending_field: str | None = None
        pending_question: str | None = None
        conversation_state: str
        should_call_docgen = False
        docgen_pending_fields: list[str] = []

        if explicit_field_request:
            pending_field = explicit_field_request
            pending_question = get_dialogue_field_definition(explicit_field_request).question
            conversation_state = ConversationState.CLARIFYING.value
        elif active_doc_type:
            resolved_doc_mode = _resolve_doc_mode(
                requested_doc_type=active_doc_type,
                requested_doc_mode=active_doc_mode,
                message=str(state.get("message") or ""),
                selected_candidate_id=str(
                    state.get("selected_candidate_id")
                    or session_snapshot.get("selected_candidate_id")
                    or ""
                ).strip()
                or None,
            )
            if not resolved_doc_mode:
                pending_field = DOC_MODE_PENDING_FIELD
                pending_question = _build_docgen_mode_prompt(
                    requested_doc_type=active_doc_type,
                    has_matching=bool(state.get("matching_result") or session_snapshot.get("matching_result")),
                )
                conversation_state = ConversationState.CLARIFYING.value
            else:
                missing_doc_fields = _get_docgen_missing_fields_for_type_and_mode(
                    requested_doc_type=active_doc_type,
                    requested_doc_mode=resolved_doc_mode,
                    dialogue_state=state.get("dialogue_state", {}),
                    entites_validees=state.get("entites_validees", {}),
                    signaux_contractuels=signaux_contractuels,
                    selected_candidate_id=str(
                        state.get("selected_candidate_id")
                        or session_snapshot.get("selected_candidate_id")
                        or ""
                    ).strip()
                    or None,
                    counterparty_profile=state.get("counterparty_profile")
                    or session_snapshot.get("counterparty_profile", {}),
                )
                docgen_pending_fields = list(missing_doc_fields)
                if missing_doc_fields:
                    pending_field = missing_doc_fields[0]
                    pending_question = _build_docgen_missing_question_for_mode(
                        requested_doc_type=active_doc_type,
                        requested_doc_mode=resolved_doc_mode,
                        field_name=pending_field,
                        remaining_count=len(missing_doc_fields),
                    )
                    conversation_state = ConversationState.CLARIFYING.value
                else:
                    conversation_state = ConversationState.COMPLETE.value
                    should_call_docgen = True
                active_doc_mode = resolved_doc_mode
        elif blocking_missing_fields:
            pending_field = select_next_blocking_field(state.get("priority_status", {}))
            pending_question = (
                get_dialogue_field_definition(pending_field).question
                if pending_field
                else None
            )
            if _count_entities(state.get("entites_validees", {})) > 0:
                conversation_state = ConversationState.CLARIFYING.value
            else:
                conversation_state = ConversationState.COLLECTING.value
        else:
            next_layer2_field = _select_guided_layer2_field(
                guided_layer2_missing_fields=guided_layer2_missing_fields,
                layer2_questions_asked=layer2_questions_asked,
                previous_pending_field=previous_pending_field,
            )
            if next_layer2_field is not None and not _should_fast_track_to_offer_review(
                dialogue_state=state.get("dialogue_state", {}),
            ):
                pending_field = next_layer2_field
                pending_question = get_dialogue_field_definition(next_layer2_field).question
                conversation_state = ConversationState.CLARIFYING.value
                if next_layer2_field not in layer2_questions_asked:
                    layer2_questions_asked.append(next_layer2_field)
            else:
                conversation_state = ConversationState.OFFER_REVIEW.value

        response_alerts = [
            alert
            for alert in alerts
            if alert != signaux_contractuels.get("message_nda")
        ]
        review_summary = (
            _build_offer_review_summary(
                dialogue_state=state.get("dialogue_state", {}),
                entites_validees=state.get("entites_validees", {}),
                guided_layer2_missing_fields=guided_layer2_missing_fields,
                owner_company_name=str(
                    (state.get("session_snapshot") or {}).get("owner_company_name") or ""
                ).strip()
                or None,
            )
            if conversation_state == ConversationState.OFFER_REVIEW.value
            else None
        )
        suggested_actions = (
            list(DEFAULT_REVIEW_ACTIONS)
            if conversation_state == ConversationState.OFFER_REVIEW.value
            else []
        )

        return {
            "conversation_state": conversation_state,
            "alerts": alerts,
            "response_alerts": response_alerts,
            "pending_field_key": pending_field,
            "pending_question": pending_question,
            "layer2_questions_asked": layer2_questions_asked,
            "docgen_pending_fields": docgen_pending_fields,
            "review_summary": review_summary,
            "suggested_actions": suggested_actions,
            "should_call_ner": False,
            "should_call_matching": False,
            "should_propose_nda": False,
            "should_call_docgen": should_call_docgen,
            "requested_doc_type": active_doc_type or None,
            "requested_doc_mode": active_doc_mode or None,
            "draft_offre_json": (
                _build_offer_json(
                    offre_id=state["offre_id"],
                    conversation_state=conversation_state,
                    description_brute=state.get("description_brute", ""),
                    entites_validees=state.get("entites_validees", {}),
                    dialogue_state=state.get("dialogue_state", {}),
                    priority_status=state.get("priority_status", {}),
                    validation_nli=validation_nli,
                    signaux_contractuels=signaux_contractuels,
                    missing_fields_bass=state.get("missing_fields_bass", []),
                    missing_fields_matching=blocking_missing_fields,
                    conversation_turns=int(state.get("conversation_turns", 0)),
                )
                if conversation_state in {
                    ConversationState.OFFER_REVIEW.value,
                    ConversationState.COMPLETE.value,
                }
                else None
            ),
        }

    def _finalize_confirmation_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Handle explicit confirmation after `confirming` or `nda_proposed` states."""
        previous_state = state.get("previous_state", ConversationState.INIT.value)
        intent_mode = str(state.get("intent_mode") or "").strip().lower()
        session_snapshot = state["session_snapshot"]
        validation_nli = dict(session_snapshot.get("validation_nli") or {})
        signaux_contractuels = dict(
            session_snapshot.get(
                "signaux_contractuels",
                {"nda_required": False, "exclusivity_detected": False},
            )
        )
        alerts = _collect_alerts(signaux_contractuels, validation_nli)
        response_alerts = [
            alert
            for alert in alerts
            if alert != signaux_contractuels.get("message_nda")
        ]
        explicit_matching_launch = intent_mode == "launch_matching"

        if previous_state == ConversationState.NDA_PROPOSED.value:
            conversation_state = ConversationState.COMPLETE.value
            should_call_docgen = bool(signaux_contractuels.get("nda_required"))
            should_propose_nda = False
        elif explicit_matching_launch:
            # Launching the search is an execution action, not a blocking
            # contractual confirmation step. Keep the NDA warning visible in the
            # response, but do not divert the user into an `nda_proposed` gate.
            conversation_state = ConversationState.COMPLETE.value
            should_call_docgen = False
            should_propose_nda = False
            response_alerts = alerts
        elif signaux_contractuels.get("nda_required"):
            conversation_state = ConversationState.NDA_PROPOSED.value
            should_call_docgen = False
            should_propose_nda = True
        else:
            conversation_state = ConversationState.COMPLETE.value
            should_call_docgen = False
            should_propose_nda = False

        draft_offre_json = _build_offer_json(
            offre_id=state["offre_id"],
            conversation_state=conversation_state,
            description_brute=str(session_snapshot.get("description_brute", "")),
            entites_validees=session_snapshot.get("entites_validees", {}),
            dialogue_state=session_snapshot.get("dialogue_state", {}),
            priority_status=session_snapshot.get("priority_status", {}),
            validation_nli=validation_nli,
            signaux_contractuels=signaux_contractuels,
            missing_fields_bass=champs_manquants(
                session_snapshot.get("entites_validees", {}),
                pipeline="bass",
            ),
            missing_fields_matching=champs_manquants(
                session_snapshot.get("entites_validees", {}),
                pipeline="matching",
            ),
            conversation_turns=int(session_snapshot.get("conversation_turns", 0)) + 1,
        )

        return {
            "conversation_state": conversation_state,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "entites_validees": deepcopy(session_snapshot.get("entites_validees", {})),
            "dialogue_state": deepcopy(session_snapshot.get("dialogue_state", {})),
            "priority_status": deepcopy(session_snapshot.get("priority_status", {})),
            "layer2_questions_asked": list(session_snapshot.get("layer2_questions_asked", [])),
            "description_brute": str(session_snapshot.get("description_brute", "")),
            "validation_nli": validation_nli,
            "signaux_contractuels": signaux_contractuels,
            "missing_fields_matching": champs_manquants(
                session_snapshot.get("entites_validees", {}),
                pipeline="matching",
            ),
            "blocking_missing_fields": [],
            "guided_layer2_missing_fields": _get_guided_layer2_missing_fields(
                session_snapshot.get("priority_status", {}),
            ),
            "missing_fields_bass": champs_manquants(
                session_snapshot.get("entites_validees", {}),
                pipeline="bass",
            ),
            "missing_fields_docgen": champs_manquants(
                session_snapshot.get("entites_validees", {}),
                pipeline="docgen",
            ),
            "alerts": alerts,
            "response_alerts": response_alerts,
            "pending_field_key": None,
            "pending_question": None,
            "review_summary": None,
            "suggested_actions": [],
            "requested_doc_type": None,
            "requested_doc_mode": None,
            "docgen_pending_fields": [],
            "should_call_ner": True,
            "should_call_matching": False,
            "should_propose_nda": should_propose_nda,
            "should_call_docgen": should_call_docgen,
            "draft_offre_json": draft_offre_json,
        }

    def _prepare_doc_action_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Handle an explicit document-generation choice from the offer review state."""
        session_snapshot = state["session_snapshot"]
        previous_state = str(
            state.get("previous_state")
            or session_snapshot.get("state")
            or ConversationState.INIT.value
        ).strip()
        validation_nli = dict(session_snapshot.get("validation_nli") or {})
        signaux_contractuels = dict(
            session_snapshot.get(
                "signaux_contractuels",
                {"nda_required": False, "exclusivity_detected": False},
            )
        )
        alerts = _collect_alerts(signaux_contractuels, validation_nli)
        response_alerts = [
            alert
            for alert in alerts
            if alert != signaux_contractuels.get("message_nda")
        ]
        requested_doc_type = str(
            state.get("requested_doc_type")
            or session_snapshot.get("requested_doc_type")
            or ""
        ).strip()
        requested_doc_mode = str(
            state.get("requested_doc_mode")
            or session_snapshot.get("requested_doc_mode")
            or ""
        ).strip()
        selected_candidate_id = str(
            state.get("selected_candidate_id")
            or session_snapshot.get("selected_candidate_id")
            or ""
        ).strip() or None
        previous_entities = session_snapshot.get("entites_validees", {})
        previous_dialogue_state = session_snapshot.get("dialogue_state", {})
        turn_update = state.get("turn_update", {})
        combined_form_payload = dict(state.get("form_payload", {}))
        combined_form_payload.update(state.get("pending_field_updates", {}))
        combined_form_payload.update(state.get("explicit_field_updates", {}))
        scoped_turn_entities = _filter_turn_entities_for_scoped_updates(
            turn_update.get("entites_validees", {}),
            {
                **state.get("pending_field_updates", {}),
                **state.get("explicit_field_updates", {}),
            },
        )
        merged_entities = merge_entity_payloads(
            previous_entities,
            scoped_turn_entities,
        )
        dialogue_state, priority_status = build_dialogue_state_snapshot(
            current_state=previous_dialogue_state,
            entites_validees=merged_entities,
            raw_form_payload=combined_form_payload,
        )
        counterparty_profile = _build_counterparty_profile_from_dialogue_state(dialogue_state)
        merged_description = _append_description(
            existing=str(session_snapshot.get("description_brute", "")),
            new=str(turn_update.get("description_brute", "")),
        )

        resolved_doc_type = requested_doc_type or (
            "NDA"
            if (
                previous_state == ConversationState.NDA_PROPOSED.value
                and signaux_contractuels.get("nda_required")
            )
            else ""
        )
        resolved_doc_mode = _resolve_doc_mode(
            requested_doc_type=resolved_doc_type,
            requested_doc_mode=requested_doc_mode,
            message=str(state.get("message") or ""),
            selected_candidate_id=selected_candidate_id,
        ) if resolved_doc_type else ""

        missing_doc_fields: list[str] = []
        pending_field_key: str | None = None

        if not resolved_doc_type:
            conversation_state = ConversationState.CLARIFYING.value
            should_call_docgen = False
            pending_question = (
                "Quel document souhaitez-vous preparer ? "
                "Vous pouvez me demander par exemple un RFP, un NDA ou une lettre d'intention (LOI)."
            )
            pending_field_key = DOC_TYPE_PENDING_FIELD
            response_alerts = []
            alerts = []
        elif not resolved_doc_mode:
            conversation_state = ConversationState.CLARIFYING.value
            should_call_docgen = False
            pending_question = _build_docgen_mode_prompt(
                requested_doc_type=resolved_doc_type,
                has_matching=bool(state.get("matching_result") or session_snapshot.get("matching_result")),
            )
            pending_field_key = DOC_MODE_PENDING_FIELD
        else:
            missing_doc_fields = _get_docgen_missing_fields_for_type_and_mode(
                requested_doc_type=resolved_doc_type,
                requested_doc_mode=resolved_doc_mode,
                dialogue_state=dialogue_state,
                entites_validees=merged_entities,
                signaux_contractuels=signaux_contractuels,
                selected_candidate_id=selected_candidate_id,
                counterparty_profile=counterparty_profile,
            )
            if missing_doc_fields:
                conversation_state = ConversationState.CLARIFYING.value
                should_call_docgen = False
                pending_field_key = missing_doc_fields[0]
                pending_question = _build_docgen_missing_question_for_mode(
                    requested_doc_type=resolved_doc_type,
                    requested_doc_mode=resolved_doc_mode,
                    field_name=missing_doc_fields[0],
                    remaining_count=len(missing_doc_fields),
                )
            else:
                conversation_state = ConversationState.COMPLETE.value
                should_call_docgen = True
                pending_question = None

        draft_offre_json = _build_offer_json(
            offre_id=state["offre_id"],
            conversation_state=conversation_state,
            description_brute=merged_description,
            entites_validees=merged_entities,
            dialogue_state=dialogue_state,
            priority_status=priority_status,
            validation_nli=validation_nli,
            signaux_contractuels=signaux_contractuels,
            missing_fields_bass=champs_manquants(
                merged_entities,
                pipeline="bass",
            ),
            missing_fields_matching=champs_manquants(
                merged_entities,
                pipeline="matching",
            ),
            conversation_turns=int(session_snapshot.get("conversation_turns", 0)) + 1,
        )

        return {
            "conversation_state": conversation_state,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "entites_validees": merged_entities,
            "dialogue_state": dialogue_state,
            "priority_status": priority_status,
            "layer2_questions_asked": list(session_snapshot.get("layer2_questions_asked", [])),
            "description_brute": merged_description,
            "validation_nli": validation_nli,
            "signaux_contractuels": signaux_contractuels,
            "missing_fields_matching": champs_manquants(
                merged_entities,
                pipeline="matching",
            ),
            "blocking_missing_fields": [],
            "guided_layer2_missing_fields": _get_guided_layer2_missing_fields(
                priority_status,
            ),
            "missing_fields_bass": champs_manquants(
                merged_entities,
                pipeline="bass",
            ),
            "missing_fields_docgen": champs_manquants(
                merged_entities,
                pipeline="docgen",
            ),
            "docgen_pending_fields": list(missing_doc_fields),
            "alerts": alerts,
            "response_alerts": response_alerts,
            "pending_field_key": pending_field_key,
            "pending_question": pending_question,
            "review_summary": None,
            "suggested_actions": [],
            "should_call_ner": False,
            "should_call_matching": False,
            "should_propose_nda": False,
            "should_call_docgen": should_call_docgen,
            "requested_doc_type": resolved_doc_type or None,
            "requested_doc_mode": resolved_doc_mode or None,
            "selected_candidate_id": selected_candidate_id,
            "counterparty_profile": counterparty_profile,
            "draft_offre_json": draft_offre_json if conversation_state == ConversationState.COMPLETE.value else None,
        }

    def _reject_confirmation_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Return the dialogue to a clarification state after a negative answer."""
        session_snapshot = state["session_snapshot"]
        existing_alerts = list(session_snapshot.get("alerts", []))
        requested_field = str(state.get("explicit_field_request") or "").strip()
        if requested_field:
            try:
                custom_edit_prompt = get_dialogue_field_definition(requested_field).question
            except KeyError:
                custom_edit_prompt = "Quelle nouvelle valeur souhaitez-vous enregistrer ?"
        else:
            custom_edit_prompt = (
                "Quel element souhaitez-vous corriger ? Par exemple : "
                "nom, secteur, zone cible, certifications requises, duree souhaitee ou budget prevu."
            )
        existing_alerts.append(custom_edit_prompt)

        return {
            "conversation_state": ConversationState.CLARIFYING.value,
            "conversation_turns": int(session_snapshot.get("conversation_turns", 0)) + 1,
            "entites_validees": deepcopy(session_snapshot.get("entites_validees", {})),
            "dialogue_state": deepcopy(session_snapshot.get("dialogue_state", {})),
            "priority_status": deepcopy(session_snapshot.get("priority_status", {})),
            "layer2_questions_asked": list(session_snapshot.get("layer2_questions_asked", [])),
            "description_brute": str(session_snapshot.get("description_brute", "")),
            "validation_nli": deepcopy(session_snapshot.get("validation_nli")),
            "signaux_contractuels": deepcopy(
                session_snapshot.get(
                    "signaux_contractuels",
                    {"nda_required": False, "exclusivity_detected": False},
                )
            ),
            "missing_fields_matching": list(session_snapshot.get("champs_manquants", [])),
            "blocking_missing_fields": list(session_snapshot.get("champs_manquants", [])),
            "guided_layer2_missing_fields": _get_guided_layer2_missing_fields(
                session_snapshot.get("priority_status", {}),
            ),
            "alerts": existing_alerts,
            "response_alerts": existing_alerts,
            "pending_field_key": requested_field or None,
            "pending_question": custom_edit_prompt,
            "review_summary": None,
            "suggested_actions": [],
            "requested_doc_type": None,
            "requested_doc_mode": None,
            "docgen_pending_fields": [],
            "should_call_ner": False,
            "should_call_matching": False,
            "should_propose_nda": False,
            "should_call_docgen": False,
            "draft_offre_json": None,
        }

    def _prepare_downstream_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Prepare optional downstream payloads once the graph reaches a ready state."""
        alerts = list(state.get("alerts", []))
        response_alerts = list(state.get("response_alerts", []))
        updates: dict[str, Any] = {
            "matching_payload": None,
            "docgen_context": None,
            "matching_result": None,
            "docgen_result": None,
            "offre_json": None,
            "alerts": alerts,
            "response_alerts": response_alerts,
        }

        draft_offre_json = state.get("draft_offre_json")
        conversation_state = state.get("conversation_state")

        if state.get("should_call_ner"):
            ner_description = _build_canonical_ner_summary(
                description_brute=str(state.get("description_brute", "")),
                dialogue_state=state.get("dialogue_state", {}),
                entites_validees=state.get("entites_validees", {}),
            )
            ner_output = self._call_ner(
                offre_id=str(state["offre_id"]),
                description=ner_description,
            )
            updates["ner_output"] = ner_output

            if ner_output is not None:
                # Faithful handoff: drive Matching from the partner-requirement
                # slots (authoritative per dialogue_schema), not from NER's
                # re-extraction of a prose summary that leads with the requester's
                # own sector. NER entities remain the fallback source for `nace`.
                matching_payload = {
                    "offre_id": state["offre_id"],
                    "entites": build_matching_entites_from_dialogue_state(
                        dialogue_state=state.get("dialogue_state", {}),
                        fallback_entities=ner_output.get("entites", {}),
                    ),
                    # Role 2: free-form refinements ride along as a non-breaking
                    # context hint (semantic partner expectations / ranking signals).
                    # They are NOT injected into `entites`, so the C1/C2/C3 algorithm
                    # is unchanged; matching may consume them later as soft signals.
                    "partner_expectations": _read_partner_expectations(
                        state.get("dialogue_state", {})
                    ),
                }
                requester_enterprise_id = str(
                    state.get("session_snapshot", {}).get("owner_enterprise_id") or ""
                ).strip()
                if requester_enterprise_id:
                    # Stable owner identity is an eligibility constraint: a company
                    # must never be recommended as a partner for its own offer.
                    matching_payload["requester_enterprise_id"] = requester_enterprise_id
                updates["matching_payload"] = matching_payload
                updates["should_call_matching"] = True

                matching_result, matching_error = self._call_matching(matching_payload)
                if matching_result is not None:
                    updates["matching_result"] = matching_result
                if matching_error is not None:
                    self._append_alert(updates, matching_error)
            else:
                self._append_alert(
                    updates,
                    "Le service NER local n'a pas pu fournir la charge canonique pour le Matching.",
                )

        if conversation_state in {
            ConversationState.NDA_PROPOSED.value,
            ConversationState.COMPLETE.value,
        } and draft_offre_json is not None:
            docgen_context = _build_docgen_context(
                draft_offre_json=draft_offre_json,
                description_brute=str(state.get("description_brute", "")),
                signaux_contractuels=state.get("signaux_contractuels", {}),
                requested_doc_type=str(state.get("requested_doc_type") or "").strip() or None,
                requested_doc_mode=str(state.get("requested_doc_mode") or "").strip() or None,
                counterparty_profile=state.get("counterparty_profile", {}),
                owner_profile=self._resolve_owner_profile(state),
            )
            updates["docgen_context"] = docgen_context

            if conversation_state == ConversationState.COMPLETE.value:
                updates["offre_json"] = draft_offre_json

            if state.get("should_call_docgen"):
                docgen_result, docgen_error = self._call_docgen(docgen_context)
                if docgen_result is not None:
                    updates["docgen_result"] = docgen_result
                    updates["requested_doc_type"] = None
                    updates["requested_doc_mode"] = None
                    updates["docgen_pending_fields"] = []
                if docgen_error is not None:
                    self._append_alert(updates, docgen_error)

        return updates

    def _generate_response_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Generate the final French reply for the current graph state."""
        docgen_result = state.get("docgen_result")
        docgen_doc_type = None
        if isinstance(docgen_result, Mapping):
            docgen_doc_type = str(docgen_result.get("doc_type") or "").strip() or None

        context = {
            "offre_id": state.get("offre_id"),
            "description_brute": state.get("description_brute", ""),
            "entites_validees": state.get("entites_validees", {}),
            "validation_nli": state.get("validation_nli"),
            "signaux_contractuels": state.get("signaux_contractuels"),
            "previous_state": state.get("previous_state"),
            "review_summary": state.get("review_summary"),
            "suggested_actions": state.get("suggested_actions", []),
            # Action-aware confirmation hints (P2): let the reply builder point the
            # user to the workspace where the freshly produced artifact now lives.
            "matching_ran": bool(state.get("should_call_matching"))
            or state.get("matching_result") is not None,
            # A requested DocGen call is not enough to claim that an artifact exists:
            # failed downstream calls are surfaced as alerts and must not produce a
            # "document generated" confirmation.
            "docgen_ran": docgen_result is not None,
            "docgen_doc_type": docgen_doc_type,
        }

        reply = self.response_generator.generate_response(
            mode=state.get("conversation_state", ConversationState.COLLECTING.value),
            message_utilisateur=str(state.get("message") or ""),
            contexte_offre=context,
            champs_manquants=state.get("blocking_missing_fields", []),
            pending_question=state.get("pending_question"),
            alerts=state.get("response_alerts", []),
            validation_nli=state.get("validation_nli") or {},
            signaux_contractuels=state.get("signaux_contractuels") or {},
        )
        llm_diagnostics_getter = getattr(self.response_generator, "get_last_llm_diagnostic", None)
        llm_diagnostics = None
        if callable(llm_diagnostics_getter):
            llm_diagnostics = llm_diagnostics_getter()
        return {
            "reply": reply,
            "llm_diagnostics": llm_diagnostics,
        }

    def _persist_session_node(self, state: DialogueGraphState) -> dict[str, Any]:
        """Persist the graph result back into the in-memory session manager."""
        updates = {
            "offre_id": state["offre_id"],
            "state": state.get("conversation_state", ConversationState.INIT.value),
            "normalized_input": state.get("normalized_input", {}),
            "description_brute": state.get("description_brute", ""),
            "entites_validees": deepcopy(state.get("entites_validees", {})),
            "dialogue_state": deepcopy(state.get("dialogue_state", {})),
            "priority_status": deepcopy(state.get("priority_status", {})),
            "layer2_questions_asked": list(state.get("layer2_questions_asked", [])),
            "alerts": list(state.get("alerts", [])),
            "champs_manquants": list(state.get("blocking_missing_fields", [])),
            "pending_field": state.get("pending_field_key"),
            "requested_doc_type": state.get("requested_doc_type"),
            "requested_doc_mode": state.get("requested_doc_mode"),
            "selected_candidate_id": state.get("selected_candidate_id"),
            "docgen_pending_fields": list(state.get("docgen_pending_fields", [])),
            "counterparty_profile": deepcopy(state.get("counterparty_profile", {})),
            "validation_nli": deepcopy(state.get("validation_nli")),
            "signaux_contractuels": deepcopy(state.get("signaux_contractuels", {})),
            "conversation_turns": int(state.get("conversation_turns", 0)),
            "latest_reply": state.get("reply"),
            "review_summary": state.get("review_summary"),
            "offre_json": deepcopy(state.get("offre_json")),
            "matching_payload": deepcopy(state.get("matching_payload")),
            "docgen_context": deepcopy(state.get("docgen_context")),
            "matching_result": deepcopy(state.get("matching_result")),
            "docgen_result": deepcopy(state.get("docgen_result")),
            "suggested_actions": list(state.get("suggested_actions", [])),
        }
        session_snapshot = self.state_manager.update_session(state["session_id"], updates)
        return {"session_snapshot": session_snapshot}

    def _route_after_intent(self, state: DialogueGraphState) -> str:
        """Return the next node key after intent classification."""
        return str(state.get("intent_mode", "unknown"))

    def _route_after_completeness(self, state: DialogueGraphState) -> str:
        """Route to NLI validation only when Matching-required fields are present."""
        return "ready" if (
            not state.get("missing_fields_matching")
            and not state.get("blocking_missing_fields")
        ) else "incomplete"

    def _resolve_owner_profile(self, state: DialogueGraphState) -> dict[str, Any]:
        """Resolve the authoritative owner enterprise profile for DocGen (spec 3.2).

        Prefers the persisted owner enterprise record; falls back to the session's
        authenticated owner name/contact. Never derives owner identity from
        free-text chat, so a document cannot mix owner account A with company text B.
        """
        session_snapshot = state.get("session_snapshot") or {}
        owner_enterprise_id = str(session_snapshot.get("owner_enterprise_id") or "").strip()
        profile: dict[str, Any] = {}
        getter = getattr(self.state_manager, "get_business_enterprise", None)
        if owner_enterprise_id and callable(getter):
            try:
                fetched = getter(owner_enterprise_id)
            except Exception:  # pragma: no cover - defensive
                fetched = None
            if isinstance(fetched, Mapping):
                profile = dict(fetched)
        owner_company = str(session_snapshot.get("owner_company_name") or "").strip()
        if owner_company:
            profile["display_name"] = owner_company
        if not str(profile.get("email_contact") or "").strip():
            owner_email = str(session_snapshot.get("owner_email") or "").strip()
            if owner_email:
                profile["email_contact"] = owner_email
        return profile

    def _call_ner(self, offre_id: str, description: str) -> dict[str, Any] | None:
        """Run the optional canonical NER extraction when a client is configured."""
        if self.ner_client is None:
            return None

        try:
            return self.ner_client(offre_id, description)
        except Exception:  # pragma: no cover - defensive path
            logger.exception("Dialogue NER handoff failed for offer '%s'.", offre_id)
            return None

    def _call_matching(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Run the optional Matching handoff and surface a compact alert on failure."""
        if self.matching_client is None:
            return None, None

        try:
            return self.matching_client(payload), None
        except Exception as exc:  # pragma: no cover - defensive path
            offre_id = str(payload.get("offre_id", "")).strip() or "unknown"
            logger.exception("Dialogue Matching handoff failed for offer '%s'.", offre_id)
            return None, (
                "Le service Matching local est indisponible ou a rejeté la charge canonique : "
                f"{exc}"
            )

    def _call_docgen(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Run the optional DocGen handoff and surface a compact alert on failure."""
        if self.docgen_client is None:
            return None, None

        try:
            return self.docgen_client(payload), None
        except Exception as exc:  # pragma: no cover - defensive path
            offre_id = str(payload.get("offre_id", "")).strip() or "unknown"
            logger.exception("Dialogue DocGen handoff failed for offer '%s'.", offre_id)
            return None, (
                "Le service DocGen local est indisponible ou a rejete la demande de document : "
                f"{exc}"
            )

    @staticmethod
    def _append_alert(updates: dict[str, Any], message: str) -> None:
        """Append one alert message to both stored and user-facing alert lists."""
        cleaned_message = message.strip()
        if not cleaned_message:
            return

        alerts = updates.setdefault("alerts", [])
        response_alerts = updates.setdefault("response_alerts", [])
        if cleaned_message not in alerts:
            alerts.append(cleaned_message)
        if cleaned_message not in response_alerts:
            response_alerts.append(cleaned_message)

    def _build_public_result(self, state: DialogueGraphState) -> dict[str, Any]:
        """Format the final graph state into the public dialogue service contract."""
        return {
            "session_id": state["session_id"],
            "offre_id": state["offre_id"],
            "reply": state.get("reply", ""),
            "state": state.get("conversation_state", ConversationState.INIT.value),
            "champs_manquants": list(state.get("blocking_missing_fields", [])),
            "offre_json": deepcopy(state.get("offre_json")),
            "matching_payload": deepcopy(state.get("matching_payload")),
            "docgen_context": deepcopy(state.get("docgen_context")),
            "alerts": list(state.get("alerts", [])),
            "suggested_actions": list(state.get("suggested_actions", [])),
            "review_summary": state.get("review_summary"),
            "llm_diagnostics": deepcopy(state.get("llm_diagnostics")),
            "validation_nli": deepcopy(state.get("validation_nli")),
            "signaux_contractuels": deepcopy(state.get("signaux_contractuels", {})),
            "should_call_ner": bool(state.get("should_call_ner", False)),
            "should_call_matching": bool(state.get("should_call_matching", False)),
            "should_propose_nda": bool(state.get("should_propose_nda", False)),
            "should_call_docgen": bool(state.get("should_call_docgen", False)),
            "matching_result": deepcopy(state.get("matching_result")),
            "docgen_result": deepcopy(state.get("docgen_result")),
        }


def _build_pending_field_updates(
    pending_field: Any,
    message: Any,
    form_payload: Mapping[str, Any] | None,
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
) -> dict[str, str]:
    """Capture direct answers to the currently pending dialogue question.

    The richer layered questionnaire asks one field at a time. Some answers,
    such as a plain company name, may not match the generic regex extractor.
    This helper uses the session's pending field as local context so short,
    direct replies can still populate the right slot.
    """
    field_name = str(pending_field or "").strip()
    cleaned_message = str(message or "").strip()
    if not field_name or not cleaned_message or form_payload:
        return {}

    normalized_pending_value = _normalize_pending_field_value(field_name, cleaned_message)
    if normalized_pending_value is None and not _looks_like_direct_pending_answer(field_name, cleaned_message):
        return {}

    stored_value = normalized_pending_value or cleaned_message
    mapped_entity_field = DIALOGUE_TO_ENTITY_FIELD_MAP.get(field_name)
    if (
        mapped_entity_field is not None
        and not entites_validees.get(mapped_entity_field)
        and not is_absence_value(field_name, stored_value)
    ):
        add_entity(
            entites_validees,
            mapped_entity_field,
            stored_value,
            MESSAGE_SCORE,
            "pending_field",
        )

    return {field_name: stored_value}


# Action verbs + artifacts that mark a message as a COMMAND (matched on the
# accent-stripped normalized text), not as content answering a pending question.
_PENDING_ANSWER_COMMAND_PATTERN = re.compile(
    r"\b(gener\w*|prepar\w*|redig\w*|cre\w*|lanc\w*|publi\w*)\b"
    r".*\b(document|rfp|nda|loi|ebf|lettre|recherche|matching|offre)\b"
)


def _looks_like_direct_pending_answer(field_name: str, message: str) -> bool:
    """Decide whether a message looks like a direct answer to one pending field."""
    cleaned_message = message.strip()
    if not cleaned_message or "?" in cleaned_message:
        return False

    normalized_message = _normalize_text(cleaned_message)
    if normalized_message in {
        "je ne sais pas",
        "j en sais rien",
        "aucune idee",
        "pas encore",
        "plus tard",
    }:
        return False

    # An action command ("generer un document", "lancer la recherche") or a
    # bare document-type selection ("LOI", "un NDA") is an instruction, never
    # the content answer to the pending question - capturing it as an answer
    # silently swallowed the command and derailed the intent routing.
    if _PENDING_ANSWER_COMMAND_PATTERN.search(normalized_message):
        return False
    if (
        len(cleaned_message.split()) <= 6
        and _extract_requested_doc_type(cleaned_message) is not None
    ):
        return False

    if field_name == "org_name":
        return _looks_like_company_name_answer(cleaned_message)
    if field_name == "counterparty_name":
        return _looks_like_counterparty_name_answer(cleaned_message)
    if field_name == "taille_effectif":
        return _looks_like_employee_count_answer(cleaned_message)
    if field_name in {"chiffre_affaires_annuel_mad", "budget_partenariat_mad"}:
        return _looks_like_amount_answer(cleaned_message)
    if _normalize_pending_field_value(field_name, cleaned_message) is not None:
        return True

    # Guided docgen/publication questions (documents requis, criteres,
    # resume public, date en toutes lettres...) legitimately receive long
    # free-form answers. The 10-word cap below protects short identity slots;
    # applying it here made the RFP flow loop forever on its own question.
    try:
        definition = get_dialogue_field_definition(field_name)
    except KeyError:
        definition = None
    if definition is not None and definition.layer == "docgen":
        return len(cleaned_message) <= 600

    return len(cleaned_message.split()) <= 10


def _normalize_pending_field_value(field_name: str, message: str) -> str | None:
    """Normalize one contextual answer without persisting its sentence wrapper."""
    normalized_message = _normalize_text(message)
    if field_name == "certifications_entreprise":
        if _expresses_no_certification(normalized_message):
            return ABSENCE_SENTINELS_BY_FIELD[field_name]
    if field_name == "certifications_requises_partenaire":
        if _expresses_no_required_certification(normalized_message):
            return ABSENCE_SENTINELS_BY_FIELD[field_name]
    if field_name == "exigences_sectorielles_partenaire":
        if normalized_message in {
            "non",
            "aucune",
            "pas de preference",
            "aucune preference",
            "n importe quel secteur",
            "n'importe quel secteur",
        }:
            return ABSENCE_SENTINELS_BY_FIELD[field_name]
    if field_name == "preference_taille_partenaire":
        if normalized_message in {
            "non",
            "aucune",
            "pas de preference",
            "aucune preference",
            "toutes tailles",
        }:
            return ABSENCE_SENTINELS_BY_FIELD[field_name]
    if field_name == "exclusivite_partenariat":
        if normalized_message in {
            "non",
            "aucune",
            "pas d exclusivite",
            "pas d'exclusivite",
            "non exclusif",
        }:
            return ABSENCE_SENTINELS_BY_FIELD[field_name]
    if field_name == "confidentialite_partagee":
        if normalized_message in {
            "non",
            "aucune",
            "pas de confidentialite",
            "pas de confidentialite particuliere",
            "pas de nda",
        }:
            return ABSENCE_SENTINELS_BY_FIELD[field_name]

    duration_match = re.search(
        r"\b(\d{1,3})\s*(mois|ans?|annees?|années?|semaines?)\b",
        message,
        re.IGNORECASE,
    )
    if field_name == "duree_partenariat" and duration_match is not None:
        return f"{duration_match.group(1)} {duration_match.group(2)}"

    amount_match = re.search(
        r"\b([\d][\d\s.,]*)\s*(MAD|DH|dirhams?|EUR|euros?|€)\b",
        message,
        re.IGNORECASE,
    )
    if field_name == "budget_partenariat_mad" and amount_match is not None:
        return f"{amount_match.group(1).strip()} {amount_match.group(2).upper()}"

    prefix_patterns: dict[str, tuple[str, ...]] = {
        "type_partenaire_recherche": (
            r"^(?:nous|je)\s+(?:recherchons|recherche|cherchons|cherche)\s+(?:un|une|des)\s+",
            r"^(?:le\s+)?type\s+de\s+partenaire\s+(?:recherche\s+)?(?:est\s+)?[:\-]?\s*",
        ),
        "zone_cible": (
            r"^(?:la\s+)?zone(?:\s+geographique)?\s+cible\s+(?:est|sera)\s+",
            r"^zone(?:\s+geographique)?\s+cible\s*[:\-]\s*",
        ),
        "exigences_sectorielles_partenaire": (
            r"^dans\s+un\s+secteur\s+compl[ée]mentaire\s*[:\-]\s*",
            r"^secteur\s+(?:pr[ée]cis|partenaire|recherche)\s*[:\-]\s*",
            r"^(?:le\s+)?partenaire\s+doit\s+(?:etre|operer)\s+dans\s+(?:le\s+)?secteur\s+",
        ),
        "secteur_activite": (
            r"^(?:notre|mon|le)\s+secteur(?:\s+d[' ]activite)?\s+(?:est|devient)\s+(?:celui\s+des?|le\s+)?",
            r"^secteur(?:\s+d[' ]activite)?\s*[:\-]\s*",
        ),
        "certifications_entreprise": (
            r"^(?:notre|mon|les?)\s+certifications?(?:\s+de\s+l[' ]entreprise)?\s*(?:sont|:|-)\s*",
        ),
        "certifications_requises_partenaire": (
            r"^(?:les?\s+)?certifications?\s+(?:requises?|obligatoires?)(?:\s+du\s+partenaire)?\s*(?:sont|:|-)\s*",
        ),
    }
    cleaned_value = message.strip(" \t\r\n,.;")
    for pattern in prefix_patterns.get(field_name, ()):
        stripped_value = re.sub(pattern, "", cleaned_value, count=1, flags=re.IGNORECASE)
        if stripped_value != cleaned_value:
            stripped_value = stripped_value.strip(" \t\r\n,.;")
            return stripped_value or None
    return None


def _expresses_no_certification(normalized_message: str) -> bool:
    """Return whether the requester explicitly declares no company certification."""
    exact_answers = {
        "non",
        "aucune",
        "aucune certification",
        "pas de certification",
        "nous n avons pas de certification",
    }
    return normalized_message in exact_answers


def _expresses_no_required_certification(normalized_message: str) -> bool:
    """Return whether certification is optional rather than a hard requirement."""
    if normalized_message in {
        "non",
        "aucune",
        "aucune certification",
        "aucune certification requise",
        "pas de certification",
        "pas de certification requise",
        "aucune exigence",
    }:
        return True
    return bool(
        re.search(
            r"\b(?:aucune|pas de)\s+certification\b.*\b(?:obligatoire|requise)\b",
            normalized_message,
        )
        or re.search(
            r"\bcertification\b.*\b(?:n est|ne sera)\s+(?:pas\s+)?obligatoire\b",
            normalized_message,
        )
    )


def _filter_turn_entities_for_scoped_updates(
    entities: Mapping[str, list[Mapping[str, Any]]],
    scoped_updates: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Prevent generic NER families from crossing company/partner perspectives."""
    filtered = {
        str(field_name): [deepcopy(dict(entity)) for entity in field_entities]
        for field_name, field_entities in entities.items()
    }

    def keep_explicit_form_values(field_name: str) -> None:
        filtered[field_name] = [
            entity
            for entity in filtered.get(field_name, [])
            if str(entity.get("source") or "").strip().lower() in {"form", "chat_and_form"}
        ]

    update_fields = set(scoped_updates)
    if "exigences_sectorielles_partenaire" in update_fields:
        keep_explicit_form_values("secteur")
    if "certifications_requises_partenaire" in update_fields:
        keep_explicit_form_values("certif")
    if "preference_taille_partenaire" in update_fields:
        keep_explicit_form_values("taille")
    return filtered


def _looks_like_soft_partner_preference(message: str) -> bool:
    """Keep optional partner wishes as ranking context, not hard requirements."""
    normalized_message = _normalize_text(message)
    return any(
        marker in normalized_message
        for marker in ("souhaite", "souhaitee", "de preference", "priorite")
    )


def _looks_like_company_name_answer(message: str) -> bool:
    """Accept compact company-name answers without swallowing full new requests."""
    normalized_message = _normalize_text(message)
    tokens = message.split()
    if len(tokens) > 8:
        return False

    # A fallback company-name capture should stay conservative. Requiring at
    # least two tokens avoids reclassifying short sector replies such as
    # `industriel` as an organization name when ORG is still pending.
    if len(tokens) < 2:
        return False

    blocked_prefixes = (
        "je ",
        "nous ",
        "quel ",
        "quelle ",
        "qu est",
        "qu'est",
        "comment ",
        "pourquoi ",
        "je cherche",
        "nous cherchons",
        "je recherche",
        "nous recherchons",
    )
    return not normalized_message.startswith(blocked_prefixes)


def _looks_like_counterparty_name_answer(message: str) -> bool:
    """Accept one plausible counterparty name while rejecting generic placeholders."""
    cleaned_message = message.strip()
    if not cleaned_message:
        return False
    if _is_generic_counterparty_reference(cleaned_message):
        return False
    return _looks_like_company_name_answer(cleaned_message)


def _is_generic_counterparty_reference(value: str) -> bool:
    """Reject generic partner labels that do not identify one real counterparty."""
    normalized_value = _normalize_text(value)
    generic_values = {
        "un partenaire",
        "le partenaire",
        "ce partenaire",
        "partenaire",
        "un partenaire existant",
        "partenaire existant",
        "un partenaire deja identifie",
        "partenaire deja identifie",
        "un partenaire externe",
        "partenaire externe",
        "une entreprise",
        "entreprise",
        "une societe",
        "societe",
        "une contrepartie",
        "contrepartie",
        "l autre partie",
        "l'autre partie",
        "autre partie",
        "un candidat",
        "le candidat",
        "ce candidat",
    }
    if normalized_value in generic_values:
        return True
    generic_prefixes = (
        "un partenaire ",
        "une entreprise ",
        "une societe ",
        "une contrepartie ",
        "l autre partie ",
        "l'autre partie ",
    )
    return normalized_value.startswith(generic_prefixes)


def _looks_like_employee_count_answer(message: str) -> bool:
    """Accept compact employee-count answers while rejecting unrelated free text."""
    normalized_message = _normalize_text(message)
    has_digits = any(character.isdigit() for character in normalized_message)
    if not has_digits:
        return False

    employee_markers = (
        "employe",
        "employes",
        "salarie",
        "salaries",
        "personne",
        "personnes",
        "collaborateur",
        "collaborateurs",
        "effectif",
    )
    if any(marker in normalized_message for marker in employee_markers):
        return True

    compact_numeric = re.fullmatch(r"[\d\s.,]+", normalized_message)
    return compact_numeric is not None and len(normalized_message.split()) <= 3


def _looks_like_amount_answer(message: str) -> bool:
    """Accept compact amount answers while rejecting action phrases or plain prose."""
    normalized_message = _normalize_text(message)
    if not any(character.isdigit() for character in normalized_message):
        return False

    amount_markers = (
        "mad",
        "dh",
        "dirham",
        "dirhams",
        "eur",
        "euro",
        "euros",
        "€",
        "million",
        "millions",
        "mille",
        "k",
        "m",
    )
    if any(marker in normalized_message for marker in amount_markers):
        return True

    compact_numeric = re.fullmatch(r"[\d\s.,]+", normalized_message)
    return compact_numeric is not None and len(normalized_message.split()) <= 4


def _extract_explicit_dialogue_field_reference(message: Any) -> tuple[str | None, str | None]:
    """Detect explicit field-selection or field-update messages during offer edits."""
    cleaned_message = str(message or "").strip()
    if not cleaned_message:
        return None, None

    for alias, field_name in REVIEW_EDIT_FIELD_ALIASES:
        pattern = re.compile(
            rf"^\s*{re.escape(alias)}(?:\s*[:\-])?\s*(.*)$",
            re.IGNORECASE,
        )
        match = pattern.match(cleaned_message)
        if match is None:
            continue
        raw_value = match.group(1).strip()
        return field_name, raw_value or None

    for alias, field_name in REVIEW_EDIT_FIELD_ALIASES:
        update_pattern = re.compile(
            rf"(?:je\s+veux\s+)?(?:changer|modifier|corriger|mettre\s+a\s+jour)\b.*?\b{re.escape(alias)}\b"
            rf"(?:\s*(?:a|en|pour|:|-)\s*(.+?))?\s*[.!?]?\s*$",
            re.IGNORECASE,
        )
        match = update_pattern.search(cleaned_message)
        if match is None:
            continue
        raw_value = str(match.group(1) or "").strip()
        return field_name, raw_value or None

    return None, None


def _extract_structured_dialogue_field_updates(message: Any) -> dict[str, str]:
    """Parse one compact `Champ : valeur` operational brief into dialogue slots."""
    cleaned_message = str(message or "").strip()
    if not cleaned_message or ":" not in cleaned_message and "-" not in cleaned_message:
        return {}

    matches = _find_structured_dialogue_field_matches(cleaned_message)
    if not matches:
        return {}

    updates: dict[str, str] = {}
    for index, (start, end, field_name) in enumerate(matches):
        value_end = matches[index + 1][0] if index + 1 < len(matches) else len(cleaned_message)
        raw_value = cleaned_message[end:value_end].strip(" \t\r\n,.;")
        raw_value = _strip_trailing_followup_request(raw_value)
        if not raw_value:
            continue
        updates[field_name] = _normalize_pending_field_value(field_name, raw_value) or raw_value
    return updates


def _find_structured_dialogue_field_matches(message: str | None) -> list[tuple[int, int, str]]:
    """Return non-overlapping `Champ :` spans sorted in reading order."""
    normalized_message = _normalize_text_preserving_offsets(message)
    raw_matches: list[tuple[int, int, str]] = []
    for field_name, pattern in STRUCTURED_DIALOGUE_FIELD_PATTERNS:
        for match in pattern.finditer(normalized_message):
            raw_matches.append((match.start(), match.end(), field_name))

    if not raw_matches:
        return []

    raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    matches: list[tuple[int, int, str]] = []
    current_end = -1
    for start, end, field_name in raw_matches:
        if start < current_end:
            continue
        matches.append((start, end, field_name))
        current_end = end
    return matches


def _normalize_text_preserving_offsets(value: str | None) -> str:
    """Lowercase and strip accents while keeping one output character per input character.

    This is used by regex extractors that need stable start/end offsets back into
    the original message string. Tolerates ``None`` (e.g. form-only turns carry no
    chat message) by treating it as an empty string.
    """
    normalized_chars: list[str] = []
    for character in (value or "").lower():
        decomposed = unicodedata.normalize("NFKD", character)
        base = next((item for item in decomposed if not unicodedata.combining(item)), "")
        normalized_chars.append(base or character)
    return "".join(normalized_chars)


def _seed_entities_from_dialogue_field_updates(
    *,
    entites_validees: dict[str, list[dict[str, Any]]],
    field_updates: Mapping[str, str],
) -> None:
    """Backfill validated entities from explicit structured slot updates."""
    for field_name, field_value in field_updates.items():
        entity_field = DIALOGUE_TO_ENTITY_FIELD_MAP.get(field_name)
        if entity_field is None or is_absence_value(field_name, field_value):
            continue
        add_entity(
            entites_validees,
            entity_field,
            field_value,
            MESSAGE_SCORE,
            "structured_message",
        )


def _extract_requested_doc_type(message: Any) -> str | None:
    """Detect a supported document type from a natural-language DocGen choice."""
    normalized_message = _normalize_text(str(message or ""))
    if not normalized_message:
        return None
    # Acronyms are matched on WORD BOUNDARIES: a bare substring test turned
    # ordinary French words into document requests ("pendant"/"demandant"
    # contain "nda", "surfpark" contains "rfp") and hijacked active flows.
    if (
        re.search(r"\brfp\b", normalized_message)
        or "request for partnership" in normalized_message
        or "appel a candidatures" in normalized_message
        or "offre publiee" in normalized_message
        or "offre publie" in normalized_message
    ):
        return "RFP"
    if (
        re.search(r"\bebf\b", normalized_message)
        or "expression de besoin" in normalized_message
        or "besoin formalise" in normalized_message
        or "besoin formalisee" in normalized_message
    ):
        return "EBF"
    has_nda_marker = bool(
        re.search(r"\bnda\b", normalized_message)
        or "accord de confidentialite" in normalized_message
    )
    if has_nda_marker:
        bare_nda_choices = {
            "nda",
            "un nda",
            "le nda",
            "accord de confidentialite",
            "un accord de confidentialite",
        }
        has_generation_action = any(
            marker in normalized_message
            for marker in (
                "generer",
                "genere",
                "prepare",
                "preparer",
                "rediger",
                "redige",
                "creer",
                "cree",
                "produire",
                "produis",
                "document",
            )
        )
        if normalized_message.strip(" .!?") in bare_nda_choices or has_generation_action:
            return "NDA"
    if "lettre d intention" in normalized_message or "lettre d'intention" in normalized_message:
        return "LOI"
    if re.search(r"\bloi\b", normalized_message) and (
        "lettre" in normalized_message
        or normalized_message.strip() == "loi"
        or any(
            marker in normalized_message
            for marker in ("generer", "preparer", "document", "rediger", "creer")
        )
    ):
        return "LOI"
    return None


def _extract_requested_doc_mode(message: Any) -> str | None:
    """Detect a supported document-generation mode from a natural-language answer."""
    normalized_message = _normalize_text(str(message or ""))
    if not normalized_message:
        return None
    if any(
        marker in normalized_message
        for marker in ("template", "modele", "standard", "a completer", "plus tard")
    ):
        return "TEMPLATE"
    if any(
        marker in normalized_message
        for marker in ("matching", "ce candidat", "candidat du matching", "issu du matching")
    ):
        return "FROM_MATCHING"
    if any(
        marker in normalized_message
        for marker in ("partenaire deja identifie", "partenaire externe", "avec ")
    ):
        return "EXTERNAL"
    if normalized_message in {"offer_based", "offer based", "base sur l offre", "base sur l'offre"}:
        return "OFFER_BASED"
    return None


def _extract_counterparty_name_from_doc_request(message: Any) -> str | None:
    """Extract a counterparty name from direct document requests such as `avec EuroFrost`."""
    cleaned_message = str(message or "").strip()
    if not cleaned_message:
        return None
    match = re.search(r"\bavec\s+(.+)$", cleaned_message, re.IGNORECASE)
    if match is None:
        return None
    candidate_name = match.group(1).strip(" .,:;!?")
    normalized_candidate = _normalize_text(candidate_name)
    if normalized_candidate in {"ce candidat", "le candidat", "un candidat", "matching"}:
        return None
    if _is_generic_counterparty_reference(candidate_name):
        return None
    return candidate_name or None


def _resolve_doc_mode(
    requested_doc_type: str,
    requested_doc_mode: str | None,
    message: str,
    selected_candidate_id: str | None,
) -> str | None:
    """Resolve the effective document mode from explicit choice and context."""
    normalized_doc_type = str(requested_doc_type or "").strip().upper()
    if not normalized_doc_type:
        return None

    if normalized_doc_type == "RFP":
        return "OFFER_BASED"

    explicit_mode = str(requested_doc_mode or "").strip().upper()
    if explicit_mode:
        return explicit_mode

    normalized_message = _normalize_text(message)
    if any(
        marker in normalized_message
        for marker in ("template", "modele", "standard", "a completer", "plus tard")
    ):
        return "TEMPLATE"
    if selected_candidate_id and any(
        marker in normalized_message
        for marker in ("matching", "ce candidat", "issu du matching")
    ):
        return "FROM_MATCHING"
    if _extract_counterparty_name_from_doc_request(message):
        return "EXTERNAL"
    return None


def _get_docgen_required_fields(
    requested_doc_type: str,
    requested_doc_mode: str,
) -> tuple[str, ...]:
    """Return the required field list for one document type and mode."""
    normalized_doc_type = str(requested_doc_type or "").strip().upper()
    normalized_doc_mode = str(requested_doc_mode or "").strip().upper()
    doc_rule = DOCGEN_MODE_RULES.get(normalized_doc_type, {})
    required_by_mode = doc_rule.get("required", {})
    return tuple(required_by_mode.get(normalized_doc_mode, ()))


def _get_docgen_missing_fields_for_type_and_mode(
    requested_doc_type: str,
    requested_doc_mode: str,
    dialogue_state: Mapping[str, Mapping[str, Any]],
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
    signaux_contractuels: Mapping[str, Any],
    selected_candidate_id: str | None,
    counterparty_profile: Mapping[str, Any],
) -> list[str]:
    """Return the document-specific fields still missing before DocGen can run."""
    normalized_doc_type = str(requested_doc_type or "").strip().upper()
    normalized_doc_mode = str(requested_doc_mode or "").strip().upper()
    required_fields = _get_docgen_required_fields(normalized_doc_type, normalized_doc_mode)
    missing_fields: list[str] = []

    entity_fallback_fields = {
        "org_name": "org",
        "secteur_activite": "secteur",
        "type_partenaire_recherche": "partenaire",
        "zone_cible": "zone",
        "duree_partenariat": "duree",
        "budget_partenariat_mad": "montant",
    }
    template_counterparty_fields = {
        "counterparty_name",
        "counterparty_zone",
        "counterparty_sector",
        "counterparty_registration",
        "counterparty_representative",
    }

    for field_name in required_fields:
        if normalized_doc_mode == "TEMPLATE" and field_name in template_counterparty_fields:
            continue
        if field_name == "selected_candidate_id":
            if not selected_candidate_id:
                missing_fields.append(field_name)
            continue

        value = _read_dialogue_value(dialogue_state, field_name)
        if not value:
            value = str(counterparty_profile.get(field_name, "")).strip()
        if not value and field_name in entity_fallback_fields:
            value = _get_primary_entity_value(entites_validees, entity_fallback_fields[field_name])

        if field_name == "confidentialite_partagee":
            if not value or is_absence_value(field_name, value):
                missing_fields.append(field_name)
            continue

        if not value:
            missing_fields.append(field_name)

    return missing_fields


def _build_docgen_mode_prompt(
    requested_doc_type: str,
    has_matching: bool,
) -> str:
    """Prompt the user to choose the appropriate generation mode for one document."""
    normalized_doc_type = str(requested_doc_type or "").strip().upper()
    if normalized_doc_type == "RFP":
        return (
            "Je vais preparer ce RFP a partir de l'offre et des informations de publication manquantes."
        )

    options = [
        "un modele a completer plus tard",
        "un document avec un partenaire deja identifie",
    ]
    if has_matching:
        options.append("utiliser un candidat issu du matching")
    options_text = ", ".join(options[:-1]) + f" ou {options[-1]}" if len(options) > 1 else options[0]
    return (
        f"Pour preparer ce {normalized_doc_type}, j'ai besoin de savoir quel mode vous souhaitez. "
        f"Souhaitez-vous {options_text} ?"
    )


def _build_docgen_missing_question_for_mode(
    requested_doc_type: str,
    requested_doc_mode: str,
    field_name: str,
    remaining_count: int,
) -> str:
    """Build one clearer assistant prompt for document-specific missing data."""
    question = get_dialogue_field_definition(field_name).question
    normalized_doc_type = str(requested_doc_type or "").strip().upper() or "document"
    normalized_doc_mode = str(requested_doc_mode or "").strip().upper() or "mode"
    doc_labels = {
        "RFP": "cet appel a candidatures (RFP)",
        "NDA": "ce NDA",
        "LOI": "une lettre d'intention (LOI)",
    }
    mode_labels = {
        "OFFER_BASED": "a partir de l'offre",
        "TEMPLATE": "sous forme de modele",
        "EXTERNAL": "avec un partenaire deja identifie",
        "FROM_MATCHING": "a partir du candidat retenu",
    }
    doc_label = doc_labels.get(normalized_doc_type, f"ce document {normalized_doc_type}")
    mode_label = mode_labels.get(normalized_doc_mode, normalized_doc_mode.lower())
    if remaining_count <= 1:
        return (
            f"Pour preparer {doc_label} {mode_label}, il me manque encore une information. "
            f"{question}"
        )
    return (
        f"Pour preparer {doc_label} {mode_label} proprement, il me manque encore quelques informations. "
        f"Commencons par ceci : {question}"
    )


def _normalize_text(value: str) -> str:
    """Normalize text for simple local intent heuristics."""
    normalized = unicodedata.normalize("NFKD", value.lower().strip())
    without_accents = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    return " ".join(without_accents.split())


def _sanitize_for_local_pattern_matching(value: str) -> str:
    """Simplify punctuation so lightweight regexes can match longer business prompts."""
    sanitized = re.sub(r"[^a-z0-9\s-]", " ", _normalize_text(value))
    return " ".join(sanitized.split())


def _extract_dialogue_field_hints_from_message(message: Any) -> dict[str, str]:
    """Infer a few richer dialogue fields directly from one long operational brief."""
    cleaned_message = str(message or "").strip()
    if not cleaned_message:
        return {}

    sanitized_message = _sanitize_for_local_pattern_matching(cleaned_message)
    updates: dict[str, str] = {}

    company_name = _extract_offer_company_name_hint(cleaned_message)
    if company_name:
        updates["org_name"] = company_name

    company_sector = _extract_company_sector_hint(cleaned_message)
    if company_sector:
        updates["secteur_activite"] = company_sector

    partner_type = _extract_partner_type_hint(cleaned_message)
    if partner_type:
        updates["type_partenaire_recherche"] = partner_type

    if _expresses_no_required_certification(sanitized_message) or any(
        phrase in sanitized_message
        for phrase in (
            "sans certification obligatoire",
            "sans certification requise",
        )
    ):
        updates["certifications_requises_partenaire"] = ABSENCE_SENTINELS_BY_FIELD[
            "certifications_requises_partenaire"
        ]

    if "meme secteur" in sanitized_message and (
        "secteur proche" in sanitized_message
        or "secteur connexe" in sanitized_message
        or "secteur similaire" in sanitized_message
    ):
        updates["exigences_sectorielles_partenaire"] = "Meme secteur ou secteur proche"
    elif "meme secteur" in sanitized_message:
        updates["exigences_sectorielles_partenaire"] = "Meme secteur"
    elif (
        "secteur proche" in sanitized_message
        or "secteur connexe" in sanitized_message
        or "secteur similaire" in sanitized_message
    ):
        updates["exigences_sectorielles_partenaire"] = "Secteur proche ou connexe"

    if any(
        phrase in sanitized_message
        for phrase in (
            "taille moyenne a importante",
            "taille moyenne ou importante",
            "taille moyenne a grande",
            "taille moyenne ou grande",
            "taille moyenne a importante ",
        )
    ):
        updates["preference_taille_partenaire"] = "Taille moyenne a importante"
    elif "taille moyenne" in sanitized_message:
        updates["preference_taille_partenaire"] = "Taille moyenne"

    company_zone = _extract_company_zone_hint(sanitized_message)
    if company_zone:
        updates["zone_implantation"] = company_zone

    target_zone = _extract_target_zone_hint(sanitized_message)
    if target_zone:
        updates["zone_cible"] = target_zone

    if _states_confidentiality_requirement(sanitized_message):
        updates["confidentialite_partagee"] = (
            "Confidentialite requise - NDA avant partage des informations sensibles"
            if "nda" in sanitized_message
            else "Confidentialite requise"
        )

    if "nda" in sanitized_message:
        if re.search(r"\bnda\s+mutuel\b", sanitized_message, re.IGNORECASE) or re.search(
            r"\bmutuel\b", sanitized_message, re.IGNORECASE
        ):
            updates["nda_type"] = "mutuel"
        elif re.search(
            r"\bnda\s+unilateral\b", sanitized_message, re.IGNORECASE
        ) or re.search(r"\bunilateral\b", sanitized_message, re.IGNORECASE):
            updates["nda_type"] = "unilateral"

    return updates


def _extract_offer_company_name_hint(message: str) -> str | None:
    """Extract the named requester from a natural offer-creation sentence."""
    match = re.search(
        r"\b(?:offre\s+de\s+partenariat|offre)\s+pour\s+"
        r"(?P<name>[A-Z0-9][A-Za-z0-9&'/-]*(?:\s+[A-Z0-9][A-Za-z0-9&'/-]*){0,5})"
        r"(?=\.|,|$)",
        message,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return match.group("name").strip()


def _extract_company_sector_hint(message: str) -> str | None:
    """Preserve the full requester sector instead of a coarse keyword category."""
    patterns = (
        r"\bnotre\s+secteur(?:\s+d[' ]activite)?\s+est\s+(?:celui\s+des?|le\s+)?(?P<value>[^.!?]+)",
        r"\bsecteur\s+de\s+(?:notre|mon)\s+entreprise\s*[:\-]\s*(?P<value>[^.!?]+)",
        r"\bentreprise\b[^.!?]{0,50}?\bdu\s+secteur\s+(?P<value>.+?)(?=\s+basee?\s+a\b|[.!?])",
    )
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match is not None:
            return match.group("value").strip(" \t\r\n,.;")
    return None


def _extract_partner_type_hint(message: str) -> str | None:
    """Preserve a specific partner role from natural request language."""
    match = re.search(
        r"\b(?:nous|je)\s+(?:recherchons|recherche|cherchons|cherche)\s+"
        r"(?:un|une|des)\s+(?P<value>[^.!?]+)",
        message,
        re.IGNORECASE,
    )
    if match is None:
        return None
    value = match.group("value").strip(" \t\r\n,.;")
    value = re.split(r"\s+pour\s+", value, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    normalized_value = _normalize_text(value)
    for canonical_role in ("distributeur", "revendeur", "fournisseur"):
        if normalized_value in {canonical_role, f"{canonical_role} b2b"}:
            return canonical_role
    return value if len(value.split()) <= 8 else None


def _states_confidentiality_requirement(sanitized_message: str) -> bool:
    """Detect an operational confidentiality requirement without starting DocGen."""
    patterns = (
        r"\bconfidentialite\s+(?:est|sera)\s+(?:requise|obligatoire)\b",
        r"\bnda\s+(?:devra|doit|sera)\s+etre\s+signe\b",
        r"\b(?:signer|signature)\b.*\bnda\b.*\bavant\b.*\bpartage\b",
    )
    return any(re.search(pattern, sanitized_message) for pattern in patterns)


def _strip_trailing_followup_request(value: str) -> str:
    """Trim a trailing `je veux generer/preparer...` narrative from a structured field value."""
    if not value:
        return value
    match = re.search(
        r"\bje\s+(?:veux|souhaite)\s+(?:aussi\s+)?(?:generer|g[ée]n[ée]rer|preparer|pr[ée]parer|creer|cr[ée]er|rediger|r[ée]diger)\b",
        value,
        re.IGNORECASE,
    )
    if match is None:
        return value
    return value[: match.start()].strip(" \t\r\n,.;")


def _extract_company_zone_hint(sanitized_message: str) -> str | None:
    """Capture a company base location from phrases such as `basee a Tanger`."""
    match = re.search(
        rf"\b(?:basee|base|implantee|situee)\s+a\s+(?P<zone>{_zone_hint_pattern()})\b",
        sanitized_message,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return _canonicalize_zone_hint(match.group("zone"))


def _extract_target_zone_hint(sanitized_message: str) -> str | None:
    """Capture the partner target zone from `sur Casablanca` or nearby regional wording."""
    patterns = (
        rf"\bsur\s+(?P<zone>{_zone_hint_pattern()})\b",
        rf"\bpour\s+(?P<zone>{_zone_hint_pattern()})\b",
        rf"\bregion\s+(?:du|de la|de l)\s+(?P<zone>{_zone_hint_pattern()})\b",
        rf"\bplus\s+largement\s+la\s+region\s+(?:du|de la|de l)\s+(?P<zone>{_zone_hint_pattern()})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, sanitized_message, re.IGNORECASE)
        if match is None:
            continue
        canonical_zone = _canonicalize_zone_hint(match.group("zone"))
        if canonical_zone:
            return canonical_zone
    return None


def _zone_hint_pattern() -> str:
    """Return one compact regex alternation that covers the main offer zones."""
    variants = (
        "grand casablanca",
        "casablanca",
        "tanger tetouan al hoceima",
        "tanger",
        "rabat",
        "fes",
        "meknes",
        "marrakech",
        "agadir",
        "oujda",
        "tetouan",
        "europe",
        "maghreb",
        "france",
        "espagne",
        "belgique",
    )
    return "|".join(re.escape(variant) for variant in sorted(variants, key=len, reverse=True))


def _canonicalize_zone_hint(raw_zone: str) -> str | None:
    """Map a free-text zone mention back to the canonical label used by the offer state."""
    normalized_zone = _sanitize_for_local_pattern_matching(raw_zone)
    canonical_by_variant = {
        "grand casablanca": "Casablanca",
        "casablanca": "Casablanca",
        "tanger tetouan al hoceima": "Tanger-Tetouan-Al Hoceima",
        "tanger": "Tanger",
        "rabat": "Rabat",
        "fes": "Fes",
        "meknes": "Meknes",
        "marrakech": "Marrakech",
        "agadir": "Agadir",
        "oujda": "Oujda",
        "tetouan": "Tetouan",
        "europe": "Europe",
        "maghreb": "Maghreb",
        "france": "France",
        "espagne": "Espagne",
        "belgique": "Belgique",
    }
    return canonical_by_variant.get(normalized_zone)


def _looks_like_advisory(message: str) -> bool:
    """Return `True` when the message looks like a general advisory question."""
    return "?" in message or any(keyword in message for keyword in ADVISORY_KEYWORDS)


def _looks_like_offer_building(message: str) -> bool:
    """Return `True` when the message sounds like offer preparation content."""
    return any(keyword in message for keyword in OFFER_KEYWORDS)


def _is_affirmative(message: str) -> bool:
    """Return `True` when the user appears to confirm the current step."""
    return _starts_with_keywords(message, AFFIRMATIVE_KEYWORDS)


def _is_negative(message: str) -> bool:
    """Return `True` when the user appears to reject the current step."""
    return _starts_with_keywords(message, NEGATIVE_KEYWORDS)


def _has_core_offer_entities(entities: Mapping[str, list[Mapping[str, Any]]]) -> bool:
    """Check whether the turn contains offer-building entities beyond contract signals."""
    core_fields = {
        "secteur",
        "nace",
        "certif",
        "zone",
        "taille",
        "partenaire",
        "org",
        "montant",
        "duree",
        "obligation",
    }
    return any(entities.get(field_name) for field_name in core_fields)


def _has_core_offer_entities_for_routing(
    entities: Mapping[str, list[Mapping[str, Any]]],
    normalized_message: str,
) -> bool:
    """Ignore partner-topic mentions when they appear inside pure advisory questions."""
    populated_fields = {
        field_name for field_name, field_entities in entities.items() if field_entities
    }
    if not populated_fields:
        return False

    if (
        populated_fields == {"partenaire"}
        and _looks_like_advisory(normalized_message)
        and not _looks_like_offer_building(normalized_message)
    ):
        return False

    return _has_core_offer_entities(entities)


def _starts_with_keywords(message: str, keywords: tuple[str, ...]) -> bool:
    """Match leading intent words while tolerating common punctuation."""
    for keyword in keywords:
        pattern = rf"^{re.escape(keyword)}(?:$|[\s,.;:!?])"
        if re.match(pattern, message):
            return True
    return False


def _count_entities(entities: Mapping[str, list[Mapping[str, Any]]]) -> int:
    """Count the total extracted entities across all normalized fields."""
    return sum(len(field_entities) for field_entities in entities.values())


def _append_description(existing: str, new: str) -> str:
    """Append a new turn description to the running free-text offer context."""
    existing_clean = existing.strip()
    new_clean = new.strip()
    if not existing_clean:
        return new_clean
    if not new_clean or new_clean.lower() == existing_clean.lower():
        return existing_clean
    return f"{existing_clean} {new_clean}".strip()


def _get_primary_entity_value(
    entities: Mapping[str, list[Mapping[str, Any]]],
    field_name: str,
) -> str:
    """Read the first entity value for one field when available."""
    field_entities = entities.get(field_name, [])
    for entity in field_entities:
        value = str(entity.get("valeur", "")).strip()
        if value:
            return value
    return ""


def _collect_alerts(
    signaux_contractuels: Mapping[str, Any],
    validation_nli: Mapping[str, Any],
) -> list[str]:
    """Aggregate alerts from NLI and contractual-signal analysis."""
    alerts: list[str] = []

    nli_alert = validation_nli.get("alerte")
    if isinstance(nli_alert, str) and nli_alert.strip():
        alerts.append(nli_alert.strip())

    nda_message = signaux_contractuels.get("message_nda")
    if isinstance(nda_message, str) and nda_message.strip():
        alerts.append(nda_message.strip())

    exclusivite_message = signaux_contractuels.get("message_exclusivite")
    if isinstance(exclusivite_message, str) and exclusivite_message.strip():
        alerts.append(exclusivite_message.strip())

    return alerts


def _get_guided_layer2_missing_fields(
    priority_status: Mapping[str, Mapping[str, Any]] | None,
) -> list[str]:
    """Return the guided Layer 2 fields that are still missing."""
    layer2_status = (priority_status or {}).get("layer_2", {})
    missing_fields = layer2_status.get("missing_fields", [])
    if not isinstance(missing_fields, list):
        return []
    return [
        field_name
        for field_name in GUIDED_LAYER2_FIELDS
        if field_name in missing_fields
    ]


def _select_guided_layer2_field(
    guided_layer2_missing_fields: list[str],
    layer2_questions_asked: list[str],
    previous_pending_field: str,
) -> str | None:
    """Choose the next high-value Layer 2 field to ask before review."""
    if previous_pending_field in guided_layer2_missing_fields:
        return previous_pending_field

    if len(layer2_questions_asked) >= MAX_GUIDED_LAYER2_QUESTIONS:
        return None

    for field_name in guided_layer2_missing_fields:
        if field_name not in layer2_questions_asked:
            return field_name

    return None


def _should_fast_track_to_offer_review(
    dialogue_state: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Skip extra enrichment questions when a long brief already contains core partner constraints."""
    duration = _read_dialogue_value(dialogue_state, "duree_partenariat")
    budget = _read_dialogue_value(dialogue_state, "budget_partenariat_mad")
    if not duration or not budget:
        return False

    return any(
        _read_dialogue_value(dialogue_state, field_name)
        for field_name in RICH_REVIEW_PARTNER_DETAIL_FIELDS
    )


def _build_offer_review_summary(
    dialogue_state: Mapping[str, Mapping[str, Any]],
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
    guided_layer2_missing_fields: list[str],
    owner_company_name: str | None = None,
) -> str:
    """Build a short three-line summary for the semi-automatic review step."""
    org_name = (
        str(owner_company_name or "").strip()
        or _read_dialogue_value(dialogue_state, "org_name")
        or _get_primary_entity_value(entites_validees, "org")
    )
    secteur = _read_dialogue_value(dialogue_state, "secteur_activite") or _get_primary_entity_value(entites_validees, "secteur")
    partenaire = _read_dialogue_value(dialogue_state, "type_partenaire_recherche") or _get_primary_entity_value(entites_validees, "partenaire")
    zone = _read_dialogue_value(dialogue_state, "zone_cible") or _get_primary_entity_value(entites_validees, "zone")
    certifs_entreprise = _read_dialogue_value(dialogue_state, "certifications_entreprise")
    effectif = _read_dialogue_value(dialogue_state, "taille_effectif")
    chiffre_affaires = _read_dialogue_value(dialogue_state, "chiffre_affaires_annuel_mad")
    secteur_partenaire = _read_dialogue_value(
        dialogue_state,
        "exigences_sectorielles_partenaire",
    )
    certifs_partenaire = _read_dialogue_value(
        dialogue_state,
        "certifications_requises_partenaire",
    )
    duree = _read_dialogue_value(dialogue_state, "duree_partenariat")
    budget = _read_dialogue_value(dialogue_state, "budget_partenariat_mad")
    obligations = _read_dialogue_value(dialogue_state, "obligations_particulieres")
    partner_expectations = _read_partner_expectations(dialogue_state)

    company_lines = [
        "Votre entreprise :",
        f"- Nom : {org_name or '[a completer]'}",
        f"- Secteur : {secteur or '[secteur]'}",
    ]
    if certifs_entreprise:
        company_lines.append(
            f"- Certifications : {_format_review_display_value('certifications_entreprise', certifs_entreprise)}"
        )
    if effectif:
        company_lines.append(f"- Effectif : {effectif}")
    if chiffre_affaires:
        company_lines.append(f"- CA : {chiffre_affaires}")

    partner_lines = [
        "Partenaire et partenariat recherches :",
        f"- Type : {partenaire or '[partenaire]'}",
        f"- Zone cible : {zone or '[zone]'}",
    ]
    if secteur_partenaire:
        partner_lines.append(
            f"- Secteur partenaire : {_format_review_display_value('exigences_sectorielles_partenaire', secteur_partenaire)}"
        )
    if certifs_partenaire:
        partner_lines.append(
            f"- Certifications requises : {_format_review_display_value('certifications_requises_partenaire', certifs_partenaire)}"
        )
    if duree:
        partner_lines.append(f"- Duree souhaitee : {duree}")
    if budget:
        partner_lines.append(f"- Budget prevu : {budget}")
    if not certifs_partenaire and not duree and not budget and guided_layer2_missing_fields:
        partner_lines.append("- Des informations complementaires peuvent encore affiner les resultats.")

    # Free-form refinements + explicit obligations are surfaced so the visible
    # synthesis actually changes when the user refines an already-active offer.
    refinement_lines: list[str] = []
    if obligations:
        refinement_lines.append(f"- Obligations : {obligations}")
    for expectation in partner_expectations:
        refinement_lines.append(f"- {expectation}")

    sections = [*company_lines, "", *partner_lines]
    if refinement_lines:
        sections.extend(["", "Priorites et attentes specifiques :", *refinement_lines])
    return "\n".join(sections)


def _read_partner_expectations(
    dialogue_state: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return the internal partner-expectation refinement notes, in order."""
    slot = dialogue_state.get("partner_expectations", {})
    value = slot.get("value") if isinstance(slot, Mapping) else None
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _append_partner_expectation(
    dialogue_state: dict[str, Any],
    note: str,
    max_notes: int = 12,
    max_length: int = 280,
) -> None:
    """Append one free-form refinement note to the internal partner_expectations slot.

    Notes are deduplicated (case-insensitive) and capped so the internal memory
    stays bounded. The slot is created defensively for sessions persisted before
    this field existed.
    """
    cleaned = " ".join(str(note or "").split())[:max_length].strip()
    if not cleaned:
        return
    slot = dialogue_state.get("partner_expectations")
    if not isinstance(slot, dict):
        slot = {"value": [], "score": None, "source": "refinement", "question": None}
        dialogue_state["partner_expectations"] = slot
    existing = slot.get("value")
    notes = (
        [str(item).strip() for item in existing if str(item).strip()]
        if isinstance(existing, list)
        else []
    )
    if any(cleaned.casefold() == item.casefold() for item in notes):
        return
    notes.append(cleaned)
    slot["value"] = notes[-max_notes:]
    slot["source"] = "refinement"


def _format_review_display_value(field_key: str, value: Any) -> str:
    """Convert internal absence sentinels into friendlier review labels."""
    if is_absence_value(field_key, value):
        friendly_labels = {
            "certifications_entreprise": "Aucune certification declaree",
            "certifications_requises_partenaire": "Aucune certification obligatoire",
            "exigences_sectorielles_partenaire": "Tous secteurs acceptes",
            "preference_taille_partenaire": "Toutes tailles acceptees",
            "exclusivite_partenariat": "Aucune exclusivite demandee",
            "confidentialite_partagee": "Aucune exigence de confidentialite particuliere",
        }
        return friendly_labels.get(field_key, str(value))
    return str(value)


def _read_dialogue_value(
    dialogue_state: Mapping[str, Mapping[str, Any]],
    field_name: str,
) -> str:
    """Read one dialogue-state slot as a compact display string."""
    slot = dialogue_state.get(field_name, {})
    value = slot.get("value")
    if isinstance(value, list):
        cleaned_values = _split_and_deduplicate_display_values(value)
        return ", ".join(cleaned_values)
    if value is None:
        return ""
    return str(value).strip()


def _split_and_deduplicate_display_values(values: list[Any]) -> list[str]:
    """Split comma-separated multi-values and deduplicate them for display."""
    deduplicated: list[str] = []
    seen: set[str] = set()

    for raw_item in values:
        raw_text = str(raw_item).strip()
        if not raw_text:
            continue
        parts = [part.strip() for part in re.split(r"[;,]", raw_text) if part.strip()]
        for part in parts or [raw_text]:
            normalized = part.casefold()
            if normalized in seen:
                continue
            seen.add(normalized)
            deduplicated.append(part)

    return deduplicated


def _build_counterparty_profile_from_dialogue_state(
    dialogue_state: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Project counterparty-related document fields into one compact profile."""
    profile_fields = (
        "counterparty_name",
        "counterparty_zone",
        "counterparty_sector",
        "counterparty_registration",
        "counterparty_representative",
    )
    return {
        field_name: _read_dialogue_value(dialogue_state, field_name)
        for field_name in profile_fields
        if _read_dialogue_value(dialogue_state, field_name)
    }


def _build_offer_json(
    offre_id: str,
    conversation_state: str,
    description_brute: str,
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
    dialogue_state: Mapping[str, Mapping[str, Any]],
    priority_status: Mapping[str, Mapping[str, Any]],
    validation_nli: Mapping[str, Any],
    signaux_contractuels: Mapping[str, Any],
    missing_fields_bass: list[str],
    missing_fields_matching: list[str],
    conversation_turns: int,
) -> dict[str, Any]:
    """Build the structured dialogue output once the offer is ready."""
    return {
        "offre_id": offre_id,
        "org": _get_primary_entity_value(entites_validees, "org"),
        "statut_dialogue": conversation_state,
        "description_brute": description_brute,
        "entites_validees": deepcopy(dict(entites_validees)),
        "dialogue_state": deepcopy(dict(dialogue_state)),
        "priority_status": deepcopy(dict(priority_status)),
        "validation_nli": deepcopy(dict(validation_nli)),
        "signaux_contractuels": deepcopy(dict(signaux_contractuels)),
        "champs_manquants_bass": list(missing_fields_bass),
        "champs_manquants_matching": list(missing_fields_matching),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "conversation_turns": conversation_turns,
    }


def _build_docgen_context(
    draft_offre_json: Mapping[str, Any],
    description_brute: str,
    signaux_contractuels: Mapping[str, Any],
    requested_doc_type: str | None = None,
    requested_doc_mode: str | None = None,
    counterparty_profile: Mapping[str, Any] | None = None,
    owner_profile: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ready-to-use context payload for later DocGen handoff.

    Owner company identity / contact / implantation come from the authoritative
    owner enterprise profile (`owner_profile`) when available, NOT from free-text
    chat. The offer target zone is kept strictly separate from the owner's
    implantation so a document never states that the owner is based in the target
    zone (spec 3.2 / P1).
    """
    entites_validees = draft_offre_json.get("entites_validees", {})
    dialogue_state = draft_offre_json.get("dialogue_state", {})
    counterparty_state = dict(counterparty_profile or {})
    owner_state = dict(owner_profile or {})
    chat_org_name = _get_primary_entity_value(entites_validees, "org")
    org_name = (
        str(owner_state.get("display_name") or "").strip()
        or chat_org_name
        or "[A COMPLETER]"
    )
    zone = _get_primary_entity_value(entites_validees, "zone")
    duree = _get_primary_entity_value(entites_validees, "duree")
    montant = _get_primary_entity_value(entites_validees, "montant")
    partenaire = _get_primary_entity_value(entites_validees, "partenaire")
    secteur = _get_primary_entity_value(entites_validees, "secteur")
    certifications_entreprise = _read_dialogue_value(dialogue_state, "certifications_entreprise")
    certifications_requises = _read_dialogue_value(
        dialogue_state,
        "certifications_requises_partenaire",
    )
    secteur_recherche = _read_dialogue_value(
        dialogue_state,
        "exigences_sectorielles_partenaire",
    )
    budget_partenariat = _read_dialogue_value(dialogue_state, "budget_partenariat_mad")
    exclusivite = _read_dialogue_value(dialogue_state, "exclusivite_partenariat")
    confidentialite = _read_dialogue_value(dialogue_state, "confidentialite_partagee")
    obligations = _read_dialogue_value(dialogue_state, "obligations_particulieres")
    # Owner implantation: prefer the authoritative owner enterprise profile; fall
    # back to the chat-stated company location. It is NEVER the offer target zone,
    # so a document cannot claim the owner is based in the market it targets.
    zone_implantation = (
        str(
            owner_state.get("location")
            or owner_state.get("region")
            or owner_state.get("country")
            or ""
        ).strip()
        or _read_dialogue_value(dialogue_state, "zone_implantation")
    )
    owner_email = str(owner_state.get("email_contact") or "").strip()
    owner_legal_form = str(owner_state.get("legal_form") or "").strip()
    owner_sector = str(owner_state.get("sector") or "").strip() or secteur
    counterparty_name = str(counterparty_state.get("counterparty_name", "")).strip() or "[A COMPLETER]"
    counterparty_zone = str(counterparty_state.get("counterparty_zone", "")).strip()
    counterparty_sector = str(counterparty_state.get("counterparty_sector", "")).strip()
    counterparty_registration = str(counterparty_state.get("counterparty_registration", "")).strip()
    counterparty_representative = str(counterparty_state.get("counterparty_representative", "")).strip()
    doc_type = requested_doc_type or ("NDA" if signaux_contractuels.get("nda_required") else None)
    doc_mode = requested_doc_mode or ("OFFER_BASED" if doc_type == "RFP" else None)

    compact_description = " ".join(str(description_brute or "").split())
    if len(compact_description) > 320:
        compact_description = f"{compact_description[:317].rstrip()}..."

    company_profile = {
        "org_name": org_name,
        "secteur_activite": owner_sector,
        "zone_implantation": zone_implantation,
        "certifications_entreprise": certifications_entreprise,
        "legal_form": owner_legal_form,
        "email_contact": owner_email,
    }
    partnership_requirements = {
        "type_partenaire_recherche": partenaire,
        "zone_cible": zone,
        "exigences_sectorielles_partenaire": secteur_recherche,
        "certifications_requises_partenaire": certifications_requises,
        "duree_partenariat": duree,
        "budget_partenariat_mad": budget_partenariat or montant,
        "obligations_particulieres": obligations,
        "exclusivite_partenariat": exclusivite,
        "confidentialite_partagee": confidentialite,
        # Refinement notes are reusable as document context (e.g. RFP eligibility /
        # evaluation drafting), without becoming matching hard filters.
        "partner_expectations": _read_partner_expectations(dialogue_state),
    }
    all_document_fields = {
        "publication_title": _read_dialogue_value(dialogue_state, "publication_title"),
        "public_opportunity_summary": _read_dialogue_value(dialogue_state, "public_opportunity_summary"),
        "submission_deadline": _read_dialogue_value(dialogue_state, "submission_deadline"),
        "submission_channel": _read_dialogue_value(dialogue_state, "submission_channel"),
        "contact_email_or_point": _read_dialogue_value(dialogue_state, "contact_email_or_point"),
        "required_candidate_documents": _read_dialogue_value(dialogue_state, "required_candidate_documents"),
        "eligibility_criteria_required": _read_dialogue_value(dialogue_state, "eligibility_criteria_required"),
        "evaluation_criteria": _read_dialogue_value(dialogue_state, "evaluation_criteria"),
        "submission_language": _read_dialogue_value(dialogue_state, "submission_language"),
        "nda_type": _read_dialogue_value(dialogue_state, "nda_type"),
        "nda_purpose": _read_dialogue_value(dialogue_state, "nda_purpose"),
        "nda_confidential_scope": _read_dialogue_value(dialogue_state, "nda_confidential_scope"),
        "nda_duration": _read_dialogue_value(dialogue_state, "nda_duration"),
        "nda_return_destroy_obligation": _read_dialogue_value(dialogue_state, "nda_return_destroy_obligation"),
        "nda_authorized_access": _read_dialogue_value(dialogue_state, "nda_authorized_access"),
        "nda_exclusions": _read_dialogue_value(dialogue_state, "nda_exclusions"),
        "loi_object": _read_dialogue_value(dialogue_state, "loi_object"),
        "binding_scope": _read_dialogue_value(dialogue_state, "binding_scope"),
        "loi_validity_period": _read_dialogue_value(dialogue_state, "loi_validity_period"),
        "preliminary_commitments": _read_dialogue_value(dialogue_state, "preliminary_commitments"),
        "conditions_precedent": _read_dialogue_value(dialogue_state, "conditions_precedent"),
        "signature_place": _read_dialogue_value(dialogue_state, "signature_place"),
        "signature_date": _read_dialogue_value(dialogue_state, "signature_date"),
        "governing_law": _read_dialogue_value(dialogue_state, "governing_law"),
        "jurisdiction_clause": _read_dialogue_value(dialogue_state, "jurisdiction_clause"),
    }
    document_fields = _select_docgen_document_fields(
        doc_type=doc_type,
        doc_mode=doc_mode,
        document_fields=all_document_fields,
    )

    context = {
        "offre_id": draft_offre_json.get("offre_id"),
        "description": compact_description,
        "entreprise_a": org_name,
        "entreprise_b": counterparty_name,
        "secteur_a": owner_sector,
        "zone_a": zone_implantation,
        "secteur_recherche": secteur_recherche or secteur,
        "type_partenariat": partenaire,
        "zone": zone,
        "duree": duree,
        "montant": budget_partenariat or montant,
        "certifs_souhaitees": certifications_entreprise,
        "certifs_requises": certifications_requises,
        "exclusivite": exclusivite,
        "confidentialite": confidentialite,
        "obligations_particulieres": obligations,
        "nda_required": bool(signaux_contractuels.get("nda_required")),
        "counterparty_zone": counterparty_zone,
        "counterparty_sector": counterparty_sector,
        "counterparty_registration": counterparty_registration,
        "counterparty_representative": counterparty_representative,
        "company_profile": company_profile,
        # Explicit, publication-safe blocks (spec 3.2): the owner enterprise profile
        # is kept strictly separate from the offer requirements, and the offer
        # requirements never carry owner-private notes or the owner's implantation.
        "owner_enterprise_profile": {
            "org_name": org_name,
            "legal_form": owner_legal_form,
            "secteur_activite": owner_sector,
            "zone_implantation": zone_implantation,
            "email_contact": owner_email,
            "certifications_entreprise": certifications_entreprise,
        },
        "offer_requirements": {
            "type_partenaire_recherche": partenaire,
            "zone_cible": zone,
            "exigences_sectorielles_partenaire": secteur_recherche,
            "certifications_requises_partenaire": certifications_requises,
            "duree_partenariat": duree,
            "budget_partenariat_mad": budget_partenariat or montant,
            "public_opportunity_summary": _read_dialogue_value(
                dialogue_state, "public_opportunity_summary"
            ),
            "eligibility_criteria_required": _read_dialogue_value(
                dialogue_state, "eligibility_criteria_required"
            ),
            "evaluation_criteria": _read_dialogue_value(dialogue_state, "evaluation_criteria"),
            "required_candidate_documents": _read_dialogue_value(
                dialogue_state, "required_candidate_documents"
            ),
        },
        "counterparty_profile": {
            "counterparty_name": counterparty_name,
            "counterparty_zone": counterparty_zone,
            "counterparty_sector": counterparty_sector,
            "counterparty_registration": counterparty_registration,
            "counterparty_representative": counterparty_representative,
        },
        "document_fields": document_fields,
    }
    if doc_type == "RFP":
        context["partnership_requirements"] = partnership_requirements
    elif doc_type == "LOI":
        context["partnership_requirements"] = {
            key: partnership_requirements[key]
            for key in (
                "type_partenaire_recherche",
                "zone_cible",
                "duree_partenariat",
                "budget_partenariat_mad",
                "exclusivite_partenariat",
            )
        }
    return {
        "doc_type": doc_type,
        "mode": doc_mode,
        "context": context,
        **context,
    }


def _select_docgen_document_fields(
    doc_type: str | None,
    doc_mode: str | None,
    document_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep only the document fields relevant to the requested doc family."""
    normalized_doc_type = str(doc_type or "").strip().upper()
    normalized_doc_mode = str(doc_mode or "").strip().upper()

    if normalized_doc_type == "RFP":
        keys = (
            "publication_title",
            "public_opportunity_summary",
            "submission_deadline",
            "submission_channel",
            "contact_email_or_point",
            "required_candidate_documents",
            "eligibility_criteria_required",
            "evaluation_criteria",
            "submission_language",
        )
    elif normalized_doc_type == "NDA":
        keys = (
            "nda_type",
            "nda_purpose",
            "nda_confidential_scope",
            "nda_duration",
            "nda_return_destroy_obligation",
            "nda_authorized_access",
            "nda_exclusions",
            "signature_place",
            "signature_date",
            "governing_law",
            "jurisdiction_clause",
        )
        if normalized_doc_mode in {"EXTERNAL", "FROM_MATCHING"}:
            keys = (*keys, "signature_place", "signature_date")
    elif normalized_doc_type == "LOI":
        keys = (
            "loi_object",
            "binding_scope",
            "loi_validity_period",
            "preliminary_commitments",
            "conditions_precedent",
            "signature_place",
            "signature_date",
            "governing_law",
            "jurisdiction_clause",
        )
    else:
        return dict(document_fields)

    return {
        key: document_fields.get(key, "")
        for key in keys
    }


def _build_ner_description(
    description_brute: str,
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
) -> str:
    """Build a richer canonical offer text that satisfies the NER input contract."""
    base_description = description_brute.strip()
    structured_parts: list[str] = []

    org_name = _get_primary_entity_value(entites_validees, "org")
    secteur = _get_primary_entity_value(entites_validees, "secteur")
    partenaire = _get_primary_entity_value(entites_validees, "partenaire")
    zone = _get_primary_entity_value(entites_validees, "zone")
    taille = _get_primary_entity_value(entites_validees, "taille")
    certif = _get_primary_entity_value(entites_validees, "certif")
    montant = _get_primary_entity_value(entites_validees, "montant")
    duree = _get_primary_entity_value(entites_validees, "duree")

    subject = org_name or "Une entreprise"
    if secteur:
        structured_parts.append(f"{subject} opère dans le secteur {secteur}.")
    if partenaire and zone:
        structured_parts.append(
            f"Elle recherche un partenaire de type {partenaire} dans la zone {zone}."
        )
    elif partenaire:
        structured_parts.append(
            f"Elle recherche un partenaire de type {partenaire}."
        )
    elif zone:
        structured_parts.append(f"Le besoin concerne la zone {zone}.")
    if taille:
        structured_parts.append(f"La taille ou le profil visé est {taille}.")
    if certif:
        structured_parts.append(f"Une certification attendue est {certif}.")
    if montant:
        structured_parts.append(f"Le budget mentionné est {montant}.")
    if duree:
        structured_parts.append(f"La durée envisagée est {duree}.")

    structured_description = " ".join(structured_parts).strip()
    if not base_description:
        return structured_description
    if not structured_description:
        return base_description

    normalized_base = " ".join(base_description.casefold().split())
    normalized_structured = " ".join(structured_description.casefold().split())
    if normalized_structured in normalized_base:
        return base_description

    return f"{base_description} {structured_description}".strip()


def _build_canonical_ner_summary(
    description_brute: str,
    dialogue_state: Mapping[str, Mapping[str, Any]],
    entites_validees: Mapping[str, list[Mapping[str, Any]]],
) -> str:
    """Build a structured French offer summary better aligned with NER training data."""
    org_name = _read_dialogue_value(dialogue_state, "org_name") or _get_primary_entity_value(entites_validees, "org")
    secteur = _read_dialogue_value(dialogue_state, "secteur_activite") or _get_primary_entity_value(entites_validees, "secteur")
    partenaire = _read_dialogue_value(dialogue_state, "type_partenaire_recherche") or _get_primary_entity_value(entites_validees, "partenaire")
    zone = _read_dialogue_value(dialogue_state, "zone_cible") or _get_primary_entity_value(entites_validees, "zone")
    description_activite = _read_dialogue_value(dialogue_state, "description_activite")
    exigences_sectorielles = _read_dialogue_value(dialogue_state, "exigences_sectorielles_partenaire")
    certifications_requises = _read_dialogue_value(dialogue_state, "certifications_requises_partenaire")
    taille_partenaire = _read_dialogue_value(dialogue_state, "preference_taille_partenaire")
    duree = _read_dialogue_value(dialogue_state, "duree_partenariat") or _get_primary_entity_value(entites_validees, "duree")
    budget = _read_dialogue_value(dialogue_state, "budget_partenariat_mad") or _get_primary_entity_value(entites_validees, "montant")
    obligations = _read_dialogue_value(dialogue_state, "obligations_particulieres") or _get_primary_entity_value(entites_validees, "obligation")
    exclusivite = _read_dialogue_value(dialogue_state, "exclusivite_partenariat") or _get_primary_entity_value(entites_validees, "exclusivite")
    confidentialite = _read_dialogue_value(dialogue_state, "confidentialite_partagee") or _get_primary_entity_value(entites_validees, "confidentialite")

    subject = org_name or "Une entreprise"
    summary_parts: list[str] = []

    if secteur:
        summary_parts.append(f"L'entreprise {subject} opere dans le secteur {secteur}.")
    else:
        summary_parts.append(f"L'entreprise {subject} prepare une offre de partenariat.")

    if description_activite:
        summary_parts.append(f"Son activite peut etre resumee ainsi : {description_activite}.")

    if partenaire and zone:
        summary_parts.append(f"Elle recherche un partenaire de type {partenaire} dans la zone {zone}.")
    elif partenaire:
        summary_parts.append(f"Elle recherche un partenaire de type {partenaire}.")
    elif zone:
        summary_parts.append(f"Le besoin concerne la zone {zone}.")

    if exigences_sectorielles and not is_absence_value(
        "exigences_sectorielles_partenaire",
        exigences_sectorielles,
    ):
        summary_parts.append(
            f"Le partenaire recherche doit respecter les exigences sectorielles suivantes : {exigences_sectorielles}."
        )
    if certifications_requises and not is_absence_value(
        "certifications_requises_partenaire",
        certifications_requises,
    ):
        summary_parts.append(
            f"Le partenaire recherche doit disposer des certifications suivantes : {certifications_requises}."
        )
    if taille_partenaire and not is_absence_value(
        "preference_taille_partenaire",
        taille_partenaire,
    ):
        summary_parts.append(
            f"Le partenaire recherche doit correspondre a la taille suivante : {taille_partenaire}."
        )
    if duree:
        summary_parts.append(f"La duree envisagee pour ce partenariat est de {duree}.")
    if budget:
        summary_parts.append(f"Le budget ou volume d'affaires prevu est de {budget}.")
    if obligations:
        summary_parts.append(f"Les obligations particulieres mentionnees sont les suivantes : {obligations}.")
    if exclusivite and not is_absence_value("exclusivite_partenariat", exclusivite):
        summary_parts.append(f"Le partenariat prevoit une exclusivite decrite ainsi : {exclusivite}.")
    if confidentialite and not is_absence_value("confidentialite_partagee", confidentialite):
        summary_parts.append(f"Des informations confidentielles seront partagees : {confidentialite}.")

    structured_summary = " ".join(part.strip() for part in summary_parts if part.strip()).strip()
    if structured_summary:
        return structured_summary

    return description_brute.strip()
