"""Hybrid intent routing for the Dialogue Advisory Agent pipeline.

This module isolates user-intent classification from the rest of the dialogue
flow. The router is intentionally lightweight and local-first:

- deterministic rules handle obvious cases quickly
- a local Ollama fallback is used only for ambiguous turns
- a structured result is returned so LangGraph can route explicitly

The goal is to decide which major branch should handle each user turn before
slot filling, completeness checks, or advisory retrieval take over.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .llm_client import build_default_llm_client
except ImportError:
    MODULE_DIR = Path(__file__).resolve().parent
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    from llm_client import build_default_llm_client  # type: ignore

logger = logging.getLogger(__name__)

DEFAULT_INTENT_MODEL = (
    os.getenv(
        "DIALOGUE_INTENT_MODEL",
        os.getenv(
            "DIALOGUE_LLM_MODEL",
            os.getenv(
                "LLM_MODEL",
                os.getenv("DIALOGUE_OLLAMA_MODEL", "llama3.1:8b"),
            ),
        ),
    ).strip()
    or "llama3.1:8b"
)
DEFAULT_ENABLE_INTENT_LLM_FALLBACK = os.getenv(
    "DIALOGUE_ENABLE_INTENT_LLM_FALLBACK",
    "false",
).strip().lower() in {"1", "true", "yes", "on"}

ALLOWED_INTENTS: tuple[str, ...] = (
    "advisory_legal",
    "offer_building",
    "confirm_yes",
    "confirm_no",
    "launch_matching",
    "generate_doc",
    "modify_offer",
    "mixed",
    "unknown",
)

ADVISORY_MARKERS: tuple[str, ...] = (
    "?",
    "c'est quoi",
    "c est quoi",
    "qu'est-ce",
    "qu est ce",
    "quelle difference",
    "quelle différence",
    "comment",
    "pourquoi",
    "quand",
    "cadre juridique",
    "risques",
    "clause",
    "loi",
    "code",
    "droit",
    "contrat",
    "nda",
    "confidentialite",
    "confidentialité",
    "exclusivite",
    "exclusivité",
)

LEGAL_TOPIC_MARKERS: tuple[str, ...] = (
    "cadre juridique",
    "loi",
    "code",
    "droit",
    "contrat",
    "nda",
    "confidentialite",
    "confidentialité",
    "exclusivite",
    "exclusivité",
    "franchise",
    "distribution",
    "distributeur",
    "sous traitance",
    "sous-traitance",
    "sous traitant",
    "sous-traitant",
)

OFFER_MARKERS: tuple[str, ...] = (
    "cherche",
    "cherchons",
    "recherche",
    "recherchons",
    "besoin",
    "distributeur",
    "fournisseur",
    "sous-traitant",
    "sous traitant",
    "franchiseur",
    "franchisseur",
    "joint venture",
    "zone",
    "secteur",
    "budget",
    "duree",
    "durée",
    "mad",
)

STRONG_OFFER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:je|nous)\s+(?:cherche|cherchons|recherche|recherchons)\b"),
    re.compile(r"\b(?:cherche|cherchons|recherche|recherchons)\s+un\b"),
    re.compile(r"\b(?:cherche|cherchons|recherche|recherchons)\s+une\b"),
    re.compile(r"\b(?:je|nous)\s+(?:veux|veut|voulons|voudrais|souhaite|souhaitons)\b.*\bpartenaire\b"),
    re.compile(
        r"\b(?:je|nous)\s+(?:veux|veut|voulons|voudrais|souhaite|souhaitons)\b.*\b(?:preparer|pr[eé]parer|structurer|creer|cr[eé]er|publier)\b.*\boffre\b"
    ),
    re.compile(r"\b(?:preparer|pr[eé]parer|structurer|creer|cr[eé]er|publier)\b.*\boffre de partenariat\b"),
    re.compile(r"\baidez?\s*[- ]?moi\b.*\btrouver\b"),
    re.compile(r"\bbesoin\b.*\bpartenaire\b"),
    re.compile(r"\bpartenaire\b.*\b(?:a|au|dans|sur)\b.*\b(?:tanger|casablanca|rabat|fes|marrakech|agadir|oujda|tetouan|maghreb)\b"),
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

SEARCH_ACTION_KEYWORDS: tuple[str, ...] = (
    "lancer la recherche",
    "lance la recherche",
    "relancer la recherche",
    "relance la recherche",
    "lancer le matching",
    "lance le matching",
    "relancer le matching",
    "relance le matching",
    "rechercher",
    "vas y",
    "vas-y",
    "go",
)

DOC_ACTION_KEYWORDS: tuple[str, ...] = (
    "generer un document",
    "générer un document",
    "generer le document",
    "générer le document",
    "generer un nda",
    "générer un nda",
    "preparer un nda",
    "préparer un nda",
)

# Accent-agnostic: the routing text is de-accented by normalize_text, so only
# the unaccented forms are needed (earlier accented entries were mojibake and
# never matched anything).
DOC_ACTION_MARKERS: tuple[str, ...] = (
    "generer",
    "preparer",
    "rediger",
    "creer",
    "produire",
    "sortir",
)

DOC_TYPE_MARKERS: tuple[str, ...] = (
    "document",
    "nda",
    "rfp",
    "loi",
    "lettre d intention",
    "lettre d'intention",
)

MODIFY_ACTION_KEYWORDS: tuple[str, ...] = (
    "modifier",
    "modifier l offre",
    "modifier l'offre",
    "corriger",
    "changer",
)

# Free-form refinement / PATCH verbs. When an offer is already active, a message
# carrying one of these (e.g. "ajoute une priorite...", "oriente vers...",
# "precise que le partenaire doit...") is a refinement of the current offer, not a
# generic question. These are accent/apostrophe-agnostic substrings.
REFINE_ACTION_MARKERS: tuple[str, ...] = (
    "ajoute",
    "rajoute",
    "precise",
    "précise",
    "orient",
    "accent",
    "renforce",
    "priorise",
    "priorit",
    "insiste",
    "focalise",
    "emphase",
    "enrichi",
    "complete",
    "complète",
    "plutot",
    "plutôt",
    "remplace",
    "ajuste",
    "mets a jour",
    "met a jour",
    "mets à jour",
    "je veux que cette offre",
    "fais en sorte",
)

CONFIRMATION_STATES: tuple[str, ...] = ("confirming", "nda_proposed")
REVIEW_ACTION_STATES: tuple[str, ...] = ("offer_review", "complete")
FOLLOW_UP_STATES: tuple[str, ...] = ("collecting", "clarifying")
OFFER_ENTITY_FIELDS: tuple[str, ...] = (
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
)


@dataclass(frozen=True)
class IntentDecision:
    """Structured result returned by the hybrid intent router."""

    intent: str
    confidence: float
    source: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the decision into a JSON-friendly dictionary."""
        payload = asdict(self)
        payload["confidence"] = round(float(self.confidence), 3)
        return payload


class IntentRouter:
    """Classify one user turn before LangGraph routes it to the next branch."""

    def __init__(
        self,
        model_name: str = DEFAULT_INTENT_MODEL,
        ollama_client: Any | None = None,
        llm_client: Any | None = None,
        enable_llm_fallback: bool = DEFAULT_ENABLE_INTENT_LLM_FALLBACK,
    ) -> None:
        """Store optional chat-client configuration used for ambiguous turns."""
        self.model_name = model_name
        self._llm_client = llm_client or ollama_client
        self.enable_llm_fallback = enable_llm_fallback

    def classify_intent(
        self,
        message: str | None = None,
        form_payload: Mapping[str, Any] | None = None,
        previous_state: str | None = None,
        extracted_entities: Mapping[str, list[Mapping[str, Any]]] | None = None,
        known_entities: Mapping[str, list[Mapping[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Return the best intent decision for the current user turn."""
        normalized_message = normalize_text(message or "")
        current_state = (previous_state or "").strip().lower()
        form_data = dict(form_payload or {})
        turn_entities = extracted_entities or {}
        stored_entities = known_entities or {}

        rule_decision = self._classify_by_rules(
            normalized_message=normalized_message,
            form_payload=form_data,
            previous_state=current_state,
            extracted_entities=turn_entities,
        )
        if rule_decision is not None:
            return rule_decision.to_dict()

        llm_decision = self._classify_with_llm(
            normalized_message=normalized_message,
            previous_state=current_state,
            extracted_entities=turn_entities,
            known_entities=stored_entities,
            has_form=bool(form_data),
        )
        if llm_decision is not None:
            return llm_decision.to_dict()

        return self._fallback_decision(
            normalized_message=normalized_message,
            previous_state=current_state,
            extracted_entities=turn_entities,
        ).to_dict()

    def _classify_by_rules(
        self,
        normalized_message: str,
        form_payload: Mapping[str, Any],
        previous_state: str,
        extracted_entities: Mapping[str, list[Mapping[str, Any]]],
    ) -> IntentDecision | None:
        """Handle the obvious routing cases deterministically."""
        if not form_payload and wants_generate_doc(normalized_message):
            return IntentDecision(
                "generate_doc",
                0.98,
                "rule",
                "Detected an explicit document-generation request.",
            )

        if previous_state in REVIEW_ACTION_STATES and not form_payload:
            if wants_launch_matching(normalized_message) or is_simple_affirmative(normalized_message):
                return IntentDecision("launch_matching", 0.98, "rule", "Detected search-launch choice.")
            # Bare "modifier l'offre" shortcut keeps the guided field-selection flow.
            if wants_modify_offer(normalized_message) and _is_bare_modify_request(
                normalized_message, extracted_entities
            ):
                return IntentDecision("modify_offer", 0.97, "rule", "Detected bare offer-modification shortcut.")
            # Free-form refinement / PATCH of the active offer (no keyword required):
            # routes to offer_building so the turn is merged into the current offer.
            if (
                has_offer_entities_for_routing(extracted_entities, normalized_message)
                or looks_like_offer_building(normalized_message)
                or (
                    looks_like_offer_refinement(normalized_message)
                    and not looks_like_advisory_question(normalized_message)
                )
            ):
                return IntentDecision(
                    "offer_building",
                    0.9,
                    "rule",
                    "Free-form refinement merged into the active offer.",
                )

        if previous_state in CONFIRMATION_STATES and not form_payload:
            if is_affirmative(normalized_message):
                return IntentDecision("confirm_yes", 0.99, "rule", "Detected confirmation keyword.")
            if is_negative(normalized_message):
                return IntentDecision("confirm_no", 0.99, "rule", "Detected rejection keyword.")

        if form_payload:
            return IntentDecision("offer_building", 0.99, "rule", "Structured form payload requires offer collection.")

        offer_signal = looks_like_offer_building(normalized_message)
        advisory_signal = looks_like_advisory_question(normalized_message)
        legal_signal = looks_like_legal_advisory(normalized_message)
        has_offer_entities = has_offer_entities_for_routing(
            extracted_entities,
            normalized_message,
        )

        if advisory_signal and (offer_signal or has_offer_entities):
            return IntentDecision("mixed", 0.88, "rule", "Message combines advisory and offer-building signals.")

        if previous_state in FOLLOW_UP_STATES and normalized_message:
            if has_offer_entities or offer_signal or len(normalized_message.split()) <= 5:
                return IntentDecision(
                    "offer_building",
                    0.86,
                    "rule",
                    "Short follow-up inside an active offer-collection flow.",
                )

        if legal_signal and not offer_signal and not has_offer_entities:
            return IntentDecision("advisory_legal", 0.95, "rule", "Legal or contractual advisory question detected.")

        if has_offer_entities or offer_signal:
            return IntentDecision("offer_building", 0.92, "rule", "Offer-building content detected.")

        if advisory_signal:
            return IntentDecision("advisory_legal", 0.82, "rule", "General advisory question detected.")

        return None

    def _classify_with_llm(
        self,
        normalized_message: str,
        previous_state: str,
        extracted_entities: Mapping[str, list[Mapping[str, Any]]],
        known_entities: Mapping[str, list[Mapping[str, Any]]],
        has_form: bool,
    ) -> IntentDecision | None:
        """Use the configured LLM classifier only when the rules stay inconclusive."""
        if not normalized_message:
            return None
        if not self.enable_llm_fallback:
            return None

        client = self._get_llm_client()
        if client is None:
            return None

        try:
            response = client.chat(
                model=self.model_name,
                messages=self._build_llm_messages(
                    normalized_message=normalized_message,
                    previous_state=previous_state,
                    extracted_entities=extracted_entities,
                    known_entities=known_entities,
                    has_form=has_form,
                ),
            )
        except Exception:  # pragma: no cover - defensive runtime path
            logger.info("IntentRouter LLM classification failed.")
            return None

        content = self._extract_ollama_content(response)
        if not content:
            return None

        parsed_decision = self._parse_llm_decision(content)
        if parsed_decision is None:
            logger.debug("IntentRouter could not parse LLM decision: %s", content)
        return parsed_decision

    def _fallback_decision(
        self,
        normalized_message: str,
        previous_state: str,
        extracted_entities: Mapping[str, list[Mapping[str, Any]]],
    ) -> IntentDecision:
        """Return a safe fallback when both rules and LLM stay inconclusive."""
        if previous_state in FOLLOW_UP_STATES and normalized_message:
            return IntentDecision(
                "offer_building",
                0.45,
                "fallback",
                "Active collection flow kept as the safest continuation.",
            )

        if has_offer_entities_for_routing(extracted_entities, normalized_message):
            return IntentDecision(
                "offer_building",
                0.42,
                "fallback",
                "Extracted entities suggest an offer-related turn.",
            )

        return IntentDecision(
            "unknown",
            0.30,
            "fallback",
            "No reliable signal was strong enough to route this turn explicitly.",
        )

    def _build_llm_messages(
        self,
        normalized_message: str,
        previous_state: str,
        extracted_entities: Mapping[str, list[Mapping[str, Any]]],
        known_entities: Mapping[str, list[Mapping[str, Any]]],
        has_form: bool,
    ) -> list[dict[str, str]]:
        """Build the provider-agnostic classifier prompt for ambiguous user turns."""
        extracted_json = json.dumps(simplify_entities(extracted_entities), ensure_ascii=False)
        known_json = json.dumps(simplify_entities(known_entities), ensure_ascii=False)

        system_prompt = """
Tu es un classifieur d'intention pour un agent de dialogue B2B marocain.
Tu dois choisir UNE seule intention parmi :
- advisory_legal
- offer_building
- confirm_yes
- confirm_no
- mixed
- unknown

Définitions :
- advisory_legal : question de conseil, explication juridique, contractuelle ou business.
- offer_building : l'utilisateur décrit un besoin de partenariat ou répond pour compléter une offre.
- confirm_yes : l'utilisateur confirme une offre déjà prête.
- confirm_no : l'utilisateur rejette ou corrige une offre déjà prête.
- mixed : le message contient à la fois une demande de conseil et une demande de construction d'offre.
- unknown : cas trop flou.

Réponds uniquement avec un JSON compact :
{"intent":"...", "confidence":0.0, "reason":"..."}
""".strip()

        user_prompt = f"""
Message utilisateur :
{normalized_message}

Etat précédent :
{previous_state or "init"}

Formulaire présent :
{str(has_form).lower()}

Entités extraites sur ce tour :
{extracted_json}

Entités déjà connues :
{known_json}
""".strip()

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _parse_llm_decision(self, content: str) -> IntentDecision | None:
        """Parse a JSON intent decision returned by the local classifier prompt."""
        cleaned_content = content.strip()
        if cleaned_content.startswith("```"):
            cleaned_content = cleaned_content.strip("`")
            cleaned_content = cleaned_content.replace("json", "", 1).strip()

        try:
            payload = json.loads(cleaned_content)
        except json.JSONDecodeError:
            payload = None

        if isinstance(payload, Mapping):
            intent = str(payload.get("intent", "")).strip()
            confidence = _coerce_confidence(payload.get("confidence"))
            reason = str(payload.get("reason", "")).strip() or "LLM classifier response."
            if intent in ALLOWED_INTENTS:
                return IntentDecision(intent, confidence, "llm", reason)

        for allowed_intent in ALLOWED_INTENTS:
            if allowed_intent in cleaned_content:
                return IntentDecision(
                    allowed_intent,
                    0.55,
                    "llm",
                    "Parsed fallback intent label from the LLM response body.",
                )

        return None

    def _get_llm_client(self) -> Any | None:
        """Load the configured chat client lazily so tests can inject a fake one."""
        if self._llm_client is not None:
            return self._llm_client

        try:
            self._llm_client = build_default_llm_client()
        except Exception:
            logger.warning("Dialogue LLM client is unavailable for intent classification.")
            return None

        return self._llm_client

    def _extract_ollama_content(self, response: Any) -> str:
        """Support both dict-like and typed provider response payloads."""
        if isinstance(response, Mapping):
            message = response.get("message")
            if isinstance(message, Mapping):
                content = message.get("content")
                if isinstance(content, str):
                    return content.strip()

            content = response.get("content")
            if isinstance(content, str):
                return content.strip()

        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()

        top_level_content = getattr(response, "content", None)
        if isinstance(top_level_content, str):
            return top_level_content.strip()

        logger.debug("Unexpected IntentRouter LLM response format: %s", response)
        return ""


def normalize_text(value: str) -> str:
    """Normalize case, whitespace, and DIACRITICS for the local routing rules.

    Accents are stripped so "Je veux générer un RFP." routes exactly like
    "je veux generer un rfp" - every keyword list in this module follows the
    accent-agnostic convention (unaccented variants are always present).
    """
    decomposed = unicodedata.normalize("NFKD", value)
    without_accents = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(without_accents.lower().strip().split())


def looks_like_advisory_question(normalized_message: str) -> bool:
    """Detect the broad shape of an advisory question."""
    if not normalized_message:
        return False

    if normalized_message.rstrip().endswith("?"):
        return True

    return any(
        marker != "?" and _contains_topic_marker(normalized_message, marker)
        for marker in ADVISORY_MARKERS
    )


def looks_like_legal_advisory(normalized_message: str) -> bool:
    """Detect legal or contractual advisory questions."""
    if not normalized_message:
        return False

    has_legal_topic = any(
        _contains_topic_marker(normalized_message, marker)
        for marker in LEGAL_TOPIC_MARKERS
    )
    has_question_shape = looks_like_advisory_question(normalized_message)
    return has_legal_topic and has_question_shape


def looks_like_offer_building(normalized_message: str) -> bool:
    """Detect explicit offer-building language."""
    if not normalized_message:
        return False

    if any(pattern.search(normalized_message) for pattern in STRONG_OFFER_PATTERNS):
        return True

    return any(marker in normalized_message for marker in OFFER_MARKERS)


def is_affirmative(normalized_message: str) -> bool:
    """Detect explicit positive confirmation tokens."""
    return _starts_with_keywords(normalized_message, AFFIRMATIVE_KEYWORDS)


def is_simple_affirmative(normalized_message: str) -> bool:
    """Detect short standalone confirmations that can safely trigger review actions."""
    if not is_affirmative(normalized_message):
        return False

    return len(normalized_message.split()) <= 3


def is_negative(normalized_message: str) -> bool:
    """Detect explicit negative confirmation tokens."""
    return _starts_with_keywords(normalized_message, NEGATIVE_KEYWORDS)


def wants_launch_matching(normalized_message: str) -> bool:
    """Detect the user's intention to launch the partner search."""
    return any(keyword in normalized_message for keyword in SEARCH_ACTION_KEYWORDS)


def wants_generate_doc(normalized_message: str) -> bool:
    """Detect the user's intention to generate a document."""
    if any(keyword in normalized_message for keyword in DOC_ACTION_KEYWORDS):
        return True

    has_action_marker = any(marker in normalized_message for marker in DOC_ACTION_MARKERS)
    has_doc_type_marker = any(marker in normalized_message for marker in DOC_TYPE_MARKERS)
    return has_action_marker and has_doc_type_marker


def wants_modify_offer(normalized_message: str) -> bool:
    """Detect the user's intention to modify the current offer draft."""
    return any(keyword in normalized_message for keyword in MODIFY_ACTION_KEYWORDS)


def looks_like_offer_refinement(normalized_message: str) -> bool:
    """Detect a free-form refinement / PATCH instruction for an active offer."""
    if not normalized_message:
        return False
    return any(marker in normalized_message for marker in REFINE_ACTION_MARKERS)


def _is_bare_modify_request(
    normalized_message: str,
    extracted_entities: Mapping[str, list[Mapping[str, Any]]],
) -> bool:
    """Tell apart the bare "modifier l'offre" shortcut from a content-bearing edit.

    A bare request carries no new offer content (no extracted entities and stays
    short), so it should open the guided field-selection flow. A longer message or
    one carrying entities is a real refinement and must be merged instead.
    """
    if has_offer_entities_for_routing(extracted_entities, normalized_message):
        return False
    return len(normalized_message.split()) <= 4


def has_offer_entities_for_routing(
    entities: Mapping[str, list[Mapping[str, Any]]],
    normalized_message: str,
) -> bool:
    """Ignore partner-only mentions when they appear inside advisory questions."""
    populated_fields = {
        field_name for field_name in OFFER_ENTITY_FIELDS if entities.get(field_name)
    }
    if not populated_fields:
        return False

    if (
        populated_fields == {"partenaire"}
        and looks_like_advisory_question(normalized_message)
        and not looks_like_offer_building(normalized_message)
    ):
        return False

    return True


def simplify_entities(
    entities: Mapping[str, list[Mapping[str, Any]]],
) -> dict[str, list[str]]:
    """Flatten entity payloads for prompts and debug metadata."""
    simplified: dict[str, list[str]] = {}
    for field_name in OFFER_ENTITY_FIELDS:
        values = [
            str(entity.get("valeur", "")).strip()
            for entity in entities.get(field_name, [])
            if str(entity.get("valeur", "")).strip()
        ]
        if values:
            simplified[field_name] = values
    return simplified


def _starts_with_keywords(normalized_message: str, keywords: Sequence[str]) -> bool:
    """Match a leading intent word while tolerating simple punctuation."""
    for keyword in keywords:
        pattern = rf"^{re.escape(keyword)}(?:$|[\s,.;:!?])"
        if re.match(pattern, normalized_message):
            return True
    return False


def _contains_topic_marker(normalized_message: str, marker: str) -> bool:
    """Match one topic marker as a word or phrase, not as a substring of another word."""
    escaped_marker = re.escape(marker).replace(r"\ ", r"\s+")
    pattern = rf"(?<!\w){escaped_marker}(?!\w)"
    return re.search(pattern, normalized_message) is not None


def _coerce_confidence(value: Any) -> float:
    """Clamp a confidence score into the `[0.0, 1.0]` interval."""
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return 0.6
    return max(0.0, min(1.0, numeric_value))
