"""Reply generation for the Dialogue Advisory Agent pipeline.

This module implements Step 7 of `dialogue_pipeline_spec.md`.
It is responsible for turning the current dialogue context into one short
French reply for the user.

Design goals for v1:
- use `questions_bank.json` for simple missing-field collection turns
- keep the LLM transport provider-agnostic for local or API-key testing
- stay lightweight, local-first, and testable
- keep responses concise, usually one to three sentences
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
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

def get_default_dialogue_llm_model() -> str:
    """Read the configured dialogue model from the current environment."""
    return (
        os.getenv(
            "DIALOGUE_LLM_MODEL",
            os.getenv(
                "LLM_MODEL",
                os.getenv("DIALOGUE_OLLAMA_MODEL", "llama3.1:8b"),
            ),
        ).strip()
        or "llama3.1:8b"
    )


def is_advisory_llm_enabled() -> bool:
    """Return whether advisory replies should use the configured LLM."""
    return os.getenv(
        "DIALOGUE_ENABLE_ADVISORY_LLM",
        "true",
    ).strip().lower() in {"1", "true", "yes", "on"}


DEFAULT_OLLAMA_MODEL = get_default_dialogue_llm_model()
DEFAULT_ENABLE_ADVISORY_LLM = is_advisory_llm_enabled()
DEFAULT_QUESTIONS_BANK_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "questions_bank.json"
)
GREETING_TOKENS: frozenset[str] = frozenset(
    {
        "bonjour",
        "bonsoir",
        "salut",
        "salam",
        "slm",
        "hello",
        "hi",
        "hey",
        "hy",
        "coucou",
        "habibi",
        "habibti",
        "ca",
        "va",
        "comment",
        "tu",
        "vous",
        "vas",
        "allez",
        "how",
        "are",
        "is",
        "it",
        "going",
        "today",
        "doing",
        "up",
        "whats",
        "what",
        "s",
        "sup",
        "yo",
    }
)
GREETING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:bonjour|bonsoir|salut|salam|slm|hello|hi|hey|hy|coucou)\b"),
    re.compile(r"\b(?:ca va|comment ca va|comment allez vous|comment vas tu)\b"),
    re.compile(r"\bhow (?:are you|is it going|are things going)\b"),
    re.compile(r"\bwhat(?:'s|s) up\b"),
)


class ResponseGenerator:
    """Generate short French replies from dialogue context and mode."""

    def __init__(
        self,
        questions_bank_path: str | Path = DEFAULT_QUESTIONS_BANK_PATH,
        model_name: str | None = None,
        ollama_client: Any | None = None,
        llm_client: Any | None = None,
        enable_advisory_llm: bool | None = None,
    ) -> None:
        """Load the static question bank and store optional chat-client configuration."""
        self.questions_bank_path = Path(questions_bank_path)
        self.model_name = (model_name or get_default_dialogue_llm_model()).strip() or "llama3.1:8b"
        self._llm_client = llm_client or ollama_client
        self.enable_advisory_llm = (
            enable_advisory_llm
            if enable_advisory_llm is not None
            else is_advisory_llm_enabled()
        )
        self.last_llm_error: str | None = None
        self.last_llm_provider: str | None = None
        self.last_llm_model: str | None = None
        self._questions_bank = self._load_questions_bank()

    def generate_response(
        self,
        mode: str,
        message_utilisateur: str = "",
        contexte_offre: Mapping[str, Any] | None = None,
        champs_manquants: Sequence[str] | None = None,
        pending_question: str | None = None,
        alerts: Sequence[str] | None = None,
        validation_nli: Mapping[str, Any] | None = None,
        signaux_contractuels: Mapping[str, Any] | None = None,
    ) -> str:
        """Generate one French reply for the current dialogue turn."""
        self.last_llm_error = None
        self.last_llm_provider = None
        self.last_llm_model = None
        normalized_mode = (mode or "").strip().lower()
        context = dict(contexte_offre or {})
        missing_fields = list(champs_manquants or [])
        alerts_list = [str(alert).strip() for alert in (alerts or []) if str(alert).strip()]
        nli_result = dict(validation_nli or {})
        contractual_signals = dict(signaux_contractuels or {})

        if normalized_mode in {"collecting", "clarifying"} and pending_question:
            return self._build_pending_question_reply(pending_question, alerts_list)

        if normalized_mode in {"collecting", "clarifying"} and missing_fields:
            return self._build_missing_field_reply(missing_fields[0], alerts_list)

        if normalized_mode == "confirming":
            return self._build_confirmation_reply(alerts_list, nli_result)

        if normalized_mode == "offer_review":
            return self._build_offer_review_reply(
                contexte_offre=context,
                alerts=alerts_list,
            )

        if normalized_mode == "nda_proposed":
            return self._build_nda_reply(contractual_signals, alerts_list)

        if normalized_mode == "complete":
            return self._build_complete_reply(alerts_list, context)

        if normalized_mode == "assistant_meta":
            return self._build_assistant_meta_response(
                message_utilisateur=message_utilisateur,
                contexte_offre=context,
            )

        if normalized_mode == "advising_grounded":
            return self._build_grounded_advisory_response(
                message_utilisateur=message_utilisateur,
                contexte_offre=context,
            )

        if normalized_mode == "advising":
            greeting_reply = self._build_greeting_advisory_reply(message_utilisateur)
            if greeting_reply:
                return greeting_reply

            # Prefer the curated French glossary for a small set of high-value
            # questions (NDA, distribution, franchise, sous-traitance, ambiguous
            # acronym comparisons). These answers were authored by hand and are
            # known to be more reliable than the LLM for these exact patterns.
            direct_reply = self._build_direct_advisory_reply(message_utilisateur)
            if direct_reply:
                return direct_reply

            if self.enable_advisory_llm:
                llm_reply = self.generate_llm_response(
                    contexte_offre=context,
                    champs_manquants=missing_fields,
                    message_utilisateur=message_utilisateur,
                    mode=normalized_mode,
                )
                if llm_reply:
                    return llm_reply

            return self._build_advisory_fallback_reply()

        return self._build_fallback_reply(alerts_list, missing_fields)

    def get_question_for_field(self, field_name: str) -> str:
        """Return the French follow-up question associated with one missing field."""
        normalized_field = field_name.strip()
        if normalized_field in self._questions_bank:
            return self._questions_bank[normalized_field]

        logger.debug("Unknown field '%s' in question bank lookup.", field_name)
        return "Pouvez-vous préciser ce point pour que je complète votre offre ?"

    def generate_llm_response(
        self,
        contexte_offre: Mapping[str, Any],
        champs_manquants: Sequence[str],
        message_utilisateur: str,
        mode: str,
    ) -> str:
        """Generate one advisory response with the configured LLM when available."""
        messages = self._build_llm_messages(
            contexte_offre=contexte_offre,
            champs_manquants=champs_manquants,
            message_utilisateur=message_utilisateur,
            mode=mode,
        )
        client = self._get_llm_client()
        if client is None:
            return ""

        self.last_llm_provider = str(getattr(client, "provider", "") or "").strip() or None
        self.last_llm_model = self.model_name
        try:
            response = client.chat(
                model=self.model_name,
                messages=messages,
            )
        except Exception as exc:  # pragma: no cover - defensive path
            self.last_llm_error = self._compact_llm_error(exc)
            logger.info("Dialogue LLM response generation failed for mode '%s'.", mode)
            return ""

        content = self._extract_ollama_content(response)
        if not content:
            self.last_llm_error = "The dialogue LLM returned no textual content."
        return content or ""

    def get_last_llm_diagnostic(self) -> dict[str, str] | None:
        """Return one compact diagnostic payload for the latest LLM failure."""
        if not self.last_llm_error:
            return None

        diagnostic = {"error": self.last_llm_error}
        if self.last_llm_provider:
            diagnostic["provider"] = self.last_llm_provider
        if self.last_llm_model:
            diagnostic["model"] = self.last_llm_model
        return diagnostic

    def _load_questions_bank(self) -> dict[str, str]:
        """Load the static questions bank from the JSON file on disk."""
        with self.questions_bank_path.open("r", encoding="utf-8") as file_handle:
            raw_data = json.load(file_handle)

        if not isinstance(raw_data, dict):
            raise ValueError("Questions bank must contain a JSON object.")

        return {
            str(field_name): str(question).strip()
            for field_name, question in raw_data.items()
            if str(question).strip()
        }

    def _build_missing_field_reply(
        self,
        missing_field: str,
        alerts: Sequence[str],
    ) -> str:
        """Build the reply used when one required field is still missing."""
        question = self.get_question_for_field(missing_field)
        if alerts:
            return f"{self._format_alerts(alerts)} {question}"
        return question

    def _build_pending_question_reply(
        self,
        pending_question: str,
        alerts: Sequence[str],
    ) -> str:
        """Build the reply used when the graph already selected the next question."""
        cleaned_question = pending_question.strip()
        if alerts:
            formatted_alerts = self._format_alerts(alerts).strip()
            if cleaned_question and cleaned_question.casefold() in formatted_alerts.casefold():
                return formatted_alerts
            return f"{formatted_alerts} {cleaned_question}".strip()
        return cleaned_question

    def _build_confirmation_reply(
        self,
        alerts: Sequence[str],
        validation_nli: Mapping[str, Any],
    ) -> str:
        """Build the short confirmation message once the offer seems complete."""
        parts: list[str] = []
        all_alerts = list(alerts)

        nli_alert = validation_nli.get("alerte")
        if isinstance(nli_alert, str) and nli_alert.strip() and nli_alert not in all_alerts:
            all_alerts.append(nli_alert)

        if all_alerts:
            parts.append(self._format_alerts(all_alerts))

        parts.append("Votre offre semble complète. Voulez-vous confirmer cette offre ?")
        return " ".join(parts)

    def _build_nda_reply(
        self,
        signaux_contractuels: Mapping[str, Any],
        alerts: Sequence[str],
    ) -> str:
        """Build the response used when confidentiality signals require attention."""
        parts: list[str] = []
        if alerts:
            parts.append(self._format_alerts(alerts))

        if signaux_contractuels.get("nda_required"):
            parts.append(
                "Des informations confidentielles ont été détectées. "
                "Souhaitez-vous que je vous aide à préparer un NDA ?"
            )
        else:
            parts.append(
                "Je peux vous aider à préciser les aspects contractuels sensibles "
                "de cette offre."
            )

        return " ".join(parts)

    def _build_offer_review_reply(
        self,
        contexte_offre: Mapping[str, Any],
        alerts: Sequence[str],
    ) -> str:
        """Build the semi-automatic offer review reply with explicit next actions."""
        parts: list[str] = []
        if alerts:
            parts.append(self._format_alerts(alerts))

        review_summary = str(contexte_offre.get("review_summary") or "").strip()
        if review_summary:
            parts.append(
                "J'ai bien structure votre besoin. Voici la synthese actuelle de votre offre :\n"
                f"{review_summary}\n"
                "Vous pouvez maintenant lancer la recherche, preparer un document "
                "ou ajuster l'offre."
            )
            return " ".join(parts)

        parts.append(
            "J'ai bien structure votre besoin. Vous pouvez maintenant lancer la recherche, "
            "preparer un document ou ajuster l'offre."
        )
        return " ".join(parts)

    def _build_complete_reply(
        self,
        alerts: Sequence[str],
        contexte_offre: Mapping[str, Any] | None = None,
    ) -> str:
        """Build the reply once the offer is ready for the next processing stage.

        The message is action-aware: when a matching search or a document was just
        produced, point the user to the workspace that now holds the result instead
        of the vague "prete pour la suite" wording.
        """
        context = dict(contexte_offre or {})
        parts: list[str] = []
        if alerts:
            parts.append(self._format_alerts(alerts))

        actions: list[str] = []
        if context.get("matching_ran"):
            actions.append(
                "Recherche lancee. Consultez les resultats dans l'espace Matching."
            )
        if context.get("docgen_ran"):
            doc_type = str(context.get("docgen_doc_type") or "").strip().upper()
            label = "Le document" if not doc_type else f"Le document {doc_type}"
            actions.append(
                f"{label} a ete genere. Retrouvez-le dans votre espace Documents."
            )

        if actions:
            parts.extend(actions)
        else:
            parts.append("Votre offre est prete pour la suite.")

        return " ".join(part for part in parts if part).strip()

    def _build_fallback_reply(
        self,
        alerts: Sequence[str],
        missing_fields: Sequence[str],
    ) -> str:
        """Return a deterministic fallback when no specialized mode applies."""
        if missing_fields:
            return self._build_missing_field_reply(missing_fields[0], alerts)

        if alerts:
            return (
                f"{self._format_alerts(alerts)} "
                "Pouvez-vous préciser votre besoin pour que je vous accompagne ?"
            )

        return "Pouvez-vous préciser votre besoin pour que je vous accompagne ?"

    def _build_advisory_fallback_reply(self) -> str:
        """Return a short advisory fallback when LLM generation is unavailable."""
        return (
            "Je peux vous orienter sur les partenariats, la confidentialité, "
            "l'exclusivité et la préparation de votre offre. "
            "Si vous le souhaitez, je peux aussi vous aider à formuler votre besoin."
        )

    def _build_assistant_meta_response(
        self,
        *,
        message_utilisateur: str,
        contexte_offre: Mapping[str, Any],
    ) -> str:
        """Answer naturally when the user asks about the assistant itself."""
        llm_reply = self.generate_llm_response(
            contexte_offre=contexte_offre,
            champs_manquants=[],
            message_utilisateur=message_utilisateur,
            mode="assistant_meta",
        )
        if llm_reply:
            return llm_reply
        return (
            "Je peux vous aider à clarifier une question juridique, contractuelle "
            "ou business autour d'un partenariat B2B, puis vous orienter vers la "
            "suite la plus utile si besoin."
        )

    def _build_grounded_advisory_response(
        self,
        *,
        message_utilisateur: str,
        contexte_offre: Mapping[str, Any],
    ) -> str:
        """Generate a grounded advisory answer from retrieved passages."""
        llm_reply = self.generate_llm_response(
            contexte_offre=contexte_offre,
            champs_manquants=[],
            message_utilisateur=message_utilisateur,
            mode="advising_grounded",
        )
        if llm_reply:
            return llm_reply
        return ""

    def _build_greeting_advisory_reply(self, message_utilisateur: str) -> str:
        """Return a deterministic reply for greetings and short small-talk turns."""
        normalized_message = " ".join(message_utilisateur.lower().split())
        if not self._is_greeting_message(normalized_message):
            return ""

        return (
            "Bonjour ! Je peux vous aider a preparer une offre de partenariat "
            "ou repondre a vos questions sur le NDA, l'exclusivite et le cadre "
            "juridique au Maroc. Dites-moi simplement ce que vous souhaitez faire."
        )

    def _build_direct_advisory_reply(self, message_utilisateur: str) -> str:
        """Return a deterministic glossary-style answer for common advisory questions."""
        normalized_message = " ".join(message_utilisateur.lower().split())
        if not normalized_message:
            return ""

        if self._is_greeting_message(normalized_message):
            return (
                "Bonjour ! Je peux vous aider a preparer une offre de partenariat "
                "ou repondre a vos questions sur le NDA, l'exclusivite et le cadre "
                "juridique au Maroc. Dites-moi simplement ce que vous souhaitez faire."
            )

        if self._is_definition_request(normalized_message, ("nda", "accord de confidentialite", "accord de confidentialité")):
            return (
                "Un NDA, ou accord de confidentialité, est un contrat par lequel les parties "
                "s'engagent à ne pas divulguer ni utiliser hors du cadre prévu les informations "
                "sensibles échangées entre elles. Il est utile avant de partager des données "
                "commerciales, techniques ou financières dans une discussion de partenariat."
            )

        if self._is_definition_request(normalized_message, ("exclusivite", "exclusivité", "clause d'exclusivite", "clause d'exclusivité")):
            return (
                "Une clause d'exclusivité accorde à une partie un droit réservé sur un territoire, "
                "un client ou une activité pendant une période définie. Elle doit être encadrée "
                "avec précision pour éviter des engagements trop larges ou déséquilibrés."
            )

        if self._is_ambiguous_acronym_comparison(normalized_message):
            return (
                "Les sigles que vous mentionnez sont ambigus sans contexte précis. Dans la pratique, "
                "ils peuvent désigner des documents ou clauses différents selon l'entreprise ou le "
                "secteur. Si vous me donnez l'intitulé exact de chaque sigle dans votre cas, je vous "
                "expliquerai la différence de façon fiable."
            )

        if self._is_distribution_legal_framework_question(normalized_message):
            return (
                "Au Maroc, un contrat de distribution repose surtout sur la liberté contractuelle, "
                "les règles générales du Code des obligations et contrats, et le Code de commerce "
                "pour les relations commerciales. Il faut surtout cadrer l'objet, le territoire, "
                "l'exclusivité éventuelle, la durée, les conditions financières, la résiliation et "
                "le règlement des litiges. Si le montage touche à l'importation, à la concurrence "
                "ou à un secteur réglementé, une vérification juridique ciblée est recommandée."
            )

        if self._is_subcontracting_legal_framework_question(normalized_message):
            return (
                "Au Maroc, la sous-traitance repose surtout sur la liberté contractuelle, le Code "
                "des obligations et contrats, et selon le contexte les règles du Code de commerce. "
                "Le contrat doit préciser l'objet des prestations, le cahier des charges, les "
                "délais, le contrôle qualité, la responsabilité, la confidentialité, le paiement, "
                "les pénalités et la résiliation. Si la relation touche à la mise à disposition de "
                "personnel, à la commande publique ou à un secteur réglementé, une vérification "
                "juridique ciblée est recommandée."
            )

        if self._is_franchise_legal_framework_question(normalized_message):
            return (
                "Au Maroc, un contrat de franchise repose surtout sur la liberté contractuelle, le "
                "Code des obligations et contrats, et selon la structure de l'opération certaines "
                "règles du Code de commerce et du droit de la propriété intellectuelle. Il faut "
                "surtout cadrer l'usage de la marque, le savoir-faire transmis, l'assistance, "
                "l'exclusivité éventuelle, les redevances, la durée, le contrôle du réseau et la "
                "résiliation. Comme l'équilibre du contrat est sensible, une vérification juridique "
                "ciblée est recommandée avant signature."
            )

        if self._is_nda_sufficiency_question(normalized_message):
            return (
                "Un NDA est utile, mais il est souvent insuffisant à lui seul si vous allez partager "
                "un savoir-faire technique avec un partenaire potentiel. Il faut aussi encadrer "
                "l'usage autorisé des informations, la non-utilisation, la propriété intellectuelle, "
                "la restitution des supports, la durée de protection et les sanctions en cas de "
                "violation. Si vous le souhaitez, je peux aussi vous aider à lister les clauses à "
                "prévoir avant tout échange détaillé."
            )

        return ""

    def _is_greeting_message(self, normalized_message: str) -> bool:
        """Detect short greeting or small-talk turns that should bypass the LLM."""
        if not normalized_message:
            return False

        simplified_message = re.sub(r"[^a-z0-9]+", " ", normalized_message).strip()
        if not simplified_message:
            return False

        if any(pattern.search(simplified_message) for pattern in GREETING_PATTERNS):
            return True

        tokens = tuple(token for token in simplified_message.split() if token)
        if not tokens or len(tokens) > 6:
            return False

        return all(token in GREETING_TOKENS for token in tokens)

    def _build_llm_messages(
        self,
        contexte_offre: Mapping[str, Any],
        champs_manquants: Sequence[str],
        message_utilisateur: str,
        mode: str,
    ) -> list[dict[str, str]]:
        """Build the chat messages sent to the configured dialogue LLM."""
        normalized_mode = (mode or "").strip().lower()
        contexte_json = json.dumps(contexte_offre, ensure_ascii=False, indent=2)
        champs_json = json.dumps(list(champs_manquants), ensure_ascii=False)

        system_prompt = """
Tu es un assistant spécialisé dans les partenariats B2B marocains.
Tu aides une entreprise à construire son offre de partenariat ou à comprendre
les notions contractuelles liées à ce sujet.

Règles générales :
- Réponds toujours en français professionnel et clair.
- Garde un ton pratique et prudent, sans te présenter comme un avocat.
- N'invente pas de contexte absent du message utilisateur.
- Maximum 3 phrases courtes.
""".strip()

        if normalized_mode == "assistant_meta":
            user_prompt = f"""
Mode courant :
assistant_meta

Contexte assistant :
{contexte_json}

Message de l'utilisateur :
{message_utilisateur}

Consignes pour ce tour :
- La question porte sur ton rôle, tes capacités ou tes limites dans ce canal.
- Réponds naturellement, comme dans une conversation normale entre professionnels.
- Reste concret et humain. N'utilise JAMAIS d'en-têtes figés comme "En bref", "Points clés" ou "Vigilance".
- Pas de listes par défaut ; écris en prose. Une liste très courte est acceptable seulement si tu énumères réellement plusieurs capacités distinctes.
- N'invente pas d'actions opérationnelles que ce canal ne peut pas faire.
- Si c'est utile, tu peux mentionner brièvement que l'Assistant Offre prend le relais pour publier, générer ou lancer des actions.
- Si le message est en anglais ou mélange anglais/français, réponds quand même en français professionnel.
- Maximum 4 phrases courtes.
""".strip()
        elif normalized_mode == "advising_grounded":
            user_prompt = f"""
Mode courant :
advising_grounded

Contexte de retrieval :
{contexte_json}

Message de l'utilisateur :
{message_utilisateur}

Consignes pour ce tour :
- Réponds en prose naturelle et professionnelle, comme un copilote B2B expérimenté.
- N'utilise JAMAIS d'en-têtes figés comme "En bref", "Points clés" ou "Vigilance".
- Tu peux utiliser des puces uniquement si le contenu est intrinsèquement une liste (étapes, critères, clauses) ; sinon, écris en paragraphes.
- Appuie-toi d'abord sur les passages récupérés. Synthétise-les, ne les recopie pas.
- Si une formulation n'est pas explicitement écrite dans les passages, reste prudente et présente-la comme une déduction pratique.
- Si les passages sont insuffisants pour la question, dis-le clairement en une phrase puis donne un repère général prudent.
- N'invente jamais une règle juridique absente du contexte récupéré.
- Pas de jargon technique interne (offre_json, matching_payload, champs_manquants, score, etc.).
- Maximum 5 phrases courtes, ou 3 phrases + une liste courte si la liste apporte de la valeur.
""".strip()
        elif normalized_mode == "advising":
            user_prompt = f"""
Mode courant :
advising

Contexte offre actuel :
{contexte_json}

Message de l'utilisateur :
{message_utilisateur}

Consignes pour ce tour :
- Réponds d'abord directement à la question posée.
- Ne suppose pas que l'utilisateur est déjà en train de préparer une offre.
- Ne mentionne pas les champs manquants ni un processus de collecte sauf si l'utilisateur le demande explicitement.
- Ne pose pas de question de suivi par défaut.
- Ne fais jamais référence à des clés techniques, variables internes ou champs JSON comme nda_required, offre_json, matching_payload, champs_manquants ou score.
- Si la question contient des sigles ambigus ou peu clairs, dis qu'un contexte supplémentaire est nécessaire au lieu d'inventer leur signification.
- N'introduis pas une notion contractuelle voisine comme le NDA si elle n'est pas demandée ou nécessaire pour répondre.
- Si c'est utile, termine par UNE phrase optionnelle proposant de l'aide pour la suite, sans insister.
- Si la question porte sur un NDA, une exclusivité ou une notion contractuelle, donne une définition ou un repère pratique avant toute autre chose.
""".strip()
        else:
            user_prompt = f"""
Mode courant :
{normalized_mode or mode}

Contexte offre actuel :
{contexte_json}

Message de l'utilisateur :
{message_utilisateur}

Champs encore manquants :
{champs_json}

Consignes pour ce tour :
- Si tu es en collecte, pose UNE seule question à la fois.
- Si tu es en conseil général, réponds de façon claire, concise et prudente.
""".strip()

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _get_llm_client(self) -> Any | None:
        """Resolve the configured chat client lazily."""
        if self._llm_client is not None:
            return self._llm_client

        try:
            self._llm_client = build_default_llm_client()
        except Exception:
            logger.warning("Dialogue LLM client is unavailable; using advisory fallback reply.")
            return None

        return self._llm_client

    def _extract_ollama_content(self, response: Any) -> str:
        """Read response text from the normalized provider payload shape."""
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

        logger.warning("Unexpected dialogue LLM response format: %s", response)
        return ""

    def _compact_llm_error(self, exc: Exception) -> str:
        """Render one compact provider error suitable for technical diagnostics."""
        message = " ".join(str(exc).split())
        if not message:
            return "The dialogue LLM call failed with an empty error message."
        if len(message) <= 300:
            return message
        return message[:297].rstrip() + "..."

    def _format_alerts(self, alerts: Sequence[str]) -> str:
        """Render one or more alerts as a single short prefix sentence."""
        cleaned_alerts = [alert.strip() for alert in alerts if alert.strip()]
        if not cleaned_alerts:
            return ""

        if len(cleaned_alerts) == 1:
            return f"Point à clarifier : {cleaned_alerts[0]}"

        return "Points à clarifier : " + " ; ".join(cleaned_alerts)

    def _is_definition_request(
        self,
        normalized_message: str,
        keywords: Sequence[str],
    ) -> bool:
        """Check whether a message is asking for a definition of one of the given keywords."""
        definition_markers = (
            "c'est quoi",
            "qu'est-ce qu",
            "quest ce qu",
            "défin",
            "defin",
            "explique",
            "signifie",
            "veut dire",
        )

        has_keyword = any(keyword in normalized_message for keyword in keywords)
        has_definition_marker = any(marker in normalized_message for marker in definition_markers)
        return has_keyword and has_definition_marker

    def _is_ambiguous_acronym_comparison(self, normalized_message: str) -> bool:
        """Detect ambiguous short-sigle comparisons that need clarification instead of guessing."""
        if "difference" not in normalized_message and "différence" not in normalized_message:
            return False

        match = re.search(
            r"\b(?:difference|différence)\b.*?\bentre\b\s+([a-z]{2,5})\s+\b(?:et|ou)\b\s+([a-z]{2,5})\b",
            normalized_message,
        )
        if match is None:
            return False

        left_sigle, right_sigle = match.groups()
        return left_sigle != right_sigle

    def _is_distribution_legal_framework_question(self, normalized_message: str) -> bool:
        """Detect common Moroccan distribution-law advisory questions."""
        has_legal_frame = "cadre juridique" in normalized_message
        has_distribution = "distribution" in normalized_message or "distributeur" in normalized_message
        has_morocco = "maroc" in normalized_message or "marocaine" in normalized_message
        return has_legal_frame and has_distribution and has_morocco

    def _is_subcontracting_legal_framework_question(self, normalized_message: str) -> bool:
        """Detect common Moroccan subcontracting-law advisory questions."""
        has_legal_frame = "cadre juridique" in normalized_message
        has_subcontracting = (
            "sous traitance" in normalized_message
            or "sous-traitance" in normalized_message
            or "sous traitant" in normalized_message
            or "sous-traitant" in normalized_message
        )
        has_morocco = "maroc" in normalized_message or "marocaine" in normalized_message
        return has_legal_frame and has_subcontracting and has_morocco

    def _is_franchise_legal_framework_question(self, normalized_message: str) -> bool:
        """Detect common Moroccan franchise-law advisory questions."""
        has_legal_frame = "cadre juridique" in normalized_message
        has_franchise = "franchise" in normalized_message or "franchiseur" in normalized_message
        has_morocco = "maroc" in normalized_message or "marocaine" in normalized_message
        return has_legal_frame and has_franchise and has_morocco

    def _is_nda_sufficiency_question(self, normalized_message: str) -> bool:
        """Detect common questions about whether an NDA alone is enough."""
        mentions_nda = "nda" in normalized_message or "accord de confidentialite" in normalized_message
        mentions_sufficiency = (
            "suffit" in normalized_message
            or "suffisant" in normalized_message
            or "autres protections" in normalized_message
            or "protections contractuelles" in normalized_message
        )
        mentions_sensitive_transfer = (
            "savoir-faire" in normalized_message
            or "savoir faire" in normalized_message
            or "informations techniques" in normalized_message
            or "donnees techniques" in normalized_message
        )
        return mentions_nda and mentions_sufficiency and mentions_sensitive_transfer
