"""Read-only pedagogical assistant service.

This service is the backend skeleton for the "Assistant Conseil" introduced by
`spec_dual_assistant.md`. It intentionally exposes no operational tools:
no offer mutation, no matching trigger, no document generation, and no
publication workflow.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import sys
from pathlib import Path
from typing import Any

try:
    from .advisory_retriever import AdvisoryPassage, AdvisoryRetriever
    from .response_generator import ResponseGenerator
except ImportError:
    MODULE_DIR = Path(__file__).resolve().parent
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    from advisory_retriever import AdvisoryPassage, AdvisoryRetriever  # type: ignore
    from response_generator import ResponseGenerator  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class AdvisorySessionContext:
    """Keep the minimal conversational context needed by the advisory agent."""

    pending_scenario: str | None = None


class AdvisoryService:
    """Serve pedagogical, read-only answers for partnership and legal guidance."""

    def __init__(
        self,
        retriever: AdvisoryRetriever | None = None,
        response_generator: ResponseGenerator | None = None,
    ) -> None:
        """Store the retrieval and generation helpers used by advisory turns."""
        self.retriever = retriever or AdvisoryRetriever()
        self.response_generator = response_generator or ResponseGenerator()
        self._session_contexts: dict[str, AdvisorySessionContext] = {}

    def process_turn(self, session_id: str, message: str | None = None) -> dict[str, Any]:
        """Return one advisory response without mutating any operational offer state."""
        cleaned_session_id = str(session_id or "").strip()
        cleaned_message = str(message or "").strip()
        if not cleaned_session_id:
            raise ValueError("A non-empty session_id is required.")
        if not cleaned_message:
            raise ValueError("A non-empty advisory message is required.")
        session_context = self._session_contexts.setdefault(
            cleaned_session_id,
            AdvisorySessionContext(),
        )
        normalized_message = _normalize_advisory_question(cleaned_message)

        contextual_follow_up = _build_contextual_follow_up_reply(
            normalized_message,
            session_context,
        )
        if contextual_follow_up:
            session_context.pending_scenario = None
            return {
                "session_id": cleaned_session_id,
                "reply": contextual_follow_up,
                "mode": "advising",
                "source_mode": "contextual_follow_up",
                "retrieval_confidence": 0.0,
                "sources": [],
                "recommended_next_step": (
                    "Si vous voulez approfondir ce point, vous pouvez maintenant me decrire le risque precis ou la clause qui vous preoccupe."
                ),
                "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
            }

        if _is_smalltalk_or_greeting(normalized_message):
            session_context.pending_scenario = None
            return {
                "session_id": cleaned_session_id,
                "reply": _build_smalltalk_reply(normalized_message),
                "mode": "advising",
                "source_mode": "smalltalk",
                "retrieval_confidence": 0.0,
                "sources": [],
                "recommended_next_step": (
                    "Vous pouvez me poser une question sur le NDA, la LOI, la distribution, l'exclusivite ou le cadre juridique d'un partenariat."
                ),
                "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
            }

        assistant_meta_intent = _detect_assistant_meta_intent(normalized_message)
        if assistant_meta_intent:
            session_context.pending_scenario = None
            return {
                "session_id": cleaned_session_id,
                "reply": self.response_generator.generate_response(
                    mode="assistant_meta",
                    message_utilisateur=cleaned_message,
                    contexte_offre={
                        "assistant_role": "pedagogique",
                        "assistant_meta_intent": assistant_meta_intent,
                        "assistant_capabilities": [
                            "expliquer des notions juridiques, contractuelles et business",
                            "recommander un type de partenariat selon un scenario",
                            "clarifier des clauses comme NDA, LOI, confidentialite ou exclusivite",
                            "orienter l'utilisateur avant la structuration ou la publication d'une offre",
                        ],
                        "assistant_limits": [
                            "ne publie pas d'offre depuis ce canal",
                            "ne lance pas le matching depuis ce canal",
                            "ne genere pas de document depuis ce canal",
                        ],
                    },
                ).strip(),
                "mode": "advising",
                "source_mode": "assistant_meta_llm",
                "retrieval_confidence": 0.0,
                "sources": [],
                "recommended_next_step": (
                    "Vous pouvez maintenant me decrire votre situation, votre clause ou votre question de partenariat, et je vous oriente."
                ),
                "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
            }

        clarification = _build_clarification_reply(normalized_message)
        if clarification:
            session_context.pending_scenario = clarification.scenario
            return {
                "session_id": cleaned_session_id,
                "reply": clarification.reply,
                "mode": "advising",
                "source_mode": "clarification",
                "retrieval_confidence": 0.0,
                "sources": [],
                "recommended_next_step": (
                    "Precisez le document, la clause ou le type de partenariat qui vous pose question, puis je vous oriente."
                ),
                "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
            }

        retrieval_result = self.retriever.retrieve_bundle(cleaned_message)
        passages = list(retrieval_result.passages)
        advisory_context = {
            "assistant_role": "pedagogique",
            "advisory_question": cleaned_message,
            "advisory_retrieval_mode": retrieval_result.source_mode,
            "advisory_retrieval_confidence": round(float(retrieval_result.best_score), 3),
            "advisory_passages": [self._serialize_passage(passage) for passage in passages],
        }

        priority_reply = self._build_priority_reply(
            normalized_question=normalized_message,
            passages=passages,
        )
        if priority_reply:
            session_context.pending_scenario = None
            return {
                "session_id": cleaned_session_id,
                "reply": priority_reply.reply,
                "mode": "advising",
                "source_mode": (
                    f"{retrieval_result.source_mode}_{priority_reply.source_mode}"
                    if retrieval_result.source_mode and retrieval_result.source_mode != "none"
                    else priority_reply.source_mode
                ),
                "retrieval_confidence": round(float(retrieval_result.best_score), 3),
                "sources": [self._serialize_passage(passage) for passage in passages],
                "recommended_next_step": (
                    "Si vous souhaitez structurer, generer ou publier une offre, basculez vers l'Assistant Offre."
                ),
                "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
            }

        source_mode = retrieval_result.source_mode
        reply = ""

        # Primary path: grounded LLM synthesis over the retrieved passages.
        if passages:
            reply = self.response_generator.generate_response(
                mode="advising_grounded",
                message_utilisateur=cleaned_message,
                contexte_offre=advisory_context,
            ).strip()
            if reply:
                source_mode = f"{retrieval_result.source_mode}_llm"

        # Secondary fallback: a generic non-grounded LLM advisory turn.
        if not reply:
            reply = self.response_generator.generate_response(
                mode="advising",
                message_utilisateur=cleaned_message,
                contexte_offre=advisory_context,
            ).strip()
            if reply:
                source_mode = "llm_fallback"

        # Last-resort deterministic fallback: only if the LLM is unavailable.
        # The thematic structured template is the last thing we try, not the
        # first, so the assistant reads as a natural answer by default and
        # avoids the rigid "En bref / Points cles / Vigilance" feel.
        if not reply:
            reply = self._build_grounded_reply(cleaned_message, passages)
            if reply:
                source_mode = "deterministic_template"

        if not reply:
            logger.info("Advisory response generator returned no content; falling back to a static reply.")
            reply = (
                "Je peux vous aider a comprendre les modeles de partenariat, les notions "
                "contractuelles et les prochaines etapes avant de passer a l'execution."
            )
            source_mode = "fallback"

        session_context.pending_scenario = None

        return {
            "session_id": cleaned_session_id,
            "reply": reply,
            "mode": "advising",
            "source_mode": source_mode,
            "retrieval_confidence": round(float(retrieval_result.best_score), 3),
            "sources": [self._serialize_passage(passage) for passage in passages],
            "recommended_next_step": (
                "Si vous souhaitez structurer, generer ou publier une offre, basculez vers l'Assistant Offre."
            ),
            "llm_diagnostics": self.response_generator.get_last_llm_diagnostic(),
        }

    def warm_index(self, *, force_rebuild: bool = False) -> int:
        """Preload the advisory index so the first user turn stays responsive."""
        chunk_count = self.retriever.ensure_index(force_rebuild=force_rebuild)
        logger.info("Advisory index ready with %s chunks.", chunk_count)
        return chunk_count

    def _build_priority_reply(
        self,
        *,
        normalized_question: str,
        passages: list[AdvisoryPassage],
    ) -> AdvisoryPriorityReply | None:
        """Prefer deterministic high-precision answers for fragile legal scenarios."""
        normalized_topic = str(passages[0].topic if passages else "").strip().lower()
        question_type = _detect_advisory_question_type(normalized_question)
        subjects = _detect_advisory_subjects(normalized_question, normalized_topic)
        scenario = _detect_guided_scenario(
            normalized_question=normalized_question,
            question_type=question_type,
            subjects=subjects,
        )

        if scenario:
            scenario_reply = _build_scenario_guided_reply(scenario)
            if scenario_reply:
                return AdvisoryPriorityReply(
                    source_mode="scenario_guided",
                    reply=scenario_reply,
                )

        if question_type == "comparison":
            comparison_reply = _build_comparison_reply(subjects)
            if comparison_reply:
                return AdvisoryPriorityReply(
                    source_mode="comparison_guided",
                    reply=comparison_reply,
                )

        return None

    def _build_grounded_reply(
        self,
        question: str,
        passages: list[AdvisoryPassage],
    ) -> str:
        """Build a concise grounded reply from retrieved corpus passages."""
        if not passages:
            return ""

        normalized_question = " ".join(str(question or "").lower().split())
        top_passage = passages[0]
        thematic_reply = self._build_thematic_reply(
            normalized_question=_normalize_advisory_question(normalized_question),
            dominant_topic=top_passage.topic,
        )
        if thematic_reply:
            return thematic_reply

        lead = self._compact_excerpt(top_passage.excerpt)
        if not lead:
            return ""

        caution = self._build_topic_caution(top_passage.topic, normalized_question)
        return _format_structured_reply(
            summary=lead,
            key_points=_sentence_to_bullets(caution),
        )

    @staticmethod
    def _build_thematic_reply(normalized_question: str, dominant_topic: str) -> str:
        """Return a cleaner advisory synthesis for recurring high-value topics."""
        normalized_topic = str(dominant_topic or "").strip().lower()
        question_type = _detect_advisory_question_type(normalized_question)
        subjects = _detect_advisory_subjects(normalized_question, normalized_topic)

        if question_type == "comparison":
            comparison_reply = _build_comparison_reply(subjects)
            if comparison_reply:
                return comparison_reply

        if question_type == "when_to_use":
            when_to_use_reply = _build_when_to_use_reply(subjects)
            if when_to_use_reply:
                return when_to_use_reply

        if question_type == "legal_framework":
            legal_framework_reply = _build_legal_framework_reply(subjects, normalized_topic)
            if legal_framework_reply:
                return legal_framework_reply

        if question_type == "recommendation":
            recommendation_reply = _build_recommendation_reply(subjects)
            if recommendation_reply:
                return recommendation_reply

        if question_type == "what_to_include" and ("nda" in subjects or "confidentialite" in subjects):
            return _format_structured_reply(
                summary="Dans un NDA, il faut cadrer clairement ce qui est protege, comment ces informations peuvent etre utilisees et ce qu'il se passe en fin de relation.",
                key_points=[
                    "Definition des informations confidentielles",
                    "Usage autorise et personnes habilitees a y acceder",
                    "Duree de protection et exceptions applicables",
                    "Restitution ou destruction des documents",
                    "Sanctions en cas de violation",
                ],
                caution="Le NDA doit rester proportionne au contexte de la negotiation et coherent avec les informations reellement echangees.",
            )

        if "nda" in subjects or "non_divulgation" in subjects:
            return _format_structured_reply(
                summary="Un NDA sert a encadrer l'echange d'informations sensibles entre les parties avant ou pendant une cooperation.",
                key_points=[
                    "Informations protegees et perimetre de confidentialite",
                    "Usage autorise des informations",
                    "Destinataires habilites et niveau d'acces",
                    "Duree, exceptions et obligations de restitution",
                    "Sanctions en cas de divulgation ou d'usage non autorise",
                ],
            )

        if question_type in {"definition", "purpose"} and "confidentialite" in subjects:
            return _format_structured_reply(
                summary="Une clause de confidentialite sert a limiter l'usage et la divulgation des informations sensibles echangees entre les parties.",
                key_points=[
                    "Proteger les informations strategiques, techniques ou commerciales",
                    "Restreindre l'acces aux seules personnes autorisees",
                    "Encadrer l'usage des informations pendant la relation et apres sa fin",
                ],
                caution="La clause doit decrire precisement les informations protegees et la duree de l'obligation.",
            )

        if question_type == "protect" and ("secret_affaires" in subjects or normalized_topic == "secret_affaires"):
            return _format_structured_reply(
                summary="Pour proteger le secret des affaires pendant des negociations, il faut combiner des mesures contractuelles et des precautions pratiques.",
                key_points=[
                    "Identifier les informations sensibles avant tout echange",
                    "Signer un NDA en amont",
                    "Limiter l'acces aux seules personnes habilitees",
                    "Marquer les documents confidentiels et tracer les transmissions",
                    "Prevoir la restitution ou destruction des supports en fin de discussion",
                ],
                caution="Il faut eviter de partager plus d'informations que necessaire tant que le cadre contractuel n'est pas stabilise.",
            )

        if normalized_topic in {"confidentialite", "nda"} or "confidentialite" in subjects:
            return _format_structured_reply(
                summary="Une confidentialite contractuelle solide doit definir les informations protegees et encadrer leur usage.",
                key_points=[
                    "Destinataires autorises",
                    "Duree de protection",
                    "Exceptions applicables",
                    "Restitution ou destruction en fin de relation",
                ],
            )

        if normalized_topic == "secret_affaires":
            return _format_structured_reply(
                summary="Le secret des affaires se protege par une combinaison de clauses de confidentialite et de mesures de controle interne.",
                key_points=[
                    "Limiter l'acces aux informations sensibles",
                    "Tracer les echanges et les supports transmis",
                    "Prevoir des sanctions civiles ou penales en cas de divulgation",
                ],
            )

        return ""

    @staticmethod
    def _serialize_passage(passage: AdvisoryPassage) -> dict[str, str]:
        """Convert one advisory passage into the public response shape."""
        return {
            "title": passage.title,
            "excerpt": passage.excerpt,
            "source": passage.source,
            "topic": passage.topic,
        }

    @staticmethod
    def _compact_excerpt(excerpt: str) -> str:
        """Return a short advisory answer from one longer retrieved excerpt."""
        normalized_excerpt = " ".join(str(excerpt or "").split())
        if not normalized_excerpt:
            return ""

        sentences = re.split(r"(?<=[\.\!\?;:])\s+", normalized_excerpt)
        compact_sentences = [
            sentence.strip()
            for sentence in sentences
            if _is_usable_advisory_sentence(sentence)
        ]
        if not compact_sentences:
            return normalized_excerpt[:260].strip()

        selected = " ".join(compact_sentences[:2]).strip()
        if len(selected) <= 340:
            return selected
        return selected[:337].rstrip() + "..."

    @staticmethod
    def _build_topic_caution(topic: str, normalized_question: str) -> str:
        """Return one practical caution tailored to the dominant advisory topic."""
        normalized_topic = str(topic or "").strip().lower()

        if normalized_topic in {"franchise_distribution", "commerce", "contrats"}:
            return (
                "En pratique, il faut surtout cadrer l'objet, le territoire, l'exclusivite eventuelle, "
                "la duree, la responsabilite, le paiement et la resiliation."
            )

        if normalized_topic == "sous_traitance":
            return (
                "En pratique, il faut surtout cadrer le cahier des charges, les delais, le controle qualite, "
                "la responsabilite, la confidentialite et les penalites."
            )

        if normalized_topic == "donnees_personnelles":
            return (
                "En pratique, il faut verifier la base legale du traitement, l'information des personnes, "
                "les mesures de securite et les transferts eventuels de donnees."
            )

        if normalized_topic in {"societes", "creation_entreprise"}:
            return (
                "En pratique, il faut surtout verifier la forme juridique, la gouvernance, la responsabilite "
                "des associes ou actionnaires et les formalites d'immatriculation."
            )

        if "nda" in normalized_question or "confidentialite" in normalized_question:
            return (
                "En pratique, il faut cadrer la definition des informations protegees, l'usage autorise, "
                "la duree, la restitution et les sanctions en cas de violation."
            )

        return ""


def _is_usable_advisory_sentence(sentence: str) -> bool:
    """Filter out noisy headers and low-signal extracted PDF fragments."""
    cleaned_sentence = " ".join(str(sentence or "").split()).strip()
    if len(cleaned_sentence) < 20:
        return False

    lowered = cleaned_sentence.lower()
    blocked_fragments = (
        "annee universitaire",
        "table des matieres",
        "sommaire",
        "module :",
        "réalisé par",
        "realise par",
        "sous la direction de",
    )
    if any(fragment in lowered for fragment in blocked_fragments):
        return False

    arabic_chars = sum(1 for char in cleaned_sentence if "\u0600" <= char <= "\u06ff")
    if arabic_chars >= 8:
        return False

    letter_chars = sum(1 for char in cleaned_sentence if char.isalpha())
    if letter_chars == 0:
        return False

    latin_chars = sum(1 for char in cleaned_sentence if ("a" <= char.lower() <= "z") or char in "àâçéèêëîïôùûüÿœæ")
    return latin_chars / letter_chars >= 0.6


def _normalize_advisory_question(question: str) -> str:
    """Normalize one user question for light thematic pattern matching."""
    collapsed = " ".join(str(question or "").lower().split())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", collapsed).split())


def _sentence_to_bullets(text: str) -> list[str]:
    """Split one practical note into short bullet-size fragments when possible."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return []
    parts = re.split(r",\s+|\s+et\s+", cleaned)
    bullets: list[str] = []
    for part in parts:
        item = part.strip(" .;:")
        if len(item) >= 12:
            bullets.append(item[:1].upper() + item[1:])
    return bullets[:5]


def _format_structured_reply(
    *,
    summary: str,
    key_points: list[str] | None = None,
    caution: str | None = None,
    middle_title: str = "Points cles",
) -> str:
    """Render one short markdown advisory answer with stable sections."""
    sections: list[str] = []
    cleaned_summary = " ".join(str(summary or "").split()).strip()
    if cleaned_summary:
        sections.append(f"**En bref**\n{cleaned_summary}")

    cleaned_points = [
        " ".join(str(point or "").split()).strip()
        for point in (key_points or [])
        if " ".join(str(point or "").split()).strip()
    ]
    if cleaned_points:
        bullet_block = "\n".join(f"- {point}" for point in cleaned_points)
        sections.append(f"**{middle_title}**\n{bullet_block}")

    cleaned_caution = " ".join(str(caution or "").split()).strip()
    if cleaned_caution:
        sections.append(f"**Vigilance**\n{cleaned_caution}")

    return "\n\n".join(sections).strip()


@dataclass(frozen=True)
class AdvisoryClarification:
    """Describe one clarification step chosen for an underspecified advisory turn."""

    scenario: str
    reply: str


@dataclass(frozen=True)
class AdvisoryPriorityReply:
    """Describe one deterministic high-precision advisory answer."""

    source_mode: str
    reply: str


def _detect_advisory_question_type(normalized_question: str) -> str:
    """Classify the user question into one reusable advisory pattern."""
    if "difference entre" in normalized_question or "quelle difference" in normalized_question or "quelle est la difference" in normalized_question:
        return "comparison"
    if "quand utiliser" in normalized_question or "dans quel cas" in normalized_question or "a quel moment" in normalized_question:
        return "when_to_use"
    if "quel est le cadre juridique" in normalized_question or "regime juridique" in normalized_question:
        return "legal_framework"
    if "que faut il prevoir" in normalized_question or "que faut il verifier" in normalized_question or "quels points verifier" in normalized_question:
        return "what_to_include"
    if "comment proteger" in normalized_question or "comment securiser" in normalized_question:
        return "protect"
    if "quels sont les risques" in normalized_question or "risques de" in normalized_question:
        return "risk_analysis"
    if "quel modele recommandez vous" in normalized_question or "quel type de partenariat recommandez vous" in normalized_question or "le plus adapte" in normalized_question:
        return "recommendation"
    if "a quoi sert" in normalized_question:
        return "purpose"
    if "qu est ce qu" in normalized_question or "que signifie" in normalized_question:
        return "definition"
    return "generic"


def _detect_advisory_subjects(normalized_question: str, normalized_topic: str) -> frozenset[str]:
    """Infer the main legal/business subjects mentioned by the question."""
    subjects: set[str] = set()
    lowered = normalized_question
    compact = f" {lowered} "

    def contains(*fragments: str) -> bool:
        return any(fragment in lowered or fragment in compact for fragment in fragments)

    if contains(" nda ", " nda", "nda ", "non divulgation", "non divulgation", "accord de non divulgation"):
        subjects.add("nda")
        subjects.add("non_divulgation")
    if contains("clause de confidentialite", "confidentialite", "confidentielles", "confidentiel"):
        subjects.add("confidentialite")
    if contains("secret des affaires", "secret d affaires", "savoir faire"):
        subjects.add("secret_affaires")
    if contains("distributeur", "distribution", "concession", "distribution exclusive", "distribution selective"):
        subjects.add("distribution")
    if contains("agent commercial", "agence commerciale"):
        subjects.add("agent_commercial")
    if contains("sous traitant", "sous traitance", "sous traitant"):
        subjects.add("sous_traitance")
    if contains("donneur d ordre", "donneur ordre"):
        subjects.add("sous_traitance")
    if contains("franchise", "franchiseur", "franchisee"):
        subjects.add("franchise")
    if contains("lettre d intention", "lettre intention") or (
        " loi " in compact
        and any(
            clue in compact
            for clue in (
                " nda ",
                " contrat ",
                " signer ",
                " partenariat ",
                " partenaire ",
                " intention ",
                " precontractuel ",
                " precontractuelle ",
            )
        )
    ):
        subjects.add("loi_document")
    if contains("pourparlers", "rupture des pourparlers", "negociations precontractuelles"):
        subjects.add("pourparlers")
    if contains("accord de principe", "protocole d accord", "protocole accord"):
        subjects.add("accord_principe")
    if contains("offre ferme", "offre contractuelle") or (" offre " in compact and "appel d offres" not in lowered):
        subjects.add("offre_contractuelle")
    if contains("exclusivite territoriale", "clause d exclusivite", "exclusivite"):
        subjects.add("exclusivite_territoriale")
    if contains("donnees personnelles", "loi 09 08", "cndp", "transfert de donnees"):
        subjects.add("donnees_personnelles")
    if contains("exporter", "export", "europe"):
        subjects.add("export_europe")
    if contains("partenariat", "partenaire"):
        subjects.add("partenariat")
    if contains("paiement", "reglement", "prix", "budget", "montant"):
        subjects.add("paiement")
    if contains("duree", "echeance", "renouvellement", "terme"):
        subjects.add("duree_contractuelle")
    if contains("resiliation", "rupture", "sortie", "fin du partenariat", "mettre fin"):
        subjects.add("resiliation")
    if contains("obligation", "obligations", "engagement", "engagements", "responsabilite", "responsabilites", "equilibre"):
        subjects.add("obligations")
    if contains(
        "specs",
        "specification",
        "specifications",
        "schema technique",
        "schemas techniques",
        "plan technique",
        "plans techniques",
        "cahier des charges",
        "prototype",
        "prototypes",
    ):
        subjects.add("specifications_sensibles")
    if contains("fiable", "serieux", "solvable", "confiance", "reputation", "references"):
        subjects.add("fiabilite_partenaire")

    if normalized_topic in {"distribution", "franchise_distribution"}:
        subjects.add("distribution")
    if normalized_topic in {"confidentialite", "nda"}:
        subjects.add("confidentialite")
    if normalized_topic == "secret_affaires":
        subjects.add("secret_affaires")
    if normalized_topic == "donnees_personnelles":
        subjects.add("donnees_personnelles")
    if normalized_topic == "sous_traitance":
        subjects.add("sous_traitance")
    if normalized_topic == "precontractuel":
        subjects.add("pourparlers")
        subjects.add("accord_principe")

    return frozenset(subjects)


def _build_comparison_reply(subjects: frozenset[str]) -> str:
    """Return a structured answer for comparison-style questions."""
    if {"offre_contractuelle", "pourparlers", "accord_principe"} <= subjects:
        return _format_structured_reply(
            summary="L'offre est une proposition suffisamment ferme pour pouvoir etre acceptee, l'invitation a entrer en pourparlers ouvre surtout une negociation, et l'accord de principe constate un rapprochement sur certains points sans valoir automatiquement contrat definitif.",
            key_points=[
                "L'offre suppose en principe un contenu assez precis et une volonte de s'engager si elle est acceptee",
                "Les pourparlers servent a discuter et explorer un accord, sans engagement final automatique",
                "L'accord de principe peut fixer un cadre de discussion ou quelques engagements limites, mais il faut verifier sa redaction clause par clause",
                "La confidentialite, l'exclusivite, le calendrier ou les frais peuvent devenir obligatoires meme avant le contrat final si le texte le prevoit clairement",
            ],
            caution="En pratique, il faut relire la formulation exacte pour distinguer ce qui releve de la simple negotiation et ce qui devient deja engageant.",
            middle_title="Difference principale",
        )

    if {"nda", "confidentialite"} <= subjects:
        return _format_structured_reply(
            summary="Un NDA est un accord autonome de confidentialite, alors qu'une clause de confidentialite est une disposition integree dans un contrat plus large.",
            key_points=[
                "Le NDA encadre specifiquement l'echange d'informations sensibles a lui seul",
                "La clause de confidentialite complete un autre contrat, par exemple un contrat commercial ou de partenariat",
                "Le NDA est utile avant ou pendant les discussions precontractuelles",
                "La clause de confidentialite est utile quand la cooperation est deja encadree par un contrat principal",
            ],
            caution="Dans les deux cas, il faut definir les informations protegees, la duree, les exceptions et les sanctions.",
            middle_title="Difference principale",
        )

    if {"distribution", "agent_commercial", "sous_traitance"} <= subjects or {"distributeur", "agent_commercial", "sous_traitance"} <= subjects:
        return _format_structured_reply(
            summary="Le distributeur commercialise et revend en son nom, l'agent commercial agit pour le compte d'un mandant, et le sous-traitant execute une partie de la production ou du service sans assurer la commercialisation.",
            key_points=[
                "Le distributeur porte surtout une logique de revente et de couverture de marche",
                "L'agent commercial sert surtout a prospecter, negocier ou conclure au nom du mandant",
                "Le sous-traitant sert surtout a executer une prestation ou une partie de l'activite",
                "Le bon choix depend du niveau de controle commercial recherche et du role attendu du partenaire",
            ],
            caution="Il faut distinguer clairement la vente, la representation commerciale et l'execution technique pour eviter les confusions contractuelles.",
            middle_title="Difference principale",
        )

    if {"distribution", "sous_traitance"} <= subjects:
        return _format_structured_reply(
            summary="Un distributeur commercialise votre offre sur un marche, alors qu'un sous-traitant execute une partie de votre production ou de votre service.",
            key_points=[
                "Le distributeur agit sur la mise en marche et la relation commerciale",
                "Le sous-traitant agit sur l'execution technique ou operationnelle",
                "Le distributeur est adapte a l'expansion commerciale",
                "Le sous-traitant est adapte a l'externalisation d'une capacite de production ou d'un service",
            ],
            caution="Il faut eviter de confondre un besoin de commercialisation avec un besoin d'execution.",
            middle_title="Difference principale",
        )

    if {"distribution", "agent_commercial"} <= subjects:
        return _format_structured_reply(
            summary="Le distributeur revend en son nom, alors que l'agent commercial agit au nom ou pour le compte du mandant sans acheter les produits pour les revendre.",
            key_points=[
                "Le distributeur prend une logique de stock, de revente ou de reseau",
                "L'agent commercial prend une logique de prospection, de negociation ou de representation",
                "Le distributeur convient mieux quand on veut une couverture terrain autonome",
                "L'agent convient mieux quand on veut garder plus de controle sur la relation commerciale",
            ],
            caution="Il faut bien cadrer la remuneration, le territoire et les obligations de performance.",
            middle_title="Difference principale",
        )

    return ""


def _build_when_to_use_reply(subjects: frozenset[str]) -> str:
    """Return a structured answer for 'when to use' questions."""
    if "exclusivite_territoriale" in subjects:
        return _format_structured_reply(
            summary="Une exclusivite territoriale est pertinente quand vous confiez a un partenaire le developpement commercial d'une zone precise et que vous attendez un vrai engagement de couverture ou d'investissement.",
            key_points=[
                "Quand un partenaire doit investir dans la prospection, le reseau ou le stock sur un territoire",
                "Quand vous voulez eviter la cannibalisation entre plusieurs partenaires sur la meme zone",
                "Quand des objectifs de performance ou de couverture peuvent etre definis clairement",
            ],
            caution="Il faut encadrer la duree, le territoire, les objectifs minimaux, les causes de retrait et la conformite au droit de la concurrence.",
            middle_title="Cas typiques",
        )

    if "nda" in subjects or "confidentialite" in subjects:
        return _format_structured_reply(
            summary="Un NDA est utile avant de partager des informations techniques, commerciales ou financieres sensibles avec un partenaire potentiel.",
            key_points=[
                "Avant des discussions precontractuelles ou une LOI",
                "Avant de transmettre des projections financieres ou un savoir-faire sensible",
                "Avant d'ouvrir l'acces a des documents internes non publics",
            ],
            caution="Le NDA n'a de valeur pratique que si les informations protegees et les obligations des parties sont definies clairement.",
            middle_title="Cas typiques",
        )

    return ""


def _build_legal_framework_reply(subjects: frozenset[str], normalized_topic: str) -> str:
    """Return a structured answer for legal framework questions."""
    if "distribution" in subjects or normalized_topic in {"distribution", "franchise_distribution", "concurrence"}:
        return _format_structured_reply(
            summary="Au Maroc, le contrat de distribution n'obeit pas a un regime unique autonome. En pratique, il est encadre par le droit commun des contrats, le droit commercial et, selon le montage retenu, par les regles de concurrence et les clauses specifiques du contrat.",
            key_points=[
                "Le Code des obligations et contrats encadre la formation, l'execution et la rupture du contrat",
                "Le Code de commerce encadre l'activite commerciale et certains intermediaires",
                "La loi 104-12 doit etre prise en compte pour l'exclusivite, les reseaux et certaines restrictions verticales",
                "Le contenu exact depend du type de distribution retenu : agence, concession, exclusive, selective ou franchise",
            ],
            caution="Il faut verifier en priorite le territoire, l'exclusivite, les obligations de performance, la duree, la resiliation et les clauses de concurrence.",
            middle_title="Base juridique",
        )

    if "donnees_personnelles" in subjects:
        return _format_structured_reply(
            summary="Le partage de donnees personnelles dans un partenariat B2B au Maroc doit etre apprecie au regard de la loi 09-08 et des obligations de securite, d'information et de transfert eventuel.",
            key_points=[
                "Verifier la base legale du traitement et la finalite poursuivie",
                "Encadrer contractuellement l'acces aux donnees",
                "Verifier les mesures de securite et les transferts eventuels a l'etranger",
            ],
            caution="Le fait d'etre en relation B2B ne dispense pas de proteger les donnees des personnes physiques concernees.",
            middle_title="Base juridique",
        )

    return ""


def _build_recommendation_reply(subjects: frozenset[str]) -> str:
    """Return a structured answer for recommendation/orientation questions."""
    if {"export_europe", "partenariat"} <= subjects or {"export_europe", "distribution"} <= subjects:
        return _format_structured_reply(
            summary="Si votre objectif principal est d'entrer rapidement sur un marche europeen sans vous implanter directement, un partenariat de distribution est souvent le point de depart le plus pragmatique.",
            key_points=[
                "La distribution convient si vous cherchez de la couverture commerciale et un acces rapide au marche",
                "L'agence commerciale convient si vous voulez garder plus de controle sur la relation commerciale",
                "Une exclusivite ne se justifie que si le partenaire prend de vrais engagements de performance ou d'investissement",
            ],
            caution="Le bon choix depend du niveau de controle souhaite, du territoire cible, du budget et des obligations que vous etes pret a imposer au partenaire.",
            middle_title="Recommandation",
        )

    return ""


def _detect_guided_scenario(
    *,
    normalized_question: str,
    question_type: str,
    subjects: frozenset[str],
) -> str | None:
    """Detect high-value scenarios that deserve a reliable canned guidance path."""
    compact = f" {normalized_question} "

    if ("nda" in subjects or "confidentialite" in subjects) and any(
        marker in compact
        for marker in (
            " refus ",
            " refuse ",
            " refuser ",
            " refuse de signer ",
            " ne veut pas signer ",
            " sans nda ",
        )
    ):
        return "nda_refusal"

    if (
        "nda" in subjects
        and (
            "loi_document" in subjects
            or "accord_principe" in subjects
            or "pourparlers" in subjects
            or " contrat " in compact
        )
    ) or ("nda" in subjects and " avant " in compact and "loi_document" in subjects):
        return "nda_loi_contrat_sequence"

    if question_type == "protect" and {"specifications_sensibles", "sous_traitance"} <= subjects:
        return "sensitive_specs_subcontractor"

    return None


def _build_scenario_guided_reply(scenario: str) -> str:
    """Return one deterministic reply for a fragile scenario-focused question."""
    if scenario == "nda_refusal":
        return _format_structured_reply(
            summary="Si l'autre partie refuse de signer un NDA, il vaut mieux ralentir l'echange d'informations sensibles plutot que partager a decouvert.",
            key_points=[
                "Comprendre d'abord si le refus porte sur le principe du NDA ou seulement sur certaines clauses",
                "Limiter au debut les informations transmises a un niveau non sensible ou anonymise",
                "Proposer au besoin une version plus ciblee : NDA unilateral, clause de confidentialite ou perimetre plus precis",
                "Sequencer la divulgation : teaser commercial d'abord, specifications detaillees ensuite seulement si le cadre est accepte",
            ],
            caution="Si un partenaire refuse tout cadre de confidentialite alors que vous devez partager des informations techniques, financieres ou strategiques, le risque devient eleve.",
            middle_title="Que faire",
        )

    if scenario == "nda_loi_contrat_sequence":
        return _format_structured_reply(
            summary="En pratique, la sequence la plus classique est NDA puis LOI puis contrat definitif, car chaque document couvre un niveau d'engagement different.",
            key_points=[
                "Le NDA sert a proteger les informations sensibles avant ou pendant les discussions",
                "La LOI sert a cadrer l'intention, le perimetre, le calendrier et parfois quelques clauses deja obligatoires",
                "Le contrat definitif sert a fixer les obligations executoires, la gouvernance, le prix, la responsabilite et la sortie",
                "Si des informations sensibles circulent avant la LOI, il est prudent d'avoir le NDA en place en amont",
            ],
            caution="Une LOI peut deja contenir des clauses contraignantes, notamment sur la confidentialite, l'exclusivite, les frais ou le calendrier. Il faut donc verifier sa portee reelle.",
            middle_title="Sequence conseillee",
        )

    if scenario == "sensitive_specs_subcontractor":
        return _format_structured_reply(
            summary="Si vous envoyez des specifications sensibles a un sous-traitant, le NDA ne doit etre qu'une premiere couche de protection.",
            key_points=[
                "Signer un NDA ou integrer une clause de confidentialite avant tout envoi detaille",
                "Limiter contractuellement l'usage des specifications au seul projet confie et interdire leur reutilisation hors mission",
                "Encadrer l'acces pratique aux fichiers, versions, prototypes et supports transmis",
                "Prevoir la restitution ou destruction des documents et clarifier la propriete intellectuelle sur les livrables",
                "Associer la confidentialite aux obligations de qualite, delai, securite et controle du sous-traitant",
            ],
            caution="Plus le sous-traitant intervient dans la conception ou accede a votre savoir-faire, plus il faut cadrer aussi la propriete intellectuelle et la tracabilite des echanges.",
            middle_title="Protections a prevoir",
        )

    return ""


def _build_contextual_follow_up_reply(
    normalized_question: str,
    session_context: AdvisorySessionContext,
) -> str:
    """Use the previous clarification scenario to handle short follow-up messages naturally."""
    pending_scenario = str(session_context.pending_scenario or "").strip().lower()
    if not pending_scenario:
        return ""

    subjects = _detect_advisory_subjects(normalized_question, "")
    focus = _infer_concern_focus(subjects, normalized_question)

    if pending_scenario == "planned_partnership_concern":
        if focus == "confidentialite":
            return _format_structured_reply(
                summary="Si votre preoccupation porte surtout sur la confidentialite, le premier reflexe est de cadrer l'echange d'informations avant d'entrer dans le detail du partenariat.",
                key_points=[
                    "Identifier les informations sensibles avant tout partage",
                    "Signer un NDA ou prevoir une clause de confidentialite adaptee",
                    "Limiter les acces et tracer les documents transmis",
                    "Prevoir la restitution ou destruction des supports en fin d'echange",
                ],
                caution="Avant d'echanger des documents techniques, commerciaux ou financiers, il vaut mieux fixer ce cadre en amont.",
            )
        if focus == "obligations":
            return _format_structured_reply(
                summary="Si votre doute porte sur l'equilibre des obligations, il faut verifier tres tot ce que chaque partie doit reellement faire, fournir et garantir.",
                key_points=[
                    "Definir clairement les livrables ou engagements de chaque partie",
                    "Verifier les conditions de paiement, de delai et de performance",
                    "Encadrer les responsabilites et les cas de manquement",
                    "Prevoir un mecanisme de revision si le partenariat evolue",
                ],
                caution="Un partenariat desequilibre cree souvent des tensions des la phase d'execution.",
            )
        if focus == "fiabilite_partenaire":
            return _format_structured_reply(
                summary="Si votre inquietude porte sur la fiabilite du partenaire, il faut faire une verification prealable avant de vous engager plus loin.",
                key_points=[
                    "Verifier l'existence legale, la reputation et les references du partenaire",
                    "Examiner sa capacite financiere ou operationnelle",
                    "Valider qui signe et avec quel pouvoir",
                    "Commencer par un cadre progressif avant des engagements trop lourds",
                ],
                caution="La due diligence minimale doit intervenir avant des obligations longues, exclusives ou couteuses.",
            )
        if focus == "sortie":
            return _format_structured_reply(
                summary="Si votre preoccupation porte sur la sortie du partenariat, il faut organiser la rupture avant meme le debut de la relation.",
                key_points=[
                    "Prevoir les cas de resiliation et les delais de preavis",
                    "Encadrer le sort des donnees, documents et informations confidentielles",
                    "Verifier les effets d'une exclusivite ou d'une non-concurrence apres la fin",
                    "Prevoir comment se terminent les obligations en cours",
                ],
                caution="Une sortie mal preparee est une source classique de conflit commercial.",
            )
        if focus == "exclusivite":
            return _format_structured_reply(
                summary="Si votre point sensible est l'exclusivite, il faut verifier si elle est vraiment justifiee par des engagements concrets du partenaire.",
                key_points=[
                    "Definir un territoire ou un perimetre tres clair",
                    "Associer l'exclusivite a des objectifs mesurables",
                    "Prevoir les conditions de retrait en cas de performance insuffisante",
                ],
                caution="Une exclusivite trop large ou mal conditionnee peut vous bloquer commercialement.",
            )
        if normalized_question.split() and len(normalized_question.split()) <= 6:
            return (
                "D'accord. Pour vous orienter utilement, dites-moi si le point sensible "
                "concerne surtout la confidentialite, les obligations, la fiabilite du "
                "partenaire, l'exclusivite ou la sortie du partenariat."
            )

    if pending_scenario == "commercial_model_choice":
        if "distribution" in subjects or "agent_commercial" in subjects or "franchise" in subjects or "sous_traitance" in subjects:
            return _build_comparison_reply(subjects) or _format_structured_reply(
                summary="Le bon montage depend surtout du role exact que vous voulez confier au partenaire.",
                key_points=[
                    "Distribution pour couvrir un marche",
                    "Agence commerciale pour representer ou negocier",
                    "Sous-traitance pour executer une partie de l'activite",
                    "Franchise pour reproduire un concept et une marque",
                ],
            )

    return ""


def _infer_advisory_scenario(normalized_question: str) -> str | None:
    """Infer one broad advisory scenario from a vague user message."""
    compact = f" {normalized_question} "

    if any(fragment in compact for fragment in (" partenariat prevu ", " partenariat en vue ", " avant signer ", " en negociation ", " futur partenariat ")):
        return "planned_partnership_concern"
    if any(fragment in compact for fragment in (" distribution ", " franchise ", " agence commerciale ", " sous traitance ", " distributeur ")):
        return "commercial_model_choice"
    if any(fragment in compact for fragment in (" paiement ", " duree ", " resiliation ", " obligations ", " responsabilite ", " exclusivite ")):
        return "contract_terms"
    return None


def _infer_concern_focus(subjects: frozenset[str], normalized_question: str) -> str | None:
    """Infer the main focus behind a broad partnership concern."""
    if "nda" in subjects or "confidentialite" in subjects or "secret_affaires" in subjects:
        return "confidentialite"
    if "exclusivite_territoriale" in subjects:
        return "exclusivite"
    if "fiabilite_partenaire" in subjects:
        return "fiabilite_partenaire"
    if "resiliation" in subjects:
        return "sortie"
    if "paiement" in subjects or "duree_contractuelle" in subjects or "obligations" in subjects:
        return "obligations"

    compact = f" {normalized_question} "
    if any(fragment in compact for fragment in (" paiement ", " prix ", " budget ", " obligation ", " obligations ", " responsabilite ", " responsabilites ", " duree ")):
        return "obligations"
    if any(fragment in compact for fragment in (" sortie ", " resiliation ", " rupture ", " fin du partenariat ")):
        return "sortie"
    if any(fragment in compact for fragment in (" fiable ", " serieux ", " confiance ", " reputation ", " solvable ")):
        return "fiabilite_partenaire"
    if any(fragment in compact for fragment in (" confidentiel ", " confidentialite ", " nda ", " secret ")):
        return "confidentialite"

    return None


def _is_smalltalk_or_greeting(normalized_question: str) -> bool:
    """Detect small talk messages that should bypass legal/business retrieval.

    The detector tolerates common typos and missing reflexive pronouns (for
    example "comment ca passe" instead of "comment ca se passe") because real
    users routinely drop them in chat.
    """
    if not normalized_question:
        return False

    compact = f" {normalized_question} "
    greeting_markers = (
        " bonjour ",
        " salut ",
        " hello ",
        " hi ",
        " hy ",
        " hey ",
        " bonsoir ",
        " wech ",
        " salam ",
        " slm ",
        " coucou ",
        " yo ",
        " ca va ",
        " ca vas ",
        " cv ",
        " comment ca va ",
        " comment vas tu ",
        " comment allez vous ",
        " comment ca se passe ",
        " comment ca passe ",
        " comment ça se passe ",
        " how are you ",
        " how is it going ",
        " how s it going ",
        " whats up ",
        " what s up ",
        " sup ",
        " good morning ",
        " good evening ",
        " good afternoon ",
        " aujourd hui ",
    )
    if any(marker in compact for marker in greeting_markers):
        return True

    tokens = normalized_question.split()
    if len(tokens) <= 4 and any(
        token
        in {
            "bonjour",
            "salut",
            "hello",
            "hi",
            "hy",
            "hey",
            "bonsoir",
            "wech",
            "salam",
            "slm",
            "coucou",
            "yo",
            "sup",
        }
        for token in tokens
    ):
        return True

    if len(tokens) <= 6 and "comment" in tokens and (
        "ca" in tokens or "vas" in tokens or "va" in tokens or "allez" in tokens
    ):
        return True

    return False


def _build_smalltalk_reply(normalized_question: str) -> str:
    """Return a natural read-only greeting for conversational openings."""
    compact = f" {normalized_question} "

    if " comment ca va " in compact or " ca va " in compact or " comment ca se passe " in compact:
        opening = "Bonjour, ca va bien merci. Je vous ecoute."
    elif any(marker in compact for marker in (" bonsoir ", " salut ", " hello ", " hi ", " hy ")):
        opening = "Bonjour, je vous ecoute."
    else:
        opening = "Bonjour, je vous ecoute."

    return (
        f"{opening} Je peux vous aider sur les questions juridiques, contractuelles "
        "et business liees aux partenariats B2B au Maroc.\n\n"
        "Vous pouvez par exemple me demander quand utiliser un NDA, comment cadrer "
        "une exclusivite territoriale, ou quel type de partenariat convient le mieux "
        "a une situation donnee.\n\n"
        "Si vous voulez ensuite structurer, generer ou publier une offre, il faudra "
        "passer par l'Assistant Offre."
    )


def detect_assistant_meta_intent(message: str) -> str | None:
    """Detect a meta question about the assistant from a raw user message.

    This is the public entry point shared by the Operational dialogue pipeline
    so both channels (Assistant Conseil and Assistant Offre) can route meta
    questions to a natural reply instead of falling into corpus retrieval or
    slot-fill loops.
    """
    return _detect_assistant_meta_intent(_normalize_advisory_question(message))


def _detect_assistant_meta_intent(normalized_question: str) -> str | None:
    """Detect user questions about the assistant itself so retrieval can be bypassed."""
    if not normalized_question:
        return None

    compact = f" {normalized_question} "

    role_markers = (
        " quel est ton role ",
        " quel est votre role ",
        " c est quoi ton role ",
        " c est quoi votre role ",
        " tu sers a quoi ",
        " vous servez a quoi ",
        " qui es tu ",
        " qui etes vous ",
    )
    capability_markers = (
        " quels types de question ",
        " quel type de question ",
        " quelles questions ",
        " sur quoi tu peux m aider ",
        " sur quoi vous pouvez m aider ",
        " que peux tu faire ",
        " que pouvez vous faire ",
        " comment tu peux m aider ",
        " comment vous pouvez m aider ",
        " tu peux repondre a quoi ",
        " vous pouvez repondre a quoi ",
        " tu peux repondre ",
        " vous pouvez repondre ",
        " how can you help me ",
        " how can u help me ",
        " what can you do ",
        " what can u do ",
        " what do you do ",
        " what are your utilities ",
        " what are your capabilities ",
        " what are your functions ",
        " what questions can you answer ",
        " what can you help me with ",
        " what are u re utilities ",
        " what are u re capabilities ",
    )
    limitation_markers = (
        " quelles sont tes limites ",
        " quelles sont vos limites ",
        " tu peux publier ",
        " vous pouvez publier ",
        " tu peux generer ",
        " vous pouvez generer ",
        " tu peux lancer le matching ",
        " vous pouvez lancer le matching ",
    )

    if any(marker in compact for marker in role_markers):
        return "role"

    if any(marker in compact for marker in capability_markers):
        return "capabilities"

    if any(marker in compact for marker in limitation_markers):
        return "limitations"

    return None


def _build_clarification_reply(normalized_question: str) -> AdvisoryClarification | None:
    """Ask a natural follow-up when the user has not stated the real subject yet."""
    if not normalized_question:
        return None

    compact = f" {normalized_question} "
    question_type = _detect_advisory_question_type(normalized_question)
    subjects = _detect_advisory_subjects(normalized_question, "")
    tokens = normalized_question.split()

    conversational_markers = (
        " j ai une question ",
        " j ai une question qui me gene ",
        " j ai un doute ",
        " j ai besoin d aide ",
        " je veux un conseil ",
        " je veux poser une question ",
        " peux tu m aider ",
        " aide moi ",
        " quelque chose me gene ",
        " je suis perdu ",
    )
    if any(marker in compact for marker in conversational_markers):
        return AdvisoryClarification(
            scenario="open_help",
            reply=(
                "Bien sur. Dites-moi simplement ce qui vous pose probleme, et si possible "
                "precisez s'il s'agit d'un NDA, d'une LOI, d'un contrat de distribution, "
                "d'une exclusivite ou d'un autre point de partenariat."
            ),
        )

    concern_markers = (
        " concern ",
        " concerns ",
        " inquiet ",
        " inquietude ",
        " inquietudes ",
        " preoccupation ",
        " preoccupations ",
        " probleme ",
        " problemes ",
        " gene ",
        " genes ",
        " crainte ",
        " craintes ",
        " hesitation ",
        " hesitations ",
    )
    if any(marker in compact for marker in concern_markers) and (not subjects or subjects <= {"partenariat"}):
        return AdvisoryClarification(
            scenario="planned_partnership_concern",
            reply=(
                "Je comprends. Avant de vous orienter, est-ce que votre inquietude porte surtout "
                "sur la confidentialite des echanges, l'equilibre des obligations, la fiabilite "
                "du partenaire, ou les conditions de sortie du partenariat ?"
            ),
        )

    if subjects:
        return None

    inferred_scenario = _infer_advisory_scenario(normalized_question)
    if inferred_scenario == "commercial_model_choice":
        return AdvisoryClarification(
            scenario=inferred_scenario,
            reply=(
                "Je peux vous orienter. Est-ce que votre doute porte surtout sur le choix "
                "entre distribution, agence commerciale, franchise ou sous-traitance ?"
            ),
        )
    if inferred_scenario == "contract_terms":
        return AdvisoryClarification(
            scenario=inferred_scenario,
            reply=(
                "Je peux vous aider, mais precisez d'abord si votre point de vigilance "
                "concerne plutot la duree, le paiement, l'exclusivite, les obligations "
                "des parties ou la resiliation."
            ),
        )

    if question_type == "comparison":
        return AdvisoryClarification(
            scenario="comparison",
            reply="Je peux vous aider, mais il faut me preciser les deux notions ou contrats que vous souhaitez comparer.",
        )
    if question_type == "when_to_use":
        return AdvisoryClarification(
            scenario="when_to_use",
            reply="Je peux vous orienter, mais precisez d'abord la clause, le document ou le type de partenariat dont vous parlez.",
        )
    if question_type == "legal_framework":
        return AdvisoryClarification(
            scenario="legal_framework",
            reply="Je peux vous indiquer le cadre juridique, mais il faut me preciser de quel contrat, document ou montage de partenariat il s'agit.",
        )
    if question_type == "what_to_include":
        return AdvisoryClarification(
            scenario="what_to_include",
            reply="Je peux vous dire quoi prevoir, mais il faut me preciser dans quel document ou pour quelle clause.",
        )
    if question_type == "protect":
        return AdvisoryClarification(
            scenario="protect",
            reply="Je peux vous aider a proteger ce point, mais precisez d'abord ce que vous cherchez a proteger ou dans quel contexte.",
        )
    if question_type == "recommendation":
        return AdvisoryClarification(
            scenario="recommendation",
            reply="Je peux recommander un montage, mais il faut me preciser votre objectif, le type de partenaire vise ou le contexte commercial.",
        )
    if question_type in {"definition", "purpose", "risk_analysis"}:
        return AdvisoryClarification(
            scenario=question_type,
            reply="Je peux vous repondre, mais il faut me preciser la notion, la clause ou le partenariat concerne.",
        )
    if len(tokens) <= 6:
        return AdvisoryClarification(
            scenario="short_vague_message",
            reply=(
                "Je vous ecoute. Precisez simplement le sujet de votre question, par exemple "
                "NDA, LOI, distribution, exclusivite, confidentialite ou partenariat."
            ),
        )

    return None
