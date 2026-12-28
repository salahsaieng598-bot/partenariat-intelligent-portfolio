"""Deterministic screening plus shadow anomaly scoring for submissions.

This module runs a fully local, CPU-only first-pass screening on each partner
application (candidature) submitted to a published offer. It produces:

- a `completeness_status` ("complete" / "partial" / "incomplete") with the list
  of missing required items
- a rule-based `risk_level` ("low" / "medium" / "high") and `risk_score`
  in [0, 1] derived from explicit, auditable flags

The deterministic risk score remains the only operational screening value.
An optional Isolation Forest runs separately in strict shadow mode and cannot
change a candidature status, risk level, acceptance or rejection.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

# Minimum motivation length (characters) for the field to count as provided.
MIN_MOTIVATION_CHARS = 40

# Risk thresholds applied to the aggregated [0, 1] risk score.
RISK_MEDIUM_THRESHOLD = 0.34
RISK_HIGH_THRESHOLD = 0.67

# Markers that frequently appear in low-quality or fraudulent free text.
_SUSPICIOUS_MARKERS: tuple[str, ...] = (
    "100% garanti",
    "100 garanti",
    "argent rapide",
    "transfert western union",
    "western union",
    "bitcoin",
    "crypto wallet",
    "prince",
    "loterie",
    "gagnant",
    "click here",
    "cliquez ici",
)

_URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)


@dataclass
class SubmissionScreening:
    """Structured screening outcome for one partner submission."""

    completeness_status: str
    completeness_missing: list[str] = field(default_factory=list)
    risk_level: str = "low"
    risk_score: float = 0.0
    risk_flags: list[str] = field(default_factory=list)
    anomaly_shadow: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the screening result into a JSON-friendly dictionary."""
        return {
            "completeness_status": self.completeness_status,
            "completeness_missing": list(self.completeness_missing),
            "risk_level": self.risk_level,
            "risk_score": round(float(self.risk_score), 3),
            "risk_flags": list(self.risk_flags),
            "anomaly_shadow": dict(self.anomaly_shadow),
        }


def screen_submission(
    *,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_text: str | None,
    proposed_budget_amount: float | None,
    declared_items: list[str] | None = None,
    offer: Mapping[str, Any] | None = None,
    contact_email: str | None = None,
    contact_phone: str | None = None,
    attachments: list[Mapping[str, Any]] | None = None,
    applicant_profile: Mapping[str, Any] | None = None,
) -> SubmissionScreening:
    """Run completeness + risk screening for one partner submission.

    Args:
        applicant_name: Declared identity of the applicant company.
        motivation: Free-text motivation / cover note.
        proposed_budget_text: Free-text budget or proposal value.
        proposed_budget_amount: Parsed numeric budget, when available.
        declared_items: Declared required documents/items (certifications, etc.).
        offer: The target offer record, used to derive contextual requirements.
        contact_email: Structured contact email for the candidate dossier.
        contact_phone: Structured contact phone for the candidate dossier.
        attachments: Declared supporting document descriptors (proof set).
        applicant_profile: Normalized profile of the authenticated candidate.
    Returns:
        A `SubmissionScreening` with completeness and risk fields.
    """
    offer_mapping = dict(offer or {})
    declared = [str(item).strip() for item in (declared_items or []) if str(item).strip()]
    attachment_list = [dict(item) for item in (attachments or []) if item]

    missing = _evaluate_completeness(
        applicant_name=applicant_name,
        motivation=motivation,
        proposed_budget_text=proposed_budget_text,
        proposed_budget_amount=proposed_budget_amount,
        declared_items=declared,
        offer=offer_mapping,
        contact_email=contact_email,
        contact_phone=contact_phone,
        attachments=attachment_list,
    )
    completeness_status = _completeness_status_from_missing(missing)

    risk_score, risk_flags = _evaluate_risk(
        applicant_name=applicant_name,
        motivation=motivation,
        proposed_budget_amount=proposed_budget_amount,
        declared_items=declared,
        offer=offer_mapping,
        missing=missing,
    )
    risk_level = _risk_level_from_score(risk_score)
    anomaly_shadow = _score_submission_anomaly(
        applicant_profile=applicant_profile,
        applicant_name=applicant_name,
        motivation=motivation,
        proposed_budget_amount=proposed_budget_amount,
        declared_certifications=declared,
        offer=offer_mapping,
        contact_email=contact_email,
        contact_phone=contact_phone,
        attachments=attachment_list,
    )

    return SubmissionScreening(
        completeness_status=completeness_status,
        completeness_missing=missing,
        risk_level=risk_level,
        risk_score=risk_score,
        risk_flags=risk_flags,
        anomaly_shadow=anomaly_shadow,
    )


def _evaluate_completeness(
    *,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_text: str | None,
    proposed_budget_amount: float | None,
    declared_items: list[str],
    offer: Mapping[str, Any],
    contact_email: str | None = None,
    contact_phone: str | None = None,
    attachments: list[Mapping[str, Any]] | None = None,
) -> list[str]:
    """Return the list of missing required dossier items."""
    missing: list[str] = []

    if not str(applicant_name or "").strip():
        missing.append("applicant_identity")

    if len(str(motivation or "").strip()) < MIN_MOTIVATION_CHARS:
        missing.append("motivation")

    # A reachable contact channel keeps the dossier actionable for the owner.
    has_contact = bool(
        str(contact_email or "").strip() or str(contact_phone or "").strip()
    )
    if not has_contact:
        missing.append("contact_channel")

    # A budget is required only when the offer itself carries a budget signal.
    offer_expects_budget = bool(
        str(offer.get("budget_text") or "").strip()
        or offer.get("budget_amount") is not None
    )
    if offer_expects_budget:
        has_budget = bool(
            str(proposed_budget_text or "").strip() or proposed_budget_amount is not None
        )
        if not has_budget:
            missing.append("proposed_budget")

    # Required partner certifications declared on the offer must be acknowledged.
    required_certifications = [
        str(item).strip().lower()
        for item in offer.get("required_partner_certifications", [])
        if str(item).strip()
    ]
    if required_certifications:
        declared_lower = {item.lower() for item in declared_items}
        if not any(req in declared_lower for req in required_certifications):
            missing.append("required_certifications")

    # When the offer publishes an RFP, a serious dossier is expected to attach at
    # least one supporting document (presentation, references, proposal, ...).
    if offer.get("has_public_rfp") and not (attachments or []):
        missing.append("supporting_documents")

    return missing


def _completeness_status_from_missing(missing: list[str]) -> str:
    """Map a list of missing items to a completeness status label."""
    if not missing:
        return "complete"
    # Missing the core identity or motivation is a hard incompleteness.
    if "applicant_identity" in missing or "motivation" in missing:
        return "incomplete"
    return "partial"


def _evaluate_risk(
    *,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_amount: float | None,
    declared_items: list[str],
    offer: Mapping[str, Any],
    missing: list[str],
) -> tuple[float, list[str]]:
    """Aggregate rule-based risk flags into a [0, 1] score."""
    flags: list[str] = []
    score = 0.0

    if "applicant_identity" in missing:
        flags.append("missing_identity")
        score += 0.5

    if "motivation" in missing:
        flags.append("weak_or_missing_motivation")
        score += 0.2

    normalized_motivation = " ".join(str(motivation or "").lower().split())
    if normalized_motivation:
        if any(marker in normalized_motivation for marker in _SUSPICIOUS_MARKERS):
            flags.append("suspicious_language")
            score += 0.3
        if _URL_PATTERN.search(normalized_motivation):
            flags.append("contains_url")
            score += 0.1
        if _is_low_information_text(normalized_motivation):
            flags.append("low_information_text")
            score += 0.15

    # Budget coherence: a proposal wildly off the offer budget is suspicious.
    offer_budget = _coerce_float(offer.get("budget_amount"))
    if offer_budget and offer_budget > 0 and proposed_budget_amount and proposed_budget_amount > 0:
        ratio = proposed_budget_amount / offer_budget
        if ratio < 0.1 or ratio > 10.0:
            flags.append("budget_inconsistency")
            score += 0.2

    return min(1.0, score), flags


@lru_cache(maxsize=1)
def _load_submission_anomaly_module() -> Any:
    """Load the sibling shadow scorer despite the hyphenated service path."""

    module_path = Path(__file__).resolve().with_name("submission_anomaly.py")
    module_name = "dialogue_pipeline_submission_anomaly"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load submission anomaly module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _score_submission_anomaly(**kwargs: Any) -> dict[str, Any]:
    """Delegate to the optional scorer; failure remains neutral and auditable."""

    try:
        module = _load_submission_anomaly_module()
        result = module.score_submission_anomaly(**kwargs)
        return dict(result) if isinstance(result, Mapping) else {}
    except Exception as exc:
        # Import/load failures are handled here as a final safety net. The model
        # module itself logs inference failures and returns a structured fallback.
        logger.warning("Submission anomaly module unavailable: %s", exc)
        return {
            "mode": "shadow",
            "status": "unavailable",
            "reason": "module_unavailable",
            "decision_effect": "none",
            "automatic_decision": False,
            "interpretation": (
                "Signal statistique indisponible; le screening deterministe reste actif."
            ),
        }


def _risk_level_from_score(score: float) -> str:
    """Map an aggregated risk score to a discrete risk level."""
    if score >= RISK_HIGH_THRESHOLD:
        return "high"
    if score >= RISK_MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def _is_low_information_text(normalized_text: str) -> bool:
    """Detect filler text such as repeated characters or a single repeated token."""
    if re.search(r"(.)\1{6,}", normalized_text):
        return True
    tokens = normalized_text.split()
    if len(tokens) >= 4 and len(set(tokens)) <= 2:
        return True
    return False


def _coerce_float(value: Any) -> float | None:
    """Coerce one value into a float when possible."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
