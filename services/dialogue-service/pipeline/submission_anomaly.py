"""Shadow-only Isolation Forest inference for partner submissions.

The model scores a complete candidate-profile / offer / submission triplet.
Its calibrated output is an experimental statistical anomaly signal, never a
probability of fraud and never an automatic decision input.
"""

from __future__ import annotations

import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

SHADOW_MODE = "shadow"
DISABLED_MODE = "off"
EXPECTED_SCHEMA = "submission-anomaly-iforest-v2-calibrated-shadow"
TOP_FACTOR_COUNT = 3

FEATURE_NAMES: tuple[str, ...] = (
    "profile_log_employee_count",
    "profile_log_revenue_mad",
    "profile_log_revenue_per_employee",
    "profile_size_employee_deviation",
    "profile_completeness_ratio",
    "profile_certification_count",
    "profile_employee_missing",
    "profile_revenue_missing",
    "application_budget_log_deviation",
    "application_budget_signed_log_ratio",
    "application_motivation_length_scaled",
    "application_motivation_lexical_diversity",
    "application_required_field_missing_ratio",
    "application_required_document_coverage",
    "application_stored_attachment_ratio",
    "coherence_sector_similarity",
    "coherence_zone_compatibility",
    "coherence_required_certification_coverage",
    "coherence_declared_certification_evidence",
    "coherence_partnership_type_compatibility",
)


@dataclass(frozen=True)
class ShadowArtifact:
    """Validated learned components used by the local shadow scorer."""

    payload: Mapping[str, Any]
    path: Path


def score_submission_anomaly(
    *,
    applicant_profile: Mapping[str, Any] | None,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_amount: float | None,
    declared_certifications: Sequence[str] | None,
    offer: Mapping[str, Any] | None,
    contact_email: str | None,
    contact_phone: str | None,
    attachments: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Return a shadow anomaly result with no decision-side effect."""

    mode = _configured_mode()
    if mode != SHADOW_MODE:
        return _base_result(mode=DISABLED_MODE, status="disabled")

    try:
        artifact = _load_artifact(_artifact_path())
        raw_features = _build_feature_vector(
            artifact=artifact.payload,
            applicant_profile=applicant_profile or {},
            applicant_name=applicant_name,
            motivation=motivation,
            proposed_budget_amount=proposed_budget_amount,
            declared_certifications=declared_certifications or [],
            offer=offer or {},
            contact_email=contact_email,
            contact_phone=contact_phone,
            attachments=attachments or [],
        )
        return _score_feature_vector(artifact=artifact, raw_features=raw_features)
    except Exception as exc:  # Shadow mode must never block a candidature.
        logger.warning("Submission anomaly shadow scoring unavailable: %s", exc)
        result = _base_result(mode=SHADOW_MODE, status="unavailable")
        result["reason"] = _safe_failure_reason(exc)
        return result


def _configured_mode() -> str:
    """Return the normalized feature-flag mode."""

    value = str(os.getenv("SUBMISSION_ANOMALY_MODE", DISABLED_MODE)).strip().lower()
    if value in {SHADOW_MODE, "1", "true", "enabled"}:
        return SHADOW_MODE
    return DISABLED_MODE


def _artifact_path() -> Path:
    """Resolve the configured artifact path relative to the repository root."""

    repository_root = Path(__file__).resolve().parents[3]
    configured = str(os.getenv("SUBMISSION_ANOMALY_ARTIFACT_PATH") or "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if not candidate.is_absolute():
            candidate = repository_root / candidate
        return candidate.resolve()
    return (
        repository_root
        / "isolation_forest_outputs"
        / "isolation_forest_submission_v2.pkl"
    ).resolve()


@lru_cache(maxsize=4)
def _load_artifact(path: Path) -> ShadowArtifact:
    """Load and validate one compatible, self-contained model artifact."""

    if not path.is_file():
        raise FileNotFoundError(f"Isolation Forest artifact not found: {path}")

    import joblib

    payload = joblib.load(path)
    if not isinstance(payload, Mapping):
        raise TypeError("Isolation Forest artifact must contain a mapping.")
    if str(payload.get("schema_version") or "") != EXPECTED_SCHEMA:
        raise ValueError("Unsupported Isolation Forest artifact schema.")
    if tuple(payload.get("feature_names") or ()) != FEATURE_NAMES:
        raise ValueError("Isolation Forest feature contract does not match runtime.")
    for key in (
        "model",
        "scaler",
        "platt_score_scaler",
        "platt_calibrator",
        "text_vectorizer",
        "global_probability_threshold",
    ):
        if key not in payload:
            raise ValueError(f"Isolation Forest artifact is missing '{key}'.")
    logger.info("Loaded submission anomaly shadow artifact from %s.", path)
    return ShadowArtifact(payload=payload, path=path)


def _build_feature_vector(
    *,
    artifact: Mapping[str, Any],
    applicant_profile: Mapping[str, Any],
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_amount: float | None,
    declared_certifications: Sequence[str],
    offer: Mapping[str, Any],
    contact_email: str | None,
    contact_phone: str | None,
    attachments: Sequence[Mapping[str, Any]],
) -> list[float]:
    """Project live platform records into the exact 20-feature training contract."""

    profile = _project_profile(applicant_profile)
    offer_view = _project_offer(offer)
    application = _project_application(
        applicant_name=applicant_name,
        motivation=motivation,
        proposed_budget_amount=proposed_budget_amount,
        declared_certifications=declared_certifications,
        contact_email=contact_email,
        contact_phone=contact_phone,
        attachments=attachments,
    )

    raw_employee = _positive_number(profile["taille"].get("effectif"))
    raw_revenue = _positive_number(profile["taille"].get("ca_mad"))
    employee = raw_employee or float(artifact["employee_imputation"])
    revenue = raw_revenue or float(artifact["revenue_imputation"])
    revenue_per_employee = revenue / max(employee, 1.0)
    category = str(profile["taille"].get("categorie") or "UNKNOWN").upper()
    category_stats = dict(artifact.get("category_employee_stats", {})).get(
        category,
        {"median": math.log1p(float(artifact["employee_imputation"])), "mad": 1.0},
    )
    median = float(category_stats.get("median", math.log1p(employee)))
    mad = max(float(category_stats.get("mad", 1.0)), 1e-9)
    size_deviation = abs(math.log1p(employee) - median) / mad

    offer_budget = _positive_number(offer_view.get("budget_amount")) or 1.0
    proposed_budget = _positive_number(application.get("proposed_budget_amount")) or offer_budget
    budget_log_ratio = math.log(proposed_budget / offer_budget)
    motivation_text = str(application.get("motivation") or "").strip()
    motivation_tokens = _normalize_text(motivation_text).split()
    lexical_diversity = (
        len(set(motivation_tokens)) / len(motivation_tokens)
        if motivation_tokens
        else 0.0
    )

    vector = [
        math.log1p(employee),
        math.log1p(revenue),
        math.log1p(revenue_per_employee),
        float(size_deviation),
        _profile_completeness(profile),
        float(len(_as_list(profile.get("certifications")))),
        float(raw_employee is None),
        float(raw_revenue is None),
        abs(float(budget_log_ratio)),
        float(budget_log_ratio),
        min(len(motivation_text) / 500.0, 2.0),
        float(lexical_diversity),
        _required_field_missing_ratio(application, offer_view),
        _document_coverage(application, offer_view),
        _stored_attachment_ratio(application),
        _sector_similarity(profile, offer_view, artifact["text_vectorizer"]),
        _jaccard(profile.get("zones"), offer_view.get("target_zones")),
        _certification_coverage(profile, offer_view),
        _certification_evidence(application, offer_view),
        _partnership_compatibility(profile, offer_view),
    ]
    if len(vector) != len(FEATURE_NAMES):
        raise AssertionError("Unexpected submission anomaly feature count.")
    return vector


def _score_feature_vector(
    *, artifact: ShadowArtifact, raw_features: Sequence[float]
) -> dict[str, Any]:
    """Apply preprocessing, Isolation Forest, Platt calibration and SHAP."""

    import numpy as np

    payload = artifact.payload
    raw = np.asarray([raw_features], dtype=np.float64)
    scaled = payload["scaler"].transform(raw)
    raw_score = float(-payload["model"].decision_function(scaled)[0])
    score_feature = payload["platt_score_scaler"].transform(
        np.asarray([[raw_score]], dtype=np.float64)
    )
    probability = float(payload["platt_calibrator"].predict_proba(score_feature)[0, 1])
    probability = min(1.0, max(0.0, probability))
    threshold = float(payload["global_probability_threshold"])
    flagged = probability >= threshold
    factors = _top_shap_factors(
        model=payload["model"],
        scaled_features=scaled,
        raw_features=raw,
        feature_names=payload["feature_names"],
        feature_labels=payload.get("feature_display_names", {}),
    )

    result = _base_result(mode=SHADOW_MODE, status="scored")
    result.update(
        {
            "model_schema": str(payload["schema_version"]),
            "raw_score": round(raw_score, 6),
            "calibrated_probability": round(probability, 6),
            "calibrated_percentage": round(probability * 100.0, 2),
            "global_threshold": round(threshold, 6),
            "global_threshold_percentage": round(threshold * 100.0, 2),
            "flagged_for_review": bool(flagged),
            "top_factors": factors,
        }
    )
    return result


def _top_shap_factors(
    *,
    model: Any,
    scaled_features: Any,
    raw_features: Any,
    feature_names: Sequence[str],
    feature_labels: Mapping[str, str],
) -> list[dict[str, Any]]:
    """Explain the raw tree signal for every scored dossier."""

    import numpy as np
    import shap

    explainer = shap.TreeExplainer(model)
    values = np.asarray(
        explainer.shap_values(scaled_features, check_additivity=False),
        dtype=np.float64,
    )
    if values.shape != scaled_features.shape:
        raise ValueError("Unexpected SHAP output shape for Isolation Forest.")

    # TreeExplainer's Isolation Forest output is oriented opposite to
    # -decision_function, as measured and recorded during training.
    anomaly_contributions = -values[0]
    indices = np.argsort(-np.abs(anomaly_contributions))[:TOP_FACTOR_COUNT]
    factors: list[dict[str, Any]] = []
    for rank, feature_index in enumerate(indices, start=1):
        feature = str(feature_names[int(feature_index)])
        contribution = float(anomaly_contributions[int(feature_index)])
        factors.append(
            {
                "rank": rank,
                "factor": feature,
                "label": str(feature_labels.get(feature) or feature),
                "observed_value": round(float(raw_features[0, feature_index]), 6),
                "shap_contribution_to_anomaly_signal": round(contribution, 6),
                "effect": (
                    "augmente_le_signal_d_anomalie"
                    if contribution > 0
                    else "reduit_le_signal_d_anomalie"
                ),
            }
        )
    return factors


def _project_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Map a normalized platform enterprise into the training profile schema."""

    certifications = _clean_certifications(profile.get("certifications"))
    zones = _unique_strings(
        [*_as_list(profile.get("zones")), profile.get("region"), profile.get("location")]
    )
    revenue = _positive_number(profile.get("annual_revenue_amount"))
    if revenue is None:
        revenue = _number_from_text(profile.get("annual_revenue_text"))
    return {
        "profil_id": str(profile.get("enterprise_id") or profile.get("profile_uuid") or ""),
        "secteur": str(profile.get("sector") or "").strip(),
        "description": str(profile.get("activity_description") or profile.get("notes") or "").strip(),
        "nace_codes": _as_list(profile.get("nace_codes")),
        "certifications": certifications,
        "zones": zones,
        "taille": {
            "effectif": _positive_number(profile.get("employee_count")),
            "ca_mad": revenue,
            "categorie": str(profile.get("size_category") or "").strip().upper(),
        },
        "types_partenariat": _as_list(profile.get("partnership_types")),
        "keywords": _unique_strings(
            [
                *_as_list(profile.get("user_keywords")),
                *_as_list(profile.get("derived_keywords")),
            ]
        ),
    }


def _project_offer(offer: Mapping[str, Any]) -> dict[str, Any]:
    """Map a business offer into the training offer schema."""

    target_sector = str(
        offer.get("partner_sector_requirement") or offer.get("source_sector") or ""
    ).strip()
    required_documents = _as_list(
        offer.get("rfp_required_documents") or offer.get("required_documents")
    )
    return {
        "offer_id": str(offer.get("offre_id") or offer.get("offer_id") or ""),
        "target_sector": target_sector,
        "partner_type": str(offer.get("partner_type") or "").strip(),
        "need_description": " ".join(
            item
            for item in (
                str(offer.get("summary") or "").strip(),
                str(offer.get("review_summary") or "").strip(),
            )
            if item
        ),
        "target_zones": _split_zones(offer.get("target_zone")),
        "priorities": _as_list(offer.get("partner_expectations")),
        "budget_amount": _positive_number(offer.get("budget_amount"))
        or _number_from_text(offer.get("budget_text")),
        "required_certifications": _clean_certifications(
            offer.get("required_partner_certifications")
        ),
        "required_documents": required_documents,
    }


def _project_application(
    *,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_amount: float | None,
    declared_certifications: Sequence[str],
    contact_email: str | None,
    contact_phone: str | None,
    attachments: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Map one live candidature into the training application schema."""

    normalized_attachments = []
    for attachment in attachments:
        item = dict(attachment)
        normalized_attachments.append(
            {
                "category": str(item.get("category") or "").strip(),
                "stored": bool(
                    item.get("stored")
                    or item.get("storage_path")
                    or item.get("attachment_id")
                ),
            }
        )
    return {
        "applicant_name": str(applicant_name or "").strip(),
        "motivation": str(motivation or "").strip(),
        "contact_email": str(contact_email or "").strip(),
        "contact_phone": str(contact_phone or "").strip(),
        "proposed_budget_amount": _positive_number(proposed_budget_amount),
        "declared_certifications": _clean_certifications(declared_certifications),
        "attachments": normalized_attachments,
    }


def _profile_completeness(profile: Mapping[str, Any]) -> float:
    taille = profile.get("taille") if isinstance(profile.get("taille"), Mapping) else {}
    checks = [
        bool(str(profile.get("secteur") or "").strip()),
        bool(str(profile.get("description") or "").strip()),
        bool(_as_list(profile.get("zones"))),
        bool(_as_list(profile.get("types_partenariat"))),
        bool(_as_list(profile.get("nace_codes"))),
        _positive_number(taille.get("effectif")) is not None,
        _positive_number(taille.get("ca_mad")) is not None,
        bool(str(taille.get("categorie") or "").strip()),
    ]
    return sum(checks) / len(checks)


def _required_field_missing_ratio(
    application: Mapping[str, Any], offer: Mapping[str, Any]
) -> float:
    checks = [
        bool(str(application.get("applicant_name") or "").strip()),
        len(str(application.get("motivation") or "").strip()) >= 40,
        bool(
            str(application.get("contact_email") or "").strip()
            or str(application.get("contact_phone") or "").strip()
        ),
        (
            _positive_number(application.get("proposed_budget_amount")) is not None
            if _positive_number(offer.get("budget_amount")) is not None
            else True
        ),
    ]
    return 1.0 - (sum(checks) / len(checks))


def _document_coverage(
    application: Mapping[str, Any], offer: Mapping[str, Any]
) -> float:
    required = _canonical_set(offer.get("required_documents"))
    attached = {
        _normalize_text(item.get("category"))
        for item in application.get("attachments", [])
        if isinstance(item, Mapping) and _normalize_text(item.get("category"))
    }
    return len(required & attached) / len(required) if required else 1.0


def _stored_attachment_ratio(application: Mapping[str, Any]) -> float:
    attachments = [
        item for item in application.get("attachments", []) if isinstance(item, Mapping)
    ]
    if not attachments:
        return 0.0
    return sum(bool(item.get("stored")) for item in attachments) / len(attachments)


def _sector_similarity(
    profile: Mapping[str, Any], offer: Mapping[str, Any], vectorizer: Any
) -> float:
    vectors = vectorizer.transform([_profile_text(profile), _offer_text(offer)])
    return float(vectors[0].multiply(vectors[1]).sum())


def _certification_coverage(
    profile: Mapping[str, Any], offer: Mapping[str, Any]
) -> float:
    required = _canonical_set(offer.get("required_certifications"))
    available = _canonical_set(profile.get("certifications"))
    return len(required & available) / len(required) if required else 1.0


def _certification_evidence(
    application: Mapping[str, Any], offer: Mapping[str, Any]
) -> float:
    required = _canonical_set(offer.get("required_certifications"))
    if not required:
        return 1.0
    declared = _canonical_set(application.get("declared_certifications"))
    if not required.issubset(declared):
        return 0.0
    categories = {
        _normalize_text(item.get("category"))
        for item in application.get("attachments", [])
        if isinstance(item, Mapping)
    }
    return 1.0 if any("certif" in category for category in categories) else 0.0


def _partnership_compatibility(
    profile: Mapping[str, Any], offer: Mapping[str, Any]
) -> float:
    partnership_types = _canonical_set(profile.get("types_partenariat"))
    target = _normalize_text(offer.get("partner_type"))
    return 1.0 if not partnership_types or target in partnership_types else 0.0


def _profile_text(profile: Mapping[str, Any]) -> str:
    return " ".join(
        part
        for part in (
            str(profile.get("secteur") or ""),
            str(profile.get("description") or ""),
            " ".join(_as_list(profile.get("keywords"))),
            " ".join(_as_list(profile.get("types_partenariat"))),
        )
        if part
    )


def _offer_text(offer: Mapping[str, Any]) -> str:
    return " ".join(
        part
        for part in (
            str(offer.get("target_sector") or ""),
            str(offer.get("partner_type") or ""),
            str(offer.get("need_description") or ""),
            " ".join(_as_list(offer.get("target_zones"))),
            " ".join(_as_list(offer.get("priorities"))),
        )
        if part
    )


def _jaccard(left: Any, right: Any) -> float:
    left_set = _canonical_set(left)
    right_set = _canonical_set(right)
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def _canonical_set(values: Any) -> set[str]:
    return {_normalize_text(value) for value in _as_list(values) if _normalize_text(value)}


def _clean_certifications(values: Any) -> list[str]:
    cleaned: list[str] = []
    for raw in _as_list(values):
        before_confidentiality = re.split(
            r"\bconfidentialit[eé]\b", raw, maxsplit=1, flags=re.IGNORECASE
        )[0].strip(" .;,:-")
        normalized = _normalize_text(before_confidentiality)
        if not before_confidentiality or normalized.startswith(("aucune", "aucun", "sans")):
            continue
        cleaned.append(before_confidentiality)
    return _unique_strings(cleaned)


def _split_zones(value: Any) -> list[str]:
    if not isinstance(value, str):
        return _as_list(value)
    parts = re.split(r"\s*(?:,|/|;|\bet\b|\band\b)\s*", value, flags=re.IGNORECASE)
    return _unique_strings(parts)


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _unique_strings(values: Iterable[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = str(value or "").strip()
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def _positive_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _number_from_text(value: Any) -> float | None:
    match = re.search(r"\d[\d\s.,]*", str(value or ""))
    if match is None:
        return None
    digits = re.sub(r"[\s.,]", "", match.group(0))
    return _positive_number(digits)


def _normalize_text(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = "".join(char for char in raw if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-zA-Z0-9]+", " ", ascii_text).lower().split())


def _base_result(*, mode: str, status: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "status": status,
        "decision_effect": "none",
        "automatic_decision": False,
        "interpretation": (
            "Signal statistique experimental calibre sur des anomalies synthetiques; "
            "ce n'est ni une preuve ni une probabilite de fraude."
        ),
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }


def _safe_failure_reason(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return "artifact_missing"
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "dependency_unavailable"
    if isinstance(exc, (TypeError, ValueError, KeyError)):
        return "artifact_or_feature_contract_error"
    return "inference_error"
