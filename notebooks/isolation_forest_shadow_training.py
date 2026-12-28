# %% [markdown]
# # Isolation Forest en shadow mode pour les anomalies de candidature
#
# **Objectif.** Ce notebook construit un benchmark synthetique au niveau d'une
# candidature complete : profil de l'entreprise candidate, offre visee et
# dossier soumis. Il entraine un Isolation Forest non supervise, calibre son
# score avec Platt scaling, produit des explications SHAP locales, puis evalue
# sa capacite a retrouver des anomalies artificiellement injectees.
#
# Le modele ne prouve jamais une fraude. Son score est un signal statistique
# destine a completer des controles deterministes et une revue humaine.
#
# **Hypothese de volume.** Les 1 000 candidatures et 80 offres generees sont un
# choix experimental arbitraire pour disposer d'un benchmark exploitable. Ce
# ratio n'est ni observe sur la plateforme, ni calibre sur le marche marocain.
# Au moment de la conception, la base locale contenait seulement 27 offres et
# 8 candidatures, volume insuffisant pour un apprentissage empirique.

# %% [markdown]
# ## 1. Configuration et dependances
#
# L'experience est CPU-compatible. Le label cache `anomaly_true` n'est jamais
# transmis a Isolation Forest. Il sert sur le split calibration au calibrateur
# Platt et aux diagnostics de seuil, puis sur le split test a l'evaluation finale.

# %%
from __future__ import annotations

import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
try:
    import shap
except ModuleNotFoundError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "shap>=0.46,<0.50"]
    )
    import shap

from sklearn.calibration import calibration_curve
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler, StandardScaler

SEED = int(os.getenv("ANOMALY_SEED", "42"))
N_APPLICATIONS = int(os.getenv("ANOMALY_DATASET_SIZE", "1000"))
N_OFFERS = int(os.getenv("ANOMALY_OFFER_COUNT", "80"))
ANOMALY_FRACTION = float(os.getenv("ANOMALY_FRACTION", "0.10"))
CALIBRATION_FRACTION = float(os.getenv("ANOMALY_CALIBRATION_FRACTION", "0.15"))
TEST_FRACTION = float(os.getenv("ANOMALY_TEST_FRACTION", "0.30"))
EXPECTED_REFERENCE_TEMPLATES = 90
OUTPUT_DIR = Path(os.getenv("ANOMALY_OUTPUT_DIR", "isolation_forest_outputs"))

if N_APPLICATIONS < 500:
    raise ValueError("ANOMALY_DATASET_SIZE must be at least 500.")
if not 60 <= N_OFFERS <= 100:
    raise ValueError("ANOMALY_OFFER_COUNT must be between 60 and 100.")
if not 0.05 <= ANOMALY_FRACTION <= 0.25:
    raise ValueError("ANOMALY_FRACTION must be between 0.05 and 0.25.")
if not 0.10 <= CALIBRATION_FRACTION <= 0.25:
    raise ValueError(
        "ANOMALY_CALIBRATION_FRACTION must be between 0.10 and 0.25."
    )
if not 0.20 <= TEST_FRACTION <= 0.40:
    raise ValueError("ANOMALY_TEST_FRACTION must be between 0.20 and 0.40.")
if CALIBRATION_FRACTION + TEST_FRACTION >= 0.70:
    raise ValueError("Calibration and test fractions leave too little training data.")

random.seed(SEED)
np.random.seed(SEED)
rng = np.random.default_rng(SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENT_ASSUMPTIONS = {
    "application_count": N_APPLICATIONS,
    "offer_count": N_OFFERS,
    "application_offer_ratio": round(N_APPLICATIONS / N_OFFERS, 3),
    "anomaly_fraction": ANOMALY_FRACTION,
    "calibration_fraction": CALIBRATION_FRACTION,
    "test_fraction": TEST_FRACTION,
    "status": "synthetic_research_assumption_not_real_world_calibration",
}
print(json.dumps(EXPERIMENT_ASSUMPTIONS, indent=2))

# %% [markdown]
# ## 2. Chargement et nettoyage des 90 profils de reference
#
# Le snapshot contient 90 profils synthetiques structures et quelques profils
# de comptes de demonstration. Seuls les 90 profils explicitement synthetiques
# servent de modeles de generation.
#
# Le nettoyage des certifications est execute **avant** toute generation. Les
# valeurs comme `aucune Confidentialite : ...` deviennent une liste vide et ne
# peuvent donc pas contaminer le benchmark derive.

# %%
_NONE_CERTIFICATION_MARKERS = (
    "aucun",
    "aucune",
    "sans certification",
    "non obligatoire",
    "pas de certification",
)
_KNOWN_CERTIFICATION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bISO\s*9001\b", re.IGNORECASE), "ISO 9001"),
    (re.compile(r"\bISO\s*14001\b", re.IGNORECASE), "ISO 14001"),
    (re.compile(r"\bISO\s*22000\b", re.IGNORECASE), "ISO 22000"),
    (re.compile(r"\bISO\s*27001\b", re.IGNORECASE), "ISO 27001"),
    (re.compile(r"\bISO\s*45001\b", re.IGNORECASE), "ISO 45001"),
    (re.compile(r"\bIATF\s*16949\b", re.IGNORECASE), "IATF 16949"),
    (re.compile(r"\bHACCP\b", re.IGNORECASE), "HACCP"),
    (re.compile(r"\bBUREAU\s+VERITAS\b", re.IGNORECASE), "Bureau Veritas"),
    (re.compile(r"\bHALAL\b", re.IGNORECASE), "Halal certification"),
    (re.compile(r"\bCE\s+(?:MARKING|MARQUAGE)\b", re.IGNORECASE), "CE marking"),
)


def _running_in_colab() -> bool:
    return "google.colab" in sys.modules


def resolve_reference_path() -> Path:
    """Resolve the profile snapshot locally or request one Colab upload."""

    configured = os.getenv("ANOMALY_REFERENCE_PATH", "").strip()
    candidates = [
        Path(configured) if configured else None,
        Path("data/matching/gnn/artifacts/profiles_snapshot.json"),
        Path("../data/matching/gnn/artifacts/profiles_snapshot.json"),
        Path("profiles_snapshot.json"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate

    if _running_in_colab():
        from google.colab import files  # type: ignore[import-not-found]

        print("Upload profiles_snapshot.json from the project repository.")
        uploaded = files.upload()
        json_names = [name for name in uploaded if name.lower().endswith(".json")]
        if len(json_names) != 1:
            raise ValueError("Upload exactly one JSON reference snapshot.")
        uploaded_path = Path(json_names[0])
        if not uploaded_path.is_file():
            uploaded_path.write_bytes(uploaded[json_names[0]])
        return uploaded_path

    raise FileNotFoundError(
        "Reference snapshot not found. Set ANOMALY_REFERENCE_PATH or run from "
        "the repository root."
    )


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, Sequence):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _as_positive_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def _normalize_text(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = "".join(char for char in raw if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-zA-Z0-9]+", " ", ascii_text).lower().split())


def _strip_passage_prefix(value: Any) -> str:
    return re.sub(r"^\s*passage\s*:\s*", "", str(value or ""), flags=re.IGNORECASE).strip()


def clean_certifications(values: Any) -> tuple[list[str], list[str]]:
    """Return canonical certifications and rejected noisy source labels."""

    cleaned: list[str] = []
    rejected: list[str] = []
    for raw_value in _as_list(values):
        value = " ".join(raw_value.split()).strip(" .;,-")
        if not value:
            continue
        before_confidentiality = re.split(
            r"\bconfidentialit[eé]\b", value, maxsplit=1, flags=re.IGNORECASE
        )[0].strip(" .;,:-")
        normalized = _normalize_text(before_confidentiality)
        matches = [
            canonical
            for pattern, canonical in _KNOWN_CERTIFICATION_PATTERNS
            if pattern.search(before_confidentiality)
        ]
        if matches:
            cleaned.extend(matches)
            if before_confidentiality != value:
                rejected.append(value)
            continue
        if not before_confidentiality or any(
            normalized.startswith(marker) for marker in _NONE_CERTIFICATION_MARKERS
        ):
            rejected.append(value)
            continue
        if len(before_confidentiality) <= 50:
            cleaned.append(before_confidentiality)
        else:
            rejected.append(value)
    return list(dict.fromkeys(cleaned)), list(dict.fromkeys(rejected))


def normalise_reference_profile(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Project one source profile into the experiment's canonical schema."""

    taille = raw.get("taille") if isinstance(raw.get("taille"), Mapping) else {}
    certifications, rejected = clean_certifications(raw.get("certifications"))
    description = _strip_passage_prefix(raw.get("description"))
    return {
        "profil_id": str(raw.get("profil_id", "")).strip(),
        "org": str(raw.get("org", "")).strip(),
        "statut": str(raw.get("statut", "actif")).strip() or "actif",
        "secteur": str(raw.get("secteur", "")).strip(),
        "nace_codes": _as_list(raw.get("nace_codes")),
        "certifications": certifications,
        "rejected_certifications": rejected,
        "zones": _as_list(raw.get("zones")),
        "taille": {
            "effectif": _as_positive_number(taille.get("effectif")),
            "ca_mad": _as_positive_number(taille.get("ca_mad")),
            "categorie": str(taille.get("categorie", "")).strip().upper(),
        },
        "types_partenariat": _as_list(raw.get("types_partenariat")),
        "description": description,
        "keywords": _as_list(raw.get("keywords")),
        "pays": str(raw.get("pays", "Maroc")).strip() or "Maroc",
    }


def _is_staged_reference(profile: Mapping[str, Any]) -> bool:
    org = str(profile.get("org", "")).lower()
    description = str(profile.get("description", "")).lower()
    return org.endswith("exemple") or "synthet" in description


reference_path = resolve_reference_path()
with reference_path.open("r", encoding="utf-8") as handle:
    reference_raw = json.load(handle)
if not isinstance(reference_raw, list):
    raise TypeError("The reference snapshot must be a JSON list.")

all_clean_profiles = [normalise_reference_profile(item) for item in reference_raw]
reference_profiles = [
    profile
    for profile in all_clean_profiles
    if _is_staged_reference(profile)
    and profile["profil_id"]
    and profile["secteur"]
    and profile["description"]
]
if len(reference_profiles) != EXPECTED_REFERENCE_TEMPLATES:
    raise ValueError(
        f"Expected {EXPECTED_REFERENCE_TEMPLATES} staged reference profiles, "
        f"found {len(reference_profiles)}. Review the snapshot boundary."
    )

rejected_certifications = [
    rejected
    for profile in all_clean_profiles
    for rejected in profile["rejected_certifications"]
]
if any(
    "confidential" in _normalize_text(certification)
    for profile in reference_profiles
    for certification in profile["certifications"]
):
    raise AssertionError("Certification cleaning left confidentiality text behind.")

cleaning_summary = {
    "snapshot_profiles": len(all_clean_profiles),
    "staged_templates_used": len(reference_profiles),
    "rejected_or_cleaned_labels": len(rejected_certifications),
    "rejected_examples": rejected_certifications[:5],
    "cleaning_applied_before_generation": True,
}
print(json.dumps(cleaning_summary, ensure_ascii=False, indent=2))

# %% [markdown]
# ## 3. Triple split group-aware, sans fuite
#
# Le protocole est plus strict qu'un split aleatoire de lignes :
#
# - les entreprises sont separees en groupes train/calibration/test ;
# - les offres sont separees independamment dans les memes trois blocs ;
# - Isolation Forest et le preprocessing apprennent uniquement sur train ;
# - Platt scaling et les seuils exploratoires utilisent calibration ;
# - test reste intact jusqu'a l'evaluation finale.
#
# Aucune entreprise candidate, aucune offre et aucune paire entreprise-offre ne
# peut donc apparaitre dans deux ensembles differents.

# %%
def _three_way_counts(
    count: int,
    calibration_fraction: float,
    test_fraction: float,
    *,
    require_each_holdout: bool,
) -> tuple[int, int, int]:
    """Return train/calibration/test counts while preserving a train group."""

    if count < 1:
        raise ValueError("At least one group is required.")
    minimum = 1 if require_each_holdout and count >= 3 else 0
    test_count = max(minimum, int(round(count * test_fraction)))
    calibration_count = max(minimum, int(round(count * calibration_fraction)))
    while test_count + calibration_count >= count:
        if test_count >= calibration_count and test_count > minimum:
            test_count -= 1
        elif calibration_count > minimum:
            calibration_count -= 1
        else:
            break
    train_count = count - calibration_count - test_count
    return train_count, calibration_count, test_count


def split_group_ids_three_way(
    ids: Sequence[str],
    calibration_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    """Split unique identifiers into disjoint train/calibration/test groups."""

    values = np.asarray(sorted(set(ids)), dtype=object)
    local_rng = np.random.default_rng(seed)
    local_rng.shuffle(values)
    _, calibration_count, test_count = _three_way_counts(
        len(values),
        calibration_fraction,
        test_fraction,
        require_each_holdout=True,
    )
    test_ids = {str(value) for value in values[:test_count]}
    calibration_ids = {
        str(value) for value in values[test_count : test_count + calibration_count]
    }
    train_ids = {
        str(value) for value in values[test_count + calibration_count :]
    }
    return train_ids, calibration_ids, test_ids


def split_candidate_groups_by_sector(
    profiles: Sequence[Mapping[str, Any]],
    calibration_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    """Create three disjoint candidate groups with sector coverage."""

    local_rng = np.random.default_rng(seed)
    by_sector: dict[str, list[str]] = defaultdict(list)
    for profile in profiles:
        by_sector[_normalize_text(profile.get("secteur"))].append(
            str(profile["profil_id"])
        )

    train_ids: set[str] = set()
    calibration_ids: set[str] = set()
    test_ids: set[str] = set()
    for sector in sorted(by_sector):
        sector_ids = np.asarray(sorted(by_sector[sector]), dtype=object)
        local_rng.shuffle(sector_ids)
        _, calibration_count, test_count = _three_way_counts(
            len(sector_ids),
            calibration_fraction,
            test_fraction,
            require_each_holdout=True,
        )
        test_ids.update(str(value) for value in sector_ids[:test_count])
        calibration_ids.update(
            str(value)
            for value in sector_ids[test_count : test_count + calibration_count]
        )
        train_ids.update(
            str(value) for value in sector_ids[test_count + calibration_count :]
        )
    return train_ids, calibration_ids, test_ids


(
    train_candidate_ids,
    calibration_candidate_ids,
    test_candidate_ids,
) = split_candidate_groups_by_sector(
    reference_profiles,
    CALIBRATION_FRACTION,
    TEST_FRACTION,
    SEED,
)
train_profiles = [
    profile for profile in reference_profiles if profile["profil_id"] in train_candidate_ids
]
calibration_profiles = [
    profile
    for profile in reference_profiles
    if profile["profil_id"] in calibration_candidate_ids
]
test_profiles = [
    profile for profile in reference_profiles if profile["profil_id"] in test_candidate_ids
]

offer_ids = [f"offer-synthetic-{index:03d}" for index in range(N_OFFERS)]
(
    train_offer_ids,
    calibration_offer_ids,
    test_offer_ids,
) = split_group_ids_three_way(
    offer_ids,
    CALIBRATION_FRACTION,
    TEST_FRACTION,
    SEED + 1,
)

assert train_candidate_ids.isdisjoint(test_candidate_ids)
assert train_candidate_ids.isdisjoint(calibration_candidate_ids)
assert calibration_candidate_ids.isdisjoint(test_candidate_ids)
assert train_offer_ids.isdisjoint(test_offer_ids)
assert train_offer_ids.isdisjoint(calibration_offer_ids)
assert calibration_offer_ids.isdisjoint(test_offer_ids)
print(
    {
        "train_candidate_groups": len(train_candidate_ids),
        "calibration_candidate_groups": len(calibration_candidate_ids),
        "test_candidate_groups": len(test_candidate_ids),
        "train_offer_groups": len(train_offer_ids),
        "calibration_offer_groups": len(calibration_offer_ids),
        "test_offer_groups": len(test_offer_ids),
    }
)

# %% [markdown]
# ## 4. Generation des offres synthetiques
#
# Chaque offre est construite autour d'un profil ancre du meme split afin que
# des candidatures coherentes existent. Budgets, documents demandes et niveaux
# d'exigence sont des hypotheses de simulation, non des normes sectorielles.

# %%
DEFAULT_DOCUMENTS = [
    "Presentation de l'entreprise",
    "References clients",
    "Proposition commerciale",
]
TECHNICAL_DOCUMENTS = [
    "Portfolio technique",
    "CV des profils cles",
    "Plan de deploiement et support",
]
COMPLIANCE_DOCUMENTS = [
    "Fichiers de certification",
    "Registre de commerce",
]


def _profile_text(profile: Mapping[str, Any]) -> str:
    return " ".join(
        part
        for part in [
            str(profile.get("secteur", "")),
            str(profile.get("description", "")),
            " ".join(_as_list(profile.get("keywords"))),
            " ".join(_as_list(profile.get("types_partenariat"))),
        ]
        if part
    )


def _offer_text(offer: Mapping[str, Any]) -> str:
    return " ".join(
        part
        for part in [
            str(offer.get("target_sector", "")),
            str(offer.get("partner_type", "")),
            str(offer.get("need_description", "")),
            " ".join(_as_list(offer.get("target_zones"))),
            " ".join(_as_list(offer.get("priorities"))),
        ]
        if part
    )


def generate_offer(offer_id: str, split: str, profiles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Generate one offer with at least one compatible candidate profile."""

    anchor = profiles[int(rng.integers(0, len(profiles)))]
    partnership_types = _as_list(anchor.get("types_partenariat"))
    partner_type = (
        partnership_types[int(rng.integers(0, len(partnership_types)))]
        if partnership_types
        else "partenaire commercial"
    )
    zones = _as_list(anchor.get("zones")) or ["Maroc"]
    target_zones = [zones[int(rng.integers(0, len(zones)))]]
    certifications = _as_list(anchor.get("certifications"))
    required_certifications = []
    if certifications and rng.random() < 0.35:
        required_certifications = [
            certifications[int(rng.integers(0, len(certifications)))]
        ]
    revenue = _as_positive_number(anchor.get("taille", {}).get("ca_mad")) or 5_000_000.0
    budget = float(np.clip(revenue * rng.uniform(0.01, 0.08), 100_000, 8_000_000))
    required_documents = list(DEFAULT_DOCUMENTS)
    normalized_sector = _normalize_text(anchor.get("secteur"))
    if any(token in normalized_sector for token in ("logiciel", "industrie", "ingenierie", "tech")):
        required_documents.extend(TECHNICAL_DOCUMENTS[:2])
    if required_certifications:
        required_documents.append(COMPLIANCE_DOCUMENTS[0])
    priorities = list(dict.fromkeys(_as_list(anchor.get("keywords"))))[:3]
    return {
        "offer_id": offer_id,
        "split": split,
        "owner_name": f"Entreprise emettrice synthetique {offer_id[-3:]}",
        "target_sector": str(anchor.get("secteur", "")),
        "partner_type": partner_type,
        "target_zones": target_zones,
        "required_certifications": required_certifications,
        "required_documents": required_documents,
        "budget_amount": round(budget, 2),
        "duration_months": int(rng.choice([6, 12, 18, 24, 36])),
        "need_description": (
            f"Recherche d'un {partner_type} pour renforcer un projet en "
            f"{anchor.get('secteur', '')} dans la zone {target_zones[0]}."
        ),
        "priorities": priorities,
        "generation_anchor_candidate_id": str(anchor.get("profil_id", "")),
        "has_public_rfp": bool(rng.random() < 0.75),
    }


train_offers = [
    generate_offer(offer_id, "train", train_profiles)
    for offer_id in sorted(train_offer_ids)
]
calibration_offers = [
    generate_offer(offer_id, "calibration", calibration_profiles)
    for offer_id in sorted(calibration_offer_ids)
]
test_offers = [
    generate_offer(offer_id, "test", test_profiles)
    for offer_id in sorted(test_offer_ids)
]
offers = train_offers + calibration_offers + test_offers
print(
    {
        "offers_generated": len(offers),
        "train": len(train_offers),
        "calibration": len(calibration_offers),
        "test": len(test_offers),
    }
)

# %% [markdown]
# ## 5. Generation des candidatures et anomalies injectees
#
# Cinq familles couvrent le noyau MVP : incoherence structurelle du profil,
# ecart budgetaire subtil, declarations sans preuves suffisantes, incompatibilite
# avec l'offre et dossier peu informatif. Les valeurs impossibles (CA negatif,
# effectif negatif, date invalide) sont exclues : elles doivent etre bloquees par
# validation deterministe avant le modele.

# %%
ANOMALY_PATTERNS = (
    "profile_structure_inconsistency",
    "budget_statistical_outlier",
    "declaration_evidence_mismatch",
    "offer_candidate_mismatch",
    "low_information_dossier",
)


def _canonical_set(values: Any) -> set[str]:
    return {_normalize_text(value) for value in _as_list(values) if _normalize_text(value)}


def _jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = {_normalize_text(value) for value in left if _normalize_text(value)}
    right_set = {_normalize_text(value) for value in right if _normalize_text(value)}
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 0.0


def _is_compatible(profile: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
    sector_match = _normalize_text(profile.get("secteur")) == _normalize_text(
        offer.get("target_sector")
    )
    zone_match = _jaccard(_as_list(profile.get("zones")), _as_list(offer.get("target_zones"))) > 0
    types = _canonical_set(profile.get("types_partenariat"))
    partner_type = _normalize_text(offer.get("partner_type"))
    type_match = not types or partner_type in types
    required = _canonical_set(offer.get("required_certifications"))
    available = _canonical_set(profile.get("certifications"))
    certification_match = not required or required.issubset(available)
    return sector_match and zone_match and type_match and certification_match


def _candidate_for_offer(
    offer: Mapping[str, Any],
    profiles: Sequence[Mapping[str, Any]],
    *,
    compatible: bool,
) -> dict[str, Any]:
    candidates = [profile for profile in profiles if _is_compatible(profile, offer) == compatible]
    if not candidates and compatible:
        anchor_id = str(offer.get("generation_anchor_candidate_id", ""))
        candidates = [profile for profile in profiles if profile["profil_id"] == anchor_id]
    if not candidates:
        candidates = list(profiles)
    return copy.deepcopy(candidates[int(rng.integers(0, len(candidates)))])


def _motivation(profile: Mapping[str, Any], offer: Mapping[str, Any]) -> str:
    priorities = ", ".join(_as_list(offer.get("priorities"))) or "qualite de service"
    return (
        f"Notre entreprise intervient en {profile.get('secteur', '')} et souhaite repondre "
        f"a cette recherche de {offer.get('partner_type', '')}. Notre experience en "
        f"{priorities} et notre couverture de {', '.join(_as_list(profile.get('zones')))} "
        "nous permettent de proposer une execution structuree, des references verifiables "
        "et un accompagnement adapte aux objectifs de l'offre."
    )


def _attachment(category: str, stored: bool = True) -> dict[str, Any]:
    return {
        "category": category,
        "name": f"{_normalize_text(category).replace(' ', '_') or 'document'}.pdf",
        "content_type": "application/pdf",
        "size": int(rng.integers(80_000, 2_500_000)),
        "stored": stored,
    }


def _base_application(
    index: int,
    split: str,
    offer: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    proposed_budget = float(offer["budget_amount"] * rng.uniform(0.75, 1.25))
    required_documents = _as_list(offer.get("required_documents"))
    attachments = [_attachment(category, stored=rng.random() < 0.95) for category in required_documents]
    profile_copy = copy.deepcopy(profile)

    # Missing financial data is represented in a minority of otherwise normal
    # dossiers so that missingness alone is not learned as proof of anomaly.
    if rng.random() < 0.08:
        profile_copy["taille"]["ca_mad"] = None
    if rng.random() < 0.05:
        profile_copy["taille"]["effectif"] = None

    return {
        "submission_id": f"submission-synthetic-{index:04d}",
        "split": split,
        "candidate_profile": profile_copy,
        "offer": copy.deepcopy(offer),
        "application": {
            "applicant_name": profile.get("org", "Entreprise candidate"),
            "motivation": _motivation(profile, offer),
            "proposed_budget_amount": round(proposed_budget, 2),
            "declared_certifications": list(profile.get("certifications", [])),
            "contact_email": f"contact-{index:04d}@example.invalid",
            "contact_phone": "+212600000000",
            "attachments": attachments,
        },
        "anomaly_true": 0,
        "anomaly_pattern": "normal",
    }


def _inject_anomaly(row: dict[str, Any], pattern: str, profiles: Sequence[Mapping[str, Any]]) -> None:
    """Mutate one candidature with a positive but statistically suspicious pattern."""

    profile = row["candidate_profile"]
    offer = row["offer"]
    application = row["application"]

    if pattern == "profile_structure_inconsistency":
        effectif = _as_positive_number(profile["taille"].get("effectif")) or 20.0
        revenue = _as_positive_number(profile["taille"].get("ca_mad")) or 5_000_000.0
        profile["taille"]["effectif"] = max(1, int(effectif * rng.uniform(0.15, 0.35)))
        profile["taille"]["ca_mad"] = round(revenue * rng.uniform(8.0, 18.0), 2)
        profile["taille"]["categorie"] = "TPE"
    elif pattern == "budget_statistical_outlier":
        # These ratios remain inside the deterministic rule boundaries
        # (0.1..10) so the learned signal addresses a subtler deviation.
        factor = float(rng.choice([rng.uniform(0.11, 0.16), rng.uniform(6.0, 9.0)]))
        application["proposed_budget_amount"] = round(float(offer["budget_amount"]) * factor, 2)
    elif pattern == "declaration_evidence_mismatch":
        claimed = list(
            dict.fromkeys(
                _as_list(profile.get("certifications"))
                + _as_list(offer.get("required_certifications"))
            )
        )
        application["declared_certifications"] = claimed or ["ISO 9001"]
        if not _as_list(offer.get("required_certifications")):
            offer["required_certifications"] = [
                application["declared_certifications"][0]
            ]
        required_documents = _as_list(offer.get("required_documents"))
        if not any("certif" in _normalize_text(item) for item in required_documents):
            required_documents.append("Fichiers de certification")
            offer["required_documents"] = required_documents
        application["attachments"] = [
            _attachment(required_documents[0], stored=False)
        ] if required_documents else []
    elif pattern == "offer_candidate_mismatch":
        mismatched = _candidate_for_offer(offer, profiles, compatible=False)
        row["candidate_profile"] = mismatched
        application["applicant_name"] = mismatched.get("org", "Entreprise candidate")
        application["motivation"] = _motivation(mismatched, offer)
        application["declared_certifications"] = list(mismatched.get("certifications", []))
    elif pattern == "low_information_dossier":
        application["motivation"] = (
            "Notre entreprise propose un service adapte service adapte et une offre "
            "adaptee service adapte pour votre projet et votre besoin professionnel."
        )
    else:
        raise ValueError(f"Unknown anomaly pattern: {pattern}")

    row["anomaly_true"] = 1
    row["anomaly_pattern"] = pattern


def _label_schedule(count: int) -> list[str]:
    anomaly_count = int(round(count * ANOMALY_FRACTION))
    patterns = [ANOMALY_PATTERNS[index % len(ANOMALY_PATTERNS)] for index in range(anomaly_count)]
    labels = ["normal"] * (count - anomaly_count) + patterns
    rng.shuffle(labels)
    return labels


def generate_applications(
    count: int,
    split: str,
    split_offers: Sequence[Mapping[str, Any]],
    split_profiles: Sequence[Mapping[str, Any]],
    start_index: int,
) -> list[dict[str, Any]]:
    """Generate candidature rows constrained to one offer/candidate split."""

    rows: list[dict[str, Any]] = []
    for offset, label in enumerate(_label_schedule(count)):
        offer = split_offers[int(rng.integers(0, len(split_offers)))]
        compatible = label != "offer_candidate_mismatch"
        profile = _candidate_for_offer(offer, split_profiles, compatible=compatible)
        row = _base_application(start_index + offset, split, offer, profile)
        if label != "normal":
            _inject_anomaly(row, label, split_profiles)
        rows.append(row)
    return rows


calibration_count = int(round(N_APPLICATIONS * CALIBRATION_FRACTION))
test_count = int(round(N_APPLICATIONS * TEST_FRACTION))
train_count = N_APPLICATIONS - calibration_count - test_count
train_rows = generate_applications(
    train_count, "train", train_offers, train_profiles, 0
)
calibration_rows = generate_applications(
    calibration_count,
    "calibration",
    calibration_offers,
    calibration_profiles,
    train_count,
)
test_rows = generate_applications(
    test_count,
    "test",
    test_offers,
    test_profiles,
    train_count + calibration_count,
)
dataset_rows = train_rows + calibration_rows + test_rows

assert len(dataset_rows) == N_APPLICATIONS
assert all(row["anomaly_true"] in (0, 1) for row in dataset_rows)
print(
    pd.crosstab(
        pd.Series([row["split"] for row in dataset_rows], name="split"),
        pd.Series([row["anomaly_pattern"] for row in dataset_rows], name="pattern"),
    )
)

# %% [markdown]
# ## 6. Verification formelle de l'absence de fuite

# %%
def _split_identity_sets(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    return {
        "candidate_ids": {
            str(row["candidate_profile"]["profil_id"]) for row in rows
        },
        "offer_ids": {str(row["offer"]["offer_id"]) for row in rows},
        "pairs": {
            f"{row['candidate_profile']['profil_id']}::{row['offer']['offer_id']}"
            for row in rows
        },
    }


train_identity = _split_identity_sets(train_rows)
calibration_identity = _split_identity_sets(calibration_rows)
test_identity = _split_identity_sets(test_rows)
split_identities = {
    "train": train_identity,
    "calibration": calibration_identity,
    "test": test_identity,
}
leakage_checks: dict[str, dict[str, list[str]]] = {}
for left_name, right_name in (
    ("train", "calibration"),
    ("train", "test"),
    ("calibration", "test"),
):
    left = split_identities[left_name]
    right = split_identities[right_name]
    leakage_checks[f"{left_name}_vs_{right_name}"] = {
        "candidate_overlap": sorted(left["candidate_ids"] & right["candidate_ids"]),
        "offer_overlap": sorted(left["offer_ids"] & right["offer_ids"]),
        "pair_overlap": sorted(left["pairs"] & right["pairs"]),
    }
if any(
    overlaps
    for comparison in leakage_checks.values()
    for overlaps in comparison.values()
):
    raise AssertionError(f"Group leakage detected: {leakage_checks}")
print(
    {
        comparison: {key: len(value) for key, value in overlaps.items()}
        for comparison, overlaps in leakage_checks.items()
    }
)

# %% [markdown]
# ## 7. Feature engineering numerique et interpretable
#
# Le vectoriseur TF-IDF, les medianes d'imputation et les statistiques de taille
# sont ajustes exclusivement sur les groupes train. Calibration et test sont
# seulement transformes. Les 20 features couvrent profil, dossier et coherence
# avec l'offre.

# %%
FEATURE_NAMES = [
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
]

FEATURE_DISPLAY_NAMES = {
    "profile_log_employee_count": "Effectif de l'entreprise",
    "profile_log_revenue_mad": "Chiffre d'affaires",
    "profile_log_revenue_per_employee": "Chiffre d'affaires par employe",
    "profile_size_employee_deviation": "Ecart effectif / categorie de taille",
    "profile_completeness_ratio": "Completude du profil entreprise",
    "profile_certification_count": "Nombre de certifications",
    "profile_employee_missing": "Effectif non renseigne",
    "profile_revenue_missing": "Chiffre d'affaires non renseigne",
    "application_budget_log_deviation": "Ecart absolu du budget propose",
    "application_budget_signed_log_ratio": "Rapport du budget propose a l'offre",
    "application_motivation_length_scaled": "Longueur de la motivation",
    "application_motivation_lexical_diversity": "Diversite lexicale de la motivation",
    "application_required_field_missing_ratio": "Part de champs obligatoires manquants",
    "application_required_document_coverage": "Couverture des pieces obligatoires",
    "application_stored_attachment_ratio": "Part des pieces effectivement stockees",
    "coherence_sector_similarity": "Coherence secteur / offre",
    "coherence_zone_compatibility": "Compatibilite geographique",
    "coherence_required_certification_coverage": "Couverture des certifications requises",
    "coherence_declared_certification_evidence": "Preuves des certifications declarees",
    "coherence_partnership_type_compatibility": "Compatibilite du type de partenariat",
}


def _unique_profiles(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        profile = dict(row["candidate_profile"])
        unique.setdefault(str(profile["profil_id"]), profile)
    return list(unique.values())


def _profile_completeness(profile: Mapping[str, Any]) -> float:
    taille = profile.get("taille") if isinstance(profile.get("taille"), Mapping) else {}
    checks = [
        bool(str(profile.get("secteur", "")).strip()),
        bool(str(profile.get("description", "")).strip()),
        bool(_as_list(profile.get("zones"))),
        bool(_as_list(profile.get("types_partenariat"))),
        bool(_as_list(profile.get("nace_codes"))),
        _as_positive_number(taille.get("effectif")) is not None,
        _as_positive_number(taille.get("ca_mad")) is not None,
        bool(str(taille.get("categorie", "")).strip()),
    ]
    return sum(checks) / len(checks)


train_reference_profiles = _unique_profiles(train_rows)
train_employee_values = [
    value
    for profile in train_reference_profiles
    if (value := _as_positive_number(profile.get("taille", {}).get("effectif"))) is not None
]
train_revenue_values = [
    value
    for profile in train_reference_profiles
    if (value := _as_positive_number(profile.get("taille", {}).get("ca_mad"))) is not None
]
employee_imputation = float(np.median(train_employee_values))
revenue_imputation = float(np.median(train_revenue_values))

category_employee_logs: dict[str, list[float]] = defaultdict(list)
for profile in train_reference_profiles:
    taille = profile.get("taille", {})
    employee_count = _as_positive_number(taille.get("effectif"))
    category = str(taille.get("categorie", "UNKNOWN")).upper() or "UNKNOWN"
    if employee_count is not None:
        category_employee_logs[category].append(math.log1p(employee_count))
category_employee_stats = {
    category: {
        "median": float(np.median(values)),
        "mad": float(max(np.median(np.abs(np.asarray(values) - np.median(values))), 0.25)),
    }
    for category, values in category_employee_logs.items()
}

train_profile_texts = [_profile_text(profile) for profile in train_profiles]
train_offer_texts = [_offer_text(offer) for offer in train_offers]
text_vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    min_df=1,
    max_features=5000,
    sublinear_tf=True,
)
text_vectorizer.fit(train_profile_texts + train_offer_texts)

profile_vector_profiles = sorted(reference_profiles, key=lambda item: item["profil_id"])
profile_vector_index = {
    profile["profil_id"]: index
    for index, profile in enumerate(profile_vector_profiles)
}
offer_vector_offers = sorted(offers, key=lambda item: item["offer_id"])
offer_vector_index = {
    offer["offer_id"]: index
    for index, offer in enumerate(offer_vector_offers)
}
profile_text_matrix = text_vectorizer.transform(
    [_profile_text(profile) for profile in profile_vector_profiles]
)
offer_text_matrix = text_vectorizer.transform(
    [_offer_text(offer) for offer in offer_vector_offers]
)


def _sector_similarity(profile: Mapping[str, Any], offer: Mapping[str, Any]) -> float:
    profile_index = profile_vector_index.get(str(profile.get("profil_id", "")))
    offer_index = offer_vector_index.get(str(offer.get("offer_id", "")))
    if profile_index is None or offer_index is None:
        vectors = text_vectorizer.transform([_profile_text(profile), _offer_text(offer)])
        return float(vectors[0].multiply(vectors[1]).sum())
    return float(
        profile_text_matrix[profile_index]
        .multiply(offer_text_matrix[offer_index])
        .sum()
    )


def _required_field_missing_ratio(application: Mapping[str, Any], offer: Mapping[str, Any]) -> float:
    checks = [
        bool(str(application.get("applicant_name", "")).strip()),
        len(str(application.get("motivation", "")).strip()) >= 40,
        bool(str(application.get("contact_email", "")).strip() or str(application.get("contact_phone", "")).strip()),
        _as_positive_number(application.get("proposed_budget_amount")) is not None
        if _as_positive_number(offer.get("budget_amount")) is not None
        else True,
    ]
    return 1.0 - (sum(checks) / len(checks))


def _document_coverage(application: Mapping[str, Any], offer: Mapping[str, Any]) -> float:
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
    return (
        sum(bool(item.get("stored")) for item in attachments) / len(attachments)
        if attachments
        else 0.0
    )


def _certification_coverage(profile: Mapping[str, Any], offer: Mapping[str, Any]) -> float:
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
    has_certification_file = any("certif" in category for category in categories)
    return 1.0 if has_certification_file else 0.0


def _partnership_compatibility(profile: Mapping[str, Any], offer: Mapping[str, Any]) -> float:
    types = _canonical_set(profile.get("types_partenariat"))
    target = _normalize_text(offer.get("partner_type"))
    return 1.0 if not types or target in types else 0.0


def candidature_features(row: Mapping[str, Any]) -> list[float]:
    """Build the model vector for one profile-offer-application triplet."""

    profile = row["candidate_profile"]
    offer = row["offer"]
    application = row["application"]
    taille = profile.get("taille", {})
    raw_employee = _as_positive_number(taille.get("effectif"))
    raw_revenue = _as_positive_number(taille.get("ca_mad"))
    employee = raw_employee or employee_imputation
    revenue = raw_revenue or revenue_imputation
    revenue_per_employee = revenue / max(employee, 1.0)
    category = str(taille.get("categorie", "UNKNOWN")).upper() or "UNKNOWN"
    category_stats = category_employee_stats.get(
        category,
        {"median": math.log1p(employee_imputation), "mad": 1.0},
    )
    size_deviation = abs(math.log1p(employee) - category_stats["median"]) / category_stats["mad"]

    offer_budget = _as_positive_number(offer.get("budget_amount")) or 1.0
    proposed_budget = _as_positive_number(application.get("proposed_budget_amount")) or offer_budget
    budget_log_ratio = math.log(proposed_budget / offer_budget)
    budget_deviation = abs(budget_log_ratio)

    motivation = str(application.get("motivation", "")).strip()
    motivation_tokens = _normalize_text(motivation).split()
    lexical_diversity = (
        len(set(motivation_tokens)) / len(motivation_tokens)
        if motivation_tokens
        else 0.0
    )
    attachments = [
        item for item in application.get("attachments", []) if isinstance(item, Mapping)
    ]

    return [
        math.log1p(employee),
        math.log1p(revenue),
        math.log1p(revenue_per_employee),
        float(size_deviation),
        _profile_completeness(profile),
        float(len(_as_list(profile.get("certifications")))),
        float(raw_employee is None),
        float(raw_revenue is None),
        float(budget_deviation),
        float(budget_log_ratio),
        min(len(motivation) / 500.0, 2.0),
        float(lexical_diversity),
        _required_field_missing_ratio(application, offer),
        _document_coverage(application, offer),
        _stored_attachment_ratio(application),
        _sector_similarity(profile, offer),
        _jaccard(_as_list(profile.get("zones")), _as_list(offer.get("target_zones"))),
        _certification_coverage(profile, offer),
        _certification_evidence(application, offer),
        _partnership_compatibility(profile, offer),
    ]


x_train_raw = np.asarray([candidature_features(row) for row in train_rows], dtype=np.float64)
x_calibration_raw = np.asarray(
    [candidature_features(row) for row in calibration_rows], dtype=np.float64
)
x_test_raw = np.asarray([candidature_features(row) for row in test_rows], dtype=np.float64)
y_train_hidden = np.asarray([row["anomaly_true"] for row in train_rows], dtype=int)
y_calibration_hidden = np.asarray(
    [row["anomaly_true"] for row in calibration_rows], dtype=int
)
y_test_hidden = np.asarray([row["anomaly_true"] for row in test_rows], dtype=int)

if x_train_raw.shape[1] != len(FEATURE_NAMES):
    raise AssertionError("Unexpected feature matrix width.")
if not all(
    np.isfinite(matrix).all()
    for matrix in (x_train_raw, x_calibration_raw, x_test_raw)
):
    raise AssertionError("Feature matrices contain non-finite values.")
if any("anomaly" in feature.lower() for feature in FEATURE_NAMES):
    raise AssertionError("Hidden anomaly labels leaked into model features.")

feature_preview = pd.DataFrame(x_train_raw, columns=FEATURE_NAMES)
feature_preview["hidden_label_for_diagnostic_only"] = y_train_hidden
print(feature_preview.groupby("hidden_label_for_diagnostic_only").mean().round(3))

# %% [markdown]
# ## 8. Entrainement non supervise et calibration Platt
#
# Le scaler et Isolation Forest apprennent uniquement sur train, sans labels.
# Le calibrateur logistique apprend ensuite sur le split calibration disjoint.
# Sa sortie est une probabilite d'appartenance a une anomalie **synthetique sous
# l'hypothese de prevalence de l'experience** ; ce n'est pas une probabilite de
# fraude reelle. Le test reste intact jusqu'a la cellule d'evaluation.

# %%
scaler = RobustScaler()
x_train = scaler.fit_transform(x_train_raw)
x_calibration = scaler.transform(x_calibration_raw)
x_test = scaler.transform(x_test_raw)

model = IsolationForest(
    n_estimators=400,
    contamination=ANOMALY_FRACTION,
    max_samples="auto",
    random_state=SEED,
    n_jobs=-1,
)
model.fit(x_train)

calibration_anomaly_scores = -model.decision_function(x_calibration)
test_anomaly_scores = -model.decision_function(x_test)
iforest_boundary_test_predictions = (model.predict(x_test) == -1).astype(int)

platt_score_scaler = StandardScaler()
calibration_score_feature = platt_score_scaler.fit_transform(
    calibration_anomaly_scores.reshape(-1, 1)
)
platt_calibrator = LogisticRegression(
    solver="lbfgs",
    random_state=SEED,
)
platt_calibrator.fit(
    calibration_score_feature,
    y_calibration_hidden,
)
calibration_anomaly_probabilities = platt_calibrator.predict_proba(
    calibration_score_feature
)[:, 1]
test_anomaly_probabilities = platt_calibrator.predict_proba(
    platt_score_scaler.transform(test_anomaly_scores.reshape(-1, 1))
)[:, 1]

# One global threshold is selected across all calibration anomalies. The small
# per-family supports are never used to tune separate operational thresholds.
global_precision_curve, global_recall_curve, global_threshold_candidates = (
    precision_recall_curve(
        y_calibration_hidden,
        calibration_anomaly_probabilities,
    )
)
global_f1_curve = np.divide(
    2.0 * global_precision_curve[:-1] * global_recall_curve[:-1],
    global_precision_curve[:-1] + global_recall_curve[:-1],
    out=np.zeros_like(global_threshold_candidates),
    where=(global_precision_curve[:-1] + global_recall_curve[:-1]) > 0,
)
global_best_candidates = np.flatnonzero(
    np.isclose(global_f1_curve, np.max(global_f1_curve))
)
global_best_index = int(
    max(
        global_best_candidates,
        key=lambda index: (
            global_recall_curve[index],
            global_precision_curve[index],
            global_threshold_candidates[index],
        ),
    )
)
global_probability_threshold = float(
    global_threshold_candidates[global_best_index]
)
global_calibration_predictions = (
    calibration_anomaly_probabilities >= global_probability_threshold
).astype(int)
global_test_predictions = (
    test_anomaly_probabilities >= global_probability_threshold
).astype(int)

# %% [markdown]
# ## 9. Evaluation finale et qualite de calibration
#
# Les metriques de discrimination utilisent le score brut monotone. Brier,
# log-loss et la courbe de calibration evaluent la probabilite Platt sur le test
# intact. Cette probabilite reste conditionnelle au benchmark synthetique et a
# sa prevalence imposee de 10 %.

# %%
roc_auc = float(roc_auc_score(y_test_hidden, test_anomaly_scores))
pr_auc = float(average_precision_score(y_test_hidden, test_anomaly_scores))
calibrated_roc_auc = float(
    roc_auc_score(y_test_hidden, test_anomaly_probabilities)
)
calibrated_pr_auc = float(
    average_precision_score(y_test_hidden, test_anomaly_probabilities)
)
def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute equal-width expected calibration error."""

    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(probabilities, boundaries[1:-1], right=True)
    error = 0.0
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        if not np.any(mask):
            continue
        observed = float(np.mean(labels[mask]))
        predicted = float(np.mean(probabilities[mask]))
        error += float(np.mean(mask)) * abs(observed - predicted)
    return error


def _classification_summary(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    """Return precision, recall and F1 for binary diagnostic predictions."""

    precision_value, recall_value, f1_value, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )
    return {
        "precision": round(float(precision_value), 6),
        "recall": round(float(recall_value), 6),
        "f1": round(float(f1_value), 6),
    }


global_calibration_threshold_metrics = _classification_summary(
    y_calibration_hidden,
    global_calibration_predictions,
)
global_test_threshold_metrics = _classification_summary(
    y_test_hidden,
    global_test_predictions,
)
iforest_boundary_test_metrics = _classification_summary(
    y_test_hidden,
    iforest_boundary_test_predictions,
)
global_test_confusion = confusion_matrix(
    y_test_hidden,
    global_test_predictions,
    labels=[0, 1],
)
iforest_boundary_test_confusion = confusion_matrix(
    y_test_hidden,
    iforest_boundary_test_predictions,
    labels=[0, 1],
)


observed_rate, mean_predicted_probability = calibration_curve(
    y_test_hidden,
    test_anomaly_probabilities,
    n_bins=8,
    strategy="quantile",
)
calibration_metrics = {
    "method": "Platt scaling with sklearn LogisticRegression",
    "fit_scope": "calibration groups only",
    "fit_support": {
        "rows": len(calibration_rows),
        "anomalies": int(y_calibration_hidden.sum()),
        "anomalies_per_family": 3,
    },
    "evaluation_scope": {
        "rows": len(test_rows),
        "anomalies": int(y_test_hidden.sum()),
        "normal_rows": int(np.sum(y_test_hidden == 0)),
    },
    "interpretation": (
        "probability of synthetic anomaly membership under the experiment's "
        "assumed 10% prevalence; not probability of proven fraud"
    ),
    "brier_score": round(
        float(brier_score_loss(y_test_hidden, test_anomaly_probabilities)), 6
    ),
    "log_loss": round(
        float(log_loss(y_test_hidden, test_anomaly_probabilities, labels=[0, 1])),
        6,
    ),
    "expected_calibration_error_10_bins": round(
        expected_calibration_error(y_test_hidden, test_anomaly_probabilities), 6
    ),
    "roc_auc_calibrated_probability": round(calibrated_roc_auc, 6),
    "pr_auc_calibrated_probability": round(calibrated_pr_auc, 6),
    "platt_coefficient_on_standardized_score": round(
        float(platt_calibrator.coef_[0, 0]), 6
    ),
    "platt_intercept": round(float(platt_calibrator.intercept_[0]), 6),
    "test_probability_summary": {
        "mean": round(float(np.mean(test_anomaly_probabilities)), 6),
        "median": round(float(np.median(test_anomaly_probabilities)), 6),
        "min": round(float(np.min(test_anomaly_probabilities)), 6),
        "max": round(float(np.max(test_anomaly_probabilities)), 6),
    },
    "quantile_calibration_curve": [
        {
            "mean_predicted_probability": round(float(predicted), 6),
            "observed_anomaly_rate": round(float(observed), 6),
        }
        for predicted, observed in zip(
            mean_predicted_probability,
            observed_rate,
            strict=True,
        )
    ],
}

global_recall_by_pattern: dict[str, float | None] = {}
iforest_boundary_recall_by_pattern: dict[str, float | None] = {}
score_distribution_by_pattern: dict[str, dict[str, float | int]] = {}
for pattern in ("normal", *ANOMALY_PATTERNS):
    indices = [
        index
        for index, row in enumerate(test_rows)
        if row["anomaly_pattern"] == pattern
    ]
    if indices:
        pattern_scores = test_anomaly_scores[indices]
        pattern_probabilities = test_anomaly_probabilities[indices]
        score_distribution_by_pattern[pattern] = {
            "count": len(indices),
            "raw_score": {
                "mean": round(float(np.mean(pattern_scores)), 6),
                "median": round(float(np.median(pattern_scores)), 6),
                "min": round(float(np.min(pattern_scores)), 6),
                "max": round(float(np.max(pattern_scores)), 6),
            },
            "calibrated_probability": {
                "mean": round(float(np.mean(pattern_probabilities)), 6),
                "median": round(float(np.median(pattern_probabilities)), 6),
                "min": round(float(np.min(pattern_probabilities)), 6),
                "max": round(float(np.max(pattern_probabilities)), 6),
            },
        }
    if pattern != "normal":
        global_recall_by_pattern[pattern] = (
            float(global_test_predictions[indices].mean()) if indices else None
        )
        iforest_boundary_recall_by_pattern[pattern] = (
            float(iforest_boundary_test_predictions[indices].mean())
            if indices
            else None
        )

false_positive_by_sector: dict[str, dict[str, float | int]] = {}
sector_to_indices: dict[str, list[int]] = defaultdict(list)
for index, row in enumerate(test_rows):
    if row["anomaly_true"] == 0:
        sector_to_indices[str(row["candidate_profile"].get("secteur", "unknown"))].append(index)
for sector, indices in sector_to_indices.items():
    false_positives = int(global_test_predictions[indices].sum())
    false_positive_by_sector[sector] = {
        "normal_test_rows": len(indices),
        "false_positives": false_positives,
        "rate": round(false_positives / len(indices), 6),
    }

metrics = {
    "score_performance_full_test": {
        "test_rows": len(test_rows),
        "test_anomalies": int(y_test_hidden.sum()),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "interpretation": "threshold-free ranking quality on the full test set",
    },
    "global_calibrated_threshold": {
        "probability_threshold": round(global_probability_threshold, 6),
        "percentage_for_display": round(global_probability_threshold * 100.0, 2),
        "selection_scope": {
            "calibration_rows": len(calibration_rows),
            "calibration_anomalies": int(y_calibration_hidden.sum()),
        },
        "selection_objective": "maximum global F1 on calibration PR curve",
        "calibration_metrics": global_calibration_threshold_metrics,
        "full_test_metrics": global_test_threshold_metrics,
        "full_test_confusion_matrix_tn_fp_fn_tp": {
            "tn": int(global_test_confusion[0, 0]),
            "fp": int(global_test_confusion[0, 1]),
            "fn": int(global_test_confusion[1, 0]),
            "tp": int(global_test_confusion[1, 1]),
        },
        "precision_recall_curve_calibration": [
            {
                "threshold": round(float(threshold_value), 6),
                "precision": round(float(precision_value), 6),
                "recall": round(float(recall_value), 6),
                "f1": round(float(f1_value), 6),
            }
            for threshold_value, precision_value, recall_value, f1_value in zip(
                global_threshold_candidates,
                global_precision_curve[:-1],
                global_recall_curve[:-1],
                global_f1_curve,
                strict=True,
            )
        ],
        "status": "single_shadow_threshold_no_automatic_decision",
    },
    "iforest_native_boundary_reference": {
        "full_test_metrics": iforest_boundary_test_metrics,
        "full_test_confusion_matrix_tn_fp_fn_tp": {
            "tn": int(iforest_boundary_test_confusion[0, 0]),
            "fp": int(iforest_boundary_test_confusion[0, 1]),
            "fn": int(iforest_boundary_test_confusion[1, 0]),
            "tp": int(iforest_boundary_test_confusion[1, 1]),
        },
        "purpose": "reference only; replaced by the calibrated global shadow threshold",
    },
    "recall_by_anomaly_pattern_at_global_threshold": {
        key: None if value is None else round(value, 6)
        for key, value in global_recall_by_pattern.items()
    },
    "recall_by_anomaly_pattern_at_iforest_native_boundary": {
        key: None if value is None else round(value, 6)
        for key, value in iforest_boundary_recall_by_pattern.items()
    },
    "score_distribution_by_pattern": score_distribution_by_pattern,
    "false_positive_rate_by_sector": dict(sorted(false_positive_by_sector.items())),
}
print(json.dumps(metrics, ensure_ascii=False, indent=2))
print(json.dumps(calibration_metrics, ensure_ascii=False, indent=2))

# %% [markdown]
# ## 10. Explicabilite locale SHAP des dossiers signales
#
# `TreeExplainer` decompose la sortie interne de l'ensemble d'arbres. Pour
# Isolation Forest, cette sortie evolue dans le sens oppose au score d'anomalie
# sklearn ; l'orientation est donc mesuree puis normalisee. Les contributions
# indiquees ci-dessous expliquent le **signal brut** et ne s'additionnent pas
# directement pour reconstruire la probabilite Platt post-hoc.

# %%
shap_explainer = shap.TreeExplainer(model)
raw_shap_values = np.asarray(
    shap_explainer.shap_values(x_test, check_additivity=False),
    dtype=np.float64,
)
if raw_shap_values.shape != x_test.shape:
    raise AssertionError(
        f"Unexpected SHAP matrix shape: {raw_shap_values.shape} != {x_test.shape}."
    )
shap_expected_value = float(np.asarray(shap_explainer.expected_value).reshape(-1)[0])
shap_reconstructed_output = shap_expected_value + raw_shap_values.sum(axis=1)
shap_output_correlation = float(
    np.corrcoef(shap_reconstructed_output, test_anomaly_scores)[0, 1]
)
shap_anomaly_orientation = 1.0 if shap_output_correlation >= 0 else -1.0
anomaly_oriented_shap_values = raw_shap_values * shap_anomaly_orientation


def _top_shap_factors(test_index: int, top_n: int = 3) -> list[dict[str, Any]]:
    """Return ranked local factors in a BASS-compatible factor-list shape."""

    contributions = anomaly_oriented_shap_values[test_index]
    top_indices = np.argsort(-np.abs(contributions))[:top_n]
    factors: list[dict[str, Any]] = []
    for rank, feature_index in enumerate(top_indices, start=1):
        contribution = float(contributions[feature_index])
        feature = FEATURE_NAMES[int(feature_index)]
        factors.append(
            {
                "rank": rank,
                "factor": feature,
                "label": FEATURE_DISPLAY_NAMES[feature],
                "observed_value": round(
                    float(x_test_raw[test_index, feature_index]), 6
                ),
                "shap_contribution_to_anomaly_signal": round(contribution, 6),
                "effect": (
                    "augmente_le_signal_d_anomalie"
                    if contribution > 0
                    else "reduit_le_signal_d_anomalie"
                ),
            }
        )
    return factors


flagged_case_explanations = [
    {
        "submission_id": str(test_rows[index]["submission_id"]),
        "candidate_id": str(test_rows[index]["candidate_profile"]["profil_id"]),
        "offer_id": str(test_rows[index]["offer"]["offer_id"]),
        "shadow_flag": True,
        "raw_anomaly_score": round(float(test_anomaly_scores[index]), 6),
        "calibrated_anomaly_probability": round(
            float(test_anomaly_probabilities[index]), 6
        ),
        "calibrated_anomaly_percentage": round(
            float(test_anomaly_probabilities[index] * 100.0), 2
        ),
        "synthetic_label_for_evaluation_only": int(y_test_hidden[index]),
        "synthetic_pattern_for_evaluation_only": str(
            test_rows[index]["anomaly_pattern"]
        ),
        "top_factors": _top_shap_factors(index),
    }
    for index in np.flatnonzero(global_test_predictions == 1)
]
flagged_explanations_by_submission = {
    case["submission_id"]: case for case in flagged_case_explanations
}
test_case_scores = [
    {
        "submission_id": str(row["submission_id"]),
        "candidate_id": str(row["candidate_profile"]["profil_id"]),
        "offer_id": str(row["offer"]["offer_id"]),
        "raw_anomaly_score": round(float(test_anomaly_scores[index]), 6),
        "calibrated_anomaly_probability": round(
            float(test_anomaly_probabilities[index]), 6
        ),
        "calibrated_anomaly_percentage": round(
            float(test_anomaly_probabilities[index] * 100.0), 2
        ),
        "shadow_flag": bool(global_test_predictions[index]),
        "synthetic_label_for_evaluation_only": int(y_test_hidden[index]),
        "synthetic_pattern_for_evaluation_only": str(row["anomaly_pattern"]),
        "top_factors_if_flagged": flagged_explanations_by_submission.get(
            str(row["submission_id"]), {}
        ).get("top_factors", []),
    }
    for index, row in enumerate(test_rows)
]
shap_summary = {
    "library": f"shap {shap.__version__}",
    "explainer": "shap.TreeExplainer",
    "explained_output": "IsolationForest tree ensemble raw output",
    "explanation_schema": "ranked_factors_v1_compatible_with_bass_style",
    "orientation_to_larger_is_more_anomalous": (
        "unchanged" if shap_anomaly_orientation > 0 else "sign_inverted"
    ),
    "correlation_reconstructed_output_vs_anomaly_score": round(
        shap_output_correlation, 6
    ),
    "flagged_test_cases_explained": len(flagged_case_explanations),
    "top_factors_per_case": 3,
    "probability_additivity_warning": (
        "SHAP values explain the raw tree output, not the post-hoc Platt probability."
    ),
}
print(json.dumps(shap_summary, ensure_ascii=False, indent=2))

# %% [markdown]
# ## 11. Diagnostic exploratoire par famille au seuil global unique
#
# Aucun seuil n'est ajuste par famille : trois exemples de calibration par type
# ne suffisent pas. Chaque famille est seulement observee sur test avec le meme
# seuil global ajuste sur les 15 anomalies de calibration agregees. Les F1 par
# type restent des signaux preliminaires, non actionnables en l'etat.

# %%
def _pattern_subset(
    rows: Sequence[Mapping[str, Any]],
    probabilities: np.ndarray,
    pattern: str,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.asarray(
        [
            index
            for index, row in enumerate(rows)
            if row["anomaly_pattern"] in ("normal", pattern)
        ],
        dtype=int,
    )
    labels = np.asarray(
        [int(rows[index]["anomaly_pattern"] == pattern) for index in indices],
        dtype=int,
    )
    return labels, probabilities[indices]


def _pattern_diagnostic(pattern: str) -> dict[str, Any]:
    """Evaluate one anomaly family without tuning a family-specific threshold."""

    test_labels, test_probabilities = _pattern_subset(
        test_rows,
        test_anomaly_probabilities,
        pattern,
    )
    test_predictions_at_global_threshold = (
        test_probabilities >= global_probability_threshold
    ).astype(int)
    pattern_probabilities = np.asarray(
        [
            test_anomaly_probabilities[index]
            for index, row in enumerate(test_rows)
            if row["anomaly_pattern"] == pattern
        ],
        dtype=float,
    )
    return {
        "threshold_used": round(global_probability_threshold, 6),
        "threshold_source": "single global threshold fitted on all calibration anomalies",
        "calibration_pattern_support_not_used_for_tuning": int(
            sum(
                row["anomaly_pattern"] == pattern
                for row in calibration_rows
            )
        ),
        "test_support": {
            "normal": int(np.sum(test_labels == 0)),
            "pattern": int(np.sum(test_labels == 1)),
        },
        "test_metrics_at_global_threshold": _classification_summary(
            test_labels,
            test_predictions_at_global_threshold,
        ),
        "pattern_probability_summary": {
            "mean": round(float(np.mean(pattern_probabilities)), 6),
            "min": round(float(np.min(pattern_probabilities)), 6),
            "max": round(float(np.max(pattern_probabilities)), 6),
        },
        "status": "exploratory_non_actionable_insufficient_per_type_calibration_data",
    }


per_pattern_diagnostics_at_global_threshold = {
    pattern: _pattern_diagnostic(pattern) for pattern in ANOMALY_PATTERNS
}
print(
    json.dumps(
        {
            pattern: {
                "global_threshold": values["threshold_used"],
                "calibration_pattern_support": values[
                    "calibration_pattern_support_not_used_for_tuning"
                ],
                "test": values["test_metrics_at_global_threshold"],
            }
            for pattern, values in per_pattern_diagnostics_at_global_threshold.items()
        },
        ensure_ascii=False,
        indent=2,
    )
)

# %% [markdown]
# ## 12. Export reproductible

# %%
dataset_path = OUTPUT_DIR / "dataset_submission_anomaly_training.json"
artifact_path = OUTPUT_DIR / "isolation_forest_submission_v2.pkl"
report_path = OUTPUT_DIR / "submission_anomaly_training_report.json"
case_explanations_path = OUTPUT_DIR / "submission_anomaly_case_explanations.json"
methodology_path = OUTPUT_DIR / "submission_anomaly_methodology_summary.txt"

with dataset_path.open("w", encoding="utf-8") as handle:
    json.dump(dataset_rows, handle, ensure_ascii=False, indent=2)

artifact = {
    "model": model,
    "scaler": scaler,
    "platt_score_scaler": platt_score_scaler,
    "platt_calibrator": platt_calibrator,
    "text_vectorizer": text_vectorizer,
    "feature_names": FEATURE_NAMES,
    "feature_display_names": FEATURE_DISPLAY_NAMES,
    "employee_imputation": employee_imputation,
    "revenue_imputation": revenue_imputation,
    "category_employee_stats": category_employee_stats,
    "schema_version": "submission-anomaly-iforest-v2-calibrated-shadow",
    "seed": SEED,
    "score_definition": "negative decision_function; larger means more anomalous",
    "probability_definition": (
        "Platt-calibrated probability of synthetic anomaly membership under "
        "the experiment prevalence; never probability of proven fraud"
    ),
    "global_probability_threshold": global_probability_threshold,
    "decision_boundary": (
        "single Platt-calibrated global threshold selected on all calibration anomalies"
    ),
    "native_iforest_boundary": "retained for evaluation reference only",
}
joblib.dump(artifact, artifact_path)

with case_explanations_path.open("w", encoding="utf-8") as handle:
    json.dump(
        {
            "mode": "shadow_only",
            "shap_summary": shap_summary,
            "cases": flagged_case_explanations,
        },
        handle,
        ensure_ascii=False,
        indent=2,
    )

report = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "experiment_name": "isolation_forest_submission_anomaly_shadow",
    "terminology": "anomalie de candidature; jamais fraude prouvee",
    "assumptions": EXPERIMENT_ASSUMPTIONS,
    "observed_platform_audit_not_used_for_training": {
        "offers": 27,
        "submissions": 8,
        "distinct_submission_offers": 6,
        "distinct_applicants": 4,
        "complete_submissions": 0,
    },
    "reference_data": {
        "path": str(reference_path),
        **cleaning_summary,
        "reference_boundary": "90 staged synthetic templates, not real enterprises",
    },
    "split_protocol": {
        "name": "triple_group_holdout_candidate_and_offer",
        "candidate_group_stratification": "sector-preserving three-way split",
        "train_rows": len(train_rows),
        "calibration_rows": len(calibration_rows),
        "test_rows": len(test_rows),
        "train_candidate_groups": len(train_identity["candidate_ids"]),
        "calibration_candidate_groups": len(calibration_identity["candidate_ids"]),
        "test_candidate_groups": len(test_identity["candidate_ids"]),
        "train_offer_groups": len(train_identity["offer_ids"]),
        "calibration_offer_groups": len(calibration_identity["offer_ids"]),
        "test_offer_groups": len(test_identity["offer_ids"]),
        "pairwise_overlap_counts": {
            comparison: {
                key: len(value) for key, value in overlaps.items()
            }
            for comparison, overlaps in leakage_checks.items()
        },
        "preprocessing_fit_scope": "train groups only",
        "isolation_forest_fit_scope": "train groups only without labels",
        "platt_and_threshold_fit_scope": "calibration groups only",
        "final_metrics_scope": "untouched test groups only",
    },
    "dataset": {
        "rows": len(dataset_rows),
        "offers": len(offers),
        "anomaly_rows": int(sum(row["anomaly_true"] for row in dataset_rows)),
        "patterns": dict(Counter(row["anomaly_pattern"] for row in dataset_rows)),
        "patterns_by_split": {
            split: dict(
                Counter(
                    row["anomaly_pattern"]
                    for row in dataset_rows
                    if row["split"] == split
                )
            )
            for split in ("train", "calibration", "test")
        },
    },
    "feature_names": FEATURE_NAMES,
    "feature_display_names": FEATURE_DISPLAY_NAMES,
    "model": {
        "class": "sklearn.ensemble.IsolationForest",
        "n_estimators": 400,
        "contamination": ANOMALY_FRACTION,
        "seed": SEED,
    },
    "metrics": metrics,
    "score_calibration": calibration_metrics,
    "evidence_strength": {
        "global_score": {
            "status": "supported_within_synthetic_benchmark",
            "test_rows": len(test_rows),
            "test_anomalies": int(y_test_hidden.sum()),
            "statement": (
                "Global discrimination and calibration metrics use the complete "
                "held-out test set; they do not use per-family thresholds."
            ),
        },
        "per_pattern_granularity": {
            "status": "exploratory_non_actionable",
            "calibration_examples_per_pattern": 3,
            "test_examples_per_pattern": 6,
            "statement": (
                "No family-specific threshold is estimated because three "
                "calibration examples cannot support reliable calibration."
            ),
        },
    },
    "local_explainability": {
        **shap_summary,
        "flagged_cases": flagged_case_explanations,
    },
    "calibrated_test_case_scores": test_case_scores,
    "per_pattern_diagnostics_at_global_threshold": (
        per_pattern_diagnostics_at_global_threshold
    ),
    "shadow_mode_policy": {
        "automatic_decision": False,
        "automatic_rejection": False,
        "automatic_status_change": False,
        "allowed_effect": "journalisation and human-review information only",
    },
    "limits": [
        "Synthetic volume and anomaly prevalence are assumed, not observed.",
        "Injected labels encode designed anomalies, not proven fraud.",
        "Metrics measure recovery of synthetic patterns only.",
        "Impossible values must be blocked by deterministic validation before scoring.",
        "Calibrated probabilities inherit the synthetic 10% prevalence assumption.",
        "No per-pattern threshold is estimated: three calibration examples per family are insufficient.",
        "Per-pattern F1 values are exploratory diagnostics at the single global threshold.",
        "SHAP explains the tree output, not the post-hoc calibrated probability.",
        "No automated rejection is authorized; deployment remains shadow-only.",
    ],
}
with report_path.open("w", encoding="utf-8") as handle:
    json.dump(report, handle, ensure_ascii=False, indent=2)

methodology = f"""Isolation Forest - detection d'anomalies de candidature

Unite d'analyse
----------------
Une ligne correspond a un triplet: entreprise candidate + offre + dossier.

Hypothese synthetique
---------------------
Le benchmark comporte {N_APPLICATIONS} candidatures et {N_OFFERS} offres. Ce
volume est un choix experimental arbitraire et ne represente pas une frequence
observee sur la plateforme ou sur le marche marocain.

Protocole anti-fuite
--------------------
Les groupes d'entreprises candidates et les groupes d'offres sont disjoints
entre train, calibration et test. Tous les chevauchements candidats, offres et
paires sont nuls. Le TF-IDF, les imputations, le scaler, les statistiques de
taille et Isolation Forest sont ajustes uniquement sur train. Le calibrateur
Platt et un seuil global unique sont ajustes sur les 150 dossiers de calibration,
dont 15 anomalies agregees. Test reste intact.

Evaluation synthetique
----------------------
ROC-AUC du score sur test complet (n=300, anomalies=30): {metrics['score_performance_full_test']['roc_auc']}
PR-AUC du score sur test complet: {metrics['score_performance_full_test']['pr_auc']}
Seuil global calibre: {metrics['global_calibrated_threshold']['probability_threshold']}
Precision au seuil global sur test: {metrics['global_calibrated_threshold']['full_test_metrics']['precision']}
Recall au seuil global sur test: {metrics['global_calibrated_threshold']['full_test_metrics']['recall']}
F1 au seuil global sur test: {metrics['global_calibrated_threshold']['full_test_metrics']['f1']}
Brier score (probabilites Platt): {calibration_metrics['brier_score']}
Log-loss (probabilites Platt): {calibration_metrics['log_loss']}

Explicabilite et seuils
-----------------------
{len(flagged_case_explanations)} dossiers test signales disposent de trois
facteurs SHAP classes. Aucun seuil n'est ajuste par famille. Les F1 par type
utilisent le meme seuil global et restent des diagnostics exploratoires, car
chaque famille ne contient que 3 exemples en calibration et 6 en test.

Interpretation
--------------
Le score indique une atypicite statistique, jamais une fraude prouvee. Il ne
remplace ni les validations deterministes, ni la decision humaine. Les metriques
ne valent que pour les anomalies artificielles definies dans cette experience.
La probabilite calibree signifie appartenance a ces anomalies synthetiques sous
la prevalence imposee de 10 %, et non probabilite de fraude.

Le score global est evalue sur 300 dossiers test, dont 30 anomalies. Cette base
est plus robuste pour l'experience synthetique que la granularite par famille,
mais elle ne constitue pas encore une validation externe sur donnees reelles.
"""
methodology_path.write_text(methodology, encoding="utf-8")

print(
    json.dumps(
        {
            "dataset": str(dataset_path.resolve()),
            "artifact": str(artifact_path.resolve()),
            "report": str(report_path.resolve()),
            "case_explanations": str(case_explanations_path.resolve()),
            "methodology": str(methodology_path.resolve()),
        },
        ensure_ascii=False,
        indent=2,
    )
)

# %% [markdown]
# ## 13. Verification du rechargement

# %%
reloaded = joblib.load(artifact_path)
reloaded_scores = -reloaded["model"].decision_function(
    reloaded["scaler"].transform(x_test_raw)
)
if not np.allclose(reloaded_scores, test_anomaly_scores):
    raise AssertionError("Reloaded artifact does not reproduce test scores.")
reloaded_probabilities = reloaded["platt_calibrator"].predict_proba(
    reloaded["platt_score_scaler"].transform(reloaded_scores.reshape(-1, 1))
)[:, 1]
if not np.allclose(reloaded_probabilities, test_anomaly_probabilities):
    raise AssertionError("Reloaded artifact does not reproduce calibrated probabilities.")
if reloaded["feature_names"] != FEATURE_NAMES:
    raise AssertionError("Reloaded feature contract differs from training.")
print("Reload check: OK")

# %% [markdown]
# ## Conclusion
#
# Cette experience valide uniquement la chaine technique de generation,
# feature engineering, entrainement non supervise et evaluation sans fuite.
# Une integration future devra rester en shadow mode dans
# `_model_risk_signal`, conserver les regles explicables actuelles et mesurer
# les faux positifs sur des candidatures reelles annotees avant toute influence
# sur une decision metier.
