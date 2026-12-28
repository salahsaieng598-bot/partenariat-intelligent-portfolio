"""Apply the C3 business-rule elimination layer for Matching.

This module implements the hard filters that run after C1 and C2 retrieval:
- company status must be active
- requested partnership type must be compatible with the profile
- operating zones must be compatible
- company size must be reasonably balanced for the requested partnership
- availability must not be explicitly marked as unavailable

Unlike C1 and C2, C3 does not rank candidates. It only decides whether a profile
survives the business constraints before RRF fusion.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Final

logger = logging.getLogger(__name__)

MIN_CONFIDENCE: Final[float] = 0.70
GENERIC_PARTNERSHIP_TYPE: Final[str] = "generique"
MAGHREB_ZONE: Final[str] = "maghreb"
MOROCCO_COUNTRY_ALIASES: Final[set[str]] = {
    "maroc",
    "morocco",
    "royaume du maroc",
}
MOROCCAN_LOCAL_ZONES: Final[set[str]] = {
    "tanger",
    "tetouan",
    "rabat",
    "casablanca",
    "fes",
    "meknes",
    "marrakech",
    "agadir",
    "oujda",
    "tanger tetouan al hoceima",
}
PARTNERSHIP_SIZE_THRESHOLDS: Final[dict[str, float]] = {
    "sous-traitant": 0.05,
    "distributeur": 0.10,
    "integrateur": 0.10,
    "fournisseur": 0.10,
    "co-fabricant": 0.20,
    "partenaire technologique": 0.10,
    GENERIC_PARTNERSHIP_TYPE: 0.10,
}
ZONE_COMPATIBILITY_MAP: Final[dict[str, set[str]]] = {
    # This is a starter business-compatibility map for v1, not a full geographic ontology.
    "tanger": {"tetouan"},
    "tetouan": {"tanger"},
    "casablanca": {"rabat"},
    "rabat": {"casablanca"},
    "fes": {"meknes"},
    "meknes": {"fes"},
    "marrakech": {"agadir"},
    "agadir": {"marrakech"},
}
SIZE_CATEGORY_REFERENCE: Final[dict[str, int]] = {
    # Representative headcount anchors used when the offer size is categorical.
    "tpe": 5,
    "pme": 50,
    "eti": 250,
    "ge": 500,
}
REVENUE_MULTIPLIERS: Final[dict[str, int]] = {
    "k": 1_000,
    "m": 1_000_000,
    "mn": 1_000_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "milliard": 1_000_000_000,
    "milliards": 1_000_000_000,
    "bn": 1_000_000_000,
}


@dataclass(slots=True)
class C3Decision:
    """Decision returned by the C3 layer for one profile."""

    profil_id: str
    org: str
    passed_c3: bool
    raison_c3: str


class MatchingBusinessRules:
    """Hard business filters applied to Matching candidates."""

    def evaluate_profile(
        self,
        profile: dict[str, Any],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> C3Decision:
        """Evaluate one profile against the business rules of the offer.

        Args:
            profile: One company profile following the Matching schema.
            entites_offre: NER entities extracted from the structured offer requirements.
        Returns:
            A C3Decision explaining whether the profile passed or was eliminated.
        """
        profil_id = str(profile.get("profil_id", ""))
        org = str(profile.get("org", ""))

        if not self._status_is_active(profile):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="statut_inactif",
            )

        if not self._partnership_type_is_compatible(profile, entites_offre):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="type_partenariat_incompatible",
            )

        if not self._zones_are_compatible(profile, entites_offre):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="zone_incompatible",
            )

        if not self._certifications_are_compatible(profile, entites_offre):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="certification_requise_absente",
            )

        if not self._sizes_are_compatible(profile, entites_offre):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="taille_trop_asymetrique",
            )

        if not self._availability_is_compatible(profile):
            return C3Decision(
                profil_id=profil_id,
                org=org,
                passed_c3=False,
                raison_c3="profil_indisponible",
            )

        return C3Decision(
            profil_id=profil_id,
            org=org,
            passed_c3=True,
            raison_c3="ok",
        )

    def filter_profiles(
        self,
        profiles: list[dict[str, Any]],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> list[C3Decision]:
        """Evaluate a batch of profiles and keep one decision per profile.

        Args:
            profiles: Profiles to evaluate after retrieval.
            entites_offre: NER entities extracted from the offer.
        Returns:
            One C3Decision per profile, preserving the input order.
        """
        return [self.evaluate_profile(profile, entites_offre) for profile in profiles]

    @staticmethod
    def _status_is_active(profile: dict[str, Any]) -> bool:
        """Return True only for profiles explicitly marked as active."""
        return MatchingBusinessRules._normalize_text(profile.get("statut", "")) == "actif"

    def _partnership_type_is_compatible(
        self,
        profile: dict[str, Any],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> bool:
        """Check whether the requested partnership type exists on the candidate profile.

        If the offer does not contain a usable partnership-type entity, we let the
        profile pass because C3 should not eliminate a candidate on missing evidence.
        """
        requested_types = self._extract_normalized_entities(entites_offre, "partenaire")
        if not requested_types:
            return True

        profile_types = {
            self._normalize_partnership_type(partnership_type)
            for partnership_type in profile.get("types_partenariat", [])
            if self._normalize_partnership_type(partnership_type)
        }
        if not profile_types:
            return False

        return any(requested_type in profile_types for requested_type in requested_types)

    def _zones_are_compatible(
        self,
        profile: dict[str, Any],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> bool:
        """Check geographic compatibility between the offer and the candidate profile.

        The logic is intentionally conservative:
        - direct overlap passes
        - `Maghreb` acts as a broad regional coverage marker
        - a small explicit compatibility map handles nearby business corridors
        """
        offer_zones = set(self._extract_normalized_entities(entites_offre, "zone"))
        if not offer_zones:
            return True

        profile_zones = {
            self._normalize_zone(zone)
            for zone in profile.get("zones", [])
            if self._normalize_zone(zone)
        }
        if not profile_zones:
            return False

        if self._requires_moroccan_local_presence(offer_zones) and self._is_known_foreign_profile(profile):
            return False

        if MAGHREB_ZONE in offer_zones or MAGHREB_ZONE in profile_zones:
            return True

        if offer_zones & profile_zones:
            return True

        for offer_zone in offer_zones:
            compatible_zones = ZONE_COMPATIBILITY_MAP.get(offer_zone, set())
            if profile_zones & compatible_zones:
                return True

        return False

    def _requires_moroccan_local_presence(self, offer_zones: set[str]) -> bool:
        """Return True when the offer explicitly targets Moroccan local zones only."""
        return bool(offer_zones) and all(zone in MOROCCAN_LOCAL_ZONES for zone in offer_zones)

    def _is_known_foreign_profile(self, profile: dict[str, Any]) -> bool:
        """Return True only when the profile carries an explicit non-Moroccan country."""
        # Curated Matching/GNN fixtures use the French `pays` key, while some
        # account projections and legacy tests use `country`.
        raw_country = profile.get("pays") or profile.get("country") or ""
        normalized_country = self._normalize_text(raw_country)
        if not normalized_country:
            return False
        return normalized_country not in MOROCCO_COUNTRY_ALIASES

    def _sizes_are_compatible(
        self,
        profile: dict[str, Any],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> bool:
        """Check whether the company size is balanced enough for the partnership type.

        We only eliminate on size when the offer provides a usable size reference.
        This avoids false eliminations when NER did not extract a trustworthy size clue.
        """
        size_reference = self._extract_offer_size_reference(entites_offre)
        if size_reference is None:
            return True

        partnership_type = self._resolve_primary_partnership_type(entites_offre)
        threshold = PARTNERSHIP_SIZE_THRESHOLDS.get(
            partnership_type,
            PARTNERSHIP_SIZE_THRESHOLDS[GENERIC_PARTNERSHIP_TYPE],
        )

        metric, offer_value = size_reference
        profile_value = self._extract_profile_size_value(profile, metric)
        if profile_value <= 0:
            return False

        ratio = min(offer_value, profile_value) / max(offer_value, profile_value)
        return ratio >= threshold

    def _certifications_are_compatible(
        self,
        profile: dict[str, Any],
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> bool:
        """Require every explicit high-confidence certification requirement.

        Missing offer evidence keeps the filter inactive. Once the offer states a
        requirement, however, C3 treats it as a hard eligibility constraint rather
        than a ranking preference.
        """
        required: set[str] = set()
        for entity in entites_offre.get("certif", []):
            try:
                score = float(entity.get("score", 0.0))
            except (TypeError, ValueError):
                score = 0.0
            if score < MIN_CONFIDENCE:
                continue
            required.update(self._normalize_certification_values(entity.get("valeur", "")))
        if not required:
            return True

        candidate: set[str] = set()
        for certification in profile.get("certifications", []):
            candidate.update(self._normalize_certification_values(certification))
        return required.issubset(candidate)

    @staticmethod
    def _availability_is_compatible(profile: dict[str, Any]) -> bool:
        """Apply the availability rule with a v1-safe fallback for missing fields.

        The current fixture schema does not systematically include `disponibilite`.
        To stay compatible with the agreed v1 schema, we only eliminate when the
        field exists and explicitly says the profile is unavailable.
        """
        availability = MatchingBusinessRules._normalize_text(profile.get("disponibilite", ""))
        if not availability:
            return True
        return availability != "indisponible"

    def _resolve_primary_partnership_type(
        self,
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> str:
        """Resolve the first usable partnership type, or fall back to the generic one."""
        normalized_types = self._extract_normalized_entities(entites_offre, "partenaire")
        if not normalized_types:
            return GENERIC_PARTNERSHIP_TYPE
        return self._normalize_partnership_type(normalized_types[0]) or GENERIC_PARTNERSHIP_TYPE

    def _extract_offer_size_reference(
        self,
        entites_offre: dict[str, list[dict[str, Any]]],
    ) -> tuple[str, float] | None:
        """Parse the first high-confidence size hint from the offer.

        The offer may express size as headcount, revenue, or a category like PME.
        We convert the text into one comparable numeric reference so C3 can apply
        the asymmetry thresholds in a deterministic way.
        """
        for entity in entites_offre.get("taille", []):
            score = float(entity.get("score", 0.0))
            if score < MIN_CONFIDENCE:
                continue

            raw_value = str(entity.get("valeur", "")).strip()
            if not raw_value:
                continue

            parsed_reference = self._parse_size_text(raw_value)
            if parsed_reference is not None:
                return parsed_reference

        return None

    def _extract_profile_size_value(self, profile: dict[str, Any], metric: str) -> float:
        """Extract the profile size value using the same metric as the offer reference."""
        taille = profile.get("taille", {})
        if not isinstance(taille, dict):
            return 0.0

        if metric == "ca_mad":
            revenue_value = float(taille.get("ca_mad", 0) or 0)
            if revenue_value > 0:
                return revenue_value

        effectif_value = float(taille.get("effectif", 0) or 0)
        if effectif_value > 0:
            return effectif_value

        # When the numeric fields are missing, the categorical size still provides a
        # fallback anchor that is better than eliminating blindly.
        category_value = self._normalize_text(taille.get("categorie", ""))
        return float(SIZE_CATEGORY_REFERENCE.get(category_value, 0))

    def _extract_normalized_entities(
        self,
        entites_offre: dict[str, list[dict[str, Any]]],
        entity_type: str,
    ) -> list[str]:
        """Return only high-confidence, normalized entity values for one entity family."""
        values: list[str] = []
        for entity in entites_offre.get(entity_type, []):
            score = float(entity.get("score", 0.0))
            if score < MIN_CONFIDENCE:
                continue

            if entity_type == "zone":
                for zone_value in self._normalize_zone_values(entity.get("valeur", "")):
                    if zone_value not in values:
                        values.append(zone_value)
                continue

            normalized_value = self._normalize_entity_value(entity_type, entity.get("valeur", ""))
            if normalized_value:
                values.append(normalized_value)

        return values

    def _normalize_entity_value(self, entity_type: str, value: Any) -> str:
        """Normalize an entity value according to its semantic family."""
        if entity_type == "partenaire":
            return self._normalize_partnership_type(value)
        if entity_type == "zone":
            return self._normalize_zone(value)
        return self._normalize_text(value)

    @staticmethod
    def _normalize_zone(value: Any) -> str:
        """Normalize a zone label so comparisons stay accent-insensitive."""
        return MatchingBusinessRules._normalize_text(value)

    @staticmethod
    def _normalize_zone_values(value: Any) -> list[str]:
        """Normalize one zone field and split explicit multi-zone enumerations."""
        normalized = MatchingBusinessRules._normalize_zone(value)
        if not normalized:
            return []
        parts = re.split(r"\s+(?:et|and)\s+|[,;/|]+", normalized)
        return [part.strip() for part in parts if part.strip()]

    @staticmethod
    def _normalize_partnership_type(value: Any) -> str:
        """Map textual partnership expressions to a canonical Matching label."""
        normalized = MatchingBusinessRules._normalize_text(value)
        if not normalized:
            return ""

        normalized_spaced = normalized.replace("-", " ")

        if "sous" in normalized_spaced and "trait" in normalized_spaced:
            return "sous-traitant"
        # "revendeur" / "revente" / "reseller" are common offer-side phrasings for a
        # reseller, which maps to the canonical "distributeur" type. Without this the
        # requested type matches no candidate and C3 eliminates everyone.
        if (
            "revendeur" in normalized_spaced
            or "revente" in normalized_spaced
            or "reseller" in normalized_spaced
        ):
            return "distributeur"
        if "distributeur" in normalized_spaced or "distribution" in normalized_spaced:
            return "distributeur"
        # Candidate profiles express this role through variants such as
        # `integration`, `integration industrielle` or `integrateurs`. They all
        # represent the same partner family for the C3 eligibility comparison.
        if "integrat" in normalized_spaced:
            return "integrateur"
        if "co production" in normalized_spaced or "coproduction" in normalized_spaced:
            return "co-fabricant"
        if "co fabrication" in normalized_spaced or "cofabrication" in normalized_spaced:
            return "co-fabricant"
        if "co fabricant" in normalized_spaced:
            return "co-fabricant"
        if "co-fabricant" in normalized:
            return "co-fabricant"
        if "innovation" in normalized_spaced or "technolog" in normalized_spaced or "r d" in normalized_spaced:
            return "partenaire technologique"
        if "joint venture" in normalized_spaced or "joint-venture" in normalized:
            return "joint-venture"
        if "commercial" in normalized_spaced:
            return "partenaire commercial"
        if "import" in normalized_spaced:
            return "importateur"
        if "export" in normalized_spaced:
            return "exportateur"
        if "fourn" in normalized_spaced:
            return "fournisseur"
        return normalized

    @classmethod
    def _normalize_certification_values(cls, value: Any) -> set[str]:
        """Normalize certification labels and salvage values polluted by prose."""
        raw_value = str(value or "").strip()
        if not raw_value:
            return set()
        raw_value = re.split(r"\bconfidentialit", raw_value, maxsplit=1, flags=re.IGNORECASE)[0]
        normalized_value = cls._normalize_text(raw_value)
        if not normalized_value or normalized_value.startswith(
            ("aucune", "none", "sans certification", "pas de certification")
        ):
            return set()

        iso_labels = re.findall(
            r"\biso(?:\s*/\s*iec)?\s*[-:]?\s*\d{4,5}(?::\d{4})?\b",
            raw_value,
            flags=re.IGNORECASE,
        )
        normalized_labels = {cls._normalize_text(label) for label in iso_labels}
        for fragment in re.split(r"[,;|\n]+|\s+(?:et|and)\s+", raw_value):
            cleaned = re.sub(
                r"\s+(?:requise?|obligatoire|souhaitee?)s?\s*$",
                "",
                fragment,
                flags=re.IGNORECASE,
            )
            label = cls._normalize_text(cleaned)
            if label and not re.search(r"\biso\b", label) and len(label.split()) <= 8:
                normalized_labels.add(label)
        return {label for label in normalized_labels if label}

    def _parse_size_text(self, raw_value: str) -> tuple[str, float] | None:
        """Parse one free-text size expression into a comparable numeric value."""
        normalized = self._normalize_text(raw_value)
        if not normalized:
            return None

        # If the text clearly refers to revenue or MAD amounts, we prefer a revenue
        # comparison because that is closer to the business asymmetry rule supplied.
        revenue_value = self._parse_revenue_value(normalized)
        if revenue_value is not None:
            return ("ca_mad", revenue_value)

        range_match = re.search(r"(\d+)\s*[-/]\s*(\d+)", normalized)
        if range_match:
            lower_bound = int(range_match.group(1))
            upper_bound = int(range_match.group(2))
            midpoint = (lower_bound + upper_bound) / 2
            return ("effectif", midpoint)

        plus_match = re.search(r"(\d+)\s*\+", normalized)
        if plus_match:
            return ("effectif", float(plus_match.group(1)))

        number_match = re.search(r"\d+(?:[.,]\d+)?", normalized)
        if number_match:
            return ("effectif", float(number_match.group(0).replace(",", ".")))

        for category, reference_value in SIZE_CATEGORY_REFERENCE.items():
            if category in normalized:
                return ("effectif", float(reference_value))

        if "grande entreprise" in normalized:
            return ("effectif", float(SIZE_CATEGORY_REFERENCE["ge"]))

        return None

    @staticmethod
    def _parse_revenue_value(normalized_text: str) -> float | None:
        """Parse revenue-like text such as `10 m MAD` or `2 milliard` into MAD."""
        if "mad" not in normalized_text and not any(
            marker in normalized_text for marker in REVENUE_MULTIPLIERS
        ):
            return None

        multiplier = 1
        for suffix, candidate_multiplier in REVENUE_MULTIPLIERS.items():
            if re.search(rf"\b{re.escape(suffix)}\b", normalized_text):
                multiplier = candidate_multiplier
                break

        number_match = re.search(r"\d+(?:[.,]\d+)?", normalized_text)
        if not number_match:
            return None

        return float(number_match.group(0).replace(",", ".")) * multiplier

    @staticmethod
    def _normalize_text(value: Any) -> str:
        """Normalize free text for stable comparisons across accents and casing."""
        text = unicodedata.normalize("NFKD", str(value or ""))
        text = "".join(character for character in text if not unicodedata.combining(character))
        text = text.lower()
        text = text.replace("&", " ")
        text = re.sub(r"[_/]+", " ", text)
        text = re.sub(r"[-]+", "-", text)
        text = re.sub(r"[^\w\s-]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
