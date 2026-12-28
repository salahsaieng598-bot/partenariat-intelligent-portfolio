"""Normalization helpers for French NER business entities."""

from __future__ import annotations

import re
import unicodedata


ISO_PATTERN = re.compile(r"\biso\s*[-:]?\s*(9001|14001|22000|27001|45001)\b", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")
MONEY_PATTERN = re.compile(r"\b(\d[\d\s.,]*)\s*(mad|dhs|dh)\b", re.IGNORECASE)

ZONE_CANONICAL = {
    "casablanca": "Casablanca",
    "casablanca settat": "Casablanca-Settat",
    "casablanca-settat": "Casablanca-Settat",
    "rabat": "Rabat",
    "rabat sale kenitra": "Rabat-Salé-Kénitra",
    "rabat-sale-kenitra": "Rabat-Salé-Kénitra",
    "tanger": "Tanger",
    "tanger tetouan al hoceima": "Tanger-Tétouan-Al Hoceima",
    "tanger-tetouan-al hoceima": "Tanger-Tétouan-Al Hoceima",
    "tanger-tetouan-al-hoceima": "Tanger-Tétouan-Al Hoceima",
    "tanger med": "Tanger-Med",
    "tanger-med": "Tanger-Med",
    "marrakech": "Marrakech",
    "marrakech safi": "Marrakech-Safi",
    "marrakech-safi": "Marrakech-Safi",
    "fes": "Fes",
    "fès": "Fes",
    "agadir": "Agadir",
    "souss massa": "Souss-Massa",
    "souss-massa": "Souss-Massa",
    "meknes": "Meknes",
    "oujda": "Oujda",
    "oriental": "Oriental",
    "kenitra": "Kenitra",
    "maroc": "Maroc",
    "maghreb": "Maghreb",
    "afrique du nord": "Afrique du Nord",
}

SECTOR_CANONICAL = {
    "agriculture maraichere": "agriculture maraichere",
    "agro alimentaire": "agroalimentaire",
    "agroalimentaire": "agroalimentaire",
    "automobile": "automobile",
    "btp": "btp",
    "construction": "construction",
    "cyber securite": "cybersecurite",
    "cybersecurite": "cybersecurite",
    "distribution": "distribution",
    "education": "education",
    "energie": "energie",
    "energie renouvelable": "energie renouvelable",
    "fintech": "fintech",
    "industrie": "industrie",
    "industrie metallique et usinage": "industrie metallique et usinage",
    "informatique": "informatique",
    "logistique": "logistique",
    "logistique industrielle": "logistique industrielle",
    "manufacture": "manufacture",
    "pharmaceutique": "pharmaceutique",
    "sante": "sante",
    "sante numerique": "sante numerique",
    "tourisme": "tourisme",
}

EXCLUSIVITY_CANONICAL = {
    "non exclusif": "non-exclusif",
    "non exclusive": "non-exclusif",
    "non exclusivite": "non-exclusif",
    "exclusive": "exclusif",
    "exclusivite": "exclusif",
}

CONFIDENTIALITY_CANONICAL = {
    "nda": "NDA requis",
    "non divulgation": "NDA requis",
    "confidentialite": "confidentiel",
}

LEGAL_FORM_CANONICAL = {
    "sarl": "SARL",
    "sa": "SA",
    "sas": "SAS",
    "sci": "SCI",
    "gie": "GIE",
    "coopérative": "Cooperative",
    "cooperative": "Cooperative",
}


class EntityNormalizer:
    """Normalize entity values into stable canonical strings."""

    def normalize(self, label: str, value: str) -> str:
        """Normalize one entity value based on its output label."""
        cleaned = self._clean_whitespace(value)
        if not cleaned:
            return cleaned

        if label == "certif":
            return self._normalize_certification(cleaned)
        if label == "exclusivite":
            return self._normalize_exclusivity(cleaned)
        if label == "confidentialite":
            return self._normalize_confidentiality(cleaned)
        if label == "montant":
            return self._normalize_amount(cleaned)
        if label == "org":
            return self._normalize_organization(cleaned)
        if label == "zone":
            return self._normalize_zone(cleaned)
        if label == "secteur":
            return self._normalize_sector(cleaned)
        return cleaned

    def _normalize_certification(self, value: str) -> str:
        """Normalize ISO certification variants to one canonical format."""
        match = ISO_PATTERN.search(value)
        if match:
            return f"ISO {match.group(1)}"
        return value.upper() if value.upper().startswith("ISO ") else value

    def _normalize_exclusivity(self, value: str) -> str:
        """Normalize exclusivity phrasing to a canonical French value."""
        lowered = self._strip_accents(value).lower()
        return EXCLUSIVITY_CANONICAL.get(lowered, value)

    def _normalize_confidentiality(self, value: str) -> str:
        """Normalize confidentiality phrasing to a canonical French value."""
        lowered = self._strip_accents(value).lower()
        if lowered.startswith("accord de confidentialite"):
            return value
        return CONFIDENTIALITY_CANONICAL.get(lowered, value)

    def _normalize_amount(self, value: str) -> str:
        """Normalize Moroccan currency mentions to MAD."""
        match = MONEY_PATTERN.search(value)
        if match:
            amount = self._clean_whitespace(match.group(1))
            return f"{amount} MAD"
        return value

    def _normalize_organization(self, value: str) -> str:
        """Normalize legal-form casing for organization names."""
        parts = value.split()
        if not parts:
            return value
        legal_form = LEGAL_FORM_CANONICAL.get(self._strip_accents(parts[0]).lower())
        if legal_form is None:
            return value
        return " ".join([legal_form, *parts[1:]])

    def _normalize_zone(self, value: str) -> str:
        """Normalize Moroccan place-name variants to canonical forms."""
        lowered = self._strip_accents(value).lower().replace("_", " ")
        canonical = ZONE_CANONICAL.get(lowered)
        return canonical if canonical is not None else value

    def _normalize_sector(self, value: str) -> str:
        """Normalize sector vocabulary to stable canonical labels."""
        lowered = self._strip_accents(value).lower().replace("-", " ")
        canonical = SECTOR_CANONICAL.get(lowered)
        if canonical is not None:
            return canonical

        # Long free-text phrases such as "activité d'énergie renouvelable appliquée..."
        # are mapped back to the most specific known sector contained inside them.
        candidates = [
            normalized
            for raw_key, normalized in SECTOR_CANONICAL.items()
            if f" {raw_key} " in f" {lowered} "
        ]
        if candidates:
            return max(candidates, key=len)

        # Some long descriptions lose the leading token in extraction
        # (for example "renouvelable appliquée..." instead of "énergie renouvelable").
        if "renouvelable" in lowered:
            return "energie renouvelable"
        if "logistique" in lowered and "industri" in lowered:
            return "logistique industrielle"
        if "sante" in lowered and "numer" in lowered:
            return "sante numerique"

        return value.lower()

    def _clean_whitespace(self, value: str) -> str:
        """Collapse repeated whitespace in extracted values."""
        return WHITESPACE_PATTERN.sub(" ", value).strip(" ,;:.")

    def _strip_accents(self, value: str) -> str:
        """Remove accents for robust canonical matching."""
        normalized = unicodedata.normalize("NFKD", value)
        return "".join(char for char in normalized if not unicodedata.combining(char))
