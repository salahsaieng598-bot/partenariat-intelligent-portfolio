"""Turn offer priorities / partner expectations into soft matching signals.

The dialogue layer lets a user add free-form "priorites et attentes specifiques"
to an offer (e.g. "integration sur site", "interfacage ERP/MES", "actifs dans
l'automobile"). Those notes travel to Matching inside the request payload as
`partner_expectations` (a list of short phrases).

This module normalizes those phrases into two reusable, deterministic signals:

- a compact **enrichment text** appended to the C1 semantic query
- a deduplicated list of **discriminant BM25 tokens** appended to the C2 query

Both are strictly *soft* signals: they can only help a candidate rank higher, they
never eliminate anyone. C3 hard filters do not consume anything from here. Keeping
the normalization in one small module means C1, C2, and the orchestration layer
share the exact same rules and cannot drift.
"""

from __future__ import annotations

import re
from typing import Final, Iterable

# Same tokenization rule as the BM25 indexer / C2, so priority tokens match the
# way profile text was indexed (lowercase, split on punctuation and underscores).
_TOKEN_SPLIT_PATTERN: Final[re.Pattern[str]] = re.compile(r"[\W_]+")

# Minimum token length kept for C2. Three keeps useful acronyms (erp, mes, b2b)
# while dropping single/double-letter noise. Note: "mes" (MES) is intentionally
# NOT treated as the French possessive stopword, as MES is a real target signal.
_MIN_TOKEN_LENGTH: Final[int] = 3

# Bounds so a chatty user cannot flood the query with low-value terms.
_MAX_PHRASES: Final[int] = 12
_MAX_TOKENS: Final[int] = 24

# French/English function words plus weak "priority" framing words. These carry no
# discriminant business meaning, so they would only add lexical noise to BM25.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        # French articles / prepositions / conjunctions / pronouns
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou",
        "en", "au", "aux", "a", "dans", "sur", "sous", "pour", "par", "avec",
        "sans", "chez", "vers", "entre", "que", "qui", "quoi", "dont", "ce",
        "cet", "cette", "ces", "son", "sa", "ses", "leur", "leurs", "nos", "vos",
        "nous", "vous", "ils", "elles", "elle", "est", "sont", "etre", "avoir",
        "plus", "moins", "tres", "aussi", "ainsi", "donc", "car", "comme",
        # English function words (payloads are FR but stay robust to mixed input)
        "the", "and", "or", "of", "for", "with", "to", "in", "on", "an",
        # Weak priority-framing filler that adds no signal
        "priorite", "priorites", "attente", "attentes", "specifique",
        "specifiques", "particuliere", "particulieres", "notamment", "surtout",
        "idealement", "fortement", "important", "importante", "souhaite",
        "souhaitee", "capacite", "notre", "votre",
    }
)


def normalize_priority_phrases(expectations: Iterable[str] | None) -> list[str]:
    """Return cleaned, order-preserving, deduplicated priority phrases.

    Used for the C1 enrichment text and for the result explanation. Whitespace is
    collapsed and case-insensitive duplicates are removed. The list is capped to
    keep the downstream signal bounded.

    Args:
        expectations: Raw priority notes attached to the offer.
    Returns:
        A bounded list of cleaned priority phrases.
    """
    phrases: list[str] = []
    seen: set[str] = set()
    for raw in expectations or []:
        cleaned = " ".join(str(raw or "").split()).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        phrases.append(cleaned)
        if len(phrases) >= _MAX_PHRASES:
            break
    return phrases


def build_priority_query_text(expectations: Iterable[str] | None) -> str:
    """Return the compact C1 semantic enrichment text (priority phrases joined).

    Args:
        expectations: Raw priority notes attached to the offer.
    Returns:
        A single enrichment string, or "" when there is nothing usable.
    """
    return " ".join(normalize_priority_phrases(expectations)).strip()


def extract_priority_tokens(expectations: Iterable[str] | None) -> list[str]:
    """Return deduplicated discriminant BM25 tokens extracted from the priorities.

    Tokenization mirrors the BM25 indexer. Stopwords and sub-`_MIN_TOKEN_LENGTH`
    tokens are dropped to avoid lexical noise, order is preserved, and the result
    is capped. These tokens enrich - never replace - the C2 entity tokens.

    Args:
        expectations: Raw priority notes attached to the offer.
    Returns:
        A bounded list of lowercased discriminant tokens.
    """
    tokens: list[str] = []
    seen: set[str] = set()
    for phrase in normalize_priority_phrases(expectations):
        for token in _tokenize(phrase):
            if len(token) < _MIN_TOKEN_LENGTH:
                continue
            if token in _STOPWORDS:
                continue
            if token in seen:
                continue
            seen.add(token)
            tokens.append(token)
            if len(tokens) >= _MAX_TOKENS:
                return tokens
    return tokens


def _tokenize(text: str) -> list[str]:
    """Lowercase and split on punctuation/underscores, matching the BM25 indexer."""
    return [token for token in _TOKEN_SPLIT_PATTERN.split(text.lower()) if token]
