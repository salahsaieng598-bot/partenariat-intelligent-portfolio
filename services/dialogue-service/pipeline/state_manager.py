"""Session and offer persistence for the Dialogue Advisory Agent pipeline.

This module still exposes the lightweight in-memory manager used by tests and
small local flows, but it now also provides a SQLite-backed implementation for
the first persisted MVP of the operational assistant.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import sys
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping, Protocol
from uuid import uuid4

logger = logging.getLogger(__name__)

try:
    from .dialogue_schema import build_empty_dialogue_state, build_priority_status
except ImportError:
    MODULE_DIR = Path(__file__).resolve().parent
    if str(MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_DIR))
    from dialogue_schema import build_empty_dialogue_state, build_priority_status  # type: ignore

NORMALIZED_ENTITY_FIELDS: tuple[str, ...] = (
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
    "exclusivite",
    "confidentialite",
)

READY_STATES: set[str] = {"offer_review", "complete"}
SessionData = dict[str, Any]
OfferRegistryItem = dict[str, Any]

# Chat persistence: the two separate threads the product keeps distinct.
CHAT_CHANNELS: frozenset[str] = frozenset({"advisory", "operational"})
CHAT_ROLES: frozenset[str] = frozenset({"user", "assistant"})


class ConversationState(str, Enum):
    """Enumerate the dialogue states defined in the pipeline specification."""

    INIT = "init"
    ADVISING = "advising"
    ASSISTANT_META = "assistant_meta"
    COLLECTING = "collecting"
    CLARIFYING = "clarifying"
    VALIDATING_NLI = "validating_nli"
    CONFIRMING = "confirming"
    OFFER_REVIEW = "offer_review"
    COMPLETE = "complete"
    NDA_PROPOSED = "nda_proposed"
    ERROR = "error"


class StateManagerProtocol(Protocol):
    """Minimal contract shared by dialogue session stores."""

    def create_session(
        self,
        session_id: str | None = None,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Create one new session snapshot."""

    def read_session(self, session_id: str) -> SessionData | None:
        """Read one persisted session snapshot."""

    def update_session(self, session_id: str, updates: Mapping[str, Any]) -> SessionData:
        """Persist one partial session update."""

    def reset_session(
        self,
        session_id: str,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Reset one session while keeping its identifier stable."""

    def list_offers(self, owner_user_id: str | None = None) -> list[OfferRegistryItem]:
        """Return the persisted offer registry visible to the operational UI."""

    def ensure_session_owner(
        self,
        session_id: str,
        owner_user_id: str,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
        offre_id: str | None = None,
    ) -> SessionData:
        """Create or claim one session for the authenticated owner."""


class InMemoryStateManager:
    """Store dialogue sessions in process-local memory.

    This manager remains useful for unit tests and isolated local flows where
    durable persistence is not required.
    """

    def __init__(self) -> None:
        """Initialize an empty in-memory session store."""
        self._sessions: dict[str, SessionData] = {}
        self._lock = RLock()

    def create_session(
        self,
        session_id: str | None = None,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Create a new dialogue session and return a copy of its state."""
        resolved_session_id = session_id or str(uuid4())

        with self._lock:
            if resolved_session_id in self._sessions:
                raise ValueError(f"Session '{resolved_session_id}' already exists.")

            session = _build_default_session(
                session_id=resolved_session_id,
                offre_id=offre_id,
                owner_user_id=owner_user_id,
                owner_enterprise_id=owner_enterprise_id,
                owner_company_name=owner_company_name,
                owner_email=owner_email,
            )
            self._sessions[resolved_session_id] = session
            logger.debug("Created dialogue session '%s'.", resolved_session_id)
            return deepcopy(session)

    def read_session(self, session_id: str) -> SessionData | None:
        """Read one session by identifier."""
        with self._lock:
            session = self._sessions.get(session_id)
            return deepcopy(session) if session is not None else None

    def update_session(self, session_id: str, updates: Mapping[str, Any]) -> SessionData:
        """Merge updates into an existing session and return the new snapshot."""
        normalized_updates = _normalize_updates(session_id=session_id, updates=updates)

        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"Session '{session_id}' does not exist.")

            session = deepcopy(self._sessions[session_id])
            _merge_nested_dicts(target=session, updates=normalized_updates)
            session["updated_at"] = _utc_now_iso()
            self._sessions[session_id] = session
            logger.debug("Updated dialogue session '%s'.", session_id)
            return deepcopy(session)

    def reset_session(
        self,
        session_id: str,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Reset a session to a clean initial state."""
        session = _build_default_session(
            session_id=session_id,
            offre_id=offre_id,
            owner_user_id=owner_user_id,
            owner_enterprise_id=owner_enterprise_id,
            owner_company_name=owner_company_name,
            owner_email=owner_email,
        )

        with self._lock:
            self._sessions[session_id] = session
            logger.debug("Reset dialogue session '%s'.", session_id)
            return deepcopy(session)

    def list_offers(self, owner_user_id: str | None = None) -> list[OfferRegistryItem]:
        """Build a local offer registry from the in-memory session snapshots."""
        with self._lock:
            items = [
                item
                for item in (
                    _build_offer_registry_item(session)
                    for session in self._sessions.values()
                    if _session_belongs_to_owner(session, owner_user_id)
                )
                if item is not None
            ]

        return sorted(
            items,
            key=lambda item: str(item.get("updated_at", "")),
            reverse=True,
        )

    def ensure_session_owner(
        self,
        session_id: str,
        owner_user_id: str,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
        offre_id: str | None = None,
    ) -> SessionData:
        """Create or claim an in-memory session for the authenticated owner."""
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is None:
                return self.create_session(
                    session_id=session_id,
                    offre_id=offre_id,
                    owner_user_id=owner_user_id,
                    owner_enterprise_id=owner_enterprise_id,
                    owner_company_name=owner_company_name,
                    owner_email=owner_email,
                )

            current_owner = str(existing.get("owner_user_id") or "").strip()
            if current_owner and current_owner != owner_user_id:
                raise PermissionError("This session belongs to another authenticated user.")

            updates = {
                "owner_user_id": owner_user_id,
                "owner_enterprise_id": owner_enterprise_id,
                "owner_company_name": owner_company_name,
                "owner_email": owner_email,
            }
            return self.update_session(session_id, updates)


class SQLiteStateManager:
    """Persist dialogue sessions and offer registry items in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the SQLite store and create the required tables."""
        self._db_path = Path(db_path).expanduser().resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._initialize_database()

    def create_session(
        self,
        session_id: str | None = None,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Create a new dialogue session and persist its default snapshot."""
        resolved_session_id = session_id or str(uuid4())
        session = _build_default_session(
            session_id=resolved_session_id,
            offre_id=offre_id,
            owner_user_id=owner_user_id,
            owner_enterprise_id=owner_enterprise_id,
            owner_company_name=owner_company_name,
            owner_email=owner_email,
        )

        with self._lock:
            existing = self._fetch_session_row(resolved_session_id)
            if existing is not None:
                raise ValueError(f"Session '{resolved_session_id}' already exists.")

            self._write_session(session)
            self._write_offer_snapshot(session)
            logger.debug(
                "Created SQLite dialogue session '%s' in %s.",
                resolved_session_id,
                self._db_path,
            )
            return deepcopy(session)

    def read_session(self, session_id: str) -> SessionData | None:
        """Read one persisted session by identifier."""
        with self._lock:
            row = self._fetch_session_row(session_id)
            return _decode_session_row(row) if row is not None else None

    def update_session(self, session_id: str, updates: Mapping[str, Any]) -> SessionData:
        """Merge updates into one persisted session and refresh its offer snapshot."""
        normalized_updates = _normalize_updates(session_id=session_id, updates=updates)

        with self._lock:
            row = self._fetch_session_row(session_id)
            if row is None:
                raise KeyError(f"Session '{session_id}' does not exist.")

            session = _decode_session_row(row)
            _merge_nested_dicts(target=session, updates=normalized_updates)
            session["updated_at"] = _utc_now_iso()

            self._write_session(session)
            self._write_offer_snapshot(session)
            logger.debug(
                "Updated SQLite dialogue session '%s' in %s.",
                session_id,
                self._db_path,
            )
            return deepcopy(session)

    def reset_session(
        self,
        session_id: str,
        offre_id: str | None = None,
        owner_user_id: str | None = None,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
    ) -> SessionData:
        """Reset a persisted session while preserving earlier offers in the registry."""
        session = _build_default_session(
            session_id=session_id,
            offre_id=offre_id,
            owner_user_id=owner_user_id,
            owner_enterprise_id=owner_enterprise_id,
            owner_company_name=owner_company_name,
            owner_email=owner_email,
        )

        with self._lock:
            self._write_session(session)
            self._write_offer_snapshot(session)
            logger.debug(
                "Reset SQLite dialogue session '%s' in %s.",
                session_id,
                self._db_path,
            )
            return deepcopy(session)

    def list_offers(self, owner_user_id: str | None = None) -> list[OfferRegistryItem]:
        """Return the server-side offer registry ordered by latest activity."""
        query = """
            SELECT
                offre_id,
                session_id,
                title,
                summary,
                status,
                updated_at,
                has_matching,
                has_documents,
                state
            FROM business_offers
            ORDER BY updated_at DESC
        """
        with self._lock:
            rows = self._connection.execute(query).fetchall()
            items: list[OfferRegistryItem] = []
            for row in rows:
                session_payload_row = self._connection.execute(
                    """
                    SELECT session_payload_json
                    FROM dialogue_offers
                    WHERE offre_id = ?
                    """,
                    (str(row["offre_id"]),),
                ).fetchone()
                if owner_user_id is not None:
                    if session_payload_row is None:
                        continue
                    try:
                        session_payload = json.loads(str(session_payload_row["session_payload_json"]))
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(session_payload, Mapping):
                        continue
                    if not _session_belongs_to_owner(session_payload, owner_user_id):
                        continue

                items.append(
                    {
                        "offre_id": str(row["offre_id"]),
                        "session_id": str(row["session_id"]),
                        "title": str(row["title"]),
                        "summary": str(row["summary"]),
                        "status": str(row["status"]),
                        "updated_at": str(row["updated_at"]),
                        "has_matching": bool(row["has_matching"]),
                        "has_documents": bool(row["has_documents"]),
                        "state": str(row["state"]) if row["state"] is not None else None,
                    }
                )
        return items

    def ensure_session_owner(
        self,
        session_id: str,
        owner_user_id: str,
        owner_enterprise_id: str | None = None,
        owner_company_name: str | None = None,
        owner_email: str | None = None,
        offre_id: str | None = None,
    ) -> SessionData:
        """Create or claim one SQLite session for the authenticated owner."""
        with self._lock:
            row = self._fetch_session_row(session_id)
            if row is None:
                return self.create_session(
                    session_id=session_id,
                    offre_id=offre_id,
                    owner_user_id=owner_user_id,
                    owner_enterprise_id=owner_enterprise_id,
                    owner_company_name=owner_company_name,
                    owner_email=owner_email,
                )

            session = _decode_session_row(row)
            current_owner = str(session.get("owner_user_id") or "").strip()
            if current_owner and current_owner != owner_user_id:
                raise PermissionError("This session belongs to another authenticated user.")

            _merge_nested_dicts(
                target=session,
                updates={
                    "owner_user_id": owner_user_id,
                    "owner_enterprise_id": owner_enterprise_id,
                    "owner_company_name": owner_company_name,
                    "owner_email": owner_email,
                },
            )
            session["updated_at"] = _utc_now_iso()
            self._write_session(session)
            self._write_offer_snapshot(session)
            logger.debug(
                "Attached owner '%s' to SQLite dialogue session '%s'.",
                owner_user_id,
                session_id,
            )
            return deepcopy(session)

    # ------------------------------------------------------------------ #
    # Publication + partner-submission workflow
    # ------------------------------------------------------------------ #

    def publish_offer(
        self,
        offre_id: str,
        owner_user_id: str,
        submission_deadline: str | None = None,
    ) -> dict[str, Any]:
        """Transition one owned offer to the published state.

        Args:
            offre_id: Identifier of the persisted offer to publish.
            owner_user_id: Authenticated owner; must match the offer's session.
            submission_deadline: Optional ISO date/datetime for applications.
        Returns:
            The refreshed offer record after publication.
        Raises:
            KeyError: If the offer does not exist.
            PermissionError: If the offer belongs to another user.
        """
        cleaned_offer_id = str(offre_id or "").strip()
        if not cleaned_offer_id:
            raise ValueError("A non-empty offre_id is required to publish an offer.")

        with self._lock:
            row = self._fetch_business_offer_row(cleaned_offer_id)
            if row is None:
                raise KeyError(f"Offer '{cleaned_offer_id}' does not exist.")
            self._assert_offer_owner(cleaned_offer_id, owner_user_id)

            timestamp = _utc_now_iso()
            self._connection.execute(
                """
                UPDATE business_offers
                SET publication_status = 'published',
                    published_at = ?,
                    submission_deadline = ?,
                    updated_at = ?
                WHERE offre_id = ?
                """,
                (
                    timestamp,
                    str(submission_deadline or "").strip() or None,
                    timestamp,
                    cleaned_offer_id,
                ),
            )
            self._connection.commit()
            refreshed = self._fetch_business_offer_row(cleaned_offer_id)
            return _business_offer_row_to_dict(refreshed) if refreshed is not None else {}

    def close_offer(self, offre_id: str, owner_user_id: str) -> dict[str, Any]:
        """Close one owned published offer (removes it from the marketplace).

        Completes the draft -> ready -> published -> closed lifecycle. Closing is
        owner-only and leaves the offer + its submissions persisted for history.
        """
        cleaned_offer_id = str(offre_id or "").strip()
        if not cleaned_offer_id:
            raise ValueError("A non-empty offre_id is required to close an offer.")
        with self._lock:
            row = self._fetch_business_offer_row(cleaned_offer_id)
            if row is None:
                raise KeyError(f"Offer '{cleaned_offer_id}' does not exist.")
            self._assert_offer_owner(cleaned_offer_id, owner_user_id)
            timestamp = _utc_now_iso()
            self._connection.execute(
                "UPDATE business_offers SET publication_status = 'closed', updated_at = ? "
                "WHERE offre_id = ?",
                (timestamp, cleaned_offer_id),
            )
            self._connection.commit()
            refreshed = self._fetch_business_offer_row(cleaned_offer_id)
            return _business_offer_row_to_dict(refreshed) if refreshed is not None else {}

    def get_business_offer(
        self,
        offre_id: str,
        owner_user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return one normalized offer record, optionally enforcing ownership."""
        cleaned_offer_id = str(offre_id or "").strip()
        if not cleaned_offer_id:
            return None
        with self._lock:
            row = self._fetch_business_offer_row(cleaned_offer_id)
            if row is None:
                return None
            if owner_user_id is not None:
                self._assert_offer_owner(cleaned_offer_id, owner_user_id)
            record = _business_offer_row_to_dict(row)
            self._decorate_offer_owner_identity_unlocked(record)
            self._decorate_offer_matching_status_unlocked(record)
            record["documents_count"] = self._count_offer_documents(cleaned_offer_id)
            record["submissions_count"] = self._count_offer_submissions(cleaned_offer_id)
            record["has_public_rfp"] = self._offer_rfp_document_row(cleaned_offer_id) is not None
            return record

    def list_business_offers(self, owner_user_id: str) -> list[dict[str, Any]]:
        """Return the full normalized offers owned by one authenticated user."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM business_offers ORDER BY updated_at DESC"
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                offer_id = str(row["offre_id"])
                if self._offer_owner_user_id(offer_id) != str(owner_user_id):
                    continue
                record = _business_offer_row_to_dict(row)
                self._decorate_offer_owner_identity_unlocked(record)
                self._decorate_offer_matching_status_unlocked(record)
                record["documents_count"] = self._count_offer_documents(offer_id)
                record["submissions_count"] = self._count_offer_submissions(offer_id)
                record["has_public_rfp"] = self._offer_rfp_document_row(offer_id) is not None
                results.append(record)
            return results

    def list_marketplace_offers(
        self,
        exclude_owner_user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return published offers visible to other companies for application."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM business_offers
                WHERE publication_status = 'published'
                ORDER BY published_at DESC, updated_at DESC
                """
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                offer_id = str(row["offre_id"])
                if (
                    exclude_owner_user_id is not None
                    and self._offer_owner_user_id(offer_id) == str(exclude_owner_user_id)
                ):
                    continue
                record = _business_offer_row_to_dict(row)
                self._decorate_offer_owner_identity_unlocked(record)
                self._decorate_offer_matching_status_unlocked(record)
                record["submissions_count"] = self._count_offer_submissions(offer_id)
                # PUBLICATION-SAFE projection: the marketplace is seen by OTHER
                # companies, so the internal operational synthesis (which can carry
                # free-form strategy notes) must never be exposed. Owner-facing
                # endpoints (list_business_offers / get_business_offer) keep it.
                record["review_summary"] = None
                record["has_public_rfp"] = self._offer_rfp_document_row(offer_id) is not None
                results.append(record)
            return results

    def get_public_offer_detail(self, offre_id: str) -> dict[str, Any] | None:
        """Return a publication-safe detail for one PUBLISHED offer (marketplace).

        Only exposes what candidates may see: never the internal synthesis, and a
        `has_public_rfp` flag so the public detail can offer the RFP.
        """
        cleaned = str(offre_id or "").strip()
        if not cleaned:
            return None
        with self._lock:
            row = self._fetch_business_offer_row(cleaned)
            if row is None:
                return None
            if str(_row_value(row, "publication_status", "draft") or "draft") != "published":
                return None
            record = _business_offer_row_to_dict(row)
            self._decorate_offer_owner_identity_unlocked(record)
            self._decorate_offer_matching_status_unlocked(record)
            record["review_summary"] = None
            record["submissions_count"] = self._count_offer_submissions(cleaned)
            rfp_row = self._offer_rfp_document_row(cleaned)
            record["has_public_rfp"] = rfp_row is not None
            # Candidate-facing checklist published inside the RFP itself, so the
            # application page can request the exact expected documents.
            record["rfp_required_documents"] = (
                _extract_rfp_required_documents(str(rfp_row["document_text"] or ""))
                if rfp_row is not None
                else []
            )
            return record

    def get_public_offer_document(
        self,
        offre_id: str,
        doc_type: str = "RFP",
    ) -> dict[str, Any] | None:
        """Return one public offer document (default RFP) for a PUBLISHED offer.

        The `REVISION REQUISE` validation banner is stripped from public-facing
        output (spec P1), while owner-side document listing keeps the raw text.
        """
        cleaned = str(offre_id or "").strip()
        if not cleaned:
            return None
        with self._lock:
            offer = self._fetch_business_offer_row(cleaned)
            if offer is None:
                return None
            if str(_row_value(offer, "publication_status", "draft") or "draft") != "published":
                return None
            if str(doc_type or "").strip().upper() != "RFP":
                return None
            row = self._offer_rfp_document_row(cleaned)
            if row is None:
                return None
            document = _business_document_row_to_dict(row)
            # Public artifact hygiene: no internal revision banner, and a phase
            # line consistent with a PUBLISHED offer (the PDF header reuses it).
            generated_on = str(document.get("created_at") or _utc_now_iso())[:10]
            document["document_text"] = _sanitize_public_rfp_text(
                str(document.get("document_text") or ""),
                generated_on=generated_on,
            )
            return document

    def _offer_rfp_document_row(self, offre_id: str) -> sqlite3.Row | None:
        """Return the latest RFP document row linked to one offer, if any."""
        return self._connection.execute(
            """
            SELECT * FROM business_documents
            WHERE offre_id = ? AND UPPER(doc_type) = 'RFP'
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (str(offre_id),),
        ).fetchone()

    def list_offer_documents(self, offre_id: str) -> list[dict[str, Any]]:
        """Return the generated documents linked to one offer."""
        cleaned_offer_id = str(offre_id or "").strip()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM business_documents
                WHERE offre_id = ?
                ORDER BY updated_at DESC
                """,
                (cleaned_offer_id,),
            ).fetchall()
            return [_business_document_row_to_dict(row) for row in rows]

    def create_submission(
        self,
        offre_id: str,
        applicant_enterprise_id: str | None,
        applicant_name: str | None,
        motivation: str | None,
        proposed_budget_text: str | None,
        proposed_budget_amount: float | None,
        completeness_status: str,
        risk_level: str | None,
        risk_score: float | None,
        payload: Mapping[str, Any] | None = None,
        matching_score: float | None = None,
        submission_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one partner application linked to a published offer.

        Raises:
            KeyError: If the target offer does not exist.
            ValueError: If the target offer is not published.
        """
        cleaned_offer_id = str(offre_id or "").strip()
        if not cleaned_offer_id:
            raise ValueError("A non-empty offre_id is required for a submission.")

        with self._lock:
            offer_row = self._fetch_business_offer_row(cleaned_offer_id)
            if offer_row is None:
                raise KeyError(f"Offer '{cleaned_offer_id}' does not exist.")
            publication_status = str(offer_row["publication_status"] or "draft")
            if publication_status != "published":
                raise ValueError("Only published offers accept partner submissions.")

            timestamp = _utc_now_iso()
            cleaned_submission_id = str(submission_id or "").strip() or str(uuid4())
            # Preserve referential integrity: only link an applicant enterprise
            # that actually exists in the normalized table. The raw identifier
            # always stays available inside the payload for traceability.
            linked_enterprise_id = self._existing_enterprise_id(applicant_enterprise_id)
            record = {
                "submission_id": cleaned_submission_id,
                "offre_id": cleaned_offer_id,
                "applicant_enterprise_id": linked_enterprise_id,
                "applicant_name": str(applicant_name or "").strip() or None,
                "motivation": str(motivation or "").strip() or None,
                "proposed_budget_text": str(proposed_budget_text or "").strip() or None,
                "proposed_budget_amount": proposed_budget_amount,
                "status": "received",
                "completeness_status": str(completeness_status or "incomplete"),
                "risk_level": str(risk_level or "").strip() or None,
                "risk_score": risk_score,
                "matching_score": matching_score,
                "bass_score": None,
                "payload_json": _serialize_json_payload(dict(payload or {})),
                "created_at": timestamp,
                "updated_at": timestamp,
            }
            self._upsert_business_submission(record)
            self._connection.commit()
            stored = self._connection.execute(
                "SELECT * FROM business_submissions WHERE submission_id = ?",
                (cleaned_submission_id,),
            ).fetchone()
            return _business_submission_row_to_dict(stored) if stored is not None else record

    def list_submissions(self, offre_id: str) -> list[dict[str, Any]]:
        """Return all partner submissions linked to one offer."""
        cleaned_offer_id = str(offre_id or "").strip()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM business_submissions
                WHERE offre_id = ?
                ORDER BY updated_at DESC
                """,
                (cleaned_offer_id,),
            ).fetchall()
            return [_business_submission_row_to_dict(row) for row in rows]

    def get_submission(self, submission_id: str) -> dict[str, Any] | None:
        """Return one partner submission by identifier."""
        cleaned_submission_id = str(submission_id or "").strip()
        if not cleaned_submission_id:
            return None
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM business_submissions WHERE submission_id = ?",
                (cleaned_submission_id,),
            ).fetchone()
            return _business_submission_row_to_dict(row) if row is not None else None

    def list_submissions_by_applicant(
        self,
        applicant_enterprise_id: str,
    ) -> list[dict[str, Any]]:
        """Return the candidatures SENT by one enterprise (candidate perspective).

        Each submission is enriched with the public identity of the target
        offer (title, summary, deadline, publication status) and its owner
        enterprise, so the "Mes soumissions" workspace renders without extra
        round-trips. This is the mirror view of `list_submissions` (received).
        """
        cleaned = str(applicant_enterprise_id or "").strip()
        if not cleaned:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT s.*,
                       o.title            AS offer_title,
                       o.summary          AS offer_summary,
                       o.submission_deadline AS offer_deadline,
                       o.publication_status  AS offer_publication_status,
                       o.requester_enterprise_id AS offer_owner_enterprise_id,
                       e.display_name     AS offer_owner_name
                FROM business_submissions s
                LEFT JOIN business_offers o ON o.offre_id = s.offre_id
                LEFT JOIN business_enterprises e
                       ON e.enterprise_id = o.requester_enterprise_id
                WHERE s.applicant_enterprise_id = ?
                ORDER BY s.updated_at DESC
                """,
                (cleaned,),
            ).fetchall()

        submissions: list[dict[str, Any]] = []
        for row in rows:
            record = _business_submission_row_to_dict(row)
            record["offer_title"] = _row_value(row, "offer_title")
            record["offer_summary"] = _row_value(row, "offer_summary")
            record["offer_deadline"] = _row_value(row, "offer_deadline")
            record["offer_publication_status"] = _row_value(row, "offer_publication_status")
            record["offer_owner_enterprise_id"] = _row_value(row, "offer_owner_enterprise_id")
            record["offer_owner_name"] = _row_value(row, "offer_owner_name")
            submissions.append(record)
        return submissions

    # Submission lifecycle statuses and who may set them (spec dashboard P2):
    # the offer OWNER reviews and decides; the APPLICANT may only withdraw.
    _OWNER_SUBMISSION_STATUSES: frozenset[str] = frozenset(
        {"en_revue", "acceptee", "refusee"}
    )
    _APPLICANT_SUBMISSION_STATUSES: frozenset[str] = frozenset({"retiree"})
    _FINAL_SUBMISSION_STATUSES: frozenset[str] = frozenset(
        {"acceptee", "refusee", "retiree"}
    )

    def update_submission_status(
        self,
        submission_id: str,
        new_status: str,
        actor_user_id: str,
    ) -> dict[str, Any]:
        """Apply one submission status transition with strict role rules.

        - The OFFER OWNER may move a submission to `en_revue`, `acceptee`, or
          `refusee`.
        - The APPLICANT may only move their own submission to `retiree`, and
          only while no final decision has been taken.
        - Nobody else may touch the submission, and final states are terminal.

        Raises:
            KeyError: Unknown submission.
            ValueError: Unsupported status or invalid transition.
            PermissionError: Actor is neither the owner nor the applicant with
                the corresponding right.
        """
        cleaned_id = str(submission_id or "").strip()
        cleaned_status = str(new_status or "").strip().lower()
        actor = str(actor_user_id or "").strip()
        allowed = self._OWNER_SUBMISSION_STATUSES | self._APPLICANT_SUBMISSION_STATUSES
        if cleaned_status not in allowed:
            raise ValueError(
                f"Unsupported submission status '{new_status}'. "
                f"Allowed: {sorted(allowed)}."
            )

        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM business_submissions WHERE submission_id = ?",
                (cleaned_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Submission '{cleaned_id}' does not exist.")
            submission = _business_submission_row_to_dict(row)

            current_status = str(submission.get("status") or "").strip().lower()
            if current_status in self._FINAL_SUBMISSION_STATUSES:
                raise ValueError(
                    f"Submission already finalized ({current_status}); no further change."
                )

            offre_id = str(submission.get("offre_id") or "")
            offer_owner = self._offer_owner_user_id(offre_id)
            payload = submission.get("payload") or {}
            applicant_user = str(payload.get("applicant_user_id") or "").strip()

            if cleaned_status in self._OWNER_SUBMISSION_STATUSES:
                if not offer_owner or actor != offer_owner:
                    raise PermissionError(
                        "Only the offer owner can review, accept, or refuse a submission."
                    )
            else:  # retiree
                if not applicant_user or actor != applicant_user:
                    raise PermissionError(
                        "Only the applicant can withdraw their own submission."
                    )

            self._connection.execute(
                "UPDATE business_submissions SET status = ?, updated_at = ? "
                "WHERE submission_id = ?",
                (cleaned_status, _utc_now_iso(), cleaned_id),
            )
            self._connection.commit()

        updated = self.get_submission(cleaned_id)
        return updated if updated is not None else submission

    def _upsert_business_submission(self, record: Mapping[str, Any]) -> None:
        """Insert or refresh one partner submission record."""
        query = """
            INSERT INTO business_submissions (
                submission_id,
                offre_id,
                applicant_enterprise_id,
                applicant_name,
                motivation,
                proposed_budget_text,
                proposed_budget_amount,
                status,
                completeness_status,
                risk_level,
                risk_score,
                matching_score,
                bass_score,
                payload_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(submission_id) DO UPDATE SET
                applicant_enterprise_id = excluded.applicant_enterprise_id,
                applicant_name = excluded.applicant_name,
                motivation = excluded.motivation,
                proposed_budget_text = excluded.proposed_budget_text,
                proposed_budget_amount = excluded.proposed_budget_amount,
                status = excluded.status,
                completeness_status = excluded.completeness_status,
                risk_level = excluded.risk_level,
                risk_score = excluded.risk_score,
                matching_score = excluded.matching_score,
                bass_score = excluded.bass_score,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
        """
        self._connection.execute(
            query,
            (
                str(record["submission_id"]),
                str(record["offre_id"]),
                record.get("applicant_enterprise_id"),
                record.get("applicant_name"),
                record.get("motivation"),
                record.get("proposed_budget_text"),
                record.get("proposed_budget_amount"),
                record.get("status"),
                record.get("completeness_status"),
                record.get("risk_level"),
                record.get("risk_score"),
                record.get("matching_score"),
                record.get("bass_score"),
                record.get("payload_json"),
                record.get("created_at"),
                record.get("updated_at"),
            ),
        )

    def _existing_enterprise_id(self, enterprise_id: str | None) -> str | None:
        """Return the enterprise id only when it exists in the normalized table."""
        cleaned = str(enterprise_id or "").strip()
        if not cleaned:
            return None
        row = self._connection.execute(
            "SELECT 1 FROM business_enterprises WHERE enterprise_id = ?",
            (cleaned,),
        ).fetchone()
        return cleaned if row is not None else None

    def _fetch_business_offer_row(self, offre_id: str) -> sqlite3.Row | None:
        """Return one raw business_offers row."""
        return self._connection.execute(
            "SELECT * FROM business_offers WHERE offre_id = ?",
            (str(offre_id),),
        ).fetchone()

    def _count_offer_documents(self, offre_id: str) -> int:
        """Count generated documents linked to one offer."""
        row = self._connection.execute(
            "SELECT COUNT(*) AS total FROM business_documents WHERE offre_id = ?",
            (str(offre_id),),
        ).fetchone()
        return int(row["total"]) if row is not None else 0

    def _count_offer_submissions(self, offre_id: str) -> int:
        """Count partner submissions linked to one offer."""
        row = self._connection.execute(
            "SELECT COUNT(*) AS total FROM business_submissions WHERE offre_id = ?",
            (str(offre_id),),
        ).fetchone()
        return int(row["total"]) if row is not None else 0

    def _offer_owner_user_id(self, offre_id: str) -> str | None:
        """Resolve the authenticated owner of one offer via its session snapshot."""
        row = self._connection.execute(
            "SELECT session_payload_json FROM dialogue_offers WHERE offre_id = ?",
            (str(offre_id),),
        ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(str(row["session_payload_json"]))
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, Mapping):
            return None
        owner = str(payload.get("owner_user_id") or "").strip()
        return owner or None

    def _assert_offer_owner(self, offre_id: str, owner_user_id: str) -> None:
        """Raise PermissionError when the offer is owned by another user."""
        owner = self._offer_owner_user_id(offre_id)
        if owner is not None and owner != str(owner_user_id):
            raise PermissionError("This offer belongs to another authenticated user.")

    # ------------------------------------------------------------------ #
    # Enterprise profile + relationship read/write helpers
    # ------------------------------------------------------------------ #

    def get_business_enterprise(self, enterprise_id: str) -> dict[str, Any] | None:
        """Return one normalized enterprise profile, including the extended fields."""
        cleaned_id = str(enterprise_id or "").strip()
        if not cleaned_id:
            return None
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM business_enterprises WHERE enterprise_id = ?",
                (cleaned_id,),
            ).fetchone()
            if row is None:
                return None
            profile = _business_enterprise_row_to_dict(row)
            self._apply_account_owner_identity_unlocked(profile)
            return profile

    def record_enterprise_relationship(
        self,
        source_enterprise_id: str,
        target_enterprise_id: str,
        relationship_type: str,
        status: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        source_payload: Mapping[str, Any] | None = None,
        edge_source: str | None = None,
        edge_confidence: float | None = None,
    ) -> dict[str, Any]:
        """Persist one directed enterprise relationship for future graph usage.

        Duplicate edges of the same `(source, target, relationship_type)` are
        coalesced by the unique index, so re-recording a `partnered_with` link
        refreshes its status/metadata instead of creating a second edge. This
        store is intentionally NOT wired into the active matching runtime.

        Args:
            edge_source: Provenance of the edge (e.g. "profile_partnered_with").
            edge_confidence: Optional weight in [0, 1] used as a future GNN feature.
        Raises:
            ValueError: If either enterprise id or the relationship type is empty.
        """
        cleaned_source = str(source_enterprise_id or "").strip()
        cleaned_target = str(target_enterprise_id or "").strip()
        cleaned_type = str(relationship_type or "").strip()
        if not cleaned_source or not cleaned_target:
            raise ValueError("Both source and target enterprise ids are required.")
        if not cleaned_type:
            raise ValueError("A non-empty relationship_type is required.")

        with self._lock:
            self._record_relationship_unlocked(
                source_enterprise_id=cleaned_source,
                target_enterprise_id=cleaned_target,
                relationship_type=cleaned_type,
                status=status,
                metadata=metadata,
                source_payload=source_payload,
                edge_source=edge_source,
                edge_confidence=edge_confidence,
            )
            self._connection.commit()
            stored = self._connection.execute(
                """
                SELECT * FROM business_enterprise_relationships
                WHERE source_enterprise_id = ?
                  AND target_enterprise_id = ?
                  AND relationship_type = ?
                """,
                (cleaned_source, cleaned_target, cleaned_type),
            ).fetchone()
            return _business_relationship_row_to_dict(stored) if stored is not None else {}

    def _record_relationship_unlocked(
        self,
        *,
        source_enterprise_id: str,
        target_enterprise_id: str,
        relationship_type: str,
        status: str | None,
        metadata: Mapping[str, Any] | None,
        source_payload: Mapping[str, Any] | None,
        edge_source: str | None,
        edge_confidence: float | None,
    ) -> None:
        """Execute one relationship upsert without acquiring the lock or committing.

        Callers must already hold ``self._lock`` and are responsible for the commit,
        so batch importers can persist many edges inside a single transaction.
        """
        timestamp = _utc_now_iso()
        self._connection.execute(
            """
            INSERT INTO business_enterprise_relationships (
                relationship_id,
                source_enterprise_id,
                target_enterprise_id,
                relationship_type,
                status,
                edge_source,
                edge_confidence,
                metadata_json,
                source_payload_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_enterprise_id, target_enterprise_id, relationship_type)
            DO UPDATE SET
                status = excluded.status,
                edge_source = excluded.edge_source,
                edge_confidence = excluded.edge_confidence,
                metadata_json = excluded.metadata_json,
                source_payload_json = excluded.source_payload_json,
                updated_at = excluded.updated_at
            """,
            (
                str(uuid4()),
                str(source_enterprise_id),
                str(target_enterprise_id),
                str(relationship_type),
                str(status or "").strip() or None,
                str(edge_source or "").strip() or None,
                edge_confidence,
                _serialize_json_payload(dict(metadata or {})),
                _serialize_json_payload(dict(source_payload or {})),
                timestamp,
                timestamp,
            ),
        )

    def list_enterprise_relationships(
        self,
        enterprise_id: str | None = None,
        relationship_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return relationships, optionally filtered by one endpoint and/or type.

        When `enterprise_id` is given, both incoming and outgoing edges are returned.
        """
        clauses: list[str] = []
        params: list[Any] = []
        cleaned_id = str(enterprise_id or "").strip()
        if cleaned_id:
            clauses.append("(source_enterprise_id = ? OR target_enterprise_id = ?)")
            params.extend([cleaned_id, cleaned_id])
        cleaned_type = str(relationship_type or "").strip()
        if cleaned_type:
            clauses.append("relationship_type = ?")
            params.append(cleaned_type)

        query = "SELECT * FROM business_enterprise_relationships"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY updated_at DESC"

        with self._lock:
            rows = self._connection.execute(query, tuple(params)).fetchall()
            return [_business_relationship_row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------ #
    # Matching candidate profiles (DB as the source of truth)
    # ------------------------------------------------------------------ #

    def import_candidate_profiles(self, profiles: Iterable[Mapping[str, Any]]) -> int:
        """Persist Matching candidate profiles into `business_enterprises`.

        Each profile keeps its original `profil_id` as the stable `enterprise_id`
        and is tagged with the `candidate_profile` role so the matching projection
        can isolate the candidate pool from requester / counterparty rows. The full
        raw profile is preserved in `source_payload_json` (so fields such as
        `statut` remain recoverable). No data is invented.

        Returns:
            The number of candidate profiles imported.
        """
        imported = 0
        with self._lock:
            for profile in profiles:
                record = _build_candidate_enterprise_record(profile)
                if record is None:
                    continue
                self._upsert_business_enterprise(record)
                imported += 1
            self._connection.commit()
        logger.info("Imported %s matching candidate profiles into SQLite.", imported)
        return imported

    def list_matching_profiles(self) -> list[dict[str, Any]]:
        """Project the matchable enterprise pool into the Matching runtime shape.

        The pool is the curated `candidate_profile` dataset PLUS every registered
        `account_owner` that passes `_is_account_owner_matching_eligible`, so real
        companies created in the platform can be matched as EntrepriseB candidates
        without changing the C1/C2/C3 profile shape (the projection is shared).

        Deduplication: an eligible owner is skipped when it collides with a curated
        candidate by `profil_id` or by normalized company name. The curated dataset
        always wins a collision, so an owner already present as a candidate is never
        indexed twice.
        """
        with self._lock:
            candidate_rows = self._connection.execute(
                """
                SELECT * FROM business_enterprises
                WHERE role = ?
                ORDER BY enterprise_id
                """,
                (CANDIDATE_PROFILE_ROLE,),
            ).fetchall()
            owner_rows = self._connection.execute(
                """
                SELECT * FROM business_enterprises
                WHERE role = ?
                ORDER BY enterprise_id
                """,
                (ACCOUNT_OWNER_ROLE,),
            ).fetchall()

        profiles = [_project_matching_profile(row) for row in candidate_rows]

        # Dedup keys seeded from the curated dataset (candidate wins any collision).
        seen_ids = {profile["profil_id"] for profile in profiles}
        seen_names = {
            profile["org"].strip().casefold()
            for profile in profiles
            if str(profile.get("org") or "").strip()
        }

        for row in owner_rows:
            profile = _augment_account_owner_projection(row, _project_matching_profile(row))
            if not _is_account_owner_matching_eligible(profile):
                continue
            profil_id = profile["profil_id"]
            org_key = str(profile.get("org") or "").strip().casefold()
            if profil_id in seen_ids or (org_key and org_key in seen_names):
                continue
            seen_ids.add(profil_id)
            if org_key:
                seen_names.add(org_key)
            profiles.append(profile)

        return profiles

    def count_matching_profiles(self) -> int:
        """Return how many profiles are available for Matching (candidates + owners).

        Delegates to `list_matching_profiles` so the count can never drift from the
        pool actually exposed to the indexer (eligibility + dedup applied once).
        """
        return len(self.list_matching_profiles())

    def import_enterprise_relationships(
        self,
        edges: Iterable[Mapping[str, Any]],
        edge_source: str | None = None,
        default_status: str | None = None,
        default_confidence: float | None = None,
    ) -> dict[str, int]:
        """Import enterprise graph edges, skipping edges with unknown endpoints.

        Each edge accepts either the enterprise (`source_enterprise_id`) or dataset
        (`source_profil_id`) id naming. Edges are FK-safe: if either endpoint is not
        present in `business_enterprises`, the edge is skipped (not invented). Edges
        are deduplicated by `(source, target, relationship_type)` via upsert. This
        store is for future GNN graph construction and is NOT used by matching.

        Returns:
            A summary dict: {"imported": int, "skipped": int}.
        """
        imported = 0
        skipped = 0
        with self._lock:
            for edge in edges:
                source = str(
                    edge.get("source_enterprise_id") or edge.get("source_profil_id") or ""
                ).strip()
                target = str(
                    edge.get("target_enterprise_id") or edge.get("target_profil_id") or ""
                ).strip()
                relationship_type = str(
                    edge.get("relationship_type") or edge.get("relation_type") or ""
                ).strip()
                if not source or not target or not relationship_type:
                    skipped += 1
                    continue
                # FK safety: both endpoints must already exist as enterprises.
                if (
                    self._existing_enterprise_id(source) is None
                    or self._existing_enterprise_id(target) is None
                ):
                    skipped += 1
                    continue

                metadata = edge.get("metadata")
                if not isinstance(metadata, Mapping):
                    metadata = {
                        key: value
                        for key, value in edge.items()
                        if key
                        not in {
                            "source_enterprise_id",
                            "source_profil_id",
                            "target_enterprise_id",
                            "target_profil_id",
                            "relationship_type",
                            "relation_type",
                            "status",
                            "edge_confidence",
                            "metadata",
                        }
                    }
                confidence = edge.get("edge_confidence")
                self._record_relationship_unlocked(
                    source_enterprise_id=source,
                    target_enterprise_id=target,
                    relationship_type=relationship_type,
                    status=str(edge.get("status") or default_status or "").strip() or None,
                    metadata=metadata,
                    source_payload=dict(edge),
                    edge_source=edge_source,
                    edge_confidence=(
                        confidence if confidence is not None else default_confidence
                    ),
                )
                imported += 1
            self._connection.commit()
        logger.info(
            "Imported %s enterprise relationships (%s skipped) from source '%s'.",
            imported,
            skipped,
            edge_source,
        )
        return {"imported": imported, "skipped": skipped}

    def import_partnered_with_relationships(
        self,
        profiles: Iterable[Mapping[str, Any]],
        relationship_type: str = "partnered_with",
        edge_source: str = "profile_partnered_with",
        edge_confidence: float = 1.0,
    ) -> dict[str, int]:
        """Project each profile's legacy `partnered_with` list into graph edges.

        This helper remains available for explicit legacy migrations / audits
        only. Active imports must use typed relations from `partnerships.json`
        instead. Edges are FK-safe (unknown endpoints are skipped) and
        deduplicated. Nodes must already be imported
        (`import_candidate_profiles` first).
        """
        edges: list[dict[str, Any]] = []
        for profile in profiles:
            source = str(profile.get("profil_id") or "").strip()
            if not source:
                continue
            for target in profile.get("partnered_with") or []:
                cleaned_target = str(target).strip()
                if cleaned_target:
                    edges.append(
                        {
                            "source_profil_id": source,
                            "target_profil_id": cleaned_target,
                            "relationship_type": relationship_type,
                            "status": "active",
                            "edge_confidence": edge_confidence,
                        }
                    )
        return self.import_enterprise_relationships(edges, edge_source=edge_source)

    # ------------------------------------------------------------------ #
    # Owner enterprise profile (identity, completion, directory, profile page)
    # ------------------------------------------------------------------ #

    def upsert_owner_enterprise_profile(
        self,
        *,
        enterprise_id: str,
        owner_user_id: str,
        company_name: str,
        legal_form: str | None = None,
        country: str | None = None,
        city_region: str | None = None,
        primary_sector: str | None = None,
        short_activity_description: str | None = None,
        representative_name: str | None = None,
    ) -> dict[str, Any]:
        """Write the typed enterprise-profile columns for a freshly registered owner.

        Called by the registration endpoint right after the auth store created the
        account anchor, so the account always owns a minimally usable enterprise
        profile (not only a technical account).
        """
        cleaned_id = str(enterprise_id or "").strip()
        if not cleaned_id:
            raise ValueError("A non-empty enterprise_id is required.")
        timestamp = _utc_now_iso()
        provenance = {
            "origin": "registration",
            "owner_user_id": str(owner_user_id),
            "company_name": str(company_name or "").strip(),
            "legal_form": str(legal_form or "").strip() or None,
            "country": str(country or "").strip() or None,
            "city_region": str(city_region or "").strip() or None,
            "primary_sector": str(primary_sector or "").strip() or None,
            "short_activity_description": str(short_activity_description or "").strip() or None,
            "representative_name": str(representative_name or "").strip() or None,
        }
        record = {
            "enterprise_id": cleaned_id,
            "role": "account_owner",
            "source_session_id": None,
            "source_offre_id": None,
            "display_name": str(company_name or "").strip() or None,
            "legal_form": str(legal_form or "").strip() or None,
            "sector": str(primary_sector or "").strip() or None,
            "location": str(city_region or "").strip() or None,
            "registration_number": None,
            "representative_name": str(representative_name or "").strip() or None,
            "representative_role": None,
            "website": None,
            "employee_count": None,
            "annual_revenue_text": None,
            "annual_revenue_amount": None,
            "certifications_json": _serialize_json_payload([]),
            "notes": None,
            "source_payload_json": _serialize_json_payload(provenance),
            "country": str(country or "").strip() or None,
            "region": str(city_region or "").strip() or None,
            "activity_description": str(short_activity_description or "").strip() or None,
            "email_contact": None,
            "phone": None,
            "year_founded": None,
            "size_category": None,
            "nace_codes_json": _serialize_json_payload([]),
            "partnership_types_json": _serialize_json_payload([]),
            "user_keywords_json": _serialize_json_payload([]),
            "derived_keywords_json": _serialize_json_payload([]),
            "zones_json": _serialize_json_payload([]),
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        with self._lock:
            self._upsert_business_enterprise(record)
            self._connection.commit()
        return self.get_business_enterprise(cleaned_id) or {}

    # Whitelisted profile-completion fields: column name -> ("scalar"|"json_list").
    _OWNER_PROFILE_UPDATE_FIELDS: dict[str, str] = {
        "legal_form": "scalar",
        "sector": "scalar",
        "country": "scalar",
        "region": "scalar",
        "location": "scalar",
        "registration_number": "scalar",
        "representative_name": "scalar",
        "website": "scalar",
        "email_contact": "scalar",
        "phone": "scalar",
        "employee_count": "int",
        "annual_revenue_text": "scalar",
        "annual_revenue_amount": "number",
        "size_category": "scalar",
        "year_founded": "int",
        "activity_description": "scalar",
        "notes": "scalar",
        "certifications_json": "json_list",
        "zones_json": "json_list",
        "nace_codes_json": "json_list",
        "partnership_types_json": "json_list",
        "user_keywords_json": "json_list",
    }
    # Friendly aliases accepted from the API layer.
    _OWNER_PROFILE_UPDATE_ALIASES: dict[str, str] = {
        "certifications": "certifications_json",
        "zones": "zones_json",
        "nace_codes": "nace_codes_json",
        "partnership_types": "partnership_types_json",
        "user_keywords": "user_keywords_json",
        "city_region": "region",
        "primary_sector": "sector",
        "short_activity_description": "activity_description",
    }

    def update_owner_enterprise_profile(
        self,
        enterprise_id: str,
        owner_user_id: str,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Apply a partial, FK-safe profile completion update to an owned enterprise.

        Only whitelisted columns are touched; unspecified columns are preserved
        (no clobbering of data captured elsewhere). Ownership is enforced.
        """
        cleaned_id = str(enterprise_id or "").strip()
        if not cleaned_id:
            raise ValueError("A non-empty enterprise_id is required.")

        set_clauses: list[str] = []
        params: list[Any] = []
        for raw_key, raw_value in dict(updates).items():
            key = self._OWNER_PROFILE_UPDATE_ALIASES.get(str(raw_key), str(raw_key))
            field_type = self._OWNER_PROFILE_UPDATE_FIELDS.get(key)
            if field_type is None:
                continue
            if field_type == "json_list":
                values = [str(item).strip() for item in (raw_value or []) if str(item).strip()]
                params.append(_serialize_json_payload(values))
            elif field_type == "int":
                params.append(_parse_int(raw_value))
            elif field_type == "number":
                params.append(_parse_number(raw_value))
            else:
                cleaned = str(raw_value).strip() if raw_value is not None else None
                params.append(cleaned or None)
            set_clauses.append(f"{key} = ?")

        # Auto-classify size_category from a freshly provided headcount when the
        # caller did not set it explicitly (deterministic, not invented).
        normalized_keys = {
            self._OWNER_PROFILE_UPDATE_ALIASES.get(str(k), str(k)) for k in updates
        }
        if "employee_count" in normalized_keys and "size_category" not in normalized_keys:
            category = _classify_size_category(_parse_int(updates.get("employee_count")))
            if category is not None:
                set_clauses.append("size_category = ?")
                params.append(category)

        # The profile editor collects a human-readable amount (for example
        # ``12 000 000 MAD``). Keep that display value while deriving the
        # numeric column consumed by completeness and matching features.
        if (
            "annual_revenue_text" in normalized_keys
            and "annual_revenue_amount" not in normalized_keys
        ):
            amount = _parse_number(updates.get("annual_revenue_text"))
            if amount is not None:
                set_clauses.append("annual_revenue_amount = ?")
                params.append(amount)

        with self._lock:
            self._assert_enterprise_owner(cleaned_id, owner_user_id)
            if set_clauses:
                set_clauses.append("updated_at = ?")
                params.append(_utc_now_iso())
                params.append(cleaned_id)
                self._connection.execute(
                    f"UPDATE business_enterprises SET {', '.join(set_clauses)} "
                    "WHERE enterprise_id = ?",
                    tuple(params),
                )
                current = self._connection.execute(
                    """
                    SELECT sector, certifications_json, activity_description
                    FROM business_enterprises
                    WHERE enterprise_id = ?
                    """,
                    (cleaned_id,),
                ).fetchone()
                if current is not None:
                    derived_keywords = _derive_enterprise_keywords(
                        _row_value(current, "sector"),
                        _decode_json_list(_row_value(current, "certifications_json")),
                        _row_value(current, "activity_description"),
                    )
                    self._connection.execute(
                        """
                        UPDATE business_enterprises
                        SET derived_keywords_json = ?
                        WHERE enterprise_id = ?
                        """,
                        (_serialize_json_payload(derived_keywords), cleaned_id),
                    )
                self._connection.commit()
        return self.get_enterprise_profile(cleaned_id, viewer_user_id=owner_user_id) or {}

    def get_enterprise_profile(
        self,
        enterprise_id: str,
        viewer_user_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return a directory-style enterprise profile (identity + graph + offers).

        Works for both the viewer's own company and any other enterprise. Includes
        completeness, provenance, last-updated and the published offers, so the
        frontend profile page can render without extra round-trips.
        """
        cleaned_id = str(enterprise_id or "").strip()
        if not cleaned_id:
            return None
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM business_enterprises WHERE enterprise_id = ?",
                (cleaned_id,),
            ).fetchone()
            if row is None:
                return None
            profile = _business_enterprise_row_to_dict(row)
            self._apply_account_owner_identity_unlocked(profile)
            owner_user_id = self._enterprise_owner_user_id(cleaned_id)
            profile["is_owner"] = bool(
                viewer_user_id is not None and owner_user_id == str(viewer_user_id)
            )
            profile["completeness"] = _compute_profile_completeness(profile)
            profile["relationships"] = self.list_enterprise_relationships(cleaned_id)
            profile["published_offers"] = self._published_offers_for_enterprise(cleaned_id)
            return profile

    def search_enterprises(
        self,
        query: str | None = None,
        sector: str | None = None,
        zone: str | None = None,
        country: str | None = None,
        partnership_type: str | None = None,
        roles: tuple[str, ...] | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Search the enterprise directory with simple, indexable filters.

        Returns a page dict: {"items": [...], "total": int, "limit", "offset"}.
        """
        clauses: list[str] = []
        params: list[Any] = []
        if query and str(query).strip():
            clauses.append("LOWER(display_name) LIKE ?")
            params.append(f"%{str(query).strip().lower()}%")
        if sector and str(sector).strip():
            clauses.append("LOWER(sector) LIKE ?")
            params.append(f"%{str(sector).strip().lower()}%")
        if country and str(country).strip():
            clauses.append("LOWER(country) = ?")
            params.append(str(country).strip().lower())
        if zone and str(zone).strip():
            needle = str(zone).strip().lower()
            clauses.append("(LOWER(location) LIKE ? OR LOWER(zones_json) LIKE ?)")
            params.extend([f"%{needle}%", f"%{needle}%"])
        if partnership_type and str(partnership_type).strip():
            clauses.append("LOWER(partnership_types_json) LIKE ?")
            params.append(f"%{str(partnership_type).strip().lower()}%")
        # Only enterprises with a display name are listable in the directory.
        clauses.append("display_name IS NOT NULL AND TRIM(display_name) <> ''")
        if roles:
            placeholders = ", ".join("?" for _ in roles)
            clauses.append(f"role IN ({placeholders})")
            params.extend(list(roles))

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        safe_limit = max(1, min(int(limit or 20), 100))
        safe_offset = max(0, int(offset or 0))

        with self._lock:
            total_row = self._connection.execute(
                f"SELECT COUNT(*) AS total FROM business_enterprises{where}",
                tuple(params),
            ).fetchone()
            total = int(total_row["total"]) if total_row is not None else 0
            rows = self._connection.execute(
                f"SELECT * FROM business_enterprises{where} "
                "ORDER BY updated_at DESC LIMIT ? OFFSET ?",
                tuple([*params, safe_limit, safe_offset]),
            ).fetchall()
            items = []
            for row in rows:
                summary = _business_enterprise_directory_summary(
                    _business_enterprise_row_to_dict(row)
                )
                items.append(summary)
        return {"items": items, "total": total, "limit": safe_limit, "offset": safe_offset}

    def _published_offers_for_enterprise(self, enterprise_id: str) -> list[dict[str, Any]]:
        """Return the published offers owned by one enterprise (for its profile page)."""
        rows = self._connection.execute(
            """
            SELECT offre_id, title, summary, status, publication_status,
                   published_at, submission_deadline, target_zone, partner_type,
                   updated_at
            FROM business_offers
            WHERE requester_enterprise_id = ? AND publication_status = 'published'
            ORDER BY published_at DESC, updated_at DESC
            """,
            (str(enterprise_id),),
        ).fetchall()
        return [
            {
                "offre_id": str(row["offre_id"]),
                "title": str(row["title"]),
                "summary": str(row["summary"]),
                "status": str(row["status"]),
                "publication_status": str(_row_value(row, "publication_status", "draft") or "draft"),
                "published_at": _row_value(row, "published_at"),
                "submission_deadline": _row_value(row, "submission_deadline"),
                "target_zone": _row_value(row, "target_zone"),
                "partner_type": _row_value(row, "partner_type"),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def _canonical_owner_company_name_unlocked(self, enterprise_id: str) -> str | None:
        """Resolve the canonical company name for one account-owned enterprise."""
        cleaned_id = str(enterprise_id or "").strip()
        if not cleaned_id:
            return None
        try:
            row = self._connection.execute(
                "SELECT company_name FROM auth_users WHERE enterprise_id = ?",
                (cleaned_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            row = None
        if row is not None:
            company_name = str(_row_value(row, "company_name") or "").strip()
            if company_name:
                return company_name

        enterprise_row = self._connection.execute(
            "SELECT display_name, source_payload_json FROM business_enterprises WHERE enterprise_id = ?",
            (cleaned_id,),
        ).fetchone()
        if enterprise_row is None:
            return None

        payload = _decode_json_object(_row_value(enterprise_row, "source_payload_json"))
        company_name = str(payload.get("company_name") or "").strip()
        if company_name:
            return company_name

        display_name = str(_row_value(enterprise_row, "display_name") or "").strip()
        return display_name or None

    def _apply_account_owner_identity_unlocked(self, profile: dict[str, Any]) -> None:
        """Force one owner profile to expose its canonical account company name."""
        if str(profile.get("role") or "").strip() != "account_owner":
            return
        canonical_name = self._canonical_owner_company_name_unlocked(
            str(profile.get("enterprise_id") or "")
        )
        if canonical_name:
            profile["display_name"] = canonical_name

    def _decorate_offer_owner_identity_unlocked(self, record: dict[str, Any]) -> None:
        """Attach the canonical owner company name to one offer projection."""
        requester_enterprise_id = str(record.get("requester_enterprise_id") or "").strip()
        record["requester_enterprise_name"] = self._canonical_owner_company_name_unlocked(
            requester_enterprise_id
        )

    def _decorate_offer_matching_status_unlocked(self, record: dict[str, Any]) -> None:
        """Project the latest persisted matching history back onto one offer.

        Matching runs are first-class history objects. An offer that already has
        matching history must stay flagged as `has_matching=True` even if a later
        offer-edit turn persists a session snapshot without an in-memory
        `matching_result`.
        """
        offer_id = str(record.get("offre_id") or "").strip()
        if not offer_id:
            return
        latest_run = self._connection.execute(
            """
            SELECT nb_final
            FROM matching_runs
            WHERE offre_id = ?
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (offer_id,),
        ).fetchone()
        if latest_run is None:
            return
        record["has_matching"] = True
        latest_count = _parse_int(_row_value(latest_run, "nb_final"))
        if latest_count is not None:
            record["matching_candidates_count"] = latest_count

    def _enterprise_owner_user_id(self, enterprise_id: str) -> str | None:
        """Resolve the authenticated owner of one enterprise via the auth account."""
        try:
            row = self._connection.execute(
                "SELECT user_id FROM auth_users WHERE enterprise_id = ?",
                (str(enterprise_id),),
            ).fetchone()
        except sqlite3.OperationalError:
            # The auth_users table is owned by the auth store and may be absent in
            # state-manager-only contexts; fall back to the offer-session mapping.
            row = None
        if row is not None:
            return str(row["user_id"])

        # Fall back to the owner recorded on the enterprise row at registration so
        # ownership resolves even when auth_users is not part of this connection.
        enterprise_row = self._connection.execute(
            "SELECT source_payload_json FROM business_enterprises WHERE enterprise_id = ?",
            (str(enterprise_id),),
        ).fetchone()
        if enterprise_row is not None:
            payload = _decode_json_object(enterprise_row["source_payload_json"])
            owner = str(payload.get("owner_user_id") or "").strip()
            if owner:
                return owner

        # Finally, fall back to the offer-session owner mapping.
        offer_row = self._connection.execute(
            "SELECT offre_id FROM business_offers WHERE requester_enterprise_id = ? LIMIT 1",
            (str(enterprise_id),),
        ).fetchone()
        if offer_row is None:
            return None
        return self._offer_owner_user_id(str(offer_row["offre_id"]))

    def _assert_enterprise_owner(self, enterprise_id: str, owner_user_id: str) -> None:
        """Raise PermissionError when the enterprise is not owned by the user."""
        owner = self._enterprise_owner_user_id(enterprise_id)
        if owner is not None and owner != str(owner_user_id):
            raise PermissionError("This enterprise profile belongs to another account.")

    # ------------------------------------------------------------------ #
    # Persistent matching history (first-class, reopenable; not in C1/C2/C3)
    # ------------------------------------------------------------------ #

    def record_matching_run(
        self,
        offre_id: str,
        matching_result: Mapping[str, Any],
        matching_payload: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        requester_enterprise_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one matching run plus its ranked candidates as history.

        Called when a fresh partner search is triggered, so older runs stay
        reopenable instead of living only in the current UI session.
        """
        cleaned_offer_id = str(offre_id or "").strip()
        if not cleaned_offer_id:
            raise ValueError("A non-empty offre_id is required to record a matching run.")

        candidates = list(matching_result.get("top_N") or [])
        run_id = str(uuid4())
        timestamp = _utc_now_iso()
        metadata = matching_result.get("metadata") or {}
        nb_final = _parse_int(matching_result.get("nb_final"))

        with self._lock:
            self._connection.execute(
                """
                INSERT INTO matching_runs (
                    run_id, offre_id, session_id, requester_enterprise_id,
                    nb_candidats_c1, nb_candidats_c2, nb_apres_filtres_c3, nb_final,
                    top_n_count, matching_payload_json, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    cleaned_offer_id,
                    str(session_id or "").strip() or None,
                    str(requester_enterprise_id or "").strip() or None,
                    _parse_int(matching_result.get("nb_candidats_c1")),
                    _parse_int(matching_result.get("nb_candidats_c2")),
                    _parse_int(matching_result.get("nb_apres_filtres_c3")),
                    nb_final,
                    len(candidates),
                    _serialize_json_payload(dict(matching_payload or {})),
                    _serialize_json_payload(dict(metadata) if isinstance(metadata, Mapping) else {}),
                    timestamp,
                ),
            )
            for index, candidate in enumerate(candidates, start=1):
                if not isinstance(candidate, Mapping):
                    continue
                candidate_id = str(uuid4())
                candidate_payload = dict(candidate)
                bass_shadow = candidate_payload.pop("bass_shadow", None)
                self._connection.execute(
                    """
                    INSERT INTO matching_run_candidates (
                        candidate_id, run_id, rank, profil_id, org, rrf_score,
                        rang_c1, rang_c2, passed_c3, score_c1_cosinus, score_c2_bm25,
                        raison_c3, payload_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate_id,
                        run_id,
                        index,
                        str(candidate.get("profil_id") or "").strip() or None,
                        str(candidate.get("org") or "").strip() or None,
                        _parse_number(candidate.get("rrf_score")),
                        _parse_int(candidate.get("rang_c1")),
                        _parse_int(candidate.get("rang_c2")),
                        (1 if candidate.get("passed_c3") else 0)
                        if candidate.get("passed_c3") is not None
                        else None,
                        _parse_number(candidate.get("score_c1_cosinus")),
                        _parse_number(candidate.get("score_c2_bm25")),
                        str(candidate.get("raison_c3") or "").strip() or None,
                        _serialize_json_payload(candidate_payload),
                        timestamp,
                    ),
                )
                if isinstance(bass_shadow, Mapping):
                    inference = bass_shadow.get("inference")
                    if not isinstance(inference, Mapping):
                        inference = {}
                    self._connection.execute(
                        """
                        INSERT INTO bass_shadow_results (
                            bass_shadow_id, run_id, candidate_id, profil_id, status,
                            model_version, expert_fit_probability, calibrated,
                            ranking_affected, result_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(uuid4()),
                            run_id,
                            candidate_id,
                            str(candidate.get("profil_id") or "").strip() or None,
                            str(bass_shadow.get("status") or "unknown"),
                            str(inference.get("model_version") or "").strip() or None,
                            _parse_number(inference.get("expert_fit_probability")),
                            1 if inference.get("calibrated") is True else 0,
                            1 if bass_shadow.get("ranking_affected") is True else 0,
                            _serialize_json_payload(dict(bass_shadow)),
                            timestamp,
                        ),
                    )
            self._connection.execute(
                """
                UPDATE business_offers
                SET has_matching = 1,
                    matching_candidates_count = ?,
                    updated_at = ?
                WHERE offre_id = ?
                """,
                (
                    nb_final,
                    timestamp,
                    cleaned_offer_id,
                ),
            )
            self._connection.commit()
        logger.info(
            "Recorded matching run %s for offer %s (%s candidates).",
            run_id,
            cleaned_offer_id,
            len(candidates),
        )
        return self.get_matching_run(run_id) or {}

    def list_matching_runs(self, offre_id: str) -> list[dict[str, Any]]:
        """Return matching-run summaries for one offer, newest first."""
        cleaned_offer_id = str(offre_id or "").strip()
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM matching_runs
                WHERE offre_id = ?
                ORDER BY created_at DESC
                """,
                (cleaned_offer_id,),
            ).fetchall()
            return [_matching_run_row_to_dict(row) for row in rows]

    def get_matching_run(self, run_id: str) -> dict[str, Any] | None:
        """Return one matching run with its ranked candidates."""
        cleaned_run_id = str(run_id or "").strip()
        if not cleaned_run_id:
            return None
        with self._lock:
            run_row = self._connection.execute(
                "SELECT * FROM matching_runs WHERE run_id = ?",
                (cleaned_run_id,),
            ).fetchone()
            if run_row is None:
                return None
            candidate_rows = self._connection.execute(
                """
                SELECT * FROM matching_run_candidates
                WHERE run_id = ?
                ORDER BY rank
                """,
                (cleaned_run_id,),
            ).fetchall()
            bass_rows = self._connection.execute(
                """
                SELECT * FROM bass_shadow_results
                WHERE run_id = ?
                """,
                (cleaned_run_id,),
            ).fetchall()
            bass_by_candidate = {
                str(row["candidate_id"]): _bass_shadow_row_to_dict(row)
                for row in bass_rows
            }
            run = _matching_run_row_to_dict(run_row)
            candidates: list[dict[str, Any]] = []
            for row in candidate_rows:
                candidate = _matching_run_candidate_row_to_dict(row)
                bass_shadow = bass_by_candidate.get(str(row["candidate_id"]))
                if bass_shadow is not None:
                    candidate["bass_shadow"] = bass_shadow["result"]
                candidates.append(candidate)
            run["candidates"] = candidates
            return run

    def list_bass_shadow_results(self, run_id: str) -> list[dict[str, Any]]:
        """Return separately persisted BASS results for one matching run."""
        cleaned_run_id = str(run_id or "").strip()
        if not cleaned_run_id:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM bass_shadow_results
                WHERE run_id = ?
                ORDER BY created_at, bass_shadow_id
                """,
                (cleaned_run_id,),
            ).fetchall()
            return [_bass_shadow_row_to_dict(row) for row in rows]

    def get_offer_owner_user_id(self, offre_id: str) -> str | None:
        """Public helper to resolve the authenticated owner of one offer."""
        with self._lock:
            return self._offer_owner_user_id(str(offre_id or "").strip())

    # ------------------------------------------------------------------ #
    # Chat persistence (advisory + operational threads)
    # ------------------------------------------------------------------ #

    def append_chat_message(
        self,
        session_id: str,
        channel: str,
        role: str,
        content: str,
        offre_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one chat message on the advisory or operational thread.

        Messages are append-only history (no destructive deletion). The advisory
        and operational channels stay fully separate via the `channel` column.

        Raises:
            ValueError: If the session id is empty, or the channel/role is unknown.
        """
        cleaned_session = str(session_id or "").strip()
        if not cleaned_session:
            raise ValueError("A non-empty session_id is required to store a chat message.")
        cleaned_channel = str(channel or "").strip().lower()
        if cleaned_channel not in CHAT_CHANNELS:
            raise ValueError(f"Unsupported chat channel '{channel}'.")
        cleaned_role = str(role or "").strip().lower()
        if cleaned_role not in CHAT_ROLES:
            raise ValueError(f"Unsupported chat role '{role}'.")

        record = {
            "message_id": str(uuid4()),
            "session_id": cleaned_session,
            "offre_id": str(offre_id or "").strip() or None,
            "channel": cleaned_channel,
            "role": cleaned_role,
            "content": str(content or ""),
            "created_at": _utc_now_iso(),
        }
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO chat_messages (
                    message_id, session_id, offre_id, channel, role, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["message_id"],
                    record["session_id"],
                    record["offre_id"],
                    record["channel"],
                    record["role"],
                    record["content"],
                    record["created_at"],
                ),
            )
            self._connection.commit()
        return record

    def list_chat_messages(
        self,
        session_id: str | None = None,
        channel: str | None = None,
        offre_id: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return one chat thread in chronological order.

        Provide at least a `session_id` or an `offre_id`. The operational thread is
        readable by `session_id` and/or `offre_id`; the advisory thread by
        `session_id`. Ordering is stable insertion order (created_at then rowid).
        """
        clauses: list[str] = []
        params: list[Any] = []
        cleaned_session = str(session_id or "").strip()
        if cleaned_session:
            clauses.append("session_id = ?")
            params.append(cleaned_session)
        cleaned_channel = str(channel or "").strip().lower()
        if cleaned_channel:
            clauses.append("channel = ?")
            params.append(cleaned_channel)
        cleaned_offer = str(offre_id or "").strip()
        if cleaned_offer:
            clauses.append("offre_id = ?")
            params.append(cleaned_offer)
        if not clauses:
            raise ValueError("A session_id or offre_id is required to list chat messages.")

        safe_limit = max(1, min(int(limit or 1000), 5000))
        query = (
            "SELECT * FROM chat_messages WHERE "
            + " AND ".join(clauses)
            + " ORDER BY created_at ASC, rowid ASC LIMIT ?"
        )
        with self._lock:
            rows = self._connection.execute(query, tuple([*params, safe_limit])).fetchall()
            return [_chat_message_row_to_dict(row) for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection explicitly."""
        with self._lock:
            self._connection.close()

    def _initialize_database(self) -> None:
        """Create the SQLite schema used by the persisted dialogue MVP."""
        with self._lock:
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS dialogue_sessions (
                    session_id TEXT PRIMARY KEY,
                    offre_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS dialogue_offers (
                    offre_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    is_started INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    registry_json TEXT NOT NULL,
                    session_payload_json TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_dialogue_offers_updated_at
                ON dialogue_offers(updated_at DESC)
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS business_enterprises (
                    enterprise_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    source_session_id TEXT,
                    source_offre_id TEXT,
                    display_name TEXT,
                    legal_form TEXT,
                    sector TEXT,
                    location TEXT,
                    registration_number TEXT,
                    representative_name TEXT,
                    representative_role TEXT,
                    website TEXT,
                    employee_count INTEGER,
                    annual_revenue_text TEXT,
                    annual_revenue_amount REAL,
                    certifications_json TEXT NOT NULL,
                    notes TEXT,
                    source_payload_json TEXT NOT NULL,
                    profile_uuid TEXT,
                    country TEXT,
                    region TEXT,
                    activity_description TEXT,
                    email_contact TEXT,
                    phone TEXT,
                    year_founded INTEGER,
                    size_category TEXT,
                    nace_codes_json TEXT NOT NULL DEFAULT '[]',
                    partnership_types_json TEXT NOT NULL DEFAULT '[]',
                    user_keywords_json TEXT NOT NULL DEFAULT '[]',
                    derived_keywords_json TEXT NOT NULL DEFAULT '[]',
                    zones_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS business_enterprise_relationships (
                    relationship_id TEXT PRIMARY KEY,
                    source_enterprise_id TEXT NOT NULL,
                    target_enterprise_id TEXT NOT NULL,
                    relationship_type TEXT NOT NULL,
                    status TEXT,
                    edge_source TEXT,
                    edge_confidence REAL,
                    metadata_json TEXT NOT NULL,
                    source_payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(source_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(target_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE CASCADE
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS business_offers (
                    offre_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    requester_enterprise_id TEXT,
                    counterparty_enterprise_id TEXT,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state TEXT NOT NULL,
                    source_sector TEXT,
                    partner_type TEXT,
                    target_zone TEXT,
                    partner_sector_requirement TEXT,
                    partner_size_preference TEXT,
                    duration_text TEXT,
                    budget_text TEXT,
                    budget_amount REAL,
                    exclusivity_text TEXT,
                    confidentiality_text TEXT,
                    company_certifications_json TEXT NOT NULL,
                    required_partner_certifications_json TEXT NOT NULL,
                    has_matching INTEGER NOT NULL DEFAULT 0,
                    has_documents INTEGER NOT NULL DEFAULT 0,
                    matching_candidates_count INTEGER,
                    review_summary TEXT,
                    latest_reply TEXT,
                    source_payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(requester_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE SET NULL,
                    FOREIGN KEY(counterparty_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE SET NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS business_documents (
                    document_id TEXT PRIMARY KEY,
                    offre_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    requester_enterprise_id TEXT,
                    counterparty_enterprise_id TEXT,
                    doc_type TEXT NOT NULL,
                    mode TEXT,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL,
                    document_text TEXT NOT NULL,
                    clauses_used INTEGER,
                    metadata_json TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(offre_id) REFERENCES business_offers(offre_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(requester_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE SET NULL,
                    FOREIGN KEY(counterparty_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE SET NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS business_submissions (
                    submission_id TEXT PRIMARY KEY,
                    offre_id TEXT NOT NULL,
                    applicant_enterprise_id TEXT,
                    applicant_name TEXT,
                    motivation TEXT,
                    proposed_budget_text TEXT,
                    proposed_budget_amount REAL,
                    status TEXT NOT NULL,
                    completeness_status TEXT NOT NULL,
                    risk_level TEXT,
                    risk_score REAL,
                    matching_score REAL,
                    bass_score REAL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(offre_id) REFERENCES business_offers(offre_id)
                        ON DELETE CASCADE,
                    FOREIGN KEY(applicant_enterprise_id) REFERENCES business_enterprises(enterprise_id)
                        ON DELETE SET NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_enterprises_role_name
                ON business_enterprises(role, display_name)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_offers_updated_at
                ON business_offers(updated_at DESC)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_documents_offre_id
                ON business_documents(offre_id, updated_at DESC)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_submissions_offre_id
                ON business_submissions(offre_id, updated_at DESC)
                """
            )
            # One directed relation of a given type per (source, target) pair: this
            # prevents duplicate `partnered_with` edges in the future graph store.
            self._connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_business_relationship_unique_edge
                ON business_enterprise_relationships(
                    source_enterprise_id, target_enterprise_id, relationship_type
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_relationship_source
                ON business_enterprise_relationships(source_enterprise_id)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_business_relationship_target
                ON business_enterprise_relationships(target_enterprise_id)
                """
            )
            # Persistent matching history: each partner-search run becomes a
            # first-class, reopenable business object (kept fully separate from the
            # submission flow). Not used by the C1/C2/C3 retrieval core.
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS matching_runs (
                    run_id TEXT PRIMARY KEY,
                    offre_id TEXT NOT NULL,
                    session_id TEXT,
                    requester_enterprise_id TEXT,
                    nb_candidats_c1 INTEGER,
                    nb_candidats_c2 INTEGER,
                    nb_apres_filtres_c3 INTEGER,
                    nb_final INTEGER,
                    top_n_count INTEGER NOT NULL DEFAULT 0,
                    matching_payload_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS matching_run_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    profil_id TEXT,
                    org TEXT,
                    rrf_score REAL,
                    rang_c1 INTEGER,
                    rang_c2 INTEGER,
                    passed_c3 INTEGER,
                    score_c1_cosinus REAL,
                    score_c2_bm25 REAL,
                    raison_c3 TEXT,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES matching_runs(run_id) ON DELETE CASCADE
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_matching_runs_offre
                ON matching_runs(offre_id, created_at DESC)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_matching_run_candidates_run
                ON matching_run_candidates(run_id, rank)
                """
            )
            # BASS is persisted separately from ranked candidate payloads. It is
            # experimental shadow evidence and must never become a ranking column.
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS bass_shadow_results (
                    bass_shadow_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    profil_id TEXT,
                    status TEXT NOT NULL,
                    model_version TEXT,
                    expert_fit_probability REAL,
                    calibrated INTEGER NOT NULL DEFAULT 0,
                    ranking_affected INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES matching_runs(run_id) ON DELETE CASCADE,
                    FOREIGN KEY(candidate_id) REFERENCES matching_run_candidates(candidate_id)
                        ON DELETE CASCADE,
                    UNIQUE(run_id, candidate_id)
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bass_shadow_results_run
                ON bass_shadow_results(run_id, created_at)
                """
            )
            # Server-side chat persistence: one normalized row per message, with the
            # `advisory` and `operational` threads kept distinct via `channel`. The
            # frontend hydrates its transcripts from here; local storage is only a
            # light fallback. Scoping differs per channel and is enforced at the API
            # layer: `operational` is auth + owner-scoped (one offer session per
            # owner), while `advisory` is public and session/workspace-scoped (keyed
            # by an unguessable client session id, not an account). No FK to
            # dialogue_sessions because advisory threads do not own an offer session.
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    offre_id TEXT,
                    channel TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages(session_id, channel, created_at)
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chat_messages_offre
                ON chat_messages(offre_id, created_at)
                """
            )
            self._apply_business_offer_publication_migration()
            self._apply_business_enterprise_profile_migration()
            self._apply_business_relationship_graph_migration()
            self._backfill_business_records_from_offer_snapshots()
            self._repair_account_owner_company_names()
            self._connection.commit()

    def _repair_account_owner_company_names(self) -> None:
        """Resync stored owner display names from the auth account table.

        This is a safe, deterministic repair for legacy rows polluted by older
        offer-session syncs: the auth account's `company_name` is the canonical
        owner identity, so we can restore it without inventing data.
        """
        try:
            rows = self._connection.execute(
                """
                SELECT enterprise_id, company_name
                FROM auth_users
                WHERE enterprise_id IS NOT NULL AND TRIM(company_name) <> ''
                """
            ).fetchall()
        except sqlite3.OperationalError:
            return

        for row in rows:
            self._connection.execute(
                """
                UPDATE business_enterprises
                SET display_name = ?, updated_at = updated_at
                WHERE enterprise_id = ? AND role = 'account_owner'
                """,
                (
                    str(_row_value(row, "company_name") or "").strip() or None,
                    str(_row_value(row, "enterprise_id") or "").strip(),
                ),
            )

    def _apply_business_relationship_graph_migration(self) -> None:
        """Add additive graph-edge columns to existing relationship tables.

        `edge_source` records the edge provenance (e.g. declared in the dataset vs
        inferred later) and `edge_confidence` carries a weight in [0, 1]. Both are
        future GNN edge features; they are additive and never alter existing edges.
        """
        existing_columns = {
            str(row["name"])
            for row in self._connection.execute(
                "PRAGMA table_info(business_enterprise_relationships)"
            ).fetchall()
        }
        additive_columns: tuple[tuple[str, str], ...] = (
            ("edge_source", "TEXT"),
            ("edge_confidence", "REAL"),
        )
        for column_name, column_definition in additive_columns:
            if column_name in existing_columns:
                continue
            self._connection.execute(
                "ALTER TABLE business_enterprise_relationships "
                f"ADD COLUMN {column_name} {column_definition}"
            )

    def _apply_business_offer_publication_migration(self) -> None:
        """Add explicit publication columns to business_offers when missing.

        These columns are owned exclusively by the publication workflow and are
        intentionally left out of the session-driven `_upsert_business_offer`
        statement, so they are never clobbered when a later dialogue turn
        re-syncs the offer snapshot.
        """
        existing_columns = {
            str(row["name"])
            for row in self._connection.execute(
                "PRAGMA table_info(business_offers)"
            ).fetchall()
        }
        additive_columns: tuple[tuple[str, str], ...] = (
            ("publication_status", "TEXT NOT NULL DEFAULT 'draft'"),
            ("published_at", "TEXT"),
            ("submission_deadline", "TEXT"),
        )
        for column_name, column_definition in additive_columns:
            if column_name in existing_columns:
                continue
            self._connection.execute(
                f"ALTER TABLE business_offers ADD COLUMN {column_name} {column_definition}"
            )

    def _apply_business_enterprise_profile_migration(self) -> None:
        """Add the extended enterprise-profile columns to existing databases.

        The columns are additive only: existing `enterprise_id` primary keys and
        the foreign-key contracts on `business_offers` / `business_submissions`
        stay untouched. The `business_enterprises` table can also be created by
        `auth_store` with the original schema, so this migration upgrades it in
        place regardless of which component initialized the database first.
        """
        existing_columns = {
            str(row["name"])
            for row in self._connection.execute(
                "PRAGMA table_info(business_enterprises)"
            ).fetchall()
        }
        additive_columns: tuple[tuple[str, str], ...] = (
            ("profile_uuid", "TEXT"),
            ("country", "TEXT"),
            ("region", "TEXT"),
            ("activity_description", "TEXT"),
            ("email_contact", "TEXT"),
            ("phone", "TEXT"),
            ("year_founded", "INTEGER"),
            ("size_category", "TEXT"),
            ("nace_codes_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("partnership_types_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("user_keywords_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("derived_keywords_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("zones_json", "TEXT NOT NULL DEFAULT '[]'"),
        )
        for column_name, column_definition in additive_columns:
            if column_name in existing_columns:
                continue
            self._connection.execute(
                f"ALTER TABLE business_enterprises ADD COLUMN {column_name} {column_definition}"
            )

        # Backfill a stable profile UUID for any row that does not have one yet.
        # This is additive graph identity only; enterprise_id remains the live FK.
        rows_without_uuid = self._connection.execute(
            "SELECT enterprise_id FROM business_enterprises "
            "WHERE profile_uuid IS NULL OR profile_uuid = ''"
        ).fetchall()
        for row in rows_without_uuid:
            self._connection.execute(
                "UPDATE business_enterprises SET profile_uuid = ? WHERE enterprise_id = ?",
                (str(uuid4()), str(row["enterprise_id"])),
            )

    def _fetch_session_row(self, session_id: str) -> sqlite3.Row | None:
        """Return one raw SQLite row for the requested session identifier."""
        query = """
            SELECT session_id, offre_id, payload_json, created_at, updated_at
            FROM dialogue_sessions
            WHERE session_id = ?
        """
        return self._connection.execute(query, (session_id,)).fetchone()

    def _write_session(self, session: Mapping[str, Any]) -> None:
        """Insert or replace one persisted session snapshot."""
        payload_json = _serialize_json_payload(session)
        query = """
            INSERT INTO dialogue_sessions (
                session_id,
                offre_id,
                payload_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                offre_id = excluded.offre_id,
                payload_json = excluded.payload_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at
        """
        self._connection.execute(
            query,
            (
                str(session["session_id"]),
                str(session["offre_id"]),
                payload_json,
                str(session["created_at"]),
                str(session["updated_at"]),
            ),
        )
        self._connection.commit()

    def _write_offer_snapshot(self, session: Mapping[str, Any]) -> None:
        """Insert or replace the registry record associated with one offer id."""
        registry_item = _build_offer_registry_item(session)
        serialized_registry = _serialize_json_payload(registry_item or {})
        serialized_session = _serialize_json_payload(session)
        query = """
            INSERT INTO dialogue_offers (
                offre_id,
                session_id,
                is_started,
                updated_at,
                registry_json,
                session_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(offre_id) DO UPDATE SET
                session_id = excluded.session_id,
                is_started = excluded.is_started,
                updated_at = excluded.updated_at,
                registry_json = excluded.registry_json,
                session_payload_json = excluded.session_payload_json
        """
        self._connection.execute(
            query,
            (
                str(session["offre_id"]),
                str(session["session_id"]),
                1 if registry_item is not None else 0,
                str(session.get("updated_at") or session.get("created_at") or _utc_now_iso()),
                serialized_registry,
                serialized_session,
            ),
        )
        self._sync_business_records(session)
        self._connection.commit()

    def _backfill_business_records_from_offer_snapshots(self) -> None:
        """Hydrate normalized business tables from already persisted session snapshots."""
        rows = self._connection.execute(
            """
            SELECT session_payload_json
            FROM dialogue_offers
            WHERE is_started = 1
            ORDER BY updated_at DESC
            """
        ).fetchall()

        for row in rows:
            try:
                payload = json.loads(str(row["session_payload_json"]))
            except json.JSONDecodeError:
                logger.warning("Skipping one invalid dialogue offer snapshot during SQLite backfill.")
                continue

            if not isinstance(payload, Mapping):
                continue
            self._sync_business_records(payload)

    def _sync_business_records(self, session: Mapping[str, Any]) -> None:
        """Project the session snapshot into the first normalized business tables."""
        if not _is_started_offer(session):
            return

        # Owner-identity lock (spec 3.1 / P0): when the session belongs to an
        # authenticated account, that account's enterprise is the authoritative
        # owner. We must NOT rebuild owner identity from free-text chat, otherwise a
        # typed `Nom entreprise : X` would overwrite the real owner's display name /
        # profile and corrupt the market enterprise link. We only fall back to the
        # chat-derived requester record for legacy / anonymous sessions.
        owner_enterprise_id = self._existing_enterprise_id(session.get("owner_enterprise_id"))
        requester_enterprise_id: str | None = None
        if owner_enterprise_id is not None:
            requester_enterprise_id = owner_enterprise_id
        else:
            requester_record = _build_requester_enterprise_record(session)
            if requester_record is not None:
                requester_enterprise_id = str(requester_record["enterprise_id"])
                self._upsert_business_enterprise(requester_record)

        counterparty_record = _build_counterparty_enterprise_record(session)
        counterparty_enterprise_id: str | None = None
        if counterparty_record is not None:
            counterparty_enterprise_id = str(counterparty_record["enterprise_id"])
            self._upsert_business_enterprise(counterparty_record)

        offer_record = _build_business_offer_record(
            session,
            requester_enterprise_id=requester_enterprise_id,
            counterparty_enterprise_id=counterparty_enterprise_id,
        )
        if offer_record is not None:
            self._upsert_business_offer(offer_record)

        document_record = _build_business_document_record(
            session,
            requester_enterprise_id=requester_enterprise_id,
            counterparty_enterprise_id=counterparty_enterprise_id,
        )
        if document_record is not None:
            self._upsert_business_document(document_record)

    def _upsert_business_enterprise(self, record: Mapping[str, Any]) -> None:
        """Insert or refresh one normalized enterprise snapshot.

        The extended profile columns use a fill-don't-wipe conflict strategy so a
        later, sparser sync can never erase profile data captured earlier:
        - `profile_uuid` is stable (kept once assigned),
        - `user_keywords_json` (user master data) is never overwritten by the
          system-derived path,
        - optional scalar/JSON profile fields are only filled, never blanked.
        The original live columns keep their existing overwrite behavior.
        """
        existing_row = self._connection.execute(
            "SELECT * FROM business_enterprises WHERE enterprise_id = ?",
            (str(record["enterprise_id"]),),
        ).fetchone()
        prepared_record = dict(record)
        if (
            existing_row is not None
            and str(_row_value(existing_row, "role") or "").strip() == "account_owner"
            and str(record.get("source_session_id") or "").strip()
        ):
            # Session-derived offer projection must not rewrite the account owner's
            # master identity/profile fields. Those stay owned by registration and
            # explicit profile-edit flows.
            for field in (
                "display_name",
                "legal_form",
                "sector",
                "location",
                "registration_number",
                "representative_name",
                "representative_role",
                "website",
                "source_payload_json",
                "country",
                "region",
                "activity_description",
                "email_contact",
                "phone",
                "year_founded",
                "size_category",
                "nace_codes_json",
                "partnership_types_json",
                "user_keywords_json",
                "derived_keywords_json",
                "zones_json",
            ):
                prepared_record[field] = _row_value(existing_row, field)
            prepared_record["role"] = "account_owner"

        query = """
            INSERT INTO business_enterprises (
                enterprise_id,
                role,
                source_session_id,
                source_offre_id,
                display_name,
                legal_form,
                sector,
                location,
                registration_number,
                representative_name,
                representative_role,
                website,
                employee_count,
                annual_revenue_text,
                annual_revenue_amount,
                certifications_json,
                notes,
                source_payload_json,
                profile_uuid,
                country,
                region,
                activity_description,
                email_contact,
                phone,
                year_founded,
                size_category,
                nace_codes_json,
                partnership_types_json,
                user_keywords_json,
                derived_keywords_json,
                zones_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(enterprise_id) DO UPDATE SET
                role = excluded.role,
                source_session_id = excluded.source_session_id,
                source_offre_id = excluded.source_offre_id,
                display_name = excluded.display_name,
                legal_form = excluded.legal_form,
                sector = excluded.sector,
                location = excluded.location,
                registration_number = excluded.registration_number,
                representative_name = excluded.representative_name,
                representative_role = excluded.representative_role,
                website = excluded.website,
                employee_count = excluded.employee_count,
                annual_revenue_text = excluded.annual_revenue_text,
                annual_revenue_amount = excluded.annual_revenue_amount,
                certifications_json = excluded.certifications_json,
                notes = excluded.notes,
                source_payload_json = excluded.source_payload_json,
                profile_uuid = COALESCE(business_enterprises.profile_uuid, excluded.profile_uuid),
                country = COALESCE(excluded.country, business_enterprises.country),
                region = COALESCE(excluded.region, business_enterprises.region),
                activity_description = COALESCE(
                    excluded.activity_description, business_enterprises.activity_description
                ),
                email_contact = COALESCE(excluded.email_contact, business_enterprises.email_contact),
                phone = COALESCE(excluded.phone, business_enterprises.phone),
                year_founded = COALESCE(excluded.year_founded, business_enterprises.year_founded),
                size_category = COALESCE(excluded.size_category, business_enterprises.size_category),
                nace_codes_json = CASE
                    WHEN excluded.nace_codes_json IS NULL OR excluded.nace_codes_json IN ('[]', '')
                    THEN business_enterprises.nace_codes_json
                    ELSE excluded.nace_codes_json
                END,
                partnership_types_json = CASE
                    WHEN excluded.partnership_types_json IS NULL
                        OR excluded.partnership_types_json IN ('[]', '')
                    THEN business_enterprises.partnership_types_json
                    ELSE excluded.partnership_types_json
                END,
                user_keywords_json = CASE
                    WHEN excluded.user_keywords_json IS NULL
                        OR excluded.user_keywords_json IN ('[]', '')
                    THEN business_enterprises.user_keywords_json
                    ELSE excluded.user_keywords_json
                END,
                derived_keywords_json = CASE
                    WHEN excluded.derived_keywords_json IS NULL
                        OR excluded.derived_keywords_json IN ('[]', '')
                    THEN business_enterprises.derived_keywords_json
                    ELSE excluded.derived_keywords_json
                END,
                zones_json = CASE
                    WHEN excluded.zones_json IS NULL OR excluded.zones_json IN ('[]', '')
                    THEN business_enterprises.zones_json
                    ELSE excluded.zones_json
                END,
                updated_at = excluded.updated_at
        """
        self._connection.execute(
            query,
            (
                str(prepared_record["enterprise_id"]),
                str(prepared_record["role"]),
                prepared_record.get("source_session_id"),
                prepared_record.get("source_offre_id"),
                prepared_record.get("display_name"),
                prepared_record.get("legal_form"),
                prepared_record.get("sector"),
                prepared_record.get("location"),
                prepared_record.get("registration_number"),
                prepared_record.get("representative_name"),
                prepared_record.get("representative_role"),
                prepared_record.get("website"),
                prepared_record.get("employee_count"),
                prepared_record.get("annual_revenue_text"),
                prepared_record.get("annual_revenue_amount"),
                prepared_record.get("certifications_json"),
                prepared_record.get("notes"),
                prepared_record.get("source_payload_json"),
                prepared_record.get("profile_uuid") or str(uuid4()),
                prepared_record.get("country"),
                prepared_record.get("region"),
                prepared_record.get("activity_description"),
                prepared_record.get("email_contact"),
                prepared_record.get("phone"),
                prepared_record.get("year_founded"),
                prepared_record.get("size_category"),
                prepared_record.get("nace_codes_json") or "[]",
                prepared_record.get("partnership_types_json") or "[]",
                prepared_record.get("user_keywords_json") or "[]",
                prepared_record.get("derived_keywords_json") or "[]",
                prepared_record.get("zones_json") or "[]",
                prepared_record.get("created_at"),
                prepared_record.get("updated_at"),
            ),
        )

    def _upsert_business_offer(self, record: Mapping[str, Any]) -> None:
        """Insert or refresh one normalized offer snapshot."""
        query = """
            INSERT INTO business_offers (
                offre_id,
                session_id,
                requester_enterprise_id,
                counterparty_enterprise_id,
                title,
                summary,
                status,
                state,
                source_sector,
                partner_type,
                target_zone,
                partner_sector_requirement,
                partner_size_preference,
                duration_text,
                budget_text,
                budget_amount,
                exclusivity_text,
                confidentiality_text,
                company_certifications_json,
                required_partner_certifications_json,
                has_matching,
                has_documents,
                matching_candidates_count,
                review_summary,
                latest_reply,
                source_payload_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(offre_id) DO UPDATE SET
                session_id = excluded.session_id,
                requester_enterprise_id = excluded.requester_enterprise_id,
                counterparty_enterprise_id = excluded.counterparty_enterprise_id,
                title = excluded.title,
                summary = excluded.summary,
                status = excluded.status,
                state = excluded.state,
                source_sector = excluded.source_sector,
                partner_type = excluded.partner_type,
                target_zone = excluded.target_zone,
                partner_sector_requirement = excluded.partner_sector_requirement,
                partner_size_preference = excluded.partner_size_preference,
                duration_text = excluded.duration_text,
                budget_text = excluded.budget_text,
                budget_amount = excluded.budget_amount,
                exclusivity_text = excluded.exclusivity_text,
                confidentiality_text = excluded.confidentiality_text,
                company_certifications_json = excluded.company_certifications_json,
                required_partner_certifications_json = excluded.required_partner_certifications_json,
                has_matching = CASE
                    WHEN business_offers.has_matching = 1
                        AND COALESCE(excluded.has_matching, 0) = 0
                    THEN 1
                    ELSE excluded.has_matching
                END,
                has_documents = excluded.has_documents,
                matching_candidates_count = CASE
                    WHEN business_offers.has_matching = 1
                        AND excluded.matching_candidates_count IS NULL
                    THEN business_offers.matching_candidates_count
                    ELSE excluded.matching_candidates_count
                END,
                review_summary = excluded.review_summary,
                latest_reply = excluded.latest_reply,
                source_payload_json = excluded.source_payload_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at
        """
        self._connection.execute(
            query,
            (
                str(record["offre_id"]),
                str(record["session_id"]),
                record.get("requester_enterprise_id"),
                record.get("counterparty_enterprise_id"),
                record.get("title"),
                record.get("summary"),
                record.get("status"),
                record.get("state"),
                record.get("source_sector"),
                record.get("partner_type"),
                record.get("target_zone"),
                record.get("partner_sector_requirement"),
                record.get("partner_size_preference"),
                record.get("duration_text"),
                record.get("budget_text"),
                record.get("budget_amount"),
                record.get("exclusivity_text"),
                record.get("confidentiality_text"),
                record.get("company_certifications_json"),
                record.get("required_partner_certifications_json"),
                record.get("has_matching"),
                record.get("has_documents"),
                record.get("matching_candidates_count"),
                record.get("review_summary"),
                record.get("latest_reply"),
                record.get("source_payload_json"),
                record.get("created_at"),
                record.get("updated_at"),
            ),
        )

    def _upsert_business_document(self, record: Mapping[str, Any]) -> None:
        """Insert or refresh the latest generated document artefact for one offer."""
        query = """
            INSERT INTO business_documents (
                document_id,
                offre_id,
                session_id,
                requester_enterprise_id,
                counterparty_enterprise_id,
                doc_type,
                mode,
                status,
                title,
                document_text,
                clauses_used,
                metadata_json,
                context_json,
                created_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(document_id) DO UPDATE SET
                offre_id = excluded.offre_id,
                session_id = excluded.session_id,
                requester_enterprise_id = excluded.requester_enterprise_id,
                counterparty_enterprise_id = excluded.counterparty_enterprise_id,
                doc_type = excluded.doc_type,
                mode = excluded.mode,
                status = excluded.status,
                title = excluded.title,
                document_text = excluded.document_text,
                clauses_used = excluded.clauses_used,
                metadata_json = excluded.metadata_json,
                context_json = excluded.context_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at
        """
        self._connection.execute(
            query,
            (
                str(record["document_id"]),
                str(record["offre_id"]),
                str(record["session_id"]),
                record.get("requester_enterprise_id"),
                record.get("counterparty_enterprise_id"),
                record.get("doc_type"),
                record.get("mode"),
                record.get("status"),
                record.get("title"),
                record.get("document_text"),
                record.get("clauses_used"),
                record.get("metadata_json"),
                record.get("context_json"),
                record.get("created_at"),
                record.get("updated_at"),
            ),
        )


def _build_default_session(
    session_id: str,
    offre_id: str | None = None,
    owner_user_id: str | None = None,
    owner_enterprise_id: str | None = None,
    owner_company_name: str | None = None,
    owner_email: str | None = None,
) -> SessionData:
    """Create the default session payload used for new or reset sessions."""
    timestamp = _utc_now_iso()
    dialogue_state = build_empty_dialogue_state()

    return {
        "session_id": session_id,
        "offre_id": offre_id or str(uuid4()),
        "owner_user_id": owner_user_id,
        "owner_enterprise_id": owner_enterprise_id,
        "owner_company_name": owner_company_name,
        "owner_email": owner_email,
        "state": ConversationState.INIT.value,
        "language": "fr",
        "normalized_input": {
            "source": None,
            "message": None,
            "form_payload": {},
        },
        "description_brute": "",
        "entites_validees": _empty_entities_payload(),
        "dialogue_state": dialogue_state,
        "priority_status": build_priority_status(dialogue_state),
        "alerts": [],
        "champs_manquants": [],
        "pending_field": None,
        "requested_doc_type": None,
        "requested_doc_mode": None,
        "selected_candidate_id": None,
        "docgen_pending_fields": [],
        "counterparty_profile": {},
        "layer2_questions_asked": [],
        "validation_nli": None,
        "signaux_contractuels": {
            "nda_required": False,
            "exclusivity_detected": False,
        },
        "conversation_turns": 0,
        "latest_reply": None,
        "review_summary": None,
        "offre_json": None,
        "matching_payload": None,
        "docgen_context": None,
        "matching_result": None,
        "docgen_result": None,
        "suggested_actions": [],
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def _empty_entities_payload() -> dict[str, list[dict[str, Any]]]:
    """Return an empty normalized entity container for future slot filling."""
    return {field_name: [] for field_name in NORMALIZED_ENTITY_FIELDS}


def _merge_nested_dicts(target: dict[str, Any], updates: Mapping[str, Any]) -> None:
    """Recursively merge nested dictionaries into the target payload."""
    for key, value in updates.items():
        current_value = target.get(key)
        if isinstance(current_value, dict) and isinstance(value, Mapping):
            _merge_nested_dicts(target=current_value, updates=value)
            continue

        target[key] = deepcopy(value)


def _normalize_updates(session_id: str, updates: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize a partial session update payload."""
    normalized_updates = _normalize_value(dict(updates))

    if not isinstance(normalized_updates, dict):
        raise ValueError("Session updates must normalize to a dictionary payload.")

    if "session_id" in normalized_updates and normalized_updates["session_id"] != session_id:
        raise ValueError("The session identifier cannot be changed once created.")

    if "state" in normalized_updates:
        normalized_updates["state"] = ConversationState(normalized_updates["state"]).value

    return normalized_updates


def _normalize_value(value: Any) -> Any:
    """Convert enums and nested containers into JSON-friendly plain values."""
    if isinstance(value, ConversationState):
        return value.value

    if isinstance(value, Mapping):
        return {key: _normalize_value(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_normalize_value(item) for item in value]

    return deepcopy(value)


def _build_offer_registry_item(session: Mapping[str, Any]) -> OfferRegistryItem | None:
    """Derive one lightweight offer-card payload from a stored session snapshot."""
    if not _is_started_offer(session):
        return None

    offre_id = str(session.get("offre_id", "")).strip()
    session_id = str(session.get("session_id", "")).strip()
    if not offre_id or not session_id:
        return None

    state = str(session.get("state") or ConversationState.INIT.value).strip()
    updated_at = str(session.get("updated_at") or session.get("created_at") or _utc_now_iso())
    dialogue_state = session.get("dialogue_state", {})
    if not isinstance(dialogue_state, Mapping):
        dialogue_state = {}

    partner_type = _read_dialogue_slot(dialogue_state, "type_partenaire_recherche")
    zone = _read_dialogue_slot(dialogue_state, "zone_cible")
    org_name = _read_dialogue_slot(dialogue_state, "org_name")
    review_summary = str(session.get("review_summary") or "").strip()
    secteur = _read_dialogue_slot(dialogue_state, "secteur_activite")

    title = f"Offre {offre_id}"
    if partner_type and zone:
        title = f"{partner_type} - {zone}"
    elif org_name and partner_type:
        title = f"{org_name} / {partner_type}"
    elif review_summary:
        title = review_summary.splitlines()[0].strip() or title

    # PUBLICATION-SAFE summary: this string is what the marketplace exposes, so it
    # must NOT inherit the internal operational synthesis (which now carries free-
    # form partner expectations and company financials). Use the explicit public
    # opportunity text when set, otherwise a neutral candidate-facing line. The
    # full internal synthesis stays in `review_summary` (owner-only).
    public_opportunity = _read_dialogue_slot(dialogue_state, "public_opportunity_summary")
    if public_opportunity:
        summary = public_opportunity[:220]
    else:
        public_bits: list[str] = []
        if partner_type:
            public_bits.append(f"Recherche {partner_type}")
        if zone:
            public_bits.append(f"zone {zone}")
        if secteur:
            public_bits.append(f"secteur {secteur}")
        summary = " · ".join(public_bits)[:220]

    return {
        "offre_id": offre_id,
        "session_id": session_id,
        "title": title,
        "summary": summary,
        "status": "ready" if state in READY_STATES else "draft",
        "updated_at": updated_at,
        "has_matching": bool(session.get("matching_result")),
        "has_documents": bool(session.get("docgen_result")),
        "state": state,
        "conversation_turns": int(session.get("conversation_turns", 0)),
    }


def _is_started_offer(session: Mapping[str, Any]) -> bool:
    """Return ``True`` once the offer contains enough activity to appear in the registry."""
    if int(session.get("conversation_turns", 0)) > 0:
        return True

    description = str(session.get("description_brute") or "").strip()
    if description:
        return True

    dialogue_state = session.get("dialogue_state", {})
    if not isinstance(dialogue_state, Mapping):
        return False

    return any(_read_dialogue_slot(dialogue_state, key) for key in dialogue_state)


def _session_belongs_to_owner(session: Mapping[str, Any], owner_user_id: str | None) -> bool:
    """Return ``True`` when the session belongs to the requested authenticated owner."""
    if owner_user_id is None:
        return True
    return str(session.get("owner_user_id") or "").strip() == str(owner_user_id).strip()


def _read_dialogue_slot(dialogue_state: Mapping[str, Any], field_name: str) -> str:
    """Read one dialogue slot as a compact display string."""
    slot = dialogue_state.get(field_name, {})
    if not isinstance(slot, Mapping):
        return ""

    value = slot.get("value")
    if isinstance(value, list):
        cleaned_values = [str(item).strip() for item in value if str(item).strip()]
        return ", ".join(cleaned_values)
    if value is None:
        return ""
    return str(value).strip()


def _strip_revision_banner(text: str) -> str:
    """Remove every `REVISION REQUISE` banner line from public-facing text.

    The banner is a coherence flag meant for internal owner review; it must not
    appear on a document exposed publicly in the marketplace (spec P1). The LLM
    sometimes emits it as a bold mid-document heading despite instructions, so
    every standalone occurrence is removed, not only a leading line.
    """
    return re.sub(
        r"(?im)^\s*(?:\*\*)?\s*REVISION\s+REQUISEE?\s*(?:\*\*)?\s*:?\s*$\n?",
        "",
        str(text or "").replace("\r\n", "\n"),
    ).strip()


# Markers revealing that the free-text sector slot absorbed other offer fields
# (a long chat message captured wholesale). Used both to clean new offers at
# write time and as a display guard for already-polluted stored offers.
_SECTOR_POLLUTION_MARKERS: tuple[str, ...] = (
    "type de partenariat",
    "description du besoin",
    "profil du partenaire",
    "confidentialite",
    "confidentialité",
    "zone cible",
    "budget",
    "duree du partenariat",
    "durée du partenariat",
    "certifications requises",
    "echeance",
    "échéance",
)
_SECTOR_MAX_LENGTH = 90


def _clean_sector_text(value: Any) -> str | None:
    """Return a display-safe sector label from a possibly polluted slot value.

    The chat slot filler occasionally captures a whole multi-field message into
    `secteur_activite`. This helper cuts the text at the first known field
    marker, drops it entirely when it STARTS with a marker (pure pollution),
    and caps the length at a chip-friendly size on a word boundary.
    """
    text = " ".join(str(value or "").split()).strip()
    if not text:
        return None
    lowered = text.lower()
    cut = len(text)
    for marker in _SECTOR_POLLUTION_MARKERS:
        index = lowered.find(marker)
        if index == 0:
            return None
        if 0 < index < cut:
            cut = index
    text = text[:cut].rstrip(" ,;:.·|-")
    if len(text) > _SECTOR_MAX_LENGTH:
        truncated = text[:_SECTOR_MAX_LENGTH].rsplit(" ", 1)[0].rstrip(" ,;:.")
        text = truncated or text[:_SECTOR_MAX_LENGTH]
    return text.strip() or None


def _clean_certification_labels(items: list[Any]) -> list[str]:
    """Return display-safe certification labels from possibly polluted entries.

    Chat capture can leave an entry like "aucune Confidentialite : oui, ...".
    Each entry is cut at the first field marker, and pure absence sentinels
    ("aucune ...") are dropped instead of rendered as fake certifications.
    """
    cleaned: list[str] = []
    for item in items:
        text = " ".join(str(item or "").split()).strip()
        if not text:
            continue
        lowered = text.lower()
        cut = len(text)
        for marker in _SECTOR_POLLUTION_MARKERS:
            index = lowered.find(marker)
            if index >= 0:
                cut = min(cut, index)
        text = text[:cut].rstrip(" ,;:.·|-").strip()
        if not text or text.lower().startswith(("aucune", "aucun", "pas de")):
            continue
        cleaned.append(text)
    return cleaned


# Canonical phase line for RFPs served on a PUBLISHED offer. The PDF exporter
# reuses a `Phase : ... | Genere le : ... | Module Partenariat Intelligent`
# line found in the document text, so injecting it here fixes the public PDF
# header without touching the RAG generation pipeline.
_PUBLIC_RFP_PHASE_LINE = (
    "Phase : PUBLICATION / APPEL A CANDIDATURES | "
    "Genere le : {date} | Module Partenariat Intelligent"
)


def _sanitize_public_rfp_text(text: str, generated_on: str) -> str:
    """Prepare an RFP text for public serving on a published offer.

    - removes every internal `REVISION REQUISE` banner line
    - rewrites any `Phase : PRE-PUBLICATION` marker (the offer IS published)
    - injects the canonical publication phase line when the text carries none,
      so the exported PDF header shows the correct lifecycle phase
    """
    normalized = _strip_revision_banner(text)
    normalized = re.sub(
        r"(?im)(^\s*Phase\s*:\s*)PRE-PUBLICATION",
        r"\1PUBLICATION / APPEL A CANDIDATURES",
        normalized,
    )
    if not re.search(r"(?im)^\s*Phase\s*:\s*.+\|\s*Genere le\s*:", normalized):
        phase_line = _PUBLIC_RFP_PHASE_LINE.format(date=generated_on)
        normalized = f"{phase_line}\n\n{normalized.lstrip()}"
    return normalized.strip()


# A heading announcing the RFP's expected-documents section, with or without
# markdown bold markers (e.g. `**Documents à Fournir**`, `Pieces attendues :`).
_RFP_DOCUMENTS_HEADING = re.compile(
    r"(?i)^\s*(?:\*\*)?\s*(?:documents?|pi[eè]ces?)\s+"
    r"(?:[aà]\s+fournir|attendu(?:e)?s?|requis(?:es)?|demand[eé](?:e)?s?)"
    r"\s*(?:\*\*)?\s*:?\s*$"
)
_RFP_DOCUMENT_BULLET = re.compile(r"^(?:[*\-•]|\d+[.)])\s+(.+)$")


def _extract_rfp_required_documents(text: str, max_items: int = 12) -> list[str]:
    """Extract the candidate document checklist published inside an RFP.

    Reads the bullet list under the first "Documents à fournir"-style heading.
    Nothing is invented: when the RFP has no such section, the caller falls
    back to the standard submission checklist.
    """
    items: list[str] = []
    in_section = False
    for line in str(text or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if not in_section:
            if _RFP_DOCUMENTS_HEADING.match(stripped):
                in_section = True
            continue
        if not stripped:
            continue
        bullet = _RFP_DOCUMENT_BULLET.match(stripped)
        if bullet:
            item = " ".join(bullet.group(1).split()).rstrip(" ;.")
            if item and len(item) <= 120:
                items.append(item)
                if len(items) >= max_items:
                    break
            continue
        if items:
            # First non-bullet line after the list (next heading/paragraph).
            break
        # Intro sentence between the heading and the bullets: skip it.
    return items


def _serialize_json_payload(payload: Any) -> str:
    """Serialize one JSON-compatible value into a stable SQLite text payload."""
    return json.dumps(_normalize_value(payload), ensure_ascii=False, separators=(",", ":"))


def _row_value(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    """Return one row value defensively, tolerating absent columns."""
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def _decode_json_list(raw_value: Any) -> list[Any]:
    """Decode one JSON array column into a Python list."""
    if not raw_value:
        return []
    try:
        decoded = json.loads(str(raw_value))
    except (json.JSONDecodeError, ValueError):
        return []
    return list(decoded) if isinstance(decoded, list) else []


def _decode_json_object(raw_value: Any) -> dict[str, Any]:
    """Decode one JSON object column into a Python dict."""
    if not raw_value:
        return {}
    try:
        decoded = json.loads(str(raw_value))
    except (json.JSONDecodeError, ValueError):
        return {}
    return dict(decoded) if isinstance(decoded, Mapping) else {}


def _business_offer_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one business_offers row into a JSON-friendly dictionary."""
    return {
        "offre_id": str(row["offre_id"]),
        "session_id": str(row["session_id"]),
        "requester_enterprise_id": _row_value(row, "requester_enterprise_id"),
        "counterparty_enterprise_id": _row_value(row, "counterparty_enterprise_id"),
        "title": str(row["title"]),
        "summary": str(row["summary"]),
        "status": str(row["status"]),
        "state": str(row["state"]) if row["state"] is not None else None,
        "publication_status": str(_row_value(row, "publication_status", "draft") or "draft"),
        "published_at": _row_value(row, "published_at"),
        "submission_deadline": _row_value(row, "submission_deadline"),
        # Read-side display guard: offers stored before the write-time cleanup
        # may carry a polluted sector; never surface it raw.
        "source_sector": _clean_sector_text(_row_value(row, "source_sector")),
        "partner_type": _row_value(row, "partner_type"),
        "target_zone": _row_value(row, "target_zone"),
        "partner_sector_requirement": _row_value(row, "partner_sector_requirement"),
        "partner_size_preference": _row_value(row, "partner_size_preference"),
        "duration_text": _row_value(row, "duration_text"),
        "budget_text": _row_value(row, "budget_text"),
        "budget_amount": _row_value(row, "budget_amount"),
        "exclusivity_text": _row_value(row, "exclusivity_text"),
        "confidentiality_text": _row_value(row, "confidentiality_text"),
        "company_certifications": _decode_json_list(_row_value(row, "company_certifications_json")),
        "required_partner_certifications": _clean_certification_labels(
            _decode_json_list(_row_value(row, "required_partner_certifications_json"))
        ),
        "has_matching": bool(_row_value(row, "has_matching", 0)),
        "has_documents": bool(_row_value(row, "has_documents", 0)),
        "matching_candidates_count": _row_value(row, "matching_candidates_count"),
        "review_summary": _row_value(row, "review_summary"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _business_document_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one business_documents row into a JSON-friendly dictionary."""
    return {
        "document_id": str(row["document_id"]),
        "offre_id": str(row["offre_id"]),
        "session_id": str(row["session_id"]),
        "doc_type": str(row["doc_type"]),
        "mode": _row_value(row, "mode"),
        "status": str(row["status"]),
        "title": str(row["title"]),
        "document_text": str(_row_value(row, "document_text", "") or ""),
        "clauses_used": _row_value(row, "clauses_used"),
        "metadata": _decode_json_object(_row_value(row, "metadata_json")),
        "context": _decode_json_object(_row_value(row, "context_json")),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _business_submission_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one business_submissions row into a JSON-friendly dictionary."""
    return {
        "submission_id": str(row["submission_id"]),
        "offre_id": str(row["offre_id"]),
        "applicant_enterprise_id": _row_value(row, "applicant_enterprise_id"),
        "applicant_name": _row_value(row, "applicant_name"),
        "motivation": _row_value(row, "motivation"),
        "proposed_budget_text": _row_value(row, "proposed_budget_text"),
        "proposed_budget_amount": _row_value(row, "proposed_budget_amount"),
        "status": str(row["status"]),
        "completeness_status": str(row["completeness_status"]),
        "risk_level": _row_value(row, "risk_level"),
        "risk_score": _row_value(row, "risk_score"),
        "matching_score": _row_value(row, "matching_score"),
        "bass_score": _row_value(row, "bass_score"),
        "payload": _decode_json_object(_row_value(row, "payload_json")),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _business_enterprise_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one business_enterprises row into a JSON-friendly dictionary.

    Tolerates rows created before the profile extension (the extra columns are
    read defensively), so it works during and after the additive migration.
    """
    return {
        "enterprise_id": str(row["enterprise_id"]),
        "role": str(row["role"]),
        "profile_uuid": _row_value(row, "profile_uuid"),
        "source_session_id": _row_value(row, "source_session_id"),
        "source_offre_id": _row_value(row, "source_offre_id"),
        "display_name": _row_value(row, "display_name"),
        "legal_form": _row_value(row, "legal_form"),
        "sector": _row_value(row, "sector"),
        "location": _row_value(row, "location"),
        "country": _row_value(row, "country"),
        "region": _row_value(row, "region"),
        "registration_number": _row_value(row, "registration_number"),
        "representative_name": _row_value(row, "representative_name"),
        "representative_role": _row_value(row, "representative_role"),
        "website": _row_value(row, "website"),
        "email_contact": _row_value(row, "email_contact"),
        "phone": _row_value(row, "phone"),
        "activity_description": _row_value(row, "activity_description"),
        "year_founded": _row_value(row, "year_founded"),
        "size_category": _row_value(row, "size_category"),
        "employee_count": _row_value(row, "employee_count"),
        "annual_revenue_text": _row_value(row, "annual_revenue_text"),
        "annual_revenue_amount": _row_value(row, "annual_revenue_amount"),
        "certifications": _decode_json_list(_row_value(row, "certifications_json")),
        "nace_codes": _decode_json_list(_row_value(row, "nace_codes_json")),
        "zones": _decode_json_list(_row_value(row, "zones_json")),
        "partnership_types": _decode_json_list(_row_value(row, "partnership_types_json")),
        "user_keywords": _decode_json_list(_row_value(row, "user_keywords_json")),
        "derived_keywords": _decode_json_list(_row_value(row, "derived_keywords_json")),
        "notes": _row_value(row, "notes"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


CANDIDATE_PROFILE_ROLE: str = "candidate_profile"


def _project_matching_profile(row: sqlite3.Row) -> dict[str, Any]:
    """Project one enterprise row into the exact Matching runtime profile shape.

    The returned dict matches the JSON fixture contract consumed by the Matching
    indexer/runtime (profil_id, org, statut, secteur, country, nace_codes,
    certifications, zones, taille, types_partenariat, description, keywords), so swapping the
    profile source from JSON to DB leaves the C1/C2/C3 logic untouched.
    """
    source_payload = _decode_json_object(_row_value(row, "source_payload_json"))
    statut = str(source_payload.get("statut") or "actif").strip() or "actif"
    country = str(
        _row_value(row, "country")
        or source_payload.get("country")
        or source_payload.get("pays")
        or ""
    ).strip()

    effectif = _row_value(row, "employee_count")
    ca_mad = _row_value(row, "annual_revenue_amount")
    categorie = _row_value(row, "size_category")
    taille: dict[str, Any] = {}
    if effectif is not None:
        taille["effectif"] = effectif
    if ca_mad is not None:
        taille["ca_mad"] = ca_mad
    if categorie:
        taille["categorie"] = categorie

    # Keywords stay BOTH user-provided and system-enriched: the runtime keyword
    # list is the union (user first), so enrichment augments and never replaces.
    user_keywords = _decode_json_list(_row_value(row, "user_keywords_json"))
    derived_keywords = _decode_json_list(_row_value(row, "derived_keywords_json"))
    keywords: list[str] = []
    seen: set[str] = set()
    for keyword in [*user_keywords, *derived_keywords]:
        normalized = str(keyword).strip()
        if not normalized or normalized.casefold() in seen:
            continue
        seen.add(normalized.casefold())
        keywords.append(normalized)

    return {
        "profil_id": str(row["enterprise_id"]),
        "org": str(_row_value(row, "display_name") or ""),
        "statut": statut,
        "secteur": str(_row_value(row, "sector") or ""),
        "country": country or None,
        "nace_codes": _decode_json_list(_row_value(row, "nace_codes_json")),
        "certifications": _decode_json_list(_row_value(row, "certifications_json")),
        "zones": _decode_json_list(_row_value(row, "zones_json")),
        "taille": taille,
        "types_partenariat": _decode_json_list(_row_value(row, "partnership_types_json")),
        "description": str(_row_value(row, "activity_description") or ""),
        "keywords": keywords,
    }


# Registered platform accounts carry this role; eligible ones join the matching pool.
ACCOUNT_OWNER_ROLE: str = "account_owner"


def _augment_account_owner_projection(
    row: sqlite3.Row, profile: dict[str, Any]
) -> dict[str, Any]:
    """Fill a prudent zone fallback for an owner projection using real location data.

    Registered owners often carry a city/region without an explicit `zones` list.
    Matching's C3 zone filter needs at least one zone, so when `zones` is empty we
    fall back to the real region/location/country already stored on the row. This
    reuses existing data only - nothing is invented.
    """
    if not profile.get("zones"):
        for column in ("region", "location", "country"):
            fallback = _row_value(row, column)
            if fallback and str(fallback).strip():
                profile["zones"] = [str(fallback).strip()]
                break
    return profile


def _is_account_owner_matching_eligible(profile: Mapping[str, Any]) -> bool:
    """Return True when a registered owner profile is complete enough to be matched.

    All conditions are required, so empty or barely-started accounts never pollute
    the candidate pool:
    - active status (matching C3 keeps only `actif` candidates)
    - a non-empty sector
    - a non-empty activity description
    - at least one zone (after the location fallback)
    - at least one partnership type OR one keyword

    The check runs on the already-normalized runtime shape, so the eligibility
    rule lives in exactly one place and mirrors what matching actually consumes.
    """
    if str(profile.get("statut") or "").strip().lower() != "actif":
        return False
    if not str(profile.get("secteur") or "").strip():
        return False
    if not str(profile.get("description") or "").strip():
        return False
    if not (profile.get("zones") or []):
        return False
    if not (profile.get("types_partenariat") or []) and not (profile.get("keywords") or []):
        return False
    return True


# Fields that contribute to the profile completeness indicator, in priority order.
_COMPLETENESS_FIELDS: tuple[tuple[str, str], ...] = (
    ("display_name", "Nom de l'entreprise"),
    ("sector", "Secteur"),
    ("country", "Pays"),
    ("region", "Ville / region"),
    ("legal_form", "Forme juridique"),
    ("representative_name", "Representant"),
    ("activity_description", "Description de l'activite"),
    ("registration_number", "RC / ICE"),
    ("website", "Site web"),
    ("phone", "Telephone"),
    ("employee_count", "Effectif"),
    ("annual_revenue_amount", "Chiffre d'affaires"),
    ("certifications", "Certifications"),
    ("zones", "Zones couvertes"),
    ("partnership_types", "Types de partenariat"),
    ("nace_codes", "Codes NACE"),
    ("user_keywords", "Mots-cles"),
)


def _completeness_field_filled(profile: Mapping[str, Any], field: str) -> bool:
    """Return True when one completeness field carries a meaningful value."""
    value = profile.get(field)
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    if isinstance(value, (int, float)):
        return value > 0
    return bool(value)


def _compute_profile_completeness(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Compute a deterministic profile-completeness summary for the UI foundation."""
    filled: list[str] = []
    missing: list[str] = []
    for field, label in _COMPLETENESS_FIELDS:
        if _completeness_field_filled(profile, field):
            filled.append(label)
        else:
            missing.append(label)
    total = len(_COMPLETENESS_FIELDS)
    score = round(100 * len(filled) / total) if total else 0
    if score >= 80:
        level = "complete"
    elif score >= 50:
        level = "partial"
    else:
        level = "incomplete"
    return {
        "score": score,
        "level": level,
        "filled": filled,
        "missing": missing,
    }


def _business_enterprise_directory_summary(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact directory-card view of one enterprise profile."""
    return {
        "enterprise_id": profile.get("enterprise_id"),
        "profile_uuid": profile.get("profile_uuid"),
        "display_name": profile.get("display_name"),
        "sector": profile.get("sector"),
        "country": profile.get("country"),
        "region": profile.get("region") or profile.get("location"),
        "legal_form": profile.get("legal_form"),
        "size_category": profile.get("size_category"),
        "partnership_types": profile.get("partnership_types", []),
        "certifications": profile.get("certifications", []),
        "zones": profile.get("zones", []),
        "role": profile.get("role"),
        "completeness_score": _compute_profile_completeness(profile)["score"],
        "updated_at": profile.get("updated_at"),
    }


def _matching_run_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one matching_runs row into a JSON-friendly summary dictionary."""
    return {
        "run_id": str(row["run_id"]),
        "offre_id": str(row["offre_id"]),
        "session_id": _row_value(row, "session_id"),
        "requester_enterprise_id": _row_value(row, "requester_enterprise_id"),
        "nb_candidats_c1": _row_value(row, "nb_candidats_c1"),
        "nb_candidats_c2": _row_value(row, "nb_candidats_c2"),
        "nb_apres_filtres_c3": _row_value(row, "nb_apres_filtres_c3"),
        "nb_final": _row_value(row, "nb_final"),
        "top_n_count": int(_row_value(row, "top_n_count", 0) or 0),
        "matching_payload": _decode_json_object(_row_value(row, "matching_payload_json")),
        "metadata": _decode_json_object(_row_value(row, "metadata_json")),
        "created_at": str(row["created_at"]),
    }


def _chat_message_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one chat_messages row into a JSON-friendly dictionary."""
    return {
        "message_id": str(row["message_id"]),
        "session_id": str(row["session_id"]),
        "offre_id": _row_value(row, "offre_id"),
        "channel": str(row["channel"]),
        "role": str(row["role"]),
        "content": str(_row_value(row, "content", "") or ""),
        "created_at": str(row["created_at"]),
    }


def _matching_run_candidate_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one matching_run_candidates row into a JSON-friendly dictionary."""
    passed = _row_value(row, "passed_c3")
    return {
        "rank": int(_row_value(row, "rank", 0) or 0),
        "profil_id": _row_value(row, "profil_id"),
        "org": _row_value(row, "org"),
        "rrf_score": _row_value(row, "rrf_score"),
        "rang_c1": _row_value(row, "rang_c1"),
        "rang_c2": _row_value(row, "rang_c2"),
        "passed_c3": (bool(passed) if passed is not None else None),
        "score_c1_cosinus": _row_value(row, "score_c1_cosinus"),
        "score_c2_bm25": _row_value(row, "score_c2_bm25"),
        "raison_c3": _row_value(row, "raison_c3"),
        "payload": _decode_json_object(_row_value(row, "payload_json")),
    }


def _bass_shadow_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one isolated BASS shadow row into an auditable dictionary."""
    calibrated = _row_value(row, "calibrated")
    ranking_affected = _row_value(row, "ranking_affected")
    return {
        "bass_shadow_id": str(row["bass_shadow_id"]),
        "run_id": str(row["run_id"]),
        "candidate_id": str(row["candidate_id"]),
        "profil_id": _row_value(row, "profil_id"),
        "status": str(_row_value(row, "status", "unknown") or "unknown"),
        "model_version": _row_value(row, "model_version"),
        "expert_fit_probability": _row_value(row, "expert_fit_probability"),
        "calibrated": bool(calibrated),
        "ranking_affected": bool(ranking_affected),
        "result": _decode_json_object(_row_value(row, "result_json")),
        "created_at": str(row["created_at"]),
    }


def _business_relationship_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert one business_enterprise_relationships row into a dictionary."""
    return {
        "relationship_id": str(row["relationship_id"]),
        "source_enterprise_id": str(row["source_enterprise_id"]),
        "target_enterprise_id": str(row["target_enterprise_id"]),
        "relationship_type": str(row["relationship_type"]),
        "status": _row_value(row, "status"),
        "edge_source": _row_value(row, "edge_source"),
        "edge_confidence": _row_value(row, "edge_confidence"),
        "metadata": _decode_json_object(_row_value(row, "metadata_json")),
        "source_payload": _decode_json_object(_row_value(row, "source_payload_json")),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _classify_size_category(employee_count: int | None) -> str | None:
    """Classify an enterprise into a French-style size band from its headcount.

    This is a deterministic mapping of trusted, user-provided headcount data (not
    invented information). Returns None when no usable headcount is available.
    """
    if employee_count is None or employee_count <= 0:
        return None
    if employee_count < 10:
        return "TPE"
    if employee_count < 250:
        return "PME"
    if employee_count < 5000:
        return "ETI"
    return "GE"


def _derive_enterprise_keywords(
    sector: str | None,
    certifications: list[str] | None,
    activity_description: str | None,
) -> list[str]:
    """Derive system-side keywords from trusted company-profile fields.

    These are *system-enriched* keywords kept strictly separate from any
    user-provided keywords. Enrichment uses only structured, trusted fields
    (sector and certifications) so nothing is invented; the free-text activity
    description is intentionally not tokenized here to avoid noisy keywords.
    """
    _ = activity_description  # reserved for a future, smarter enrichment pass
    candidates: list[str] = []
    if sector:
        candidates.append(sector)
    for certification in certifications or []:
        cleaned = str(certification).strip()
        normalized = cleaned.casefold()
        absent_or_contaminated = (
            normalized in {"aucun", "aucune", "none", "-"}
            or normalized.startswith("aucune certification")
            or normalized.startswith("sans certification")
            or "confidentialite" in normalized
            or "confidentialité" in normalized
        )
        if cleaned and not absent_or_contaminated:
            candidates.append(cleaned)

    seen: set[str] = set()
    keywords: list[str] = []
    for candidate in candidates:
        normalized = candidate.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        keywords.append(normalized)
    return keywords


def _build_candidate_enterprise_record(
    profile: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Map one Matching fixture profile onto the normalized enterprise record.

    Field mapping (company-side master data only):
        org -> display_name, secteur -> sector, nace_codes -> nace_codes_json,
        certifications -> certifications_json, zones -> zones_json (+ first zone
        as location), taille.{effectif,ca_mad,categorie} -> employee_count /
        annual_revenue_amount / size_category, types_partenariat ->
        partnership_types_json (legitimate for a candidate company),
        description -> activity_description, keywords -> user_keywords_json.
    The whole raw profile is kept in source_payload_json (preserves `statut`).
    """
    profil_id = str(profile.get("profil_id") or "").strip()
    if not profil_id:
        return None

    taille = profile.get("taille") or {}
    if not isinstance(taille, Mapping):
        taille = {}
    zones = [str(zone).strip() for zone in (profile.get("zones") or []) if str(zone).strip()]
    ca_mad = taille.get("ca_mad")
    timestamp = _utc_now_iso()

    return {
        "enterprise_id": profil_id,
        "role": CANDIDATE_PROFILE_ROLE,
        "source_session_id": None,
        "source_offre_id": None,
        "display_name": str(profile.get("org") or "").strip() or None,
        "legal_form": None,
        "sector": str(profile.get("secteur") or "").strip() or None,
        "location": zones[0] if zones else None,
        "registration_number": None,
        "representative_name": None,
        "representative_role": None,
        "website": None,
        "employee_count": _parse_int(taille.get("effectif")),
        "annual_revenue_text": (str(ca_mad).strip() if ca_mad is not None else None),
        "annual_revenue_amount": _parse_number(ca_mad),
        "certifications_json": _serialize_json_payload(list(profile.get("certifications") or [])),
        "notes": None,
        "source_payload_json": _serialize_json_payload(dict(profile)),
        # `pays` is the enriched-dataset country field; absent in the legacy 55 set
        # (stays None there). `partnered_with` stays in source_payload_json and is
        # projected to edges separately, never stored as enterprise JSON.
        "country": str(profile.get("pays") or "").strip() or None,
        "region": None,
        "activity_description": str(profile.get("description") or "").strip() or None,
        "email_contact": None,
        "phone": None,
        "year_founded": None,
        "size_category": str(taille.get("categorie") or "").strip() or None,
        "nace_codes_json": _serialize_json_payload(list(profile.get("nace_codes") or [])),
        # A candidate company's offered partnership types ARE company master data.
        "partnership_types_json": _serialize_json_payload(
            list(profile.get("types_partenariat") or [])
        ),
        # Imported dataset keywords are treated as provided master keywords; the
        # derived (system-enriched) slot stays empty so projection parity holds.
        "user_keywords_json": _serialize_json_payload(list(profile.get("keywords") or [])),
        "derived_keywords_json": _serialize_json_payload([]),
        "zones_json": _serialize_json_payload(zones),
        "created_at": timestamp,
        "updated_at": timestamp,
    }


def _build_requester_enterprise_record(session: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build the normalized requester enterprise record for the current session."""
    dialogue_state = _extract_dialogue_state(session)
    display_name = _read_dialogue_slot(dialogue_state, "org_name")
    owner_company_name = str(session.get("owner_company_name") or "").strip()
    owner_enterprise_id = str(session.get("owner_enterprise_id") or "").strip()
    owner_user_id = str(session.get("owner_user_id") or "").strip()
    if not display_name and owner_company_name:
        display_name = owner_company_name
    if not display_name or _looks_like_placeholder(display_name):
        return None

    session_id = str(session.get("session_id") or "").strip()
    offre_id = str(session.get("offre_id") or "").strip()
    created_at = str(session.get("created_at") or _utc_now_iso())
    updated_at = str(session.get("updated_at") or created_at)

    raw_payload = {
        "dialogue_state": {
            "org_name": _slot_payload(dialogue_state, "org_name"),
            "forme_juridique": _slot_payload(dialogue_state, "forme_juridique"),
            "secteur_activite": _slot_payload(dialogue_state, "secteur_activite"),
            "zone_implantation": _slot_payload(dialogue_state, "zone_implantation"),
            "certifications_entreprise": _slot_payload(dialogue_state, "certifications_entreprise"),
            "taille_effectif": _slot_payload(dialogue_state, "taille_effectif"),
            "chiffre_affaires_annuel_mad": _slot_payload(
                dialogue_state,
                "chiffre_affaires_annuel_mad",
            ),
            "description_activite": _slot_payload(dialogue_state, "description_activite"),
        },
    }

    annual_revenue_text = _read_dialogue_slot(dialogue_state, "chiffre_affaires_annuel_mad")
    sector = _read_dialogue_slot(dialogue_state, "secteur_activite") or None
    activity_description = _read_dialogue_slot(dialogue_state, "description_activite") or None
    employee_count = _parse_int(_read_dialogue_slot(dialogue_state, "taille_effectif"))
    company_certifications = _extract_list_from_dialogue_state(
        dialogue_state, "certifications_entreprise"
    )
    owner_email = str(session.get("owner_email") or "").strip() or None
    return {
        "enterprise_id": owner_enterprise_id or f"requester:{session_id}",
        "role": "account_owner" if owner_user_id else "requester",
        "source_session_id": session_id,
        "source_offre_id": offre_id,
        "display_name": display_name,
        "legal_form": _read_dialogue_slot(dialogue_state, "forme_juridique") or None,
        "sector": sector,
        "location": _read_dialogue_slot(dialogue_state, "zone_implantation") or None,
        "registration_number": None,
        "representative_name": None,
        "representative_role": None,
        "website": None,
        "employee_count": employee_count,
        "annual_revenue_text": annual_revenue_text or None,
        "annual_revenue_amount": _parse_number(annual_revenue_text),
        "certifications_json": _serialize_json_payload(company_certifications),
        "notes": activity_description or owner_user_id or None,
        "source_payload_json": _serialize_json_payload(raw_payload),
        # --- Extended profile fields (company-side, opportunistic only) ---------
        # profile_uuid is assigned by the upsert (stable once set).
        "country": None,           # not reliably captured in the current flow
        "region": None,            # zone_implantation already mapped to `location`
        "activity_description": activity_description,
        "email_contact": owner_email,   # trusted: the authenticated account email
        "phone": None,
        "year_founded": None,      # only free-text seniority exists, not a year
        "size_category": _classify_size_category(employee_count),
        "nace_codes_json": _serialize_json_payload([]),  # no company NACE in flow
        # Partnership requirements are NOT company master data -> left empty.
        "partnership_types_json": _serialize_json_payload([]),
        "user_keywords_json": _serialize_json_payload([]),  # no keyword input yet
        "derived_keywords_json": _serialize_json_payload(
            _derive_enterprise_keywords(sector, company_certifications, activity_description)
        ),
        "created_at": created_at,
        "updated_at": updated_at,
    }


def _build_counterparty_enterprise_record(session: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build the normalized external counterparty record when document mode needs one."""
    counterparty_profile = session.get("counterparty_profile", {})
    if not isinstance(counterparty_profile, Mapping):
        counterparty_profile = {}

    display_name = str(counterparty_profile.get("counterparty_name") or "").strip()
    if not display_name or _looks_like_placeholder(display_name):
        return None

    offre_id = str(session.get("offre_id") or "").strip()
    session_id = str(session.get("session_id") or "").strip()
    created_at = str(session.get("created_at") or _utc_now_iso())
    updated_at = str(session.get("updated_at") or created_at)

    representative = str(counterparty_profile.get("counterparty_representative") or "").strip()
    counterparty_sector = str(counterparty_profile.get("counterparty_sector") or "").strip() or None
    return {
        "enterprise_id": f"counterparty:{offre_id}",
        "role": "counterparty",
        "source_session_id": session_id,
        "source_offre_id": offre_id,
        "display_name": display_name,
        "legal_form": None,
        "sector": counterparty_sector,
        "location": str(counterparty_profile.get("counterparty_zone") or "").strip() or None,
        "registration_number": (
            str(counterparty_profile.get("counterparty_registration") or "").strip() or None
        ),
        "representative_name": representative or None,
        "representative_role": None,
        "website": None,
        "employee_count": None,
        "annual_revenue_text": None,
        "annual_revenue_amount": None,
        "certifications_json": _serialize_json_payload([]),
        "notes": None,
        "source_payload_json": _serialize_json_payload(dict(counterparty_profile)),
        # --- Extended profile fields (only what a document counterparty provides) -
        "country": None,
        "region": None,
        "activity_description": None,
        "email_contact": None,
        "phone": None,
        "year_founded": None,
        "size_category": None,
        "nace_codes_json": _serialize_json_payload([]),
        "partnership_types_json": _serialize_json_payload([]),
        "user_keywords_json": _serialize_json_payload([]),
        "derived_keywords_json": _serialize_json_payload(
            _derive_enterprise_keywords(counterparty_sector, [], None)
        ),
        "created_at": created_at,
        "updated_at": updated_at,
    }


def _build_business_offer_record(
    session: Mapping[str, Any],
    *,
    requester_enterprise_id: str | None,
    counterparty_enterprise_id: str | None,
) -> dict[str, Any] | None:
    """Project one session snapshot into the normalized offer table."""
    registry_item = _build_offer_registry_item(session)
    if registry_item is None:
        return None

    dialogue_state = _extract_dialogue_state(session)
    matching_result = session.get("matching_result", {})
    if not isinstance(matching_result, Mapping):
        matching_result = {}

    offre_json = session.get("offre_json")
    if not isinstance(offre_json, Mapping):
        offre_json = {}

    budget_text = _read_dialogue_slot(dialogue_state, "budget_partenariat_mad")
    source_payload = {
        "offre_json": dict(offre_json),
        "matching_payload": deepcopy(session.get("matching_payload")),
        "docgen_context": deepcopy(session.get("docgen_context")),
        "priority_status": deepcopy(session.get("priority_status")),
        "alerts": deepcopy(session.get("alerts", [])),
        "signaux_contractuels": deepcopy(session.get("signaux_contractuels", {})),
    }

    return {
        "offre_id": str(session.get("offre_id") or "").strip(),
        "session_id": str(session.get("session_id") or "").strip(),
        "requester_enterprise_id": requester_enterprise_id,
        "counterparty_enterprise_id": counterparty_enterprise_id,
        "title": str(registry_item.get("title") or "Offre").strip(),
        "summary": str(registry_item.get("summary") or "").strip(),
        "status": str(registry_item.get("status") or "draft").strip(),
        "state": str(session.get("state") or ConversationState.INIT.value).strip(),
        # Sanitized at write time: the sector slot must stay a compact label,
        # never a whole multi-field chat message (partner type, need, profile).
        "source_sector": _clean_sector_text(
            _read_dialogue_slot(dialogue_state, "secteur_activite")
        ),
        "partner_type": _read_dialogue_slot(dialogue_state, "type_partenaire_recherche") or None,
        "target_zone": _read_dialogue_slot(dialogue_state, "zone_cible") or None,
        "partner_sector_requirement": (
            _read_dialogue_slot(dialogue_state, "exigences_sectorielles_partenaire") or None
        ),
        "partner_size_preference": (
            _read_dialogue_slot(dialogue_state, "preference_taille_partenaire") or None
        ),
        "duration_text": _read_dialogue_slot(dialogue_state, "duree_partenariat") or None,
        "budget_text": budget_text or None,
        "budget_amount": _parse_number(budget_text),
        "exclusivity_text": _read_dialogue_slot(dialogue_state, "exclusivite_partenariat") or None,
        "confidentiality_text": (
            _read_dialogue_slot(dialogue_state, "confidentialite_partagee") or None
        ),
        "company_certifications_json": _serialize_json_payload(
            _extract_list_from_dialogue_state(dialogue_state, "certifications_entreprise")
        ),
        "required_partner_certifications_json": _serialize_json_payload(
            _extract_list_from_dialogue_state(
                dialogue_state,
                "certifications_requises_partenaire",
            )
        ),
        "has_matching": 1 if session.get("matching_result") else 0,
        "has_documents": 1 if session.get("docgen_result") else 0,
        "matching_candidates_count": _parse_int(matching_result.get("nb_final")),
        "review_summary": str(session.get("review_summary") or "").strip() or None,
        "latest_reply": str(session.get("latest_reply") or "").strip() or None,
        "source_payload_json": _serialize_json_payload(source_payload),
        "created_at": str(session.get("created_at") or _utc_now_iso()),
        "updated_at": str(session.get("updated_at") or session.get("created_at") or _utc_now_iso()),
    }


def _build_business_document_record(
    session: Mapping[str, Any],
    *,
    requester_enterprise_id: str | None,
    counterparty_enterprise_id: str | None,
) -> dict[str, Any] | None:
    """Project the latest generated document artefact into the normalized table."""
    docgen_result = session.get("docgen_result", {})
    if not isinstance(docgen_result, Mapping) or not docgen_result:
        return None

    docgen_context = session.get("docgen_context", {})
    if not isinstance(docgen_context, Mapping):
        docgen_context = {}

    doc_type = str(docgen_result.get("doc_type") or docgen_context.get("doc_type") or "").strip().upper()
    if not doc_type:
        return None

    mode = str(docgen_context.get("mode") or "").strip().upper() or None
    offre_id = str(session.get("offre_id") or docgen_result.get("offre_id") or "").strip()
    session_id = str(session.get("session_id") or "").strip()
    created_at = str(session.get("created_at") or _utc_now_iso())
    updated_at = str(session.get("updated_at") or created_at)
    document_id = _build_document_id(offre_id, doc_type, mode)
    title = doc_type
    offer_registry = _build_offer_registry_item(session)
    if offer_registry is not None and offer_registry.get("title"):
        title = f"{doc_type} - {offer_registry['title']}"

    metadata = docgen_result.get("metadata", {})
    if not isinstance(metadata, Mapping):
        metadata = {}

    return {
        "document_id": document_id,
        "offre_id": offre_id,
        "session_id": session_id,
        "requester_enterprise_id": requester_enterprise_id,
        "counterparty_enterprise_id": counterparty_enterprise_id,
        "doc_type": doc_type,
        "mode": mode,
        "status": "generated",
        "title": title,
        "document_text": str(docgen_result.get("document") or "").strip(),
        "clauses_used": _parse_int(docgen_result.get("clauses_used")),
        "metadata_json": _serialize_json_payload(metadata),
        "context_json": _serialize_json_payload(dict(docgen_context)),
        "created_at": created_at,
        "updated_at": updated_at,
    }


def _extract_dialogue_state(session: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the current dialogue-state mapping or an empty mapping fallback."""
    dialogue_state = session.get("dialogue_state", {})
    if not isinstance(dialogue_state, Mapping):
        return {}
    return dialogue_state


def _slot_payload(dialogue_state: Mapping[str, Any], field_name: str) -> Any:
    """Return one raw slot payload for persistence helpers."""
    slot = dialogue_state.get(field_name)
    return deepcopy(slot) if isinstance(slot, Mapping) else {}


def _extract_list_from_dialogue_state(
    dialogue_state: Mapping[str, Any],
    field_name: str,
) -> list[str]:
    """Normalize one dialogue slot into a clean list of strings."""
    slot = dialogue_state.get(field_name, {})
    if not isinstance(slot, Mapping):
        return []

    value = slot.get("value")
    if isinstance(value, list):
        items = value
    elif value is None:
        items = []
    else:
        normalized_text = str(value).replace("\n", ",").replace(";", ",")
        items = normalized_text.split(",")

    cleaned_items: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = str(item).strip()
        if not cleaned or _looks_like_placeholder(cleaned):
            continue
        dedupe_key = cleaned.casefold()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        cleaned_items.append(cleaned)
    return cleaned_items


def _parse_number(value: Any) -> float | None:
    """Extract the first numeric token from a free-text amount-like field."""
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None

    normalized = text.replace("\u202f", " ").replace(" ", "")
    normalized = normalized.replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", normalized)
    if match is None:
        return None

    try:
        return float(match.group(0))
    except ValueError:
        return None


def _parse_int(value: Any) -> int | None:
    """Extract one integer-like value from a free-text field."""
    number = _parse_number(value)
    if number is None:
        return None
    return int(number)


def _looks_like_placeholder(value: str) -> bool:
    """Return ``True`` for placeholder values that should not become business facts."""
    normalized = str(value).strip().casefold()
    return not normalized or "a completer" in normalized


def _build_document_id(offre_id: str, doc_type: str, mode: str | None) -> str:
    """Build a deterministic latest-document identifier for one offer/doc mode."""
    normalized_doc_type = _slug_token(doc_type)
    normalized_mode = _slug_token(mode or "default")
    return f"{offre_id}:{normalized_doc_type}:{normalized_mode}"


def _slug_token(value: str) -> str:
    """Normalize one short token for SQLite identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip())
    cleaned = cleaned.strip("_").lower()
    return cleaned or "item"


def _decode_session_row(row: sqlite3.Row) -> SessionData:
    """Hydrate one persisted SQLite session row back into the public session shape."""
    payload = json.loads(str(row["payload_json"]))
    if not isinstance(payload, dict):
        raise ValueError("Persisted session payload must be a JSON object.")
    return deepcopy(payload)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()
