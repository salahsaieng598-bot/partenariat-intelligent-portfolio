"""Lightweight SQLite-backed authentication for the dialogue frontend.

The advisory assistant remains public, while the operational workspace uses a
minimal email/password flow and a signed bearer token stored on the client.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Mapping
from uuid import uuid4


class SQLiteAuthStore:
    """Persist users locally in SQLite and issue signed bearer tokens."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        token_secret: str,
        token_ttl_seconds: int = 60 * 60 * 24 * 7,
    ) -> None:
        self._db_path = Path(db_path).expanduser().resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._token_secret = token_secret.encode("utf-8")
        self._token_ttl_seconds = max(300, int(token_ttl_seconds))
        self._lock = RLock()
        self._connection = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize_database()

    def register_user(
        self,
        *,
        email: str,
        password: str,
        company_name: str,
        full_name: str | None = None,
        legal_form: str | None = None,
        country: str | None = None,
        city_region: str | None = None,
        primary_sector: str | None = None,
        short_activity_description: str | None = None,
        representative_name: str | None = None,
    ) -> dict[str, Any]:
        """Create one local user account with a minimally usable enterprise profile.

        Registration now requires minimal company identity (not just email/password)
        so a new account always anchors a usable enterprise profile. The rich signup
        fields are stored on the enterprise row (via source_payload_json here, then
        enriched into typed columns by the orchestrating endpoint).
        """
        normalized_email = _normalize_email(email)
        normalized_company_name = str(company_name or "").strip()
        normalized_full_name = str(full_name or "").strip() or None
        normalized_legal_form = str(legal_form or "").strip() or None
        normalized_country = str(country or "").strip() or None
        normalized_city_region = str(city_region or "").strip() or None
        normalized_primary_sector = str(primary_sector or "").strip() or None
        normalized_activity = str(short_activity_description or "").strip() or None
        normalized_representative = (
            str(representative_name or "").strip() or normalized_full_name
        )
        if not normalized_email:
            raise ValueError("Une adresse email valide est requise.")
        if len(str(password or "")) < 8:
            raise ValueError("Le mot de passe doit contenir au moins 8 caracteres.")
        if not normalized_company_name:
            raise ValueError("Le nom de l'entreprise est requis.")
        # Minimal company identity is mandatory: a usable enterprise profile must
        # exist from signup, not only a technical account.
        missing_identity = [
            label
            for label, value in (
                ("forme juridique", normalized_legal_form),
                ("pays", normalized_country),
                ("ville ou region", normalized_city_region),
                ("secteur principal", normalized_primary_sector),
                ("nom du representant", normalized_representative),
            )
            if not value
        ]
        if missing_identity:
            raise ValueError(
                "Informations entreprise requises a l'inscription : "
                + ", ".join(missing_identity)
                + "."
            )

        with self._lock:
            existing = self._connection.execute(
                "SELECT user_id FROM auth_users WHERE email = ?",
                (normalized_email,),
            ).fetchone()
            if existing is not None:
                raise ValueError("Un compte existe deja pour cette adresse email.")

            timestamp = _utc_now_iso()
            user_id = str(uuid4())
            enterprise_id = f"account:{user_id}"
            password_hash = _hash_password(password)

            self._connection.execute(
                """
                INSERT INTO auth_users (
                    user_id,
                    email,
                    password_hash,
                    full_name,
                    company_name,
                    enterprise_id,
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    normalized_email,
                    password_hash,
                    normalized_full_name,
                    normalized_company_name,
                    enterprise_id,
                    timestamp,
                    timestamp,
                ),
            )
            self._connection.execute(
                """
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
                    created_at,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(enterprise_id) DO UPDATE SET
                    role = excluded.role,
                    display_name = excluded.display_name,
                    representative_name = excluded.representative_name,
                    source_payload_json = excluded.source_payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    enterprise_id,
                    "account_owner",
                    None,
                    None,
                    normalized_company_name,
                    None,
                    None,
                    None,
                    None,
                    normalized_representative,
                    None,
                    None,
                    None,
                    None,
                    None,
                    json.dumps([], ensure_ascii=False),
                    "Entreprise rattachee au compte authentifie.",
                    json.dumps(
                        {
                            "origin": "auth_register",
                            "email": normalized_email,
                            "company_name": normalized_company_name,
                            "full_name": normalized_full_name,
                            "legal_form": normalized_legal_form,
                            "country": normalized_country,
                            "city_region": normalized_city_region,
                            "primary_sector": normalized_primary_sector,
                            "short_activity_description": normalized_activity,
                            "representative_name": normalized_representative,
                        },
                        ensure_ascii=False,
                    ),
                    timestamp,
                    timestamp,
                ),
            )
            self._connection.commit()

            user = self._get_user_by_id_locked(user_id)
            if user is None:  # pragma: no cover - defensive path
                raise RuntimeError("Le compte a ete cree mais n'a pas pu etre relu.")
            return self._build_auth_payload(user)

    def login_user(self, *, email: str, password: str) -> dict[str, Any]:
        """Authenticate one local user account."""
        normalized_email = _normalize_email(email)
        with self._lock:
            row = self._connection.execute(
                """
                SELECT user_id, email, password_hash, full_name, company_name, enterprise_id
                FROM auth_users
                WHERE email = ?
                """,
                (normalized_email,),
            ).fetchone()
        if row is None or not _verify_password(password, str(row["password_hash"])):
            raise ValueError("Email ou mot de passe invalide.")
        return self._build_auth_payload(_row_to_user(row))

    def get_user_from_token(self, token: str) -> dict[str, Any] | None:
        """Verify one bearer token and load its user profile."""
        payload = self._decode_token(token)
        if payload is None:
            return None
        user_id = str(payload.get("sub") or "").strip()
        if not user_id:
            return None
        with self._lock:
            return self._get_user_by_id_locked(user_id)

    def close(self) -> None:
        """Close the underlying SQLite connection explicitly."""
        with self._lock:
            self._connection.close()

    def _initialize_database(self) -> None:
        """Create the local auth schema plus the enterprise anchor table when needed."""
        with self._lock:
            self._connection.execute("PRAGMA journal_mode = WAL")
            self._connection.execute("PRAGMA foreign_keys = ON")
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
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    full_name TEXT,
                    company_name TEXT NOT NULL,
                    enterprise_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._connection.commit()

    def _build_auth_payload(self, user: Mapping[str, Any]) -> dict[str, Any]:
        """Return the frontend-facing login payload."""
        normalized_user = deepcopy(dict(user))
        token = self._encode_token(
            {
                "sub": normalized_user["user_id"],
                "email": normalized_user["email"],
                "enterprise_id": normalized_user["enterprise_id"],
                "exp": int(
                    (datetime.now(timezone.utc) + timedelta(seconds=self._token_ttl_seconds)).timestamp()
                ),
            }
        )
        return {
            "access_token": token,
            "token_type": "bearer",
            "user": normalized_user,
        }

    def _get_user_by_id_locked(self, user_id: str) -> dict[str, Any] | None:
        """Load one user while assuming the caller already holds the lock."""
        row = self._connection.execute(
            """
            SELECT user_id, email, full_name, company_name, enterprise_id
            FROM auth_users
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()
        return _row_to_user(row) if row is not None else None

    def _encode_token(self, payload: Mapping[str, Any]) -> str:
        """Sign one token payload with the configured HMAC secret."""
        payload_bytes = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        encoded_payload = _b64url_encode(payload_bytes)
        signature = _b64url_encode(hmac.new(self._token_secret, encoded_payload.encode("utf-8"), hashlib.sha256).digest())
        return f"{encoded_payload}.{signature}"

    def _decode_token(self, token: str) -> dict[str, Any] | None:
        """Verify and decode one previously signed bearer token."""
        normalized_token = str(token or "").strip()
        if "." not in normalized_token:
            return None
        encoded_payload, encoded_signature = normalized_token.split(".", 1)
        expected_signature = _b64url_encode(
            hmac.new(self._token_secret, encoded_payload.encode("utf-8"), hashlib.sha256).digest()
        )
        if not hmac.compare_digest(expected_signature, encoded_signature):
            return None

        try:
            payload = json.loads(_b64url_decode(encoded_payload))
        except (json.JSONDecodeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None

        expiry = int(payload.get("exp") or 0)
        if expiry <= int(datetime.now(timezone.utc).timestamp()):
            return None
        return payload


def _normalize_email(value: str) -> str:
    """Normalize one email address for storage and comparison."""
    return str(value or "").strip().casefold()


def _hash_password(password: str) -> str:
    """Hash one password using PBKDF2-HMAC with a random salt."""
    salt = secrets.token_bytes(16)
    iterations = 120_000
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{iterations}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Verify one clear password against the stored PBKDF2 representation."""
    try:
        iterations_text, salt_hex, digest_hex = str(stored_hash).split("$", 2)
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False

    candidate_digest = hashlib.pbkdf2_hmac(
        "sha256",
        str(password or "").encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate_digest, expected_digest)


def _row_to_user(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one SQLite row into the public user payload."""
    return {
        "user_id": str(row["user_id"]),
        "email": str(row["email"]),
        "full_name": str(row["full_name"]).strip() or None if row["full_name"] is not None else None,
        "company_name": str(row["company_name"]),
        "enterprise_id": str(row["enterprise_id"]),
    }


def _b64url_encode(value: bytes) -> str:
    """Encode bytes using URL-safe base64 without padding."""
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _b64url_decode(value: str) -> bytes:
    """Decode URL-safe base64 with missing padding restored."""
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(f"{value}{padding}")


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()
