"""Expose the Dialogue pipeline through a small FastAPI application.

This module implements Step 9 of `dialogue_pipeline_spec.md`:
- `POST /api/dialogue/message` to process one chat or form turn
- `POST /api/dialogue/reset` to restart one session
- `GET /health` to report a lightweight local status

The app intentionally stays thin. All dialogue flow logic remains inside the
LangGraph orchestration layer defined in `pipeline/dialogue_service.py`.
"""

from __future__ import annotations

import base64
import binascii
from contextlib import asynccontextmanager
from functools import lru_cache
import importlib.util
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)
DEFAULT_FRONTEND_DEV_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)
DEFAULT_FRONTEND_DEV_ORIGIN_REGEX = r"^https?://(?:localhost|127\.0\.0\.1)(?::\d+)?$"


class DialogueMessageRequest(BaseModel):
    """HTTP request body expected by `POST /api/dialogue/message`."""

    session_id: str = Field(..., min_length=1)
    message: str | None = None
    offre_id: str | None = None
    form_payload: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_inputs(self) -> "DialogueMessageRequest":
        """Require at least one non-empty chat message or form payload."""
        has_message = bool((self.message or "").strip())
        has_form_payload = bool(self.form_payload)
        if not has_message and not has_form_payload:
            raise ValueError("At least one non-empty message or form_payload is required.")
        return self


class DialogueMessageResponse(BaseModel):
    """HTTP response body returned by `POST /api/dialogue/message`."""

    session_id: str
    offre_id: str
    reply: str
    state: str
    champs_manquants: list[str] = Field(default_factory=list)
    offre_json: dict[str, Any] | None = None
    matching_payload: dict[str, Any] | None = None
    docgen_context: dict[str, Any] | None = None
    alerts: list[str] = Field(default_factory=list)
    suggested_actions: list[str] = Field(default_factory=list)
    review_summary: str | None = None
    llm_diagnostics: dict[str, Any] | None = None
    validation_nli: dict[str, Any] | None = None
    signaux_contractuels: dict[str, Any] = Field(default_factory=dict)
    should_call_ner: bool = False
    should_call_matching: bool = False
    should_propose_nda: bool = False
    should_call_docgen: bool = False
    matching_result: dict[str, Any] | None = None
    docgen_result: dict[str, Any] | None = None


class AdvisoryMessageRequest(BaseModel):
    """HTTP request body expected by `POST /api/advisory/message`."""

    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class AdvisoryMessageResponse(BaseModel):
    """HTTP response body returned by `POST /api/advisory/message`."""

    session_id: str
    reply: str
    mode: str
    source_mode: str | None = None
    retrieval_confidence: float | None = None
    sources: list[dict[str, str]] = Field(default_factory=list)
    recommended_next_step: str | None = None
    llm_diagnostics: dict[str, Any] | None = None


class ChatMessageResponse(BaseModel):
    """One persisted chat message returned by the history endpoints."""

    message_id: str
    session_id: str
    offre_id: str | None = None
    channel: str
    role: str
    content: str
    created_at: str


class DocumentPdfRequest(BaseModel):
    """HTTP request body expected by `POST /api/dialogue/documents/pdf`."""

    doc_type: str = Field(..., min_length=1)
    document: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)


class ResetRequest(BaseModel):
    """HTTP request body expected by `POST /api/dialogue/reset`."""

    session_id: str = Field(..., min_length=1)
    offre_id: str | None = None


class ResetResponse(BaseModel):
    """HTTP response body returned by `POST /api/dialogue/reset`."""

    session_id: str
    offre_id: str
    state: str


class OfferRegistryItemResponse(BaseModel):
    """HTTP response item returned by `GET /api/dialogue/offers`."""

    offre_id: str
    session_id: str
    title: str
    summary: str
    status: str
    updated_at: str
    has_matching: bool = False
    has_documents: bool = False
    state: str | None = None
    conversation_turns: int | None = None


class BusinessOfferResponse(BaseModel):
    """Full persisted offer record returned by the publication endpoints."""

    offre_id: str
    session_id: str
    requester_enterprise_id: str | None = None
    requester_enterprise_name: str | None = None
    counterparty_enterprise_id: str | None = None
    title: str
    summary: str
    status: str
    state: str | None = None
    publication_status: str = "draft"
    published_at: str | None = None
    submission_deadline: str | None = None
    source_sector: str | None = None
    partner_type: str | None = None
    target_zone: str | None = None
    partner_sector_requirement: str | None = None
    partner_size_preference: str | None = None
    duration_text: str | None = None
    budget_text: str | None = None
    budget_amount: float | None = None
    exclusivity_text: str | None = None
    confidentiality_text: str | None = None
    company_certifications: list[str] = Field(default_factory=list)
    required_partner_certifications: list[str] = Field(default_factory=list)
    has_matching: bool = False
    has_documents: bool = False
    matching_candidates_count: int | None = None
    review_summary: str | None = None
    documents_count: int | None = None
    submissions_count: int | None = None
    has_public_rfp: bool = False
    created_at: str
    updated_at: str


class PublishOfferRequest(BaseModel):
    """HTTP request body expected by the offer-publication endpoint."""

    submission_deadline: str | None = None


class BusinessDocumentResponse(BaseModel):
    """Generated document artefact linked to one offer."""

    document_id: str
    offre_id: str
    session_id: str
    doc_type: str
    mode: str | None = None
    status: str
    title: str
    document_text: str
    clauses_used: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    context: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class SubmissionAttachmentModel(BaseModel):
    """Descriptor for one declared supporting document (proof set entry).

    The frontend may include `content_base64` when the candidate uploads a file.
    The API stores the bytes locally, strips the inline payload, and returns a
    download handle in the persisted submission payload.
    """

    category: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    size: int | None = None
    content_type: str | None = None
    content_base64: str | None = None


class CreateSubmissionRequest(BaseModel):
    """HTTP request body expected when a partner applies to a published offer."""

    applicant_name: str | None = None
    motivation: str = Field(..., min_length=1)
    proposed_budget_text: str | None = None
    declared_items: list[str] = Field(default_factory=list)
    # Structured submission MVP fields (all optional / additive).
    certifications: list[str] = Field(default_factory=list)
    references_text: str | None = None
    contact_name: str | None = None
    contact_email: str | None = None
    contact_phone: str | None = None
    attachments: list[SubmissionAttachmentModel] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class SubmissionStatusRequest(BaseModel):
    """HTTP request body for `PATCH /api/dialogue/submissions/{id}/status`."""

    status: str = Field(..., min_length=1)


class SubmissionResponse(BaseModel):
    """Persisted partner submission enriched with screening fields."""

    submission_id: str
    offre_id: str
    applicant_enterprise_id: str | None = None
    applicant_name: str | None = None
    motivation: str | None = None
    proposed_budget_text: str | None = None
    proposed_budget_amount: float | None = None
    status: str
    completeness_status: str
    completeness_missing: list[str] = Field(default_factory=list)
    risk_level: str | None = None
    risk_score: float | None = None
    risk_flags: list[str] = Field(default_factory=list)
    anomaly_shadow: dict[str, Any] | None = None
    matching_score: float | None = None
    bass_score: float | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str
    updated_at: str


class RegisterRequest(BaseModel):
    """HTTP request body expected by `POST /api/auth/register`.

    Registration now requires minimal company identity so a new account always
    anchors a usable enterprise profile (not only a technical account).
    """

    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=8)
    company_name: str = Field(..., min_length=1)
    legal_form: str = Field(..., min_length=1)
    country: str = Field(..., min_length=1)
    city_region: str = Field(..., min_length=1)
    primary_sector: str = Field(..., min_length=1)
    representative_name: str = Field(..., min_length=1)
    short_activity_description: str | None = None
    full_name: str | None = None


class EnterpriseProfileUpdateRequest(BaseModel):
    """HTTP request body for `PATCH /api/enterprises/me` (profile completion)."""

    legal_form: str | None = None
    sector: str | None = None
    country: str | None = None
    region: str | None = None
    registration_number: str | None = None
    representative_name: str | None = None
    website: str | None = None
    email_contact: str | None = None
    phone: str | None = None
    employee_count: int | None = None
    annual_revenue_text: str | None = None
    annual_revenue_amount: float | None = None
    size_category: str | None = None
    year_founded: int | None = None
    activity_description: str | None = None
    notes: str | None = None
    certifications: list[str] | None = None
    zones: list[str] | None = None
    nace_codes: list[str] | None = None
    partnership_types: list[str] | None = None
    user_keywords: list[str] | None = None


class LoginRequest(BaseModel):
    """HTTP request body expected by `POST /api/auth/login`."""

    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class AuthUserResponse(BaseModel):
    """Public user profile returned by the authentication endpoints."""

    user_id: str
    email: str
    full_name: str | None = None
    company_name: str
    enterprise_id: str


class AuthResponse(BaseModel):
    """HTTP response body returned by the auth endpoints."""

    access_token: str
    token_type: str = "bearer"
    user: AuthUserResponse


class HealthResponse(BaseModel):
    """HTTP response body returned by `GET /health`."""

    status: str
    model: str


def create_app(
    dialogue_service: Any | None = None,
    advisory_service: Any | None = None,
    auth_store: Any | None = None,
    document_pdf_renderer: Callable[
        [str, str, dict[str, Any], dict[str, Any]],
        tuple[bytes, str],
    ]
    | None = None,
    bass_client: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> FastAPI:
    """Create the FastAPI application for the Dialogue service.

    Args:
        dialogue_service: Optional injected orchestration service used in tests.
    Returns:
        A configured FastAPI application.
    """
    service = dialogue_service or _build_default_dialogue_service()
    pedagogical_service = advisory_service or _load_advisory_service_class()()
    authentication_store = auth_store or _build_default_auth_store()
    pdf_renderer = document_pdf_renderer or _render_document_pdf
    scoring_client = bass_client or _build_optional_bass_client()

    @asynccontextmanager
    async def app_lifespan(_: FastAPI) -> Any:
        """Warm advisory resources once when the app starts."""
        _warm_advisory_index_if_enabled(pedagogical_service)
        yield

    app = FastAPI(
        title="Dialogue Service",
        version="1.0.0",
        description="LangGraph-based dialogue advisory service for partnership offers.",
        lifespan=app_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_frontend_allow_origins(),
        allow_origin_regex=_resolve_frontend_allow_origin_regex(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def resolve_authenticated_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Require and verify a bearer token for operational routes."""
        token = _extract_bearer_token(authorization)
        if token is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        user = authentication_store.get_user_from_token(token)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token.",
            )
        return user

    @app.post("/api/auth/register", response_model=AuthResponse)
    def register(request: RegisterRequest) -> dict[str, Any]:
        """Create a new account plus its minimally usable enterprise profile."""
        try:
            auth_payload = authentication_store.register_user(
                email=request.email,
                password=request.password,
                company_name=request.company_name,
                full_name=request.full_name,
                legal_form=request.legal_form,
                country=request.country,
                city_region=request.city_region,
                primary_sector=request.primary_sector,
                short_activity_description=request.short_activity_description,
                representative_name=request.representative_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while registering a Dialogue user")
            raise HTTPException(status_code=500, detail="Registration failed") from exc

        # Enrich the typed enterprise-profile columns (state manager owns that
        # schema); the account already anchors the enterprise, this completes it.
        state_manager = getattr(service, "state_manager", None)
        if state_manager is not None and hasattr(
            state_manager, "upsert_owner_enterprise_profile"
        ):
            try:
                state_manager.upsert_owner_enterprise_profile(
                    enterprise_id=auth_payload["user"]["enterprise_id"],
                    owner_user_id=auth_payload["user"]["user_id"],
                    company_name=request.company_name,
                    legal_form=request.legal_form,
                    country=request.country,
                    city_region=request.city_region,
                    primary_sector=request.primary_sector,
                    short_activity_description=request.short_activity_description,
                    representative_name=request.representative_name,
                )
            except Exception:  # pragma: no cover - profile enrichment is best-effort
                logger.exception("Could not enrich the owner enterprise profile at signup")
        return auth_payload

    @app.post("/api/auth/login", response_model=AuthResponse)
    def login(request: LoginRequest) -> dict[str, Any]:
        """Authenticate one existing local user account."""
        try:
            return authentication_store.login_user(
                email=request.email,
                password=request.password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while logging into the Dialogue app")
            raise HTTPException(status_code=500, detail="Login failed") from exc

    @app.get("/api/auth/me", response_model=AuthUserResponse)
    def current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        """Return the authenticated user profile for the current bearer token."""
        return resolve_authenticated_user(authorization)

    @app.get("/api/enterprises/me")
    def get_my_enterprise_profile(
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return the authenticated user's own enterprise profile."""
        user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        profile = state_manager.get_enterprise_profile(
            enterprise_id=str(user["enterprise_id"]),
            viewer_user_id=str(user["user_id"]),
        )
        if profile is None:
            raise HTTPException(status_code=404, detail="Enterprise profile not found.")
        return profile

    @app.patch("/api/enterprises/me")
    def update_my_enterprise_profile(
        request: EnterpriseProfileUpdateRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Complete / enrich the authenticated user's enterprise profile."""
        user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        updates = {
            key: value
            for key, value in request.model_dump(exclude_unset=True).items()
            if value is not None
        }
        try:
            return state_manager.update_owner_enterprise_profile(
                enterprise_id=str(user["enterprise_id"]),
                owner_user_id=str(user["user_id"]),
                updates=updates,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/directory/enterprises")
    def directory_search(
        q: str | None = None,
        sector: str | None = None,
        zone: str | None = None,
        country: str | None = None,
        partnership_type: str | None = None,
        limit: int = 20,
        offset: int = 0,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Search the company directory (auth required, read-only)."""
        resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        return state_manager.search_enterprises(
            query=q,
            sector=sector,
            zone=zone,
            country=country,
            partnership_type=partnership_type,
            limit=limit,
            offset=offset,
        )

    @app.get("/api/enterprises/{enterprise_id}")
    def get_enterprise_profile(
        enterprise_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return any enterprise profile (own company or an external company)."""
        user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        profile = state_manager.get_enterprise_profile(
            enterprise_id=enterprise_id,
            viewer_user_id=str(user["user_id"]),
        )
        if profile is None:
            raise HTTPException(status_code=404, detail="Enterprise profile not found.")
        return profile

    @app.get("/api/dialogue/offers/{offre_id}/matching-runs")
    def list_offer_matching_runs(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """List the persisted matching-run history for one owned offer."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            offer = state_manager.get_business_offer(
                offre_id=offre_id, owner_user_id=str(current_user["user_id"])
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if offer is None:
            raise HTTPException(status_code=404, detail="Offer not found.")
        return state_manager.list_matching_runs(offre_id=offre_id)

    @app.get("/api/dialogue/matching-runs/{run_id}")
    def get_matching_run_detail(
        run_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return one persisted matching run with its ranked candidates (owner only)."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        run = state_manager.get_matching_run(run_id=run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Matching run not found.")
        try:
            owner = state_manager.get_offer_owner_user_id(str(run["offre_id"]))
        except Exception:  # pragma: no cover - defensive
            owner = None
        if owner is not None and owner != str(current_user["user_id"]):
            raise HTTPException(status_code=403, detail="You cannot view this matching run.")
        return run

    @app.post("/api/dialogue/message", response_model=DialogueMessageResponse)
    def process_dialogue_message(
        request: DialogueMessageRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Process one chat or form turn through the dialogue graph."""
        current_user = resolve_authenticated_user(authorization)
        try:
            _ensure_owned_dialogue_session(
                service=service,
                user=current_user,
                session_id=request.session_id,
                offre_id=request.offre_id,
            )
            response = service.process_turn(
                session_id=request.session_id,
                message=request.message,
                form_payload=request.form_payload,
                offre_id=request.offre_id,
            )
            _persist_matching_run_if_fresh(
                service,
                response,
                current_user,
                bass_client=scoring_client,
            )
            _persist_chat_turn(
                getattr(service, "state_manager", None),
                channel="operational",
                session_id=str(response.get("session_id") or request.session_id),
                user_content=_operational_user_content(request.message, request.form_payload),
                assistant_reply=str(response.get("reply") or ""),
                offre_id=str(response.get("offre_id") or request.offre_id or "").strip() or None,
            )
            return response
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while processing Dialogue turn")
            raise HTTPException(status_code=500, detail="Dialogue processing failed") from exc

    @app.post("/api/advisory/message", response_model=AdvisoryMessageResponse)
    def process_advisory_message(request: AdvisoryMessageRequest) -> dict[str, Any]:
        """Process one pedagogical advisory turn in read-only mode.

        PUBLIC BY DESIGN: advisory is the pre-login guidance channel (the `/conseil`
        route is reachable without an account), so this endpoint is intentionally
        unauthenticated. The conversation is anchored to the caller's workspace by
        an unguessable client `session_id` (a localStorage UUID), i.e. it is a
        session/workspace-scoped thread, NOT an account-level thread.
        """
        try:
            response = pedagogical_service.process_turn(
                session_id=request.session_id,
                message=request.message,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while processing Advisory turn")
            raise HTTPException(status_code=500, detail="Advisory processing failed") from exc
        # Persist on the shared dialogue SQLite store so the frontend can rehydrate
        # the read-only thread by session_id on reload (hydration replaces the local
        # transcript, so no duplication occurs).
        _persist_chat_turn(
            getattr(service, "state_manager", None),
            channel="advisory",
            session_id=request.session_id,
            user_content=request.message,
            assistant_reply=str(response.get("reply") or ""),
        )
        return response

    @app.get(
        "/api/advisory/sessions/{session_id}/messages",
        response_model=list[ChatMessageResponse],
    )
    def list_advisory_messages(session_id: str) -> list[dict[str, Any]]:
        """Return one advisory thread, keyed by the client `session_id`.

        PUBLIC BY DESIGN (MVP, assumed): this mirrors the unauthenticated advisory
        write endpoint so the pre-login `/conseil` experience can rehydrate its
        transcript. The thread is session/workspace-scoped via an unguessable
        UUID; it is deliberately NOT owner/account-scoped. (Operational threads,
        by contrast, are auth + owner-scoped below.) Promoting advisory to an
        account-portable thread would require login + an anon->account merge and is
        intentionally out of scope here.
        """
        state_manager = getattr(service, "state_manager", None)
        if state_manager is None or not hasattr(state_manager, "list_chat_messages"):
            return []
        return state_manager.list_chat_messages(
            session_id=session_id, channel="advisory"
        )

    @app.get(
        "/api/dialogue/sessions/{session_id}/messages",
        response_model=list[ChatMessageResponse],
    )
    def list_dialogue_messages(
        session_id: str,
        offre_id: str | None = None,
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Return the operational thread for one owned session (auth required)."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = getattr(service, "state_manager", None)
        if state_manager is None or not hasattr(state_manager, "list_chat_messages"):
            return []
        # Enforce ownership when the session already exists: an operational thread
        # belongs to exactly one authenticated user.
        read_session = getattr(state_manager, "read_session", None)
        if read_session is not None:
            try:
                session = read_session(session_id)
            except Exception:  # pragma: no cover - defensive
                session = None
            if session is not None:
                owner = str(session.get("owner_user_id") or "").strip()
                if owner and owner != str(current_user["user_id"]):
                    raise HTTPException(
                        status_code=403,
                        detail="You cannot view this conversation.",
                    )
        return state_manager.list_chat_messages(
            session_id=session_id, channel="operational", offre_id=offre_id
        )

    @app.post("/api/dialogue/documents/pdf")
    def export_dialogue_document_pdf(
        request: DocumentPdfRequest,
        authorization: str | None = Header(default=None),
    ) -> Response:
        """Render the current document artefact as a downloadable PDF."""
        resolve_authenticated_user(authorization)
        try:
            pdf_bytes, filename = pdf_renderer(
                request.doc_type,
                request.document,
                request.metadata,
                request.context,
            )
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )
        except ModuleNotFoundError as exc:
            raise HTTPException(status_code=500, detail=f"PDF export dependency missing: {exc}") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while exporting Dialogue PDF")
            raise HTTPException(status_code=500, detail="Dialogue PDF export failed") from exc

    @app.post("/api/dialogue/reset", response_model=ResetResponse)
    def reset_dialogue_session(
        request: ResetRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Reset one dialogue session to a clean initial state."""
        current_user = resolve_authenticated_user(authorization)
        try:
            return _reset_dialogue_session_for_user(
                service=service,
                session_id=request.session_id,
                offre_id=request.offre_id,
                user=current_user,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while resetting Dialogue session")
            raise HTTPException(status_code=500, detail="Dialogue reset failed") from exc

    @app.get("/api/dialogue/offers", response_model=list[OfferRegistryItemResponse])
    def list_dialogue_offers(authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        """Return the persisted operational offer registry."""
        current_user = resolve_authenticated_user(authorization)
        try:
            return _list_dialogue_offers_for_user(service, current_user)
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while listing Dialogue offers")
            raise HTTPException(status_code=500, detail="Dialogue offers listing failed") from exc

    def _require_business_state_manager() -> Any:
        """Return a state manager that supports the persistent business workflow."""
        state_manager = getattr(service, "state_manager", None)
        if state_manager is None or not hasattr(state_manager, "publish_offer"):
            raise HTTPException(
                status_code=501,
                detail="The configured dialogue backend does not support offer publication.",
            )
        return state_manager

    @app.get(
        "/api/dialogue/offers/full",
        response_model=list[BusinessOfferResponse],
    )
    def list_full_offers(authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        """Return the authenticated user's full persisted offers."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        return state_manager.list_business_offers(owner_user_id=str(current_user["user_id"]))

    @app.get(
        "/api/dialogue/marketplace/offers",
        response_model=list[BusinessOfferResponse],
    )
    def list_marketplace_offers(authorization: str | None = Header(default=None)) -> list[dict[str, Any]]:
        """Return published offers from other companies, open for application."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        return state_manager.list_marketplace_offers(
            exclude_owner_user_id=str(current_user["user_id"]),
        )

    @app.get("/api/dialogue/marketplace/offers/{offre_id}")
    def get_marketplace_offer_detail(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return the publication-safe detail of one published offer (candidate view)."""
        resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        detail = state_manager.get_public_offer_detail(offre_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Offre publiee introuvable.")
        return detail

    @app.get("/api/dialogue/marketplace/offers/{offre_id}/rfp")
    def get_marketplace_offer_rfp(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return the public RFP document attached to one published offer."""
        resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        document = state_manager.get_public_offer_document(offre_id, doc_type="RFP")
        if document is None:
            raise HTTPException(status_code=404, detail="RFP public introuvable.")
        return document

    @app.get(
        "/api/dialogue/offers/{offre_id}",
        response_model=BusinessOfferResponse,
    )
    def get_offer_detail(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return one offer the authenticated user owns."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            offer = state_manager.get_business_offer(
                offre_id=offre_id,
                owner_user_id=str(current_user["user_id"]),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if offer is None:
            raise HTTPException(status_code=404, detail="Offer not found.")
        return offer

    @app.post(
        "/api/dialogue/offers/{offre_id}/publish",
        response_model=BusinessOfferResponse,
    )
    def publish_offer(
        offre_id: str,
        request: PublishOfferRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Publish one owned offer with an optional submission deadline."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            return state_manager.publish_offer(
                offre_id=offre_id,
                owner_user_id=str(current_user["user_id"]),
                submission_deadline=request.submission_deadline,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Offer not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/dialogue/offers/{offre_id}/close",
        response_model=BusinessOfferResponse,
    )
    def close_offer(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Close one owned offer (draft -> ready -> published -> closed)."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            return state_manager.close_offer(
                offre_id=offre_id, owner_user_id=str(current_user["user_id"])
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Offer not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/dialogue/offers/{offre_id}/documents",
        response_model=list[BusinessDocumentResponse],
    )
    def list_offer_documents(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Return the generated documents linked to one owned offer."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            offer = state_manager.get_business_offer(
                offre_id=offre_id,
                owner_user_id=str(current_user["user_id"]),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if offer is None:
            raise HTTPException(status_code=404, detail="Offer not found.")
        return state_manager.list_offer_documents(offre_id=offre_id)

    @app.post(
        "/api/dialogue/offers/{offre_id}/submissions",
        response_model=SubmissionResponse,
    )
    def create_offer_submission(
        offre_id: str,
        request: CreateSubmissionRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Submit one partner application (candidature) to a published offer."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()

        offer = state_manager.get_business_offer(offre_id=offre_id)
        if offer is None:
            raise HTTPException(status_code=404, detail="Offer not found.")
        if str(offer.get("publication_status")) != "published":
            raise HTTPException(status_code=400, detail="This offer is not open for applications.")

        # A partnership offer is for OTHER companies. Reject self-application:
        # if the current user owns this offer, get_business_offer with the owner
        # filter succeeds (no PermissionError), which means it is their own.
        try:
            owns_offer = state_manager.get_business_offer(
                offre_id=offre_id,
                owner_user_id=str(current_user["user_id"]),
            )
        except PermissionError:
            owns_offer = None
        if owns_offer is not None:
            raise HTTPException(
                status_code=400,
                detail="You cannot submit a candidature to your own offer.",
            )

        applicant_enterprise_id = (
            str(current_user.get("enterprise_id") or "").strip() or None
        )
        applicant_name = (
            str(request.applicant_name or "").strip()
            or str(current_user.get("company_name") or "").strip()
            or None
        )
        proposed_budget_amount = _parse_budget_amount(request.proposed_budget_text)

        # Candidate identity and a reachable contact are anchored to the connected
        # account so the dossier stays coherent even if fields are left blank.
        contact_name = (
            str(request.contact_name or "").strip()
            or str(current_user.get("full_name") or "").strip()
            or applicant_name
            or None
        )
        contact_email = (
            str(request.contact_email or "").strip()
            or str(current_user.get("email") or "").strip()
            or None
        )
        contact_phone = str(request.contact_phone or "").strip() or None
        references_text = str(request.references_text or "").strip() or None

        # Structured certifications feed the required-certification check together
        # with the legacy free-form declared_items, keeping older clients working.
        certifications = [
            str(item).strip() for item in request.certifications if str(item).strip()
        ]
        declared_items = list(dict.fromkeys([*request.declared_items, *certifications]))
        attachments = [item.model_dump() for item in request.attachments]
        submission_id = str(uuid4())
        persisted_attachments = _persist_submission_attachments(
            submission_id=submission_id,
            attachments=attachments,
        )
        applicant_profile = (
            state_manager.get_business_enterprise(applicant_enterprise_id)
            if applicant_enterprise_id
            else None
        )
        # The public projection carries the exact RFP document checklist used by
        # the candidate-facing form and by the anomaly feature contract.
        screening_offer = state_manager.get_public_offer_detail(offre_id) or offer

        screening = _screen_submission_payload(
            applicant_name=applicant_name,
            motivation=request.motivation,
            proposed_budget_text=request.proposed_budget_text,
            proposed_budget_amount=proposed_budget_amount,
            declared_items=declared_items,
            offer=screening_offer,
            contact_email=contact_email,
            contact_phone=contact_phone,
            attachments=persisted_attachments,
            applicant_profile=applicant_profile,
        )

        submission_payload = dict(request.payload)
        submission_payload.update(
            {
                "declared_items": declared_items,
                "certifications": certifications,
                "references_text": references_text,
                "contact_name": contact_name,
                "contact_email": contact_email,
                "contact_phone": contact_phone,
                "attachments": persisted_attachments,
                "completeness_missing": screening["completeness_missing"],
                "risk_flags": screening["risk_flags"],
                "anomaly_shadow": screening.get("anomaly_shadow"),
                "applicant_user_id": str(current_user["user_id"]),
            }
        )

        try:
            stored = state_manager.create_submission(
                submission_id=submission_id,
                offre_id=offre_id,
                applicant_enterprise_id=applicant_enterprise_id,
                applicant_name=applicant_name,
                motivation=request.motivation,
                proposed_budget_text=request.proposed_budget_text,
                proposed_budget_amount=proposed_budget_amount,
                completeness_status=screening["completeness_status"],
                risk_level=screening["risk_level"],
                risk_score=screening["risk_score"],
                payload=submission_payload,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Offer not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _merge_submission_screening(stored, screening)

    @app.get("/api/dialogue/submissions/{submission_id}/attachments/{attachment_id}")
    def download_submission_attachment(
        submission_id: str,
        attachment_id: str,
        authorization: str | None = Header(default=None),
    ) -> FileResponse:
        """Download one file attached to a visible submission."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        submission = state_manager.get_submission(submission_id=submission_id)
        if submission is None:
            raise HTTPException(status_code=404, detail="Submission not found.")

        is_applicant = str(submission.get("applicant_enterprise_id") or "") == str(
            current_user.get("enterprise_id") or ""
        )
        if not is_applicant:
            try:
                owns_offer = state_manager.get_business_offer(
                    offre_id=str(submission.get("offre_id")),
                    owner_user_id=str(current_user["user_id"]),
                )
            except PermissionError:
                owns_offer = None
            if owns_offer is None:
                raise HTTPException(status_code=403, detail="You cannot view this attachment.")

        attachment = _find_submission_attachment(submission, attachment_id)
        if attachment is None:
            raise HTTPException(status_code=404, detail="Attachment not found.")
        stored_path = _resolve_submission_attachment_path(
            str(attachment.get("storage_path") or "")
        )
        if stored_path is None or not stored_path.is_file():
            raise HTTPException(status_code=404, detail="Attachment file not found.")
        return FileResponse(
            path=stored_path,
            media_type=str(attachment.get("content_type") or "application/octet-stream"),
            filename=str(attachment.get("name") or "piece-jointe"),
        )

    @app.get(
        "/api/dialogue/offers/{offre_id}/submissions",
        response_model=list[SubmissionResponse],
    )
    def list_offer_submissions(
        offre_id: str,
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Return the submissions received by one owned offer."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            offer = state_manager.get_business_offer(
                offre_id=offre_id,
                owner_user_id=str(current_user["user_id"]),
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if offer is None:
            raise HTTPException(status_code=404, detail="Offer not found.")
        submissions = state_manager.list_submissions(offre_id=offre_id)
        return [_merge_submission_screening(item, None) for item in submissions]

    @app.get("/api/dialogue/submissions/sent")
    def list_sent_submissions(
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Return the candidatures SENT by the connected enterprise (candidate view).

        Mirror of the owner-side listing: each entry carries the target offer's
        public identity (title, owner, deadline, publication status) so the
        "Mes soumissions" workspace renders in one call.
        """
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        enterprise_id = str(current_user.get("enterprise_id") or "").strip()
        if not enterprise_id:
            return []
        submissions = state_manager.list_submissions_by_applicant(enterprise_id)
        return [_merge_submission_screening(item, None) for item in submissions]

    @app.patch(
        "/api/dialogue/submissions/{submission_id}/status",
        response_model=SubmissionResponse,
    )
    def update_submission_status(
        submission_id: str,
        request: SubmissionStatusRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Apply one submission decision with strict role rules.

        Offer owner: `en_revue` / `acceptee` / `refusee`. Applicant: `retiree`
        only, while no final decision exists. Final states are terminal.
        """
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        try:
            updated = state_manager.update_submission_status(
                submission_id=submission_id,
                new_status=request.status,
                actor_user_id=str(current_user["user_id"]),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Submission not found.") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        screening = _rescreen_persisted_submission(updated, state_manager)
        return _merge_submission_screening(updated, screening)

    @app.get(
        "/api/dialogue/submissions/{submission_id}",
        response_model=SubmissionResponse,
    )
    def get_submission_detail(
        submission_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return one submission visible to its applicant or the offer owner."""
        current_user = resolve_authenticated_user(authorization)
        state_manager = _require_business_state_manager()
        submission = state_manager.get_submission(submission_id=submission_id)
        if submission is None:
            raise HTTPException(status_code=404, detail="Submission not found.")

        is_applicant = str(submission.get("applicant_enterprise_id") or "") == str(
            current_user.get("enterprise_id") or ""
        )
        if not is_applicant:
            try:
                owns_offer = state_manager.get_business_offer(
                    offre_id=str(submission.get("offre_id")),
                    owner_user_id=str(current_user["user_id"]),
                )
            except PermissionError:
                owns_offer = None
            if owns_offer is None:
                raise HTTPException(status_code=403, detail="You cannot view this submission.")

        screening = _rescreen_persisted_submission(submission, state_manager)
        return _merge_submission_screening(submission, screening)

    @app.get("/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        """Return a lightweight health payload for local monitoring."""
        return {
            "status": "ok",
            "model": _safe_model_name(service),
        }

    @app.get("/", include_in_schema=False)
    def frontend_root() -> Any:
        """Serve the built React frontend when available."""
        return _serve_frontend_path("")

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_path(full_path: str) -> Any:
        """Serve static frontend assets and fall back to the SPA entrypoint."""
        if _is_reserved_backend_path(full_path):
            raise HTTPException(status_code=404, detail="Not found")
        return _serve_frontend_path(full_path)

    return app


def _safe_model_name(service: Any) -> str:
    """Read the configured NLI model name without turning health into a hard failure."""
    try:
        nli_validator = getattr(service, "nli_validator", None)
        if nli_validator is None:
            return "unknown"
        return str(getattr(nli_validator, "model_name", "unknown"))
    except Exception:
        logger.debug("Could not read Dialogue health model name", exc_info=True)
        return "unknown"


def _build_default_dialogue_service() -> Any:
    """Build the production dialogue service with the configured state backend."""
    dialogue_service_class = _load_dialogue_service_class()
    backend = str(os.getenv("DIALOGUE_STATE_BACKEND") or "sqlite").strip().lower()
    if backend == "memory":
        logger.info("Dialogue state backend configured to in-memory mode.")
        return dialogue_service_class()

    sqlite_state_manager_class = _load_state_manager_class("SQLiteStateManager")
    sqlite_path = _resolve_dialogue_sqlite_path()
    logger.info("Dialogue state backend configured to SQLite at %s.", sqlite_path)
    return dialogue_service_class(
        state_manager=sqlite_state_manager_class(db_path=sqlite_path),
    )


def _build_optional_bass_client() -> Any | None:
    """Build the post-ranking BASS client unless shadow integration is disabled."""
    module = _load_pipeline_module(
        module_filename="downstream_clients.py",
        module_name="dialogue_pipeline_downstream_clients",
    )
    settings = module.DialogueDownstreamSettings.from_environment()
    if not settings.bass_shadow_enabled:
        logger.info("BASS shadow integration is disabled by configuration.")
        return None
    return module.BassServiceClient(
        base_url=settings.scoring_base_url,
        timeout_seconds=settings.bass_timeout_seconds,
    )


@lru_cache(maxsize=1)
def _build_default_auth_store() -> Any:
    """Build the production auth store on top of the same SQLite database."""
    auth_store_class = _load_auth_store_class()
    sqlite_path = _resolve_dialogue_sqlite_path()
    token_secret = str(
        os.getenv("DIALOGUE_AUTH_SECRET") or "dialogue-local-dev-secret-change-me"
    ).strip()
    token_ttl_seconds = int(str(os.getenv("DIALOGUE_AUTH_TTL_SECONDS") or "604800").strip())
    return auth_store_class(
        db_path=sqlite_path,
        token_secret=token_secret,
        token_ttl_seconds=token_ttl_seconds,
    )


@lru_cache(maxsize=1)
def _get_dialogue_pdf_exporter() -> Any:
    """Create one reusable PDF exporter for dialogue-side document export."""
    from services.rag.pdf_exporter import PDFExporter

    return PDFExporter()


def _render_document_pdf(
    doc_type: str,
    document: str,
    metadata: dict[str, Any],
    context: dict[str, Any],
) -> tuple[bytes, str]:
    """Render the already-generated document body into a PDF artefact."""
    cleaned_doc_type = str(doc_type or "").strip()
    cleaned_document = str(document or "").strip()
    if not cleaned_doc_type:
        raise ValueError("A non-empty doc_type is required for PDF export.")
    if not cleaned_document:
        raise ValueError("A non-empty document body is required for PDF export.")

    normalized_context = dict(context or {})
    normalized_metadata = dict(metadata or {})
    pdf_exporter = _get_dialogue_pdf_exporter()
    pdf_bytes = pdf_exporter.export(
        doc_type=cleaned_doc_type,
        document=cleaned_document,
        metadata=normalized_metadata,
        context=normalized_context,
    )
    return pdf_bytes, _build_document_pdf_filename(cleaned_doc_type, normalized_context)


def _build_document_pdf_filename(doc_type: str, context: dict[str, Any]) -> str:
    """Build a stable filename for dialogue-side PDF downloads."""
    entreprise_a = str(context.get("entreprise_a") or "document").strip().lower()
    safe_company = "".join(char if char.isalnum() else "_" for char in entreprise_a).strip("_") or "document"
    safe_doc_type = "".join(char if char.isalnum() else "_" for char in doc_type.lower()).strip("_") or "doc"
    return f"{safe_doc_type}_{safe_company}.pdf"


@lru_cache(maxsize=1)
def _load_submission_screening_module() -> Any:
    """Load the deterministic submission-screening module from disk."""
    return _load_pipeline_module(
        module_filename="submission_screening.py",
        module_name="dialogue_pipeline_submission_screening",
    )


def _screen_submission_payload(
    *,
    applicant_name: str | None,
    motivation: str | None,
    proposed_budget_text: str | None,
    proposed_budget_amount: float | None,
    declared_items: list[str],
    offer: dict[str, Any],
    contact_email: str | None = None,
    contact_phone: str | None = None,
    attachments: list[dict[str, Any]] | None = None,
    applicant_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run completeness + risk screening and return its serialized result."""
    screening_module = _load_submission_screening_module()
    result = screening_module.screen_submission(
        applicant_name=applicant_name,
        motivation=motivation,
        proposed_budget_text=proposed_budget_text,
        proposed_budget_amount=proposed_budget_amount,
        declared_items=declared_items,
        offer=offer,
        contact_email=contact_email,
        contact_phone=contact_phone,
        attachments=attachments,
        applicant_profile=applicant_profile,
    )
    return result.to_dict()


def _rescreen_persisted_submission(
    submission: dict[str, Any],
    state_manager: Any,
) -> dict[str, Any] | None:
    """Refresh screening details for an existing visible candidature."""
    payload = submission.get("payload")
    if not isinstance(payload, dict):
        payload = {}

    offre_id = str(submission.get("offre_id") or "").strip()
    if not offre_id:
        return None
    get_public_offer = getattr(state_manager, "get_public_offer_detail", None)
    offer = get_public_offer(offre_id) if callable(get_public_offer) else None
    if offer is None:
        get_offer = getattr(state_manager, "get_business_offer", None)
        offer = get_offer(offre_id=offre_id) if callable(get_offer) else None
    if offer is None:
        return None

    applicant_enterprise_id = str(
        submission.get("applicant_enterprise_id") or ""
    ).strip()
    get_enterprise = getattr(state_manager, "get_business_enterprise", None)
    applicant_profile = (
        get_enterprise(applicant_enterprise_id)
        if applicant_enterprise_id and callable(get_enterprise)
        else None
    )

    declared_items = payload.get("declared_items")
    certifications = payload.get("certifications")
    attachments = payload.get("attachments")
    cleaned_declared_items = [
        str(item).strip()
        for item in [
            *(declared_items if isinstance(declared_items, list) else []),
            *(certifications if isinstance(certifications, list) else []),
        ]
        if str(item).strip()
    ]

    return _screen_submission_payload(
        applicant_name=str(submission.get("applicant_name") or "").strip() or None,
        motivation=str(submission.get("motivation") or "").strip() or None,
        proposed_budget_text=(
            str(submission.get("proposed_budget_text") or "").strip() or None
        ),
        proposed_budget_amount=submission.get("proposed_budget_amount"),
        declared_items=list(dict.fromkeys(cleaned_declared_items)),
        offer=offer,
        contact_email=str(payload.get("contact_email") or "").strip() or None,
        contact_phone=str(payload.get("contact_phone") or "").strip() or None,
        attachments=attachments if isinstance(attachments, list) else [],
        applicant_profile=applicant_profile,
    )


def _merge_submission_screening(
    submission: dict[str, Any],
    screening: dict[str, Any] | None,
) -> dict[str, Any]:
    """Attach persisted deterministic and shadow screening fields."""
    merged = dict(submission)
    payload = merged.get("payload") or {}
    if screening is not None:
        merged["completeness_missing"] = list(screening.get("completeness_missing", []))
        merged["risk_flags"] = list(screening.get("risk_flags", []))
        merged["anomaly_shadow"] = screening.get("anomaly_shadow")
    else:
        merged["completeness_missing"] = list(payload.get("completeness_missing", []))
        merged["risk_flags"] = list(payload.get("risk_flags", []))
        merged["anomaly_shadow"] = payload.get("anomaly_shadow")
    return merged


def _submission_attachment_root() -> Path:
    """Return the local storage root for uploaded candidature documents."""
    configured = str(os.getenv("DIALOGUE_SUBMISSION_ATTACHMENT_ROOT") or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).resolve().parent / "data" / "submission_attachments"


def _safe_attachment_filename(filename: str) -> str:
    """Normalize one browser-provided filename for local storage."""
    cleaned = Path(str(filename or "piece-jointe")).name.strip() or "piece-jointe"
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", cleaned).strip(" .")
    return cleaned or "piece-jointe"


def _persist_submission_attachments(
    *,
    submission_id: str,
    attachments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist uploaded candidature files and return safe metadata only."""
    persisted: list[dict[str, Any]] = []
    root = _submission_attachment_root()
    submission_dir = root / _safe_attachment_filename(submission_id)
    max_bytes = int(os.getenv("DIALOGUE_SUBMISSION_ATTACHMENT_MAX_BYTES", "12582912"))

    for index, attachment in enumerate(attachments):
        item = dict(attachment)
        inline_content = str(item.pop("content_base64", "") or "").strip()
        attachment_id = str(uuid4())
        safe_name = _safe_attachment_filename(str(item.get("name") or f"piece-{index + 1}"))
        stored_name = f"{attachment_id}_{safe_name}"
        if inline_content:
            try:
                file_bytes = base64.b64decode(inline_content, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Attachment '{safe_name}' is not valid base64.",
                ) from exc
            if len(file_bytes) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Attachment '{safe_name}' exceeds the upload size limit.",
                )
            submission_dir.mkdir(parents=True, exist_ok=True)
            (submission_dir / stored_name).write_bytes(file_bytes)
            item["size"] = len(file_bytes)
            item["attachment_id"] = attachment_id
            item["storage_path"] = f"{_safe_attachment_filename(submission_id)}/{stored_name}"
        persisted.append(item)
    return persisted


def _find_submission_attachment(
    submission: Mapping[str, Any],
    attachment_id: str,
) -> dict[str, Any] | None:
    """Find one attachment descriptor inside a persisted submission payload."""
    payload = submission.get("payload")
    if not isinstance(payload, Mapping):
        return None
    attachments = payload.get("attachments")
    if not isinstance(attachments, list):
        return None
    wanted = str(attachment_id or "").strip()
    for attachment in attachments:
        if not isinstance(attachment, Mapping):
            continue
        if str(attachment.get("attachment_id") or "").strip() == wanted:
            return dict(attachment)
    return None


def _resolve_submission_attachment_path(storage_path: str) -> Path | None:
    """Resolve a stored attachment path while preventing directory traversal."""
    cleaned = str(storage_path or "").strip()
    if not cleaned:
        return None
    root = _submission_attachment_root().resolve()
    candidate = (root / cleaned).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _parse_budget_amount(text: str | None) -> float | None:
    """Extract a numeric budget from one free-text proposal value."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    match = re.search(r"\d[\d\s.,]*", cleaned)
    if match is None:
        return None
    digits = re.sub(r"[\s.,]", "", match.group(0))
    if not digits:
        return None
    try:
        return float(digits)
    except ValueError:
        return None


def _persist_matching_run_if_fresh(
    service: Any,
    response: dict[str, Any],
    user: Mapping[str, Any],
    bass_client: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> None:
    """Persist a matching run only on the turn that freshly triggered a search.

    `should_call_matching` is a per-turn flag set only when matching runs, so this
    records each new run as reopenable history without double-recording cached
    results on subsequent turns. Best-effort: never breaks the dialogue response.
    """
    if not response.get("should_call_matching"):
        return
    matching_result = response.get("matching_result")
    if not isinstance(matching_result, Mapping) or not matching_result:
        return
    state_manager = getattr(service, "state_manager", None)
    if state_manager is None or not hasattr(state_manager, "record_matching_run"):
        return
    try:
        enriched_result = _enrich_matching_result_with_bass_shadow(
            state_manager=state_manager,
            matching_result=matching_result,
            matching_payload=response.get("matching_payload"),
            offre_id=str(response.get("offre_id") or ""),
            requester_enterprise_id=str(user.get("enterprise_id") or "") or None,
            bass_client=bass_client,
        )
        response["matching_result"] = enriched_result
        state_manager.record_matching_run(
            offre_id=str(response.get("offre_id") or ""),
            matching_result=enriched_result,
            matching_payload=response.get("matching_payload"),
            session_id=str(response.get("session_id") or "") or None,
            requester_enterprise_id=str(user.get("enterprise_id") or "") or None,
        )
    except Exception:  # pragma: no cover - history persistence is best-effort
        logger.exception("Could not persist the matching run history")


def _enrich_matching_result_with_bass_shadow(
    *,
    state_manager: Any,
    matching_result: Mapping[str, Any],
    matching_payload: Mapping[str, Any] | None,
    offre_id: str,
    requester_enterprise_id: str | None,
    bass_client: Callable[[Mapping[str, Any]], dict[str, Any]] | None,
) -> dict[str, Any]:
    """Attach BASS shadow evidence after ranking while preserving candidate order."""
    enriched = dict(matching_result)
    candidates = [
        dict(candidate)
        for candidate in list(matching_result.get("top_N") or [])
        if isinstance(candidate, Mapping)
    ]
    enriched["top_N"] = candidates
    metadata = dict(matching_result.get("metadata") or {})
    bass_metadata: dict[str, Any] = {
        "mode": "shadow",
        "status": "disabled" if bass_client is None else "pending",
        "candidates_requested": len(candidates),
        "candidates_scored": 0,
        "ranking_affected": False,
        "calibrated": False,
    }
    metadata["bass"] = bass_metadata
    enriched["metadata"] = metadata
    if bass_client is None or not candidates:
        return enriched

    get_offer = getattr(state_manager, "get_business_offer", None)
    get_enterprise = getattr(state_manager, "get_business_enterprise", None)
    if not callable(get_offer) or not callable(get_enterprise):
        bass_metadata.update(
            status="unavailable",
            reason="The state backend cannot resolve BASS offer/company evidence.",
        )
        return enriched

    offer = get_offer(offre_id=offre_id)
    requester = (
        get_enterprise(requester_enterprise_id)
        if requester_enterprise_id
        else None
    )
    if not isinstance(offer, Mapping) or not isinstance(requester, Mapping):
        bass_metadata.update(
            status="unavailable",
            reason="Offer or requester profile evidence is unavailable.",
        )
        return enriched

    failure_reason: str | None = None
    model_version: str | None = None
    for candidate in candidates:
        profil_id = str(candidate.get("profil_id") or "").strip()
        candidate_profile = get_enterprise(profil_id) if profil_id else None
        if not isinstance(candidate_profile, Mapping):
            continue
        request_payload = _build_bass_shadow_payload(
            offer=offer,
            requester=requester,
            candidate_profile=candidate_profile,
            matching_candidate=candidate,
            matching_payload=matching_payload,
        )
        try:
            shadow_result = bass_client(request_payload)
        except Exception as exc:
            failure_reason = str(exc).strip() or type(exc).__name__
            logger.info(
                "BASS shadow unavailable for offer=%s candidate=%s: %s",
                offre_id,
                profil_id,
                failure_reason,
            )
            # Service-level or unsupported-model failures apply to the entire run.
            break
        if not isinstance(shadow_result, Mapping):
            failure_reason = "BASS returned an unexpected payload shape."
            break
        candidate["bass_shadow"] = dict(shadow_result)
        bass_metadata["candidates_scored"] += 1
        inference = shadow_result.get("inference")
        if isinstance(inference, Mapping) and inference.get("model_version"):
            model_version = str(inference["model_version"])

    scored = int(bass_metadata["candidates_scored"])
    if scored == len(candidates):
        bass_metadata["status"] = "scored"
    elif scored > 0:
        bass_metadata["status"] = "partial"
    else:
        bass_metadata["status"] = "unavailable"
    if failure_reason:
        bass_metadata["reason"] = failure_reason
    if model_version:
        bass_metadata["model_version"] = model_version
    return enriched


def _build_bass_shadow_payload(
    *,
    offer: Mapping[str, Any],
    requester: Mapping[str, Any],
    candidate_profile: Mapping[str, Any],
    matching_candidate: Mapping[str, Any],
    matching_payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Map persisted business evidence into the scoring-service input contract."""
    entites = (
        matching_payload.get("entites")
        if isinstance(matching_payload, Mapping)
        else None
    )
    if not isinstance(entites, Mapping):
        entites = {}
    zones = _matching_entity_values(entites, "zone")
    certifications = _matching_entity_values(entites, "certif")
    partner_types = _matching_entity_values(entites, "partenaire")
    nace_codes = _matching_entity_values(entites, "nace")
    target_zone = str(offer.get("target_zone") or "").strip()
    partner_type = str(offer.get("partner_type") or "").strip()

    return {
        "feature_request": {
            "offer": {
                "offer_id": str(offer.get("offre_id") or ""),
                "sector": offer.get("source_sector"),
                "nace_codes": nace_codes,
                "required_certifications": certifications
                or list(offer.get("required_partner_certifications") or []),
                "target_zones": zones or ([target_zone] if target_zone else []),
                "partnership_type": partner_types[0]
                if partner_types
                else partner_type or None,
                "description": offer.get("summary") or offer.get("review_summary"),
            },
            "requester": _build_bass_enterprise_payload(requester),
            "candidate": _build_bass_enterprise_payload(candidate_profile),
            # No verified outcome or reputation evidence is invented. The scoring
            # service marginalizes X5/X7 when these lists are empty.
            "pair_history": [],
            "precomputed_semantic_similarity": _parse_optional_number(
                matching_candidate.get("score_c1_cosinus")
            ),
        }
    }


def _build_bass_enterprise_payload(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Project one persisted profile into the strict BASS company contract."""
    certifications = list(profile.get("certifications") or [])
    return {
        "enterprise_id": str(profile.get("enterprise_id") or ""),
        "organization": profile.get("display_name"),
        "sector": profile.get("sector"),
        "nace_codes": list(profile.get("nace_codes") or []),
        "certifications": certifications,
        "certifications_declared": True if certifications else None,
        "zones": list(profile.get("zones") or []),
        "employee_count": profile.get("employee_count"),
        "annual_revenue_mad": profile.get("annual_revenue_amount"),
        "size_category": profile.get("size_category"),
        "description": profile.get("activity_description"),
        "reputation": profile.get("reputation"),
    }


def _matching_entity_values(
    entites: Mapping[str, Any],
    family: str,
) -> list[str]:
    """Read normalized values from one NER-shaped Matching entity family."""
    values: list[str] = []
    for item in entites.get(family) or []:
        if not isinstance(item, Mapping):
            continue
        value = str(item.get("valeur") or "").strip()
        if value:
            values.append(value)
    return values


def _parse_optional_number(value: Any) -> float | None:
    """Parse one finite numeric handoff value without inventing a default."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed and abs(parsed) != float("inf") else None


def _operational_user_content(
    message: str | None,
    form_payload: Mapping[str, Any] | None,
) -> str:
    """Derive the user-side transcript text for one operational turn.

    A turn can be a free-text message, a structured form submission, or both. The
    form case stores a compact marker (the submitted field names) so the rehydrated
    transcript keeps the user side without inventing content.
    """
    text = str(message or "").strip()
    if text:
        return text
    if form_payload:
        field_names = ", ".join(sorted(str(key) for key in form_payload))
        return f"Formulaire soumis: {field_names}" if field_names else "Formulaire soumis"
    return ""


def _persist_chat_turn(
    state_manager: Any,
    *,
    channel: str,
    session_id: str,
    user_content: str,
    assistant_reply: str,
    offre_id: str | None = None,
) -> None:
    """Persist one user/assistant exchange on a chat thread (best-effort).

    Never breaks the chat response: persistence failures, or a backend whose state
    manager does not support chat storage, are logged and ignored.
    """
    if state_manager is None or not hasattr(state_manager, "append_chat_message"):
        return
    cleaned_session = str(session_id or "").strip()
    if not cleaned_session:
        return
    try:
        if user_content and user_content.strip():
            state_manager.append_chat_message(
                session_id=cleaned_session,
                channel=channel,
                role="user",
                content=user_content,
                offre_id=offre_id,
            )
        if assistant_reply and assistant_reply.strip():
            state_manager.append_chat_message(
                session_id=cleaned_session,
                channel=channel,
                role="assistant",
                content=assistant_reply,
                offre_id=offre_id,
            )
    except Exception:  # pragma: no cover - chat persistence is best-effort
        logger.exception("Could not persist the %s chat turn", channel)


def _is_truthy_env(value: str | None) -> bool:
    """Interpret common truthy environment flag values."""
    normalized = str(value or "").strip().lower()
    return normalized in {"1", "true", "yes", "on"}


def _resolve_frontend_allow_origins() -> list[str]:
    """Return the allowed origins used by the Vite development server."""
    configured_origins = os.getenv("DIALOGUE_CORS_ALLOW_ORIGINS")
    if configured_origins:
        return [
            origin.strip().rstrip("/")
            for origin in configured_origins.split(",")
            if origin.strip()
        ]
    return list(DEFAULT_FRONTEND_DEV_ORIGINS)


def _resolve_frontend_allow_origin_regex() -> str | None:
    """Return the optional regex used to allow localhost dev origins on dynamic ports."""
    configured_regex = str(os.getenv("DIALOGUE_CORS_ALLOW_ORIGIN_REGEX") or "").strip()
    if configured_regex:
        return configured_regex
    return DEFAULT_FRONTEND_DEV_ORIGIN_REGEX


def _warm_advisory_index_if_enabled(pedagogical_service: Any) -> None:
    """Warm the pedagogical advisory index unless disabled by configuration."""
    if _is_truthy_env(os.getenv("DIALOGUE_SKIP_ADVISORY_WARMUP")):
        logger.info("Advisory warm-up skipped by configuration.")
        return

    warm_method = getattr(pedagogical_service, "warm_index", None)
    if warm_method is None:
        logger.debug("No advisory warm-up hook exposed by %s.", type(pedagogical_service).__name__)
        return

    try:
        chunk_count = int(warm_method())
    except Exception:  # pragma: no cover - unexpected path
        logger.exception("Advisory warm-up failed during application startup.")
        return

    logger.info("Advisory warm-up completed with %s cached chunks.", chunk_count)


def _is_reserved_backend_path(path: str) -> bool:
    """Protect backend routes from the frontend SPA catch-all."""
    normalized_path = str(path or "").strip("/")
    reserved_prefixes = ("api/", "docs", "redoc", "openapi.json", "health")
    return any(
        normalized_path == prefix.rstrip("/") or normalized_path.startswith(prefix)
        for prefix in reserved_prefixes
    )


def _serve_frontend_path(path: str) -> FileResponse | HTMLResponse:
    """Serve one frontend asset or the SPA shell when a build is available."""
    frontend_index = _frontend_index_path()
    if frontend_index is None:
        return _frontend_not_ready_response()

    asset_path = _resolve_frontend_asset_path(path)
    if asset_path is not None:
        return FileResponse(asset_path)

    return FileResponse(frontend_index)


def _frontend_dist_dir() -> Path:
    """Return the production build directory used by the React frontend."""
    return Path(__file__).resolve().parent / "frontend" / "dist"


def _frontend_index_path() -> Path | None:
    """Return the built SPA entrypoint when the frontend has been compiled."""
    index_path = _frontend_dist_dir() / "index.html"
    return index_path if index_path.is_file() else None


def _resolve_frontend_asset_path(path: str) -> Path | None:
    """Safely resolve one static asset inside the built frontend directory."""
    requested_path = str(path or "").strip("/")
    if not requested_path:
        return None

    dist_dir = _frontend_dist_dir().resolve()
    if not dist_dir.is_dir():
        return None

    asset_path = (dist_dir / requested_path).resolve()
    try:
        asset_path.relative_to(dist_dir)
    except ValueError:
        logger.warning("Rejected frontend asset path outside dist directory: %s", asset_path)
        return None

    return asset_path if asset_path.is_file() else None


def _frontend_not_ready_response() -> HTMLResponse:
    """Explain how to build the frontend when the compiled assets are missing."""
    return HTMLResponse(
        content=(
            "<html><body style=\"font-family:Segoe UI,sans-serif;padding:32px\">"
            "<h1>React frontend not built</h1>"
            "<p>Run <code>npm install</code> then <code>npm run build</code> in "
            "<code>services/dialogue-service/frontend</code>, or use "
            "<code>npm run dev</code> on port 5173 during development.</p>"
            "</body></html>"
        ),
        status_code=503,
    )


def _load_dialogue_service_class() -> Any:
    """Load the orchestration class from the sibling pipeline module.

    The `dialogue-service` directory contains a hyphen, so importing it as a
    normal Python package is inconvenient from the repository root. This helper
    mirrors the file-based loading pattern used in other services.
    """
    module = _load_pipeline_module(
        module_filename="dialogue_service.py",
        module_name="dialogue_pipeline_service",
    )
    return getattr(module, "DialogueService")


def _load_advisory_service_class() -> Any:
    """Load the read-only advisory service class from the sibling pipeline module."""
    module = _load_pipeline_module(
        module_filename="advisory_service.py",
        module_name="dialogue_pipeline_advisory_service",
    )
    return getattr(module, "AdvisoryService")


def _load_state_manager_class(class_name: str) -> Any:
    """Load one state-manager class from the sibling pipeline module."""
    module = _load_pipeline_module(
        module_filename="state_manager.py",
        module_name="dialogue_pipeline_state_manager",
    )
    return getattr(module, class_name)


def _load_auth_store_class() -> Any:
    """Load the auth-store class from the sibling pipeline module."""
    module = _load_pipeline_module(
        module_filename="auth_store.py",
        module_name="dialogue_pipeline_auth_store",
    )
    return getattr(module, "SQLiteAuthStore")


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Parse one `Authorization: Bearer ...` header value."""
    raw_value = str(authorization or "").strip()
    if not raw_value:
        return None
    scheme, _, token = raw_value.partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        return None
    return token.strip()


def _ensure_owned_dialogue_session(
    service: Any,
    user: dict[str, Any],
    session_id: str,
    offre_id: str | None = None,
) -> None:
    """Create or claim the authenticated operational session when supported."""
    state_manager = getattr(service, "state_manager", None)
    ensure_owner = getattr(state_manager, "ensure_session_owner", None)
    if ensure_owner is None:
        return
    ensure_owner(
        session_id=session_id,
        owner_user_id=str(user["user_id"]),
        owner_enterprise_id=str(user.get("enterprise_id") or "").strip() or None,
        owner_company_name=str(user.get("company_name") or "").strip() or None,
        owner_email=str(user.get("email") or "").strip() or None,
        offre_id=offre_id,
    )


def _list_dialogue_offers_for_user(service: Any, user: dict[str, Any]) -> list[dict[str, Any]]:
    """List only the offers owned by the authenticated operational user."""
    list_offers = getattr(service, "list_offers")
    try:
        return list_offers(owner_user_id=str(user["user_id"]))
    except TypeError:
        return list_offers()


def _reset_dialogue_session_for_user(
    service: Any,
    session_id: str,
    offre_id: str | None,
    user: dict[str, Any],
) -> dict[str, Any]:
    """Reset one operational session while preserving lightweight backward compatibility."""
    reset_session = getattr(service, "reset_session")
    try:
        return reset_session(
            session_id=session_id,
            offre_id=offre_id,
            owner_user_id=user["user_id"],
            owner_enterprise_id=user.get("enterprise_id"),
            owner_company_name=user.get("company_name"),
            owner_email=user.get("email"),
        )
    except TypeError:
        return reset_session(session_id=session_id, offre_id=offre_id)


def _load_pipeline_module(module_filename: str, module_name: str) -> Any:
    """Load one sibling pipeline module from disk."""
    module_path = Path(__file__).resolve().parent / "pipeline" / module_filename
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to load pipeline module from {module_path}")

    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return module


def _resolve_dialogue_sqlite_path() -> Path:
    """Return the SQLite path used by the persisted operational assistant."""
    configured_path = str(os.getenv("DIALOGUE_SQLITE_PATH") or "").strip()
    if configured_path:
        return Path(configured_path).expanduser().resolve()
    return (Path(__file__).resolve().parent / "data" / "dialogue_state.sqlite3").resolve()


app = create_app()
