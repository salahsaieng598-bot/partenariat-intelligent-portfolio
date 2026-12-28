"""FastAPI routes for indexing, search, status, and document generation."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from services.rag.rag_service import RAGService

logger = logging.getLogger(__name__)


class IndexRequest(BaseModel):
    """Request body for corpus indexing."""

    doc_types: list[str] | None = Field(
        default=None,
        description="Optional list of document types to index. Defaults to all supported types.",
    )


class SearchRequest(BaseModel):
    """Request body for hybrid search debugging."""

    query: str = Field(..., description="User query used for hybrid retrieval.")
    doc_type: str = Field(..., description="Target document family, for example NDA or LOI.")
    top_k: int = Field(default=5, ge=1, le=20, description="Maximum number of chunks to return.")


class DocGenRequest(BaseModel):
    """Main request body for document generation."""

    model_config = ConfigDict(populate_by_name=True)

    doc_type: str = Field(..., description="Document family to generate.")
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Business context used for retrieval and prompt generation.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of retrieved clauses used to augment the prompt.",
    )
    run_validation: bool = Field(
        default=True,
        alias="validate",
        description="Run NLI coherence validation after generation. Disable for faster dev tests.",
    )


class SearchResponse(BaseModel):
    """Hybrid search response wrapper."""

    results: list[dict[str, Any]]


class ErrorResponse(BaseModel):
    """Structured API error payload."""

    status: str = "error"
    error_type: str
    message: str


router = APIRouter(tags=["docgen"])


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    """Create one reusable service instance for the API layer.

    Reusing the same service avoids reloading models and reopening local indexes
    on every request, which is especially important for CPU-only execution.
    """
    return RAGService()


@lru_cache(maxsize=1)
def get_pdf_exporter() -> Any:
    """Create one reusable PDF exporter instance.

    The import is intentionally local so the API still starts even if the PDF
    dependency is missing; the dedicated PDF route can then report a clean error.
    """
    from services.rag.pdf_exporter import PDFExporter

    return PDFExporter()


@router.post(
    "/api/rag/index",
    response_model=dict[str, Any],
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def index_documents(
    request: IndexRequest,
    service: RAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    """Index one or more document families into ChromaDB and BM25."""
    try:
        logger.info("API request received for indexing: %s", request.doc_types)
        return service.index_documents(doc_types=request.doc_types)
    except FileNotFoundError as exc:
        raise _build_http_error(400, "file_not_found", str(exc)) from exc
    except ValueError as exc:
        raise _build_http_error(400, "validation_error", str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected indexing failure")
        raise _build_http_error(500, "indexing_error", str(exc)) from exc


@router.post(
    "/api/rag/search",
    response_model=SearchResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def search_documents(
    request: SearchRequest,
    service: RAGService = Depends(get_rag_service),
) -> SearchResponse:
    """Run hybrid search for debugging and corpus inspection."""
    try:
        logger.info("API search request for doc_type=%s top_k=%s", request.doc_type, request.top_k)
        results = service.search(
            query=request.query,
            doc_type=request.doc_type,
            top_k=request.top_k,
        )
        return SearchResponse(results=results)
    except ValueError as exc:
        raise _build_http_error(400, "validation_error", str(exc)) from exc
    except FileNotFoundError as exc:
        raise _build_http_error(400, "index_not_found", str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected hybrid search failure")
        raise _build_http_error(500, "search_error", str(exc)) from exc


@router.post(
    "/api/docgen/generate",
    response_model=dict[str, Any],
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def generate_document(
    request: DocGenRequest,
    service: RAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    """Generate one document from context using retrieval, prompting, and validation."""
    try:
        logger.info("API generation request for doc_type=%s top_k=%s", request.doc_type, request.top_k)
        return service.generate_document(
            doc_type=request.doc_type,
            context=request.context,
            top_k=request.top_k,
            validate=request.run_validation,
        )
    except ValueError as exc:
        raise _build_http_error(400, "validation_error", str(exc)) from exc
    except FileNotFoundError as exc:
        raise _build_http_error(400, "index_not_found", str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected document generation failure")
        raise _build_http_error(500, "generation_error", str(exc)) from exc


@router.post(
    "/api/docgen/generate/pdf",
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def generate_document_pdf(
    request: DocGenRequest,
    service: RAGService = Depends(get_rag_service),
    pdf_exporter: Any = Depends(get_pdf_exporter),
) -> Response:
    """Generate one document and return it as a downloadable PDF."""
    try:
        logger.info("API PDF generation request for doc_type=%s top_k=%s", request.doc_type, request.top_k)
        result = service.generate_document(
            doc_type=request.doc_type,
            context=request.context,
            top_k=request.top_k,
            validate=request.run_validation,
        )
        pdf_bytes = pdf_exporter.export(
            doc_type=request.doc_type,
            document=result["document"],
            metadata=result["metadata"],
            context=request.context,
        )
        filename = _build_pdf_filename(request.doc_type, request.context)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ModuleNotFoundError as exc:
        raise _build_http_error(500, "pdf_dependency_missing", str(exc)) from exc
    except ValueError as exc:
        raise _build_http_error(400, "validation_error", str(exc)) from exc
    except FileNotFoundError as exc:
        raise _build_http_error(400, "index_not_found", str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected PDF generation failure")
        raise _build_http_error(500, "pdf_generation_error", str(exc)) from exc


@router.get(
    "/api/docgen/types",
    response_model=list[dict[str, str]],
    responses={500: {"model": ErrorResponse}},
)
async def get_supported_types(
    service: RAGService = Depends(get_rag_service),
) -> list[dict[str, str]]:
    """Return the supported document families exposed by the RAG service."""
    try:
        return service.get_supported_types()
    except Exception as exc:
        logger.exception("Unexpected supported-types failure")
        raise _build_http_error(500, "types_error", str(exc)) from exc


@router.get(
    "/api/rag/status",
    response_model=dict[str, Any],
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def get_rag_status(
    doc_types: str | None = None,
    service: RAGService = Depends(get_rag_service),
) -> dict[str, Any]:
    """Return indexing status for all collections or a filtered subset.

    The optional `doc_types` query parameter accepts a comma-separated list such
    as `nda,loi,rapport_matching`.
    """
    try:
        requested_doc_types = None
        if doc_types:
            requested_doc_types = [item.strip() for item in doc_types.split(",") if item.strip()]

        return service.get_status(doc_types=requested_doc_types)
    except ValueError as exc:
        raise _build_http_error(400, "validation_error", str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected status failure")
        raise _build_http_error(500, "status_error", str(exc)) from exc


def _build_http_error(status_code: int, error_type: str, message: str) -> HTTPException:
    """Convert internal exceptions into a consistent FastAPI error payload."""
    return HTTPException(
        status_code=status_code,
        detail={
            "status": "error",
            "error_type": error_type,
            "message": message,
        },
    )


def _build_pdf_filename(doc_type: str, context: dict[str, Any]) -> str:
    """Build a safe download filename for generated PDFs."""
    entreprise_a = str(context.get("entreprise_a") or "document").strip().lower()
    safe_company = "".join(char if char.isalnum() else "_" for char in entreprise_a).strip("_") or "document"
    safe_doc_type = "".join(char if char.isalnum() else "_" for char in doc_type.lower()).strip("_") or "doc"
    return f"{safe_doc_type}_{safe_company}.pdf"
