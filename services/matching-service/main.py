"""Expose the Matching pipeline through a small FastAPI application.

This module implements Step 8 of the Matching specification:
- `POST /api/matching` to run the full retrieval pipeline
- `POST /api/matching/index` to build the local ChromaDB and BM25 indexes
- `GET /health` to report a lightweight service status

The app is kept intentionally small because its main role is to translate HTTP
requests into calls to the orchestration layer built in `matching_service.py`.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class MatchingRequest(BaseModel):
    """HTTP request body expected by `POST /api/matching`."""

    offre_id: str = Field(..., min_length=1)
    requester_enterprise_id: str | None = Field(default=None, min_length=1)
    entites: dict[str, list[dict[str, Any]]]
    # Offer priorities / partner expectations: optional SOFT signals that enrich
    # the C1/C2 queries only. Declared here so they survive the HTTP boundary
    # (Pydantic would otherwise drop the unknown field before it reaches match()).
    partner_expectations: list[str] = Field(default_factory=list)


class IndexRequest(BaseModel):
    """HTTP request body expected by `POST /api/matching/index`."""

    profiles_path: str | None = None


class C4InferRequest(BaseModel):
    """HTTP request body expected by `POST /api/matching/c4/infer` (isolated C4)."""

    offre_id: str = Field(..., min_length=1)
    entites: dict[str, list[dict[str, Any]]]
    partner_expectations: list[str] = Field(default_factory=list)
    top_n: int = Field(default=10, ge=1, le=90)


def create_app(
    matching_service: Any | None = None,
    c4_ranker_factory: Any | None = None,
) -> FastAPI:
    """Create the FastAPI application for the Matching service.

    Args:
        matching_service: Optional injected orchestration service used in tests.
        c4_ranker_factory: Optional zero-arg callable returning a C4 ranker
            (tests). When omitted, the C4 endpoint lazily loads the real
            trained artifacts on first call - and returns 503 when absent, so
            the live C1/C2/C3 stack is never affected by C4 availability.
    Returns:
        A configured FastAPI application.
    """
    service = matching_service or _load_matching_service_class()()
    c4_state: dict[str, Any] = {"ranker": None}

    app = FastAPI(
        title="Matching Service",
        version="1.0.0",
        description="Hybrid Matching RRF service for partnership offers and company profiles.",
    )

    @app.post("/api/matching")
    def run_matching(request: MatchingRequest) -> dict[str, Any]:
        """Run the full Matching pipeline for one NER payload."""
        try:
            return service.match(request.model_dump())
        except ValueError as exc:
            # Contract errors should be reported as client issues, not internal crashes.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while running Matching")
            raise HTTPException(status_code=500, detail="Matching pipeline failed") from exc

    @app.post("/api/matching/index")
    def index_profiles(request: IndexRequest) -> dict[str, Any]:
        """Build or rebuild the local indexes used by the Matching pipeline."""
        try:
            return service.index_profiles(profiles_path=request.profiles_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while indexing Matching profiles")
            raise HTTPException(status_code=500, detail="Matching indexing failed") from exc

    @app.post("/api/matching/c4/infer")
    def run_c4_inference(request: C4InferRequest) -> dict[str, Any]:
        """Run the ISOLATED C4 graph layer for one offer (experimental, opt-in).

        This endpoint is fully additive: it does not touch the C1/C2/C3
        pipeline, its dataset, or its indexes. It requires trained C4 artifacts
        (see `services/matching-service/pipeline/c4_gnn/train.py`) and returns
        503 when they are absent instead of degrading the live service.
        """
        if c4_state["ranker"] is None:
            try:
                factory = c4_ranker_factory or _load_default_c4_ranker
                c4_state["ranker"] = factory()
            except Exception as exc:
                logger.info("C4 ranker unavailable: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail=f"C4 layer unavailable (train it first): {exc}",
                ) from exc
        try:
            payload = request.model_dump()
            top_n = payload.pop("top_n", 10)
            return c4_state["ranker"].rank_offer(payload, top_n=top_n)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected path
            logger.exception("Unexpected error while running C4 inference")
            raise HTTPException(status_code=500, detail="C4 inference failed") from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Return a lightweight health payload for local monitoring."""
        return {
            "status": "ok",
            "profiles_indexed": _safe_profiles_indexed(service),
            "model": getattr(service, "model_version", "unknown"),
        }

    return app


def _load_default_c4_ranker() -> Any:
    """Lazily build the real C4 ranker from the trained artifacts.

    Imports torch and loads artifacts only when the C4 endpoint is actually
    called, so the live matching service startup path is unchanged.
    """
    infer_path = Path(__file__).resolve().parent / "pipeline" / "c4_gnn" / "infer.py"
    module_spec = importlib.util.spec_from_file_location("c4_gnn_infer", infer_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to load C4 inference module from {infer_path}")
    if "c4_gnn_infer" in sys.modules:
        module = sys.modules["c4_gnn_infer"]
    else:
        module = importlib.util.module_from_spec(module_spec)
        sys.modules["c4_gnn_infer"] = module
        module_spec.loader.exec_module(module)
    return module.C4Ranker()


def _safe_profiles_indexed(service: Any) -> int:
    """Read the indexed profile count without turning health checks into hard failures."""
    try:
        indexer = getattr(service, "indexer", None)
        if indexer is None:
            return 0

        # Chroma count is the best health signal when the collection already exists.
        if hasattr(indexer, "_get_collection"):
            try:
                collection = indexer._get_collection()
                if hasattr(collection, "count"):
                    return int(collection.count())
            except Exception:
                logger.debug("Could not read Chroma profile count during health check", exc_info=True)

        if hasattr(indexer, "load_profiles"):
            profiles = indexer.load_profiles()
            return len(profiles)
    except Exception:
        logger.debug("Could not compute Matching health profile count", exc_info=True)

    return 0


def _load_matching_service_class() -> Any:
    """Load the orchestration class from the sibling pipeline module.

    The `matching-service` directory contains a hyphen, so importing it as a normal
    Python package is inconvenient from the repository root. This helper mirrors the
    file-based loading pattern used elsewhere in the Matching pipeline.
    """
    module_path = Path(__file__).resolve().parent / "pipeline" / "matching_service.py"
    module_name = "matching_pipeline_service"
    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to load Matching service module from {module_path}")

    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, "MatchingService")


app = create_app()
