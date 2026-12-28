"""Main FastAPI entrypoint for the document generation service.

This file creates the application object that Uvicorn will run.
The actual RAG business logic lives in `services/rag`, while the HTTP routes
are defined in `api/routes/docgen.py`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI

from api.routes.docgen import router as docgen_router
from api.routes.docgen import get_rag_service


# Basic logging setup helps during local development and debugging.
# We keep it simple here because the project is still in MVP mode.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def app_lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Warm local models once at startup while using the modern lifespan API."""
    if os.getenv("RAG_SKIP_STARTUP_WARMUP", "0").strip().lower() in {"1", "true", "yes", "on"}:
        logging.getLogger(__name__).info("Startup warm-up skipped by configuration")
        yield
        return

    try:
        get_rag_service().warm_up()
    except Exception:
        logging.getLogger(__name__).exception("Startup warm-up failed")

    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance.

    Keeping the app creation in a function makes testing easier because tests
    can import and instantiate the app without side effects.
    """
    app = FastAPI(
        title="Partenariat Intelligent - DocGen RAG API",
        version="0.1.0",
        description=(
            "API FastAPI pour l'indexation RAG, la recherche hybride et la "
            "generation de documents juridiques/metiers."
        ),
        lifespan=app_lifespan,
    )

    # All RAG endpoints are grouped in one router for now.
    app.include_router(docgen_router)

    @app.get("/", tags=["health"])
    async def root() -> dict[str, str]:
        """Simple root endpoint to confirm the API is running."""
        return {
            "status": "ok",
            "service": "docgen-rag-api",
        }

    return app


# Uvicorn expects a module-level `app` object by default.
app = create_app()

