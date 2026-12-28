"""FastAPI application for the French NER service."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal
from uuid import UUID

from fastapi import FastAPI
from pydantic import BaseModel, Field

from pipeline.ner_fr import ENTITY_KEYS
from pipeline.ner_fr import NERFrancais


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


class ExtractedEntity(BaseModel):
    """One accepted entity returned by the service."""

    valeur: str
    score: float = Field(ge=0.0, le=1.0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class FlaggedEntity(ExtractedEntity):
    """One below-threshold entity flagged for human review."""

    label: str


class EntitiesPayload(BaseModel):
    """Structured entity groups consumed by downstream pipelines."""

    secteur: list[ExtractedEntity] = Field(default_factory=list)
    nace: list[ExtractedEntity] = Field(default_factory=list)
    certif: list[ExtractedEntity] = Field(default_factory=list)
    zone: list[ExtractedEntity] = Field(default_factory=list)
    taille: list[ExtractedEntity] = Field(default_factory=list)
    partenaire: list[ExtractedEntity] = Field(default_factory=list)
    org: list[ExtractedEntity] = Field(default_factory=list)
    legal: list[ExtractedEntity] = Field(default_factory=list)
    montant: list[ExtractedEntity] = Field(default_factory=list)
    duree: list[ExtractedEntity] = Field(default_factory=list)
    obligation: list[ExtractedEntity] = Field(default_factory=list)
    exclusivite: list[ExtractedEntity] = Field(default_factory=list)
    confidentialite: list[ExtractedEntity] = Field(default_factory=list)


class MetadataPayload(BaseModel):
    """Traceability metadata for one NER run."""

    model_version: str
    processing_time_ms: int = Field(ge=0)
    timestamp: str


class NERRequest(BaseModel):
    """Request payload accepted by the NER endpoint."""

    offre_id: UUID
    texte: str = Field(min_length=50, max_length=2000)
    source_type: Literal["offre", "profil", "pdf", "docx"] = "offre"


class NERResponse(BaseModel):
    """Structured NER payload matching the project contract."""

    offre_id: UUID
    langue: Literal["fr"]
    statut: Literal["ok", "partial", "erreur"]
    entites: EntitiesPayload
    entites_sous_seuil: list[FlaggedEntity] = Field(default_factory=list)
    metadata: MetadataPayload


@lru_cache(maxsize=1)
def get_ner_service() -> NERFrancais:
    """Return one reusable NER service instance for the process."""
    return NERFrancais()


def create_app() -> FastAPI:
    """Create the standalone FastAPI app for French NER."""
    app = FastAPI(
        title="Partenariat Intelligent - NER Francais API",
        version="0.1.0",
        description="API locale FastAPI pour l'extraction d'entites des offres de partenariat.",
    )

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        """Expose a simple healthcheck for the NER microservice."""
        return get_ner_service().healthcheck()

    @app.post("/api/nlp/ner", response_model=NERResponse, tags=["ner"])
    async def extract_ner(request: NERRequest) -> dict[str, object]:
        """Extract entities from one French partnership offer text."""
        result = get_ner_service().analyze(
            offre_id=str(request.offre_id),
            texte=request.texte,
            source_type=request.source_type,
        )
        result["offre_id"] = str(request.offre_id)
        result["entites"] = {
            key: result["entites"].get(key, []) for key in ENTITY_KEYS
        }
        return result

    return app


app = create_app()
