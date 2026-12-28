"""Expose the isolated BASS expert model through a shadow-only FastAPI API."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

from bass_pipeline import (
    BassFeatureEngineer,
    BassFeatureRequest,
    BassInferenceEngine,
    UnsupportedPartnershipTypeError,
)


logger = logging.getLogger(__name__)


class BassShadowRequest(BaseModel):
    """One offer/requester/candidate scoring request with optional model override."""

    model_config = ConfigDict(extra="forbid")

    feature_request: BassFeatureRequest
    partnership_model: str | None = None


def create_app(
    feature_engineer: BassFeatureEngineer | None = None,
    inference_engine: BassInferenceEngine | None = None,
) -> FastAPI:
    """Create the BASS service without connecting it to live ranking."""
    features = feature_engineer or BassFeatureEngineer()
    inference = inference_engine or BassInferenceEngine()
    app = FastAPI(
        title="BASS Scoring Service",
        version="1.0.0-shadow",
        description=(
            "Experimental expert partnership-fit inference. Shadow mode only; "
            "never changes matching ranks or automates a decision."
        ),
    )

    @app.post("/api/scoring/bass/shadow")
    def score_bass_shadow(request: BassShadowRequest) -> dict[str, Any]:
        """Build X1-X7 and return an uncalibrated expert fit estimate."""
        try:
            feature_vector = features.build(request.feature_request)
            result = inference.infer(
                feature_vector,
                partnership_model=request.partnership_model,
            )
            return {
                "status": "scored",
                "shadow_mode": True,
                "ranking_affected": False,
                "feature_vector": feature_vector.model_dump(mode="json"),
                "inference": result.model_dump(mode="json"),
            }
        except UnsupportedPartnershipTypeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # pragma: no cover - unexpected defensive path
            logger.exception("Unexpected BASS shadow inference failure")
            raise HTTPException(
                status_code=500,
                detail="BASS shadow inference failed.",
            ) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Report the model's explicit experimental runtime status."""
        return {
            "status": "ok",
            "mode": "shadow",
            "model_version": inference.config.model_version,
            "calibrated": inference.config.calibrated,
            "ranking_affected": False,
            "partnership_models": sorted(inference.config.partnership_models),
        }

    return app


app = create_app()

