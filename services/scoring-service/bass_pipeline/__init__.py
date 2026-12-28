"""BASS feature-contract package.

This package is intentionally isolated from the live Matching runtime. It builds
auditable feature evidence and an experimental expert Bayesian estimate in
strict shadow mode; ranking integration belongs to a later implementation phase.
"""

from .config_loader import BassContractConfig, load_bass_config
from .feature_engineering import BassFeatureEngineer
from .geography import (
    GazetteerResolution,
    GeographicGazetteer,
    load_geographic_gazetteer,
)
from .inference import (
    BassContribution,
    BassInferenceEngine,
    BassInferenceResult,
    UnsupportedPartnershipTypeError,
)
from .inference_config import BassInferenceConfig, load_bass_inference_config
from .schemas import (
    BassEnterpriseProfile,
    BassFeatureEvidence,
    BassFeatureRequest,
    BassFeatureVector,
    BassLevel,
    BassOfferContext,
    BassVariable,
    FeatureStatus,
    GeoPoint,
    PartnershipOutcome,
    ReputationEvidence,
)

__all__ = [
    "BassContractConfig",
    "BassEnterpriseProfile",
    "BassFeatureEngineer",
    "BassFeatureEvidence",
    "BassFeatureRequest",
    "BassFeatureVector",
    "GazetteerResolution",
    "GeographicGazetteer",
    "BassInferenceConfig",
    "BassInferenceEngine",
    "BassInferenceResult",
    "BassLevel",
    "BassOfferContext",
    "BassVariable",
    "FeatureStatus",
    "GeoPoint",
    "PartnershipOutcome",
    "ReputationEvidence",
    "BassContribution",
    "UnsupportedPartnershipTypeError",
    "load_bass_config",
    "load_bass_inference_config",
    "load_geographic_gazetteer",
]
