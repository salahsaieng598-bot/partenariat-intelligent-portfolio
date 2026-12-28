"""Central configuration for the C4 GNN layer.

All paths default to the staged GNN dataset (`data/matching/gnn/`) and an
isolated artifacts directory. Hyperparameters mirror the values fixed in
`gnn_c4_modelisation.md` (sections 5.3 and 8.7); change them there first if a
different setup is ever needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

# Repository root: services/matching-service/pipeline/c4_gnn/config.py -> up 4.
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[4]

GNN_DATA_DIR: Final[Path] = PROJECT_ROOT / "data" / "matching" / "gnn"
DEFAULT_PROFILES_PATH: Final[Path] = GNN_DATA_DIR / "profiles_fixtures_enriched.json"
DEFAULT_PARTNERSHIPS_PATH: Final[Path] = GNN_DATA_DIR / "partnerships.json"
DEFAULT_ARTIFACTS_DIR: Final[Path] = GNN_DATA_DIR / "artifacts"

# Environment overrides (optional, keep defaults for the staged dataset).
PROFILES_PATH_ENV: Final[str] = "C4_PROFILES_PATH"
PARTNERSHIPS_PATH_ENV: Final[str] = "C4_PARTNERSHIPS_PATH"
ARTIFACTS_DIR_ENV: Final[str] = "C4_ARTIFACTS_DIR"

# Embedding model: same as C1/RAG per the modelisation (section 3.1). Never change.
E5_MODEL_NAME: Final[str] = "intfloat/multilingual-e5-base"
E5_DIMENSION: Final[int] = 768

# Ordinal encoding for size categories (modelisation section 3.2).
SIZE_CATEGORY_ORDINALS: Final[dict[str, float]] = {
    "TPE": 0.25,
    "PME": 0.5,
    "ETI": 0.75,
    "GE": 1.0,
}

# Artifact schema guard: old 11-channel / partnered_with artifacts must fail
# loudly instead of being reused silently.
C4_ARTIFACT_SCHEMA_VERSION: Final[str] = "c4-pair-multilabel-v2"

# Canonical pair directions.
DIRECTION_A_TO_B: Final[str] = "a_to_b"
DIRECTION_B_TO_A: Final[str] = "b_to_a"

# The only business relationship families accepted by the C4 graph.
TYPED_RELATIONS: Final[tuple[str, ...]] = (
    "distribution",
    "sous_traitance",
    "export",
    "import",
    "rd",
)
REVERSE_PREFIX: Final[str] = "rev_"


@dataclass(frozen=True)
class ModelConfig:
    """GraphSAGE + offer-projection hyperparameters (modelisation section 5.3/6)."""

    hidden_dim: int = 128
    output_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters (modelisation section 8.7)."""

    learning_rate: float = 3e-3
    weight_decay: float = 1e-4  # L2 regularization lambda
    epochs: int = 200
    early_stopping_patience: int = 20
    negative_ratio: int = 5
    projection_loss_weight: float = 0.5  # beta for the auxiliary MLP loss
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    seed: int = 42


@dataclass(frozen=True)
class C4Config:
    """Full C4 configuration bundle with resolved paths."""

    profiles_path: Path = field(default_factory=lambda: _resolve_path(
        PROFILES_PATH_ENV, DEFAULT_PROFILES_PATH
    ))
    partnerships_path: Path = field(default_factory=lambda: _resolve_path(
        PARTNERSHIPS_PATH_ENV, DEFAULT_PARTNERSHIPS_PATH
    ))
    artifacts_dir: Path = field(default_factory=lambda: _resolve_path(
        ARTIFACTS_DIR_ENV, DEFAULT_ARTIFACTS_DIR
    ))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _resolve_path(env_name: str, default: Path) -> Path:
    """Resolve one path from an environment override or its staged default."""
    override = os.getenv(env_name, "").strip()
    if override:
        return Path(override).expanduser()
    return default
