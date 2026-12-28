"""Small shared helpers for the C4 GNN layer (seeding, module loading, IO)."""

from __future__ import annotations

import importlib.util
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DETERMINISTIC_ALGORITHMS_ENABLED = True


def set_global_seed(seed: int) -> None:
    """Seed all C4 RNGs and enable deterministic PyTorch algorithms."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy ships with torch
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(
            DETERMINISTIC_ALGORITHMS_ENABLED,
            warn_only=True,
        )
    except ImportError:  # pragma: no cover - torch is a hard C4 dependency
        pass


def load_json(path: str | Path) -> Any:
    """Load one JSON file with a readable error message on failure."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"C4 input file not found: {target}")
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(payload: Any, path: str | Path) -> None:
    """Write one JSON file, creating parent directories as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_sibling_pipeline_module(module_filename: str) -> Any:
    """Load one module from `services/matching-service/pipeline/` by file path.

    The matching service directory contains a hyphen, so its modules cannot be
    imported with a dotted path. This mirrors the loading pattern used by the
    production matching orchestration (`matching_service._load_local_module`).
    """
    module_path = Path(__file__).resolve().parents[1] / module_filename
    module_name = f"c4_{module_path.stem}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_c4_module(module_filename: str) -> Any:
    """Load one sibling module of the c4_gnn package by file path.

    Same rationale as `load_sibling_pipeline_module`, but for modules inside
    `c4_gnn/` itself, so scripts and tests can run without package imports.
    """
    module_path = Path(__file__).resolve().with_name(module_filename)
    module_name = f"c4_gnn_{module_path.stem}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
