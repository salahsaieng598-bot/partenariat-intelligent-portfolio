"""Align the C4 graph universe with the live matching candidate pool.

This module resolves the one integration problem that kept C4 isolated: live
matching (DB mode) and the C4 graph must operate on the SAME candidate
universe, with deterministic identity.

Source-of-truth rules (explicit, non-negotiable):

1. **Candidate universe** = the live matching pool exposed by
   `SQLiteStateManager.list_matching_profiles()` (read through the existing
   `DatabaseProfileSource`), i.e. exactly what the live indexer consumes in
   `db` mode: the curated candidates plus the eligible registered owners.
2. **Relational truth** = the staged graph files under `data/matching/gnn/`
   only. The live DB never invents or removes graph pairs.
3. **Node identity** = exact `profil_id` / `enterprise_id` string equality.
   (Verified property of the current data: the 90 DB `candidate_profile` ids
   are identical to the 90 staged graph profile ids.)

The aligned universe is deterministic:

- staged profiles keep their file order (indices `0 .. len(staged)-1`), so all
  graph pairs keep their meaning;
- live-only enterprises (e.g. registered `account_owner` companies) are
  appended sorted by id as ISOLATED nodes - features but no observed
  relations. This is the modelisation's documented cold-start behavior
  (section 8.8): without history C4 contributes little for them and C1/C2/C3
  stay dominant, which is correct;
- staged-only enterprises (present in the graph but absent from the live
  pool) stay in the graph for relational signal and are listed in the
  alignment report; live matching simply never asks C4 to score them.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _load_c4_sibling(filename: str) -> Any:
    """Load one c4_gnn sibling module by file path (hyphen-safe, cached)."""
    path = Path(__file__).resolve().with_name(filename)
    name = f"c4_gnn_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_live_pool_profiles() -> list[dict[str, Any]]:
    """Load the live matching candidate pool through the existing DB source.

    Returns an empty list (never raising) when the dialogue database is not
    available, so training can still run on the staged universe alone.
    """
    try:
        module_path = Path(__file__).resolve().parents[1] / "db_profile_source.py"
        name = "c4_db_profile_source"
        if name in sys.modules:
            module = sys.modules[name]
        else:
            spec = importlib.util.spec_from_file_location(name, module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load {module_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        profiles = module.DatabaseProfileSource().load_profiles()
        logger.info("C4 alignment: live pool provides %s profiles", len(profiles))
        return profiles
    except Exception as exc:  # noqa: BLE001 - alignment must degrade, not crash
        logger.warning("C4 alignment: live pool unavailable (%s)", exc)
        return []


def build_aligned_dataset(
    staged_dataset: Any,
    live_profiles: list[dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    """Merge the staged graph universe with the live pool into one dataset.

    Args:
        staged_dataset: The loaded staged `C4Dataset` (graph truth).
        live_profiles: The live matching pool profiles (candidate truth).
    Returns:
        (aligned_dataset, alignment_report). The aligned dataset keeps the
        staged canonical pairs untouched; live-only profiles join as isolated nodes.
    """
    dataset_module = _load_c4_sibling("dataset.py")

    staged_ids = set(staged_dataset.profile_ids)
    live_by_id: dict[str, dict[str, Any]] = {}
    for profile in live_profiles:
        profil_id = str(profile.get("profil_id") or "").strip()
        if profil_id:
            live_by_id[profil_id] = profile

    live_only_ids = sorted(set(live_by_id) - staged_ids)
    staged_only_ids = sorted(staged_ids - set(live_by_id))
    live_only_profiles = [live_by_id[profil_id] for profil_id in live_only_ids]

    aligned_profiles = [*staged_dataset.profiles, *live_only_profiles]
    aligned = dataset_module.C4Dataset(
        profiles=aligned_profiles,
        pairs=list(staged_dataset.pairs),
        issues=list(staged_dataset.issues),
    )
    report = {
        "staged_nodes": len(staged_dataset.profiles),
        "live_pool_size": len(live_by_id),
        "shared_nodes": len(staged_ids & set(live_by_id)),
        "live_only_nodes": len(live_only_ids),
        "live_only_ids": live_only_ids,
        "staged_only_nodes": len(staged_only_ids),
        "staged_only_ids": staged_only_ids,
        "total_nodes": len(aligned_profiles),
        "live_pool_available": bool(live_profiles),
    }
    logger.info(
        "C4 alignment: %s staged + %s live-only = %s nodes (%s staged-only kept for relations)",
        report["staged_nodes"],
        report["live_only_nodes"],
        report["total_nodes"],
        report["staged_only_nodes"],
    )
    return aligned, report


def node_ids_fingerprint(node_ids: list[str]) -> str:
    """Deterministic fingerprint of the node universe (order-sensitive).

    Stored in the training snapshot and re-checked at inference so stale or
    incompatible artifacts are refused instead of silently mis-scoring.
    """
    return hashlib.sha256("\n".join(node_ids).encode("utf-8")).hexdigest()


def build_data_snapshot(
    node_ids: list[str],
    alignment_report: dict[str, Any],
    pair_count: int,
) -> dict[str, Any]:
    """Assemble the artifact snapshot block persisted with each training run."""
    return {
        "node_ids_sha256": node_ids_fingerprint(node_ids),
        "total_nodes": len(node_ids),
        "pair_count": pair_count,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **{
            key: alignment_report[key]
            for key in (
                "staged_nodes",
                "live_pool_size",
                "shared_nodes",
                "live_only_nodes",
                "staged_only_nodes",
                "live_pool_available",
            )
            if key in alignment_report
        },
    }
