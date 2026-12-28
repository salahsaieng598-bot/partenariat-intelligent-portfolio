"""Import Matching profiles and typed graph relations into the SQLite store.

By default this imports the enriched 90-profile GNN dataset, which is the intended
master source. It imports, in order:
  1. enterprise nodes (profiles, incl. `pays` -> country),
  2. typed edges from `partnerships.json` (relation_type + justification), if present.

The legacy 55-profile fixture (`data/matching/profiles_fixtures.json`) is kept as a
seed/fallback. Active Matching keeps using whatever candidate profiles exist in the
DB (or the JSON fallback) and its runtime shape is unchanged. The graph edges are
stored for the future GNN layer and are NOT used by C1/C2/C3.

Important: legacy `partnered_with` rows are NOT imported anymore. If an existing
database still contains them, remove them explicitly with the dedicated migration
script instead of deleting them silently here.

    python services/dialogue-service/scripts/import_matching_profiles_to_db.py
    python services/dialogue-service/scripts/import_matching_profiles_to_db.py <profiles.json> <db.sqlite3> [partnerships.json]
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
GNN_DIR = PROJECT_ROOT / "data" / "matching" / "gnn"
DEFAULT_PROFILES = GNN_DIR / "profiles_fixtures_enriched.json"
LEGACY_PROFILES = PROJECT_ROOT / "data" / "matching" / "profiles_fixtures.json"
DEFAULT_PARTNERSHIPS = GNN_DIR / "partnerships.json"
DEFAULT_DB = PROJECT_ROOT / "services" / "dialogue-service" / "data" / "dialogue_state.sqlite3"
STATE_MANAGER_PATH = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "state_manager.py"
)


def _load_state_manager_class() -> Any:
    spec = importlib.util.spec_from_file_location("import_state_manager", STATE_MANAGER_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load state manager from {STATE_MANAGER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SQLiteStateManager


def main(
    profiles_path: str | Path = DEFAULT_PROFILES,
    db_path: str | Path = DEFAULT_DB,
    partnerships_path: str | Path | None = DEFAULT_PARTNERSHIPS,
) -> dict[str, int]:
    """Import nodes + edges into the SQLite enterprise store; return a summary."""
    profiles = json.loads(Path(profiles_path).read_text(encoding="utf-8"))
    state_manager_class = _load_state_manager_class()
    manager = state_manager_class(db_path=db_path)
    summary: dict[str, int] = {}
    try:
        # 1) Nodes first (edges need both endpoints to exist for the FK).
        summary["nodes_imported"] = manager.import_candidate_profiles(profiles)
        summary["candidate_total"] = manager.count_matching_profiles()

        # 2) Typed edges from partnerships.json only. `partnered_with` is legacy
        # duplication and must now stay out of the persisted C4 graph truth.
        if partnerships_path is not None and Path(partnerships_path).exists():
            edges = json.loads(Path(partnerships_path).read_text(encoding="utf-8"))
            typed = manager.import_enterprise_relationships(
                edges,
                edge_source="partnerships_dataset",
                default_status="active",
                default_confidence=1.0,
            )
            summary["typed_edges_imported"] = typed["imported"]
            summary["typed_edges_skipped"] = typed["skipped"]
    finally:
        manager.close()

    print("Import summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return summary


if __name__ == "__main__":
    profiles_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROFILES
    db_arg = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DB
    partnerships_arg = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_PARTNERSHIPS
    main(profiles_arg, db_arg, partnerships_arg)
