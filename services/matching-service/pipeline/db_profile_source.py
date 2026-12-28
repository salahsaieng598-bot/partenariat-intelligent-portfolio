"""Database-backed Matching profile source.

This adapter lets the Matching indexer read company profiles from the shared
SQLite enterprise store (`business_enterprises`) instead of the JSON fixture.
It reuses the dialogue persistence layer's single projection
(`SQLiteStateManager.list_matching_profiles`) so the normalized profile shape
stays defined in exactly one place and cannot drift from the writer side.

The DB is the contract between the two services; this module only *reads* it and
emits the same normalized profile dicts the indexer already consumes, so the
C1/C2/C3 retrieval logic is untouched.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_DIALOGUE_DB_PATH: Final[Path] = (
    PROJECT_ROOT / "services" / "dialogue-service" / "data" / "dialogue_state.sqlite3"
)
DIALOGUE_STATE_MANAGER_PATH: Final[Path] = (
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "state_manager.py"
)
PROFILE_DB_PATH_ENV: Final[str] = "MATCHING_PROFILE_DB_PATH"
DIALOGUE_DB_PATH_ENV: Final[str] = "DIALOGUE_SQLITE_PATH"


def resolve_profile_db_path() -> Path:
    """Resolve the SQLite database that holds the enterprise candidate profiles.

    Preference order: an explicit Matching override, then the dialogue service's
    own configured path, then the default dialogue database location.
    """
    override = os.getenv(PROFILE_DB_PATH_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    dialogue_override = os.getenv(DIALOGUE_DB_PATH_ENV, "").strip()
    if dialogue_override:
        return Path(dialogue_override).expanduser()
    return DEFAULT_DIALOGUE_DB_PATH


class DatabaseProfileSource:
    """Read normalized Matching profiles from the SQLite enterprise store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        """Bind the source to a database path (resolved from config when omitted)."""
        self.db_path = Path(db_path) if db_path is not None else resolve_profile_db_path()

    def is_available(self) -> bool:
        """Return True only when the database file actually exists on disk."""
        return self.db_path.exists()

    def load_profiles(self) -> list[dict[str, Any]]:
        """Return the candidate profiles projected into the Matching runtime shape.

        Returns an empty list (never raising) when the database does not exist, so
        the indexer can safely fall back to the JSON fixture in `auto` mode.
        """
        if not self.db_path.exists():
            logger.info(
                "Matching DB profile source unavailable; no database at %s", self.db_path
            )
            return []

        state_manager_class = _load_state_manager_class()
        manager = state_manager_class(db_path=self.db_path)
        try:
            profiles = manager.list_matching_profiles()
        finally:
            try:
                manager.close()
            except Exception:  # pragma: no cover - defensive cleanup
                logger.debug("Could not close the DB profile source connection", exc_info=True)

        logger.info("Loaded %s candidate profiles from %s", len(profiles), self.db_path)
        return profiles


def _load_state_manager_class() -> Any:
    """Load the dialogue SQLiteStateManager class from its hyphenated package path.

    The dialogue service lives in a hyphenated directory, so it cannot be imported
    with a normal dotted path. We mirror the file-based loading pattern already used
    elsewhere in the repo. `state_manager.py` only depends on the standard library,
    so loading it standalone stays cheap.
    """
    spec = importlib.util.spec_from_file_location(
        "matching_dialogue_state_manager", DIALOGUE_STATE_MANAGER_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Unable to load dialogue state manager from {DIALOGUE_STATE_MANAGER_PATH}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SQLiteStateManager
