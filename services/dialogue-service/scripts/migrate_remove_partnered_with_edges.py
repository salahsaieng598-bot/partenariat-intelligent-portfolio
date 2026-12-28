"""Explicit local migration for removing legacy `partnered_with` DB rows.

This migration is intentionally manual:

- dry-run by default
- creates a SQLite backup before any deletion
- persists the deleted rows to a JSON backup file
- idempotent: running it repeatedly after cleanup deletes 0 rows

Examples:

    python services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py
    python services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py --apply
    python services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py --db path/to/dialogue_state.sqlite3 --apply
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = (
    PROJECT_ROOT / "services" / "dialogue-service" / "data" / "dialogue_state.sqlite3"
)
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "data" / "backups"
LEGACY_RELATION_TYPE = "partnered_with"


def migrate_partnered_with_edges(
    *,
    db_path: str | Path = DEFAULT_DB,
    backup_dir: str | Path = DEFAULT_BACKUP_DIR,
    apply_changes: bool = False,
) -> dict[str, Any]:
    """Dry-run or apply the explicit deletion of legacy `partnered_with` rows."""
    database = Path(db_path).expanduser().resolve()
    backups = Path(backup_dir).expanduser().resolve()
    backups.mkdir(parents=True, exist_ok=True)
    if not database.exists():
        raise FileNotFoundError(f"SQLite database not found: {database}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    # sqlite3.Connection's context manager commits or rolls back, but does not
    # close the handle. Close it explicitly so Windows releases the database.
    with closing(sqlite3.connect(str(database))) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT *
            FROM business_enterprise_relationships
            WHERE relationship_type = ?
            ORDER BY source_enterprise_id, target_enterprise_id
            """,
            (LEGACY_RELATION_TYPE,),
        ).fetchall()

        row_payloads = [dict(row) for row in rows]
        summary: dict[str, Any] = {
            "db_path": str(database),
            "relationship_type": LEGACY_RELATION_TYPE,
            "dry_run": not apply_changes,
            "matched_rows": len(row_payloads),
            "deleted_rows": 0,
            "backup_sqlite": None,
            "backup_json": None,
        }
        if not apply_changes or not row_payloads:
            return summary

        backup_sqlite = backups / f"{database.stem}_before_remove_partnered_with_{timestamp}.sqlite3"
        backup_json = backups / f"partnered_with_rows_{timestamp}.json"
        _sqlite_backup(database, backup_sqlite)
        backup_json.write_text(
            json.dumps(row_payloads, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        deleted = connection.execute(
            """
            DELETE FROM business_enterprise_relationships
            WHERE relationship_type = ?
            """,
            (LEGACY_RELATION_TYPE,),
        ).rowcount
        connection.commit()
        summary["deleted_rows"] = int(deleted or 0)
        summary["backup_sqlite"] = str(backup_sqlite)
        summary["backup_json"] = str(backup_json)
        return summary


def _sqlite_backup(source_db: Path, target_db: Path) -> None:
    """Create a consistent SQLite backup file."""
    with closing(sqlite3.connect(str(source_db))) as source, closing(
        sqlite3.connect(str(target_db))
    ) as target:
        source.backup(target)

    wal_path = source_db.with_suffix(source_db.suffix + "-wal")
    shm_path = source_db.with_suffix(source_db.suffix + "-shm")
    if wal_path.exists():
        shutil.copy2(wal_path, target_db.with_suffix(target_db.suffix + "-wal"))
    if shm_path.exists():
        shutil.copy2(shm_path, target_db.with_suffix(target_db.suffix + "-shm"))


def main() -> None:
    """CLI entrypoint for the explicit legacy-edge migration."""
    parser = argparse.ArgumentParser(
        description="Remove legacy partnered_with rows from business_enterprise_relationships"
    )
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB))
    parser.add_argument("--backup-dir", type=str, default=str(DEFAULT_BACKUP_DIR))
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the deletion. Without this flag the command is a dry-run.",
    )
    arguments = parser.parse_args()

    result = migrate_partnered_with_edges(
        db_path=arguments.db,
        backup_dir=arguments.backup_dir,
        apply_changes=arguments.apply,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
