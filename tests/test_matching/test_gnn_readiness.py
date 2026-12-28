"""Readiness tests for importing the enriched 90-profile C4 dataset."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GNN_DIR = PROJECT_ROOT / "data" / "matching" / "gnn"
ENRICHED_PROFILES_PATH = GNN_DIR / "profiles_fixtures_enriched.json"
PARTNERSHIPS_PATH = GNN_DIR / "partnerships.json"

RUNTIME_PROFILE_KEYS = {
    "profil_id",
    "org",
    "statut",
    "secteur",
    "country",
    "nace_codes",
    "certifications",
    "zones",
    "taille",
    "types_partenariat",
    "description",
    "keywords",
}


def _load(module_name: str, relative_path: str) -> Any:
    module_path = PROJECT_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load(
    "gnn_state_manager", "services/dialogue-service/pipeline/state_manager.py"
)
indexer_module = _load("gnn_indexer", "services/matching-service/pipeline/indexer.py")
db_profile_source_module = _load(
    "gnn_db_profile_source", "services/matching-service/pipeline/db_profile_source.py"
)
import_script_module = _load(
    "gnn_import_script", "services/dialogue-service/scripts/import_matching_profiles_to_db.py"
)
migration_script_module = _load(
    "gnn_migration_script",
    "services/dialogue-service/scripts/migrate_remove_partnered_with_edges.py",
)

SQLiteStateManager = state_manager_module.SQLiteStateManager
MatchingIndexer = indexer_module.MatchingIndexer
DatabaseProfileSource = db_profile_source_module.DatabaseProfileSource


def _load_enriched() -> list[dict[str, Any]]:
    return json.loads(ENRICHED_PROFILES_PATH.read_text(encoding="utf-8"))


class EnrichedDatasetReadiness(unittest.TestCase):
    """Import the enriched 90-profile dataset and verify node/edge readiness."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "gnn.sqlite3"
        self.manager = SQLiteStateManager(db_path=self.db_path)
        self.profiles = _load_enriched()
        self.manager.import_candidate_profiles(self.profiles)

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def test_all_90_profiles_import(self) -> None:
        self.assertEqual(len(self.profiles), 90)
        self.assertEqual(self.manager.count_matching_profiles(), 90)

    def test_pays_maps_to_country(self) -> None:
        moroccan = next(profile for profile in self.profiles if profile.get("pays") == "Maroc")
        foreign = next(
            profile for profile in self.profiles if profile.get("pays") not in (None, "", "Maroc")
        )
        self.assertEqual(
            self.manager.get_business_enterprise(moroccan["profil_id"])["country"], "Maroc"
        )
        self.assertEqual(
            self.manager.get_business_enterprise(foreign["profil_id"])["country"],
            foreign["pays"],
        )

    def test_import_script_only_persists_typed_relationships(self) -> None:
        self.manager.close()
        summary = import_script_module.main(
            profiles_path=ENRICHED_PROFILES_PATH,
            db_path=self.db_path,
            partnerships_path=PARTNERSHIPS_PATH,
        )
        self.manager = SQLiteStateManager(db_path=self.db_path)
        relationships = self.manager.list_enterprise_relationships()
        relation_types = {row["relationship_type"] for row in relationships}

        self.assertEqual(summary["nodes_imported"], 90)
        self.assertEqual(summary["typed_edges_imported"], 140)
        self.assertNotIn("partnered_with_imported", summary)
        self.assertNotIn("partnered_with", relation_types)
        self.assertEqual(len(relationships), 140)

    def test_typed_partnerships_import_with_metadata(self) -> None:
        edges = json.loads(PARTNERSHIPS_PATH.read_text(encoding="utf-8"))
        result = self.manager.import_enterprise_relationships(
            edges,
            edge_source="partnerships_dataset",
            default_status="active",
            default_confidence=1.0,
        )
        self.assertGreater(result["imported"], 0)
        sample = edges[0]
        stored = self.manager.list_enterprise_relationships(sample["source_profil_id"])
        typed = [row for row in stored if row["edge_source"] == "partnerships_dataset"]
        self.assertTrue(typed)
        self.assertIn("justification", typed[0]["metadata"])

    def test_partnered_with_migration_is_dry_run_then_idempotent(self) -> None:
        seeded = self.manager.import_partnered_with_relationships(self.profiles)
        self.assertGreater(seeded["imported"], 0)
        before = len(self.manager.list_enterprise_relationships(relationship_type="partnered_with"))

        dry_run = migration_script_module.migrate_partnered_with_edges(
            db_path=self.db_path,
            backup_dir=Path(self._tmp.name) / "backups",
            apply_changes=False,
        )
        during = len(self.manager.list_enterprise_relationships(relationship_type="partnered_with"))
        self.assertTrue(dry_run["dry_run"])
        self.assertEqual(dry_run["matched_rows"], before)
        self.assertEqual(during, before)

        applied = migration_script_module.migrate_partnered_with_edges(
            db_path=self.db_path,
            backup_dir=Path(self._tmp.name) / "backups",
            apply_changes=True,
        )
        after = len(self.manager.list_enterprise_relationships(relationship_type="partnered_with"))
        self.assertFalse(applied["dry_run"])
        self.assertEqual(applied["deleted_rows"], before)
        self.assertEqual(after, 0)
        self.assertTrue(Path(applied["backup_sqlite"]).exists())
        self.assertTrue(Path(applied["backup_json"]).exists())

        again = migration_script_module.migrate_partnered_with_edges(
            db_path=self.db_path,
            backup_dir=Path(self._tmp.name) / "backups",
            apply_changes=True,
        )
        self.assertEqual(again["matched_rows"], 0)
        self.assertEqual(again["deleted_rows"], 0)

    def test_fk_safe_skip_unknown_endpoint(self) -> None:
        result = self.manager.import_enterprise_relationships(
            [
                {
                    "source_profil_id": self.profiles[0]["profil_id"],
                    "target_profil_id": "does-not-exist",
                    "relationship_type": "distribution",
                }
            ],
            edge_source="test",
        )
        self.assertEqual(result["imported"], 0)
        self.assertEqual(result["skipped"], 1)

    def test_projection_parity_vs_enriched_matching_subset(self) -> None:
        projected = {profile["profil_id"]: profile for profile in self.manager.list_matching_profiles()}
        original = {profile["profil_id"]: profile for profile in self.profiles}
        self.assertEqual(set(projected), set(original))
        for profil_id, fixture in original.items():
            candidate = projected[profil_id]
            self.assertEqual(set(candidate.keys()), RUNTIME_PROFILE_KEYS)
            for key in (
                "org",
                "statut",
                "secteur",
                "nace_codes",
                "certifications",
                "zones",
                "types_partenariat",
                "description",
                "keywords",
            ):
                self.assertEqual(candidate[key], fixture[key], f"{key} for {profil_id}")
            self.assertEqual(candidate["country"], fixture.get("pays"))
            self.assertEqual(candidate["taille"]["categorie"], fixture["taille"]["categorie"])

    def test_indexer_reads_90_from_db_with_runtime_shape(self) -> None:
        source = DatabaseProfileSource(db_path=self.db_path)
        indexer = MatchingIndexer(db_profile_source=source, profile_source="db")
        profiles = indexer.load_profiles()
        self.assertEqual(len(profiles), 90)
        for profile in profiles:
            self.assertEqual(RUNTIME_PROFILE_KEYS - set(profile.keys()), set())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
