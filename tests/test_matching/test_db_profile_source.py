"""Tests for the DB-backed Matching profile source and the indexer source switch.

These verify the migration from the JSON fixture toward the SQLite enterprise
store: import -> DB, DB -> normalized projection, and the indexer reading from
the DB while keeping the exact runtime profile shape (so C1/C2/C3 are untouched).
"""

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

FIXTURES_PATH = PROJECT_ROOT / "data" / "matching" / "profiles_fixtures.json"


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
    "mp_state_manager", "services/dialogue-service/pipeline/state_manager.py"
)
db_profile_source_module = _load(
    "mp_db_profile_source", "services/matching-service/pipeline/db_profile_source.py"
)
indexer_module = _load("mp_indexer", "services/matching-service/pipeline/indexer.py")

SQLiteStateManager = state_manager_module.SQLiteStateManager
DatabaseProfileSource = db_profile_source_module.DatabaseProfileSource
MatchingIndexer = indexer_module.MatchingIndexer
PROFILE_REQUIRED_KEYS = indexer_module.PROFILE_REQUIRED_KEYS


def _load_fixtures() -> list[dict[str, Any]]:
    return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))


class DatabaseProfileProjection(unittest.TestCase):
    """Import fixtures into SQLite and project them back to the runtime shape."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "profiles.sqlite3"
        self.manager = SQLiteStateManager(db_path=self.db_path)
        self.fixtures = _load_fixtures()
        self.imported = self.manager.import_candidate_profiles(self.fixtures)

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def test_import_persists_all_profiles(self) -> None:
        self.assertEqual(self.imported, len(self.fixtures))
        self.assertEqual(self.manager.count_matching_profiles(), len(self.fixtures))

    def test_core_field_mapping(self) -> None:
        """A representative profile must round-trip every core matching field."""
        original = self.fixtures[0]
        enterprise = self.manager.get_business_enterprise(original["profil_id"])
        self.assertIsNotNone(enterprise)
        self.assertEqual(enterprise["display_name"], original["org"])
        self.assertEqual(enterprise["sector"], original["secteur"])
        self.assertEqual(enterprise["nace_codes"], original["nace_codes"])
        self.assertEqual(enterprise["certifications"], original["certifications"])
        self.assertEqual(enterprise["zones"], original["zones"])
        self.assertEqual(enterprise["partnership_types"], original["types_partenariat"])
        self.assertEqual(enterprise["activity_description"], original["description"])
        self.assertEqual(enterprise["size_category"], original["taille"]["categorie"])
        self.assertEqual(enterprise["employee_count"], original["taille"]["effectif"])
        # Imported dataset keywords go to the user side; derived stays empty.
        self.assertEqual(enterprise["user_keywords"], original["keywords"])
        self.assertEqual(enterprise["derived_keywords"], [])

    def test_projection_parity_with_fixtures(self) -> None:
        """The DB projection must equal the fixtures field-by-field."""
        projected = {p["profil_id"]: p for p in self.manager.list_matching_profiles()}
        original = {p["profil_id"]: p for p in self.fixtures}
        self.assertEqual(set(projected), set(original))

        for profil_id, fixture in original.items():
            candidate = projected[profil_id]
            for key in ("org", "statut", "secteur", "nace_codes", "certifications",
                        "zones", "types_partenariat", "description", "keywords"):
                self.assertEqual(candidate[key], fixture[key], f"{key} mismatch for {profil_id}")
            self.assertEqual(candidate["taille"]["categorie"], fixture["taille"]["categorie"])
            self.assertEqual(
                float(candidate["taille"]["effectif"]), float(fixture["taille"]["effectif"])
            )
            self.assertEqual(
                float(candidate["taille"]["ca_mad"]), float(fixture["taille"]["ca_mad"])
            )

    def test_projection_only_returns_candidate_profiles(self) -> None:
        """Requester/counterparty enterprises must not pollute the candidate pool."""
        # Seed a non-candidate enterprise via the requester path.
        self.manager.create_session(
            session_id="req-1",
            offre_id="off-1",
            owner_user_id="u1",
            owner_enterprise_id="account:u1",
            owner_company_name="Requester Co",
            owner_email="r@e.com",
        )
        self.manager.update_session(
            "req-1",
            {
                "conversation_turns": 1,
                "dialogue_state": {
                    "org_name": {"value": "Requester Co", "score": 0.9, "source": "t"},
                    "secteur_activite": {"value": "informatique et IT", "score": 0.9, "source": "t"},
                },
            },
        )
        projected_ids = {p["profil_id"] for p in self.manager.list_matching_profiles()}
        self.assertNotIn("account:u1", projected_ids)
        self.assertEqual(len(projected_ids), len(self.fixtures))

    def test_db_profile_source_reads_projection(self) -> None:
        source = DatabaseProfileSource(db_path=self.db_path)
        self.assertTrue(source.is_available())
        profiles = source.load_profiles()
        self.assertEqual(len(profiles), len(self.fixtures))
        for profile in profiles:
            self.assertEqual(PROFILE_REQUIRED_KEYS - set(profile.keys()), set())

    def test_missing_database_returns_empty(self) -> None:
        source = DatabaseProfileSource(db_path=Path(self._tmp.name) / "absent.sqlite3")
        self.assertFalse(source.is_available())
        self.assertEqual(source.load_profiles(), [])


class IndexerSourceSwitch(unittest.TestCase):
    """The indexer must read from DB or JSON per its source mode, same shape."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "profiles.sqlite3"
        manager = SQLiteStateManager(db_path=self.db_path)
        self.fixtures = _load_fixtures()
        manager.import_candidate_profiles(self.fixtures)
        manager.close()
        self.source = DatabaseProfileSource(db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_indexer_db_mode_loads_from_database(self) -> None:
        indexer = MatchingIndexer(db_profile_source=self.source, profile_source="db")
        profiles = indexer.load_profiles()
        self.assertEqual(len(profiles), len(self.fixtures))
        for profile in profiles:
            self.assertEqual(PROFILE_REQUIRED_KEYS - set(profile.keys()), set())

    def test_indexer_auto_mode_prefers_db_when_populated(self) -> None:
        indexer = MatchingIndexer(db_profile_source=self.source, profile_source="auto")
        self.assertEqual(len(indexer.load_profiles()), len(self.fixtures))

    def test_indexer_auto_mode_falls_back_to_json(self) -> None:
        empty_source = DatabaseProfileSource(db_path=Path(self._tmp.name) / "absent.sqlite3")
        indexer = MatchingIndexer(db_profile_source=empty_source, profile_source="auto")
        profiles = indexer.load_profiles()  # uses the real JSON fixture fallback
        self.assertEqual(len(profiles), len(self.fixtures))

    def test_indexer_json_mode_ignores_database(self) -> None:
        indexer = MatchingIndexer(db_profile_source=self.source, profile_source="json")
        profiles = indexer.load_profiles()
        self.assertEqual(len(profiles), len(self.fixtures))

    def test_explicit_path_always_reads_json(self) -> None:
        indexer = MatchingIndexer(db_profile_source=self.source, profile_source="db")
        profiles = indexer.load_profiles(profiles_path=FIXTURES_PATH)
        self.assertEqual(len(profiles), len(self.fixtures))


class AccountOwnerMatchingPool(unittest.TestCase):
    """Registered account owners join the candidate pool only when eligible."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "pool.sqlite3"
        self.manager = SQLiteStateManager(db_path=self.db_path)
        self.fixtures = _load_fixtures()
        self.manager.import_candidate_profiles(self.fixtures)
        self.baseline = len(self.fixtures)

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def _register_owner(
        self,
        enterprise_id: str,
        user_id: str,
        company_name: str,
        *,
        complete: bool,
    ) -> None:
        """Register an owner enterprise, optionally completing its matchable fields."""
        self.manager.upsert_owner_enterprise_profile(
            enterprise_id=enterprise_id,
            owner_user_id=user_id,
            company_name=company_name,
            legal_form="SARL",
            country="Maroc",
            city_region="Casablanca",
            primary_sector="informatique et IT",
            short_activity_description="Integration de solutions industrielles pour PME.",
        )
        if complete:
            self.manager.update_owner_enterprise_profile(
                enterprise_id,
                user_id,
                {
                    "zones": ["Casablanca", "Rabat"],
                    "partnership_types": ["distributeur"],
                    "certifications": ["ISO 9001"],
                },
            )

    def test_complete_account_owner_joins_pool(self) -> None:
        self._register_owner(
            "account:mii", "u-mii", "Maghreb Industrial Integrators", complete=True
        )
        pool = self.manager.list_matching_profiles()
        ids = {p["profil_id"] for p in pool}

        self.assertEqual(len(pool), self.baseline + 1)
        self.assertIn("account:mii", ids)
        owner = next(p for p in pool if p["profil_id"] == "account:mii")
        # The owner projection keeps the exact matching runtime shape (no drift).
        self.assertEqual(PROFILE_REQUIRED_KEYS - set(owner.keys()), set())
        self.assertEqual(owner["statut"], "actif")
        self.assertEqual(owner["zones"], ["Casablanca", "Rabat"])
        self.assertEqual(owner["types_partenariat"], ["distributeur"])
        self.assertEqual(owner["country"], "Maroc")

    def test_incomplete_account_owner_excluded(self) -> None:
        # Only a sector, no description / zones / partnership types: not matchable.
        self.manager.upsert_owner_enterprise_profile(
            enterprise_id="account:empty",
            owner_user_id="u-empty",
            company_name="Empty Shell Co",
            primary_sector="informatique et IT",
        )
        pool_ids = {p["profil_id"] for p in self.manager.list_matching_profiles()}

        self.assertNotIn("account:empty", pool_ids)
        self.assertEqual(len(pool_ids), self.baseline)

    def test_owner_zone_fallback_uses_real_location(self) -> None:
        # A complete owner with no explicit zones still becomes matchable via the
        # registered city/region fallback (real data, not invented).
        self.manager.upsert_owner_enterprise_profile(
            enterprise_id="account:zonefallback",
            owner_user_id="u-zf",
            company_name="Zone Fallback Co",
            country="Maroc",
            city_region="Fes",
            primary_sector="agroalimentaire",
            short_activity_description="Distribution agroalimentaire regionale.",
        )
        self.manager.update_owner_enterprise_profile(
            "account:zonefallback",
            "u-zf",
            {"partnership_types": ["distributeur"]},
        )
        owner = next(
            p
            for p in self.manager.list_matching_profiles()
            if p["profil_id"] == "account:zonefallback"
        )
        self.assertEqual(owner["zones"], ["Fes"])

    def test_owner_deduplicated_on_name_collision(self) -> None:
        existing_org = self.fixtures[0]["org"]
        self._register_owner("account:dup", "u-dup", existing_org, complete=True)
        pool = self.manager.list_matching_profiles()

        # The curated candidate wins the collision; the owner is not indexed twice.
        self.assertEqual(len(pool), self.baseline)
        self.assertNotIn("account:dup", {p["profil_id"] for p in pool})

    def test_db_source_loads_more_than_baseline_with_eligible_owner(self) -> None:
        self._register_owner(
            "account:mii", "u-mii", "Maghreb Industrial Integrators", complete=True
        )
        source = DatabaseProfileSource(db_path=self.db_path)
        profiles = source.load_profiles()

        self.assertGreater(len(profiles), self.baseline)
        self.assertEqual(len(profiles), self.manager.count_matching_profiles())
        for profile in profiles:
            self.assertEqual(PROFILE_REQUIRED_KEYS - set(profile.keys()), set())

    def test_count_matches_list_length(self) -> None:
        self._register_owner(
            "account:mii", "u-mii", "Maghreb Industrial Integrators", complete=True
        )
        self.assertEqual(
            self.manager.count_matching_profiles(),
            len(self.manager.list_matching_profiles()),
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
