"""Unit tests for dialogue session persistence managers."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODULE_PATH = (
    PROJECT_ROOT
    / "services"
    / "dialogue-service"
    / "pipeline"
    / "state_manager.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "dialogue_state_manager",
    MODULE_PATH,
)
if MODULE_SPEC is None or MODULE_SPEC.loader is None:
    raise ImportError(f"Unable to load Dialogue state manager module from {MODULE_PATH}")
dialogue_state_manager = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = dialogue_state_manager
MODULE_SPEC.loader.exec_module(dialogue_state_manager)

ConversationState = dialogue_state_manager.ConversationState
SQLiteStateManager = dialogue_state_manager.SQLiteStateManager


def _dialogue_slot(value: str | list[str] | None) -> dict[str, object]:
    """Build one lightweight dialogue-state slot for persistence tests."""
    return {
        "value": value,
        "score": 0.95 if value else None,
        "source": "test" if value else None,
        "question": "test",
    }


class TestSQLiteStateManager(unittest.TestCase):
    """Validate SQLite-backed session persistence and offer registry behavior."""

    def test_sqlite_manager_persists_sessions_across_instances(self) -> None:
        """A persisted session should remain readable after re-opening the database."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.OFFER_REVIEW.value,
                    "conversation_turns": 1,
                    "latest_reply": "Votre offre est prete pour la suite.",
                    "review_summary": "Votre entreprise : Smart Automation Technology",
                    "dialogue_state": {
                        "org_name": _dialogue_slot("Smart Automation Technology"),
                        "secteur_activite": _dialogue_slot("informatique et IT"),
                        "type_partenaire_recherche": _dialogue_slot("distributeur"),
                        "zone_cible": _dialogue_slot("Casablanca"),
                    },
                    "matching_result": {"offre_id": "offre-1", "nb_final": 3},
                },
            )
            manager.close()

            reopened_manager = SQLiteStateManager(db_path)
            snapshot = reopened_manager.read_session("session-1")
            offers = reopened_manager.list_offers()
            reopened_manager.close()

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["offre_id"], "offre-1")
        self.assertEqual(snapshot["state"], "offer_review")
        self.assertEqual(len(offers), 1)
        self.assertEqual(offers[0]["offre_id"], "offre-1")
        self.assertEqual(offers[0]["title"], "distributeur - Casablanca")
        self.assertTrue(offers[0]["has_matching"])

    def test_sqlite_manager_backfills_business_offers_from_existing_snapshots(self) -> None:
        """Older dialogue snapshots should hydrate the normalized offer table on reopen."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.OFFER_REVIEW.value,
                    "conversation_turns": 1,
                    "latest_reply": "Votre offre est prete pour la suite.",
                    "dialogue_state": {
                        "org_name": _dialogue_slot("Smart Automation Technology"),
                        "type_partenaire_recherche": _dialogue_slot("distributeur"),
                        "zone_cible": _dialogue_slot("Casablanca"),
                    },
                },
            )
            manager.close()

            connection = sqlite3.connect(db_path)
            connection.execute("DELETE FROM business_offers")
            connection.commit()
            connection.close()

            reopened_manager = SQLiteStateManager(db_path)
            offers = reopened_manager.list_offers()
            reopened_manager.close()

        self.assertEqual(len(offers), 1)
        self.assertEqual(offers[0]["offre_id"], "offre-1")
        self.assertEqual(offers[0]["title"], "distributeur - Casablanca")

    def test_reset_keeps_previous_offer_and_hides_new_blank_offer(self) -> None:
        """Reset should preserve the previous offer card until the new offer actually starts."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.OFFER_REVIEW.value,
                    "conversation_turns": 2,
                    "latest_reply": "Synthese prete.",
                    "dialogue_state": {
                        "type_partenaire_recherche": _dialogue_slot("distributeur"),
                        "zone_cible": _dialogue_slot("Casablanca"),
                    },
                },
            )

            before_reset = manager.list_offers()
            manager.reset_session("session-1", offre_id="offre-2")
            after_reset = manager.list_offers()
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.COLLECTING.value,
                    "conversation_turns": 1,
                    "latest_reply": "Quel est votre secteur ?",
                    "dialogue_state": {
                        "type_partenaire_recherche": _dialogue_slot("fournisseur"),
                        "zone_cible": _dialogue_slot("Rabat"),
                    },
                },
            )
            after_restart = manager.list_offers()
            manager.close()

        self.assertEqual(len(before_reset), 1)
        self.assertEqual(before_reset[0]["offre_id"], "offre-1")
        self.assertEqual(len(after_reset), 1)
        self.assertEqual(after_reset[0]["offre_id"], "offre-1")
        self.assertEqual(len(after_restart), 2)
        self.assertEqual(after_restart[0]["offre_id"], "offre-2")
        self.assertEqual(after_restart[1]["offre_id"], "offre-1")

    def test_sqlite_manager_syncs_business_tables_from_session_snapshots(self) -> None:
        """Started sessions should hydrate normalized enterprise, offer, and document tables."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.COMPLETE.value,
                    "conversation_turns": 4,
                    "latest_reply": "Votre offre est prete pour la suite.",
                    "review_summary": "Offre distributeur Casablanca",
                    "dialogue_state": {
                        "org_name": _dialogue_slot("Smart Automation Technology"),
                        "forme_juridique": _dialogue_slot("SARL"),
                        "zone_implantation": _dialogue_slot("Tanger"),
                        "secteur_activite": _dialogue_slot("informatique et IT"),
                        "certifications_entreprise": _dialogue_slot(["ISO 9001", "ISO 27001"]),
                        "type_partenaire_recherche": _dialogue_slot("distributeur"),
                        "zone_cible": _dialogue_slot("Casablanca"),
                        "exigences_sectorielles_partenaire": _dialogue_slot("distribution B2B"),
                        "certifications_requises_partenaire": _dialogue_slot(["ISO 9001"]),
                        "duree_partenariat": _dialogue_slot("24 mois"),
                        "budget_partenariat_mad": _dialogue_slot("800 000 MAD"),
                        "confidentialite_partagee": _dialogue_slot("oui"),
                    },
                    "matching_result": {"offre_id": "offre-1", "nb_final": 3},
                    "counterparty_profile": {
                        "counterparty_name": "EuroFrost Distribution",
                        "counterparty_zone": "Casablanca",
                        "counterparty_sector": "distribution",
                        "counterparty_registration": "RC-77881",
                        "counterparty_representative": "M. Karim El Idrissi",
                    },
                    "docgen_context": {
                        "doc_type": "NDA",
                        "mode": "EXTERNAL",
                        "context": {
                            "entreprise_a": "Smart Automation Technology",
                            "entreprise_b": "EuroFrost Distribution",
                        },
                    },
                    "docgen_result": {
                        "offre_id": "offre-1",
                        "doc_type": "NDA",
                        "document": "CONFIDENTIEL - Usage restreint",
                        "clauses_used": 6,
                        "metadata": {"llm_model": "meta/llama-3.1-8b-instruct"},
                    },
                },
            )
            manager.close()

            connection = sqlite3.connect(db_path)
            connection.row_factory = sqlite3.Row
            table_names = {
                str(row["name"])
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            requester_row = connection.execute(
                """
                SELECT *
                FROM business_enterprises
                WHERE enterprise_id = 'requester:session-1'
                """
            ).fetchone()
            counterparty_row = connection.execute(
                """
                SELECT *
                FROM business_enterprises
                WHERE enterprise_id = 'counterparty:offre-1'
                """
            ).fetchone()
            offer_row = connection.execute(
                """
                SELECT *
                FROM business_offers
                WHERE offre_id = 'offre-1'
                """
            ).fetchone()
            document_row = connection.execute(
                """
                SELECT *
                FROM business_documents
                WHERE offre_id = 'offre-1'
                """
            ).fetchone()
            connection.close()

        self.assertIn("business_enterprises", table_names)
        self.assertIn("business_offers", table_names)
        self.assertIn("business_documents", table_names)
        self.assertIn("business_submissions", table_names)
        self.assertIsNotNone(requester_row)
        self.assertIsNotNone(counterparty_row)
        self.assertIsNotNone(offer_row)
        self.assertIsNotNone(document_row)
        assert requester_row is not None
        assert counterparty_row is not None
        assert offer_row is not None
        assert document_row is not None
        self.assertEqual(requester_row["display_name"], "Smart Automation Technology")
        self.assertEqual(requester_row["role"], "requester")
        self.assertEqual(counterparty_row["display_name"], "EuroFrost Distribution")
        self.assertEqual(offer_row["requester_enterprise_id"], "requester:session-1")
        self.assertEqual(offer_row["counterparty_enterprise_id"], "counterparty:offre-1")
        self.assertEqual(offer_row["partner_type"], "distributeur")
        self.assertEqual(offer_row["target_zone"], "Casablanca")
        self.assertEqual(offer_row["has_matching"], 1)
        self.assertEqual(offer_row["has_documents"], 1)
        self.assertEqual(offer_row["matching_candidates_count"], 3)
        self.assertEqual(json.loads(str(offer_row["company_certifications_json"])), ["ISO 9001", "ISO 27001"])
        self.assertEqual(document_row["doc_type"], "NDA")
        self.assertEqual(document_row["mode"], "EXTERNAL")
        self.assertEqual(document_row["clauses_used"], 6)
        self.assertEqual(document_row["document_text"], "CONFIDENTIEL - Usage restreint")

    def test_blank_reset_does_not_create_a_new_business_offer_row(self) -> None:
        """Resetting into a fresh blank offer should not create a new normalized offer record yet."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.COLLECTING.value,
                    "conversation_turns": 1,
                    "dialogue_state": {
                        "org_name": _dialogue_slot("Smart Automation Technology"),
                        "type_partenaire_recherche": _dialogue_slot("distributeur"),
                    },
                },
            )
            manager.reset_session("session-1", offre_id="offre-2")
            manager.close()

            connection = sqlite3.connect(db_path)
            count_before_restart = connection.execute(
                "SELECT COUNT(*) FROM business_offers"
            ).fetchone()[0]
            offer_ids = [
                row[0]
                for row in connection.execute(
                    "SELECT offre_id FROM business_offers ORDER BY offre_id"
                ).fetchall()
            ]
            connection.close()

        self.assertEqual(count_before_restart, 1)
        self.assertEqual(offer_ids, ["offre-1"])

    def test_matching_history_keeps_offer_flag_after_later_offer_edits(self) -> None:
        """A later offer update without in-memory matching_result must not clear matching history."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "dialogue_state.sqlite3"
            manager = SQLiteStateManager(db_path)
            manager.create_session(session_id="session-1", offre_id="offre-1")
            manager.update_session(
                "session-1",
                {
                    "state": ConversationState.OFFER_REVIEW.value,
                    "conversation_turns": 1,
                    "latest_reply": "Synthese initiale.",
                    "dialogue_state": {
                        "org_name": _dialogue_slot("FlowPilot Systems"),
                        "secteur_activite": _dialogue_slot("solutions logicielles industrielles"),
                        "type_partenaire_recherche": _dialogue_slot("integrateur industriel"),
                        "zone_cible": _dialogue_slot("Rabat et Kenitra"),
                    },
                },
            )
            manager.record_matching_run(
                "offre-1",
                {"top_N": [], "nb_final": 0},
                session_id="session-1",
            )
            manager.update_session(
                "session-1",
                {
                    "conversation_turns": 2,
                    "latest_reply": "Priorites ajoutees.",
                    # No matching_result here: this mirrors a later refinement turn
                    # after matching history already exists.
                },
            )
            offer = manager.get_business_offer("offre-1")
            manager.close()

            connection = sqlite3.connect(db_path)
            offer_row = connection.execute(
                """
                SELECT has_matching, matching_candidates_count
                FROM business_offers
                WHERE offre_id = 'offre-1'
                """
            ).fetchone()
            connection.close()

        self.assertIsNotNone(offer)
        assert offer is not None
        self.assertTrue(offer["has_matching"])
        self.assertEqual(offer["matching_candidates_count"], 0)
        self.assertIsNotNone(offer_row)
        assert offer_row is not None
        self.assertEqual(offer_row[0], 1)
        self.assertEqual(offer_row[1], 0)


EXTENDED_ENTERPRISE_COLUMNS = (
    "profile_uuid",
    "country",
    "region",
    "activity_description",
    "email_contact",
    "phone",
    "year_founded",
    "size_category",
    "nace_codes_json",
    "partnership_types_json",
    "user_keywords_json",
    "derived_keywords_json",
)


def _seed_started_requester(
    manager: object,
    *,
    session_id: str = "ent-session",
    offre_id: str = "ent-offre",
    enterprise_id: str = "account:ent-owner",
) -> None:
    """Persist a started offer so the requester enterprise is synced to SQLite."""
    manager.create_session(
        session_id=session_id,
        offre_id=offre_id,
        owner_user_id="ent-owner",
        owner_enterprise_id=enterprise_id,
        owner_company_name="Smart Automation Technology",
        owner_email="owner@sat.example",
    )
    manager.update_session(
        session_id,
        {
            "state": ConversationState.OFFER_REVIEW.value,
            "conversation_turns": 2,
            "dialogue_state": {
                "org_name": _dialogue_slot("Smart Automation Technology"),
                "secteur_activite": _dialogue_slot("informatique et IT"),
                "description_activite": _dialogue_slot("Editeur de solutions ERP industrielles."),
                "zone_implantation": _dialogue_slot("Tanger"),
                "taille_effectif": _dialogue_slot("120"),
                "certifications_entreprise": _dialogue_slot(["ISO 9001", "ISO 27001"]),
                "type_partenaire_recherche": _dialogue_slot("distributeur"),
                "zone_cible": _dialogue_slot("Casablanca"),
            },
        },
    )


class TestEnterpriseProfileExtension(unittest.TestCase):
    """Validate the additive enterprise-profile schema, relations, and sync."""

    def _column_names(self, manager: object, table: str) -> set[str]:
        return {
            str(row["name"])
            for row in manager._connection.execute(  # noqa: SLF001 - test introspection
                f"PRAGMA table_info({table})"
            ).fetchall()
        }

    def test_new_columns_exist_after_initialization(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            columns = self._column_names(manager, "business_enterprises")
            for column in EXTENDED_ENTERPRISE_COLUMNS:
                self.assertIn(column, columns)
            manager.close()

    def test_relationship_table_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            tables = {
                str(row[0])
                for row in manager._connection.execute(  # noqa: SLF001
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            self.assertIn("business_enterprise_relationships", tables)
            manager.close()

    def test_additive_migration_upgrades_old_schema(self) -> None:
        """An existing legacy table must be upgraded without data loss."""
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "legacy.sqlite3"
            legacy = sqlite3.connect(str(db_path))
            legacy.execute(
                """
                CREATE TABLE business_enterprises (
                    enterprise_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    source_session_id TEXT,
                    source_offre_id TEXT,
                    display_name TEXT,
                    legal_form TEXT,
                    sector TEXT,
                    location TEXT,
                    registration_number TEXT,
                    representative_name TEXT,
                    representative_role TEXT,
                    website TEXT,
                    employee_count INTEGER,
                    annual_revenue_text TEXT,
                    annual_revenue_amount REAL,
                    certifications_json TEXT NOT NULL,
                    notes TEXT,
                    source_payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            legacy.execute(
                """
                INSERT INTO business_enterprises (
                    enterprise_id, role, certifications_json, source_payload_json,
                    created_at, updated_at
                ) VALUES ('legacy-1', 'account_owner', '[]', '{}', 't0', 't0')
                """
            )
            legacy.commit()
            legacy.close()

            manager = SQLiteStateManager(db_path)
            columns = self._column_names(manager, "business_enterprises")
            for column in EXTENDED_ENTERPRISE_COLUMNS:
                self.assertIn(column, columns)

            enterprise = manager.get_business_enterprise("legacy-1")
            self.assertIsNotNone(enterprise)
            # profile_uuid backfilled, defaults applied, original row preserved.
            self.assertTrue(enterprise["profile_uuid"])
            self.assertEqual(enterprise["user_keywords"], [])
            self.assertEqual(enterprise["nace_codes"], [])
            manager.close()

    def test_requester_enterprise_syncs_with_extended_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            _seed_started_requester(manager)

            enterprise = manager.get_business_enterprise("account:ent-owner")
            self.assertIsNotNone(enterprise)
            # Opportunistic, trusted population from company-side data.
            self.assertEqual(enterprise["display_name"], "Smart Automation Technology")
            self.assertEqual(enterprise["sector"], "informatique et IT")
            self.assertEqual(
                enterprise["activity_description"], "Editeur de solutions ERP industrielles."
            )
            self.assertEqual(enterprise["email_contact"], "owner@sat.example")
            self.assertEqual(enterprise["size_category"], "PME")  # 120 employees
            self.assertTrue(enterprise["profile_uuid"])
            # Derived keywords are system-enriched from sector + certifications.
            self.assertIn("informatique et it", enterprise["derived_keywords"])
            self.assertIn("iso 9001", enterprise["derived_keywords"])
            # User keywords stay separate and empty (no user keyword input exists).
            self.assertEqual(enterprise["user_keywords"], [])
            # Partnership *requirements* must NOT leak into company master data.
            self.assertEqual(enterprise["partnership_types"], [])
            manager.close()

    def test_profile_uuid_is_stable_across_resyncs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            _seed_started_requester(manager)
            first = manager.get_business_enterprise("account:ent-owner")["profile_uuid"]
            # A second dialogue turn re-syncs the same enterprise.
            manager.update_session(
                "ent-session",
                {"conversation_turns": 3, "latest_reply": "mise a jour"},
            )
            second = manager.get_business_enterprise("account:ent-owner")["profile_uuid"]
            self.assertEqual(first, second)
            manager.close()

    def test_user_keywords_not_clobbered_by_resync(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            _seed_started_requester(manager)
            # Simulate user-entered keywords landing in the master profile.
            manager._connection.execute(  # noqa: SLF001
                "UPDATE business_enterprises SET user_keywords_json = ? WHERE enterprise_id = ?",
                (json.dumps(["erp", "industrie"]), "account:ent-owner"),
            )
            manager._connection.commit()  # noqa: SLF001
            # A later sync (system path) must not wipe the user keywords.
            manager.update_session("ent-session", {"conversation_turns": 4})
            enterprise = manager.get_business_enterprise("account:ent-owner")
            self.assertEqual(enterprise["user_keywords"], ["erp", "industrie"])
            manager.close()

    def test_relationship_dedup_and_listing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            _seed_started_requester(
                manager, session_id="s-a", offre_id="o-a", enterprise_id="account:A"
            )
            _seed_started_requester(
                manager, session_id="s-b", offre_id="o-b", enterprise_id="account:B"
            )

            first = manager.record_enterprise_relationship(
                "account:A", "account:B", "partnered_with", status="active"
            )
            # Re-recording the same edge updates it, does not duplicate it.
            second = manager.record_enterprise_relationship(
                "account:A", "account:B", "partnered_with", status="closed"
            )
            self.assertEqual(first["relationship_id"], second["relationship_id"])
            self.assertEqual(second["status"], "closed")

            edges = manager.list_enterprise_relationships("account:A")
            self.assertEqual(len(edges), 1)
            self.assertEqual(edges[0]["relationship_type"], "partnered_with")
            manager.close()

    def test_relationship_requires_valid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            with self.assertRaises(ValueError):
                manager.record_enterprise_relationship("", "account:B", "partnered_with")
            with self.assertRaises(ValueError):
                manager.record_enterprise_relationship("account:A", "account:B", "")
            manager.close()

    def test_relationship_graph_columns_and_migration(self) -> None:
        """edge_source / edge_confidence exist on fresh DBs and migrate legacy ones."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Fresh DB already carries the graph-edge columns.
            fresh = SQLiteStateManager(Path(temp_dir) / "fresh.sqlite3")
            columns = self._column_names(fresh, "business_enterprise_relationships")
            self.assertIn("edge_source", columns)
            self.assertIn("edge_confidence", columns)
            fresh.close()

            # Legacy relationship table (no graph columns) must be upgraded in place.
            db_path = Path(temp_dir) / "legacy_rel.sqlite3"
            legacy = sqlite3.connect(str(db_path))
            legacy.execute(
                """
                CREATE TABLE business_enterprise_relationships (
                    relationship_id TEXT PRIMARY KEY,
                    source_enterprise_id TEXT NOT NULL,
                    target_enterprise_id TEXT NOT NULL,
                    relationship_type TEXT NOT NULL,
                    status TEXT,
                    metadata_json TEXT NOT NULL,
                    source_payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            legacy.commit()
            legacy.close()

            manager = SQLiteStateManager(db_path)
            migrated = self._column_names(manager, "business_enterprise_relationships")
            self.assertIn("edge_source", migrated)
            self.assertIn("edge_confidence", migrated)
            # And edges can be recorded with the new graph fields after migration.
            _seed_started_requester(manager, session_id="s-x", offre_id="o-x", enterprise_id="account:X")
            _seed_started_requester(manager, session_id="s-y", offre_id="o-y", enterprise_id="account:Y")
            edge = manager.record_enterprise_relationship(
                "account:X", "account:Y", "partnered_with",
                edge_source="profile_partnered_with", edge_confidence=0.9,
            )
            self.assertEqual(edge["edge_source"], "profile_partnered_with")
            self.assertEqual(edge["edge_confidence"], 0.9)
            manager.close()

    def test_offer_fk_links_still_resolve_after_extension(self) -> None:
        """The requester FK on business_offers must keep resolving post-extension."""
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            _seed_started_requester(manager)
            row = manager._connection.execute(  # noqa: SLF001
                "SELECT requester_enterprise_id FROM business_offers WHERE offre_id = ?",
                ("ent-offre",),
            ).fetchone()
            self.assertEqual(row["requester_enterprise_id"], "account:ent-owner")
            # And the linked enterprise is fully readable with the new serializer.
            self.assertIsNotNone(manager.get_business_enterprise("account:ent-owner"))
            manager.close()


SAMPLE_CANDIDATE_PROFILES = [
    {
        "profil_id": "cand-001",
        "org": "Atlas Logistique Exemple",
        "statut": "actif",
        "pays": "Maroc",
        "secteur": "logistique industrielle",
        "nace_codes": ["52.10", "52.24"],
        "certifications": ["ISO 9001", "ISO 45001"],
        "zones": ["Tanger", "Maghreb"],
        "taille": {"effectif": 186, "ca_mad": 124000000, "categorie": "ETI"},
        "types_partenariat": ["sous-traitant", "joint-venture"],
        "description": "passage: Operateur logistique synthetique.",
        "keywords": ["entreposage", "cross-docking", "supply chain"],
    },
    {
        "profil_id": "cand-002",
        "org": "Agro Distribution Exemple",
        "statut": "actif",
        "pays": "Côte d'Ivoire",
        "secteur": "agroalimentaire",
        "nace_codes": ["46.39"],
        "certifications": ["ISO 22000"],
        "zones": ["Casablanca"],
        "taille": {"effectif": 90, "ca_mad": 40000000, "categorie": "PME"},
        "types_partenariat": ["distributeur"],
        "description": "passage: Distributeur agroalimentaire regional.",
        "keywords": ["distribution", "agroalimentaire"],
    },
]


class TestMatchingProfileImport(unittest.TestCase):
    """Validate import of candidate profiles and the DB -> matching projection."""

    def test_import_maps_core_matching_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            imported = manager.import_candidate_profiles(SAMPLE_CANDIDATE_PROFILES)
            self.assertEqual(imported, 2)

            enterprise = manager.get_business_enterprise("cand-001")
            self.assertIsNotNone(enterprise)
            self.assertEqual(enterprise["display_name"], "Atlas Logistique Exemple")
            self.assertEqual(enterprise["sector"], "logistique industrielle")
            self.assertEqual(enterprise["nace_codes"], ["52.10", "52.24"])
            self.assertEqual(enterprise["zones"], ["Tanger", "Maghreb"])
            self.assertEqual(enterprise["partnership_types"], ["sous-traitant", "joint-venture"])
            self.assertEqual(enterprise["country"], "Maroc")
            self.assertEqual(enterprise["size_category"], "ETI")
            self.assertEqual(enterprise["employee_count"], 186)
            self.assertEqual(enterprise["user_keywords"], ["entreposage", "cross-docking", "supply chain"])
            self.assertEqual(enterprise["derived_keywords"], [])
            manager.close()

    def test_projection_matches_matching_runtime_shape(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            manager.import_candidate_profiles(SAMPLE_CANDIDATE_PROFILES)
            projected = {p["profil_id"]: p for p in manager.list_matching_profiles()}
            self.assertEqual(set(projected), {"cand-001", "cand-002"})

            sample = projected["cand-002"]
            self.assertEqual(
                set(sample.keys()),
                {
                    "profil_id", "org", "statut", "secteur", "country", "nace_codes",
                    "certifications", "zones", "taille", "types_partenariat",
                    "description", "keywords",
                },
            )
            self.assertEqual(sample["statut"], "actif")
            self.assertEqual(sample["secteur"], "agroalimentaire")
            self.assertEqual(sample["country"], SAMPLE_CANDIDATE_PROFILES[1]["pays"])
            self.assertEqual(sample["taille"]["categorie"], "PME")
            self.assertEqual(sample["keywords"], ["distribution", "agroalimentaire"])
            manager.close()

    def test_eligible_account_owner_joins_candidate_pool(self) -> None:
        """An eligible registered owner (real company) becomes a matching candidate.

        The seeded owner carries a sector, an activity description, a location, and
        derived keywords, so it passes the account-owner eligibility rule and joins
        the pool alongside the curated candidates - without changing their shape.
        """
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = SQLiteStateManager(Path(temp_dir) / "db.sqlite3")
            manager.import_candidate_profiles(SAMPLE_CANDIDATE_PROFILES)
            _seed_started_requester(manager)  # a complete owner enterprise

            candidate_ids = {p["profil_id"] for p in manager.list_matching_profiles()}
            self.assertEqual(candidate_ids, {"cand-001", "cand-002", "account:ent-owner"})
            # The owner enterprise is persisted, linkable, and now matchable.
            self.assertIsNotNone(manager.get_business_enterprise("account:ent-owner"))
            manager.close()


if __name__ == "__main__":
    unittest.main()
