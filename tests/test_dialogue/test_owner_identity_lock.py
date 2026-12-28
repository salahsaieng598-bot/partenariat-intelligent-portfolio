"""Tests for owner-identity locking (spec 3.1 / P0).

The authenticated account enterprise is the authoritative offer owner. Free-text
company names typed in the operational chat must never override that identity, and
every owner-side / public record must resolve to the real owner enterprise.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SM_PATH = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "state_manager.py"
_SPEC = importlib.util.spec_from_file_location("owner_lock_state_manager", _SM_PATH)
state_manager_module = importlib.util.module_from_spec(_SPEC)  # type: ignore[arg-type]
sys.modules[_SPEC.name] = state_manager_module  # type: ignore[union-attr]
_SPEC.loader.exec_module(state_manager_module)  # type: ignore[union-attr]
SQLiteStateManager = state_manager_module.SQLiteStateManager


def _slot(value: Any) -> dict[str, Any]:
    return {"value": value, "score": 0.95, "source": "chat", "question": None}


class OwnerIdentityLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.mgr = SQLiteStateManager(db_path=Path(self._tmp.name) / "owner.sqlite3")
        self.addCleanup(self.mgr.close)
        # The connected account enterprise (registered), the source of truth.
        self.mgr.upsert_owner_enterprise_profile(
            enterprise_id="account:atlas",
            owner_user_id="u1",
            company_name="Atlas Bridge Distribution",
            legal_form="SARL",
            country="Maroc",
            city_region="Casablanca",
            primary_sector="distribution",
        )

    def _build_conflicting_offer(self) -> None:
        self.mgr.create_session(
            session_id="s1",
            offre_id="o1",
            owner_user_id="u1",
            owner_enterprise_id="account:atlas",
            owner_company_name="Atlas Bridge Distribution",
            owner_email="owner@atlas.ma",
        )
        # The chat types a DIFFERENT company name than the connected account.
        self.mgr.update_session(
            "s1",
            {
                "state": "offer_review",
                "conversation_turns": 1,
                "dialogue_state": {
                    "org_name": _slot("NexaFlow Technologies"),
                    "type_partenaire_recherche": _slot("revendeur"),
                    "zone_cible": _slot("Fes"),
                    "secteur_activite": _slot("informatique"),
                },
            },
        )

    def test_offer_owner_stays_the_connected_account_enterprise(self) -> None:
        self._build_conflicting_offer()
        offer = self.mgr.get_business_offer("o1", owner_user_id="u1")
        self.assertIsNotNone(offer)
        # The offer is owned by the connected account enterprise, not the chat text.
        self.assertEqual(offer["requester_enterprise_id"], "account:atlas")

    def test_chat_name_does_not_overwrite_owner_enterprise_identity(self) -> None:
        self._build_conflicting_offer()
        profile = self.mgr.get_enterprise_profile("account:atlas", viewer_user_id="u1")
        self.assertIsNotNone(profile)
        # The registered identity is preserved (NOT replaced by the chat "NexaFlow").
        self.assertEqual(profile["display_name"], "Atlas Bridge Distribution")
        self.assertEqual(profile["country"], "Maroc")

    def test_no_shadow_enterprise_created_from_chat_text(self) -> None:
        self._build_conflicting_offer()
        # The chat name must not spawn a competing enterprise row usable as owner.
        directory = self.mgr.search_enterprises(query="NexaFlow")
        self.assertEqual(directory["total"], 0)

    def test_market_link_resolves_to_owner_enterprise(self) -> None:
        self._build_conflicting_offer()
        self.mgr.publish_offer("o1", owner_user_id="u1")
        market = self.mgr.list_marketplace_offers(exclude_owner_user_id="intruder")
        self.assertEqual(len(market), 1)
        # The public market card links to the REAL owner enterprise.
        self.assertEqual(market[0]["requester_enterprise_id"], "account:atlas")

    def test_public_reads_keep_canonical_owner_name_even_if_row_was_polluted(self) -> None:
        self._build_conflicting_offer()
        self.mgr.publish_offer("o1", owner_user_id="u1")
        self.mgr._connection.execute(  # pylint: disable=protected-access
            "UPDATE business_enterprises SET display_name = ? WHERE enterprise_id = ?",
            ("NexaFlow Technologies", "account:atlas"),
        )
        self.mgr._connection.commit()  # pylint: disable=protected-access

        market = self.mgr.list_marketplace_offers(exclude_owner_user_id="intruder")
        self.assertEqual(market[0]["requester_enterprise_name"], "Atlas Bridge Distribution")

        profile = self.mgr.get_enterprise_profile("account:atlas", viewer_user_id="intruder")
        self.assertIsNotNone(profile)
        self.assertEqual(profile["display_name"], "Atlas Bridge Distribution")

    def test_anonymous_session_still_builds_requester_from_chat(self) -> None:
        # Non-regression: legacy / anonymous sessions (no owner account) keep the
        # chat-derived requester record so the offer still links to something.
        self.mgr.create_session(session_id="s2", offre_id="o2")
        self.mgr.update_session(
            "s2",
            {
                "state": "offer_review",
                "conversation_turns": 1,
                "dialogue_state": {
                    "org_name": _slot("Anonyme SARL"),
                    "type_partenaire_recherche": _slot("distributeur"),
                    "zone_cible": _slot("Rabat"),
                },
            },
        )
        offer = self.mgr.get_business_offer("o2")
        self.assertIsNotNone(offer)
        self.assertTrue(offer["requester_enterprise_id"])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
