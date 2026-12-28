"""Tests for server-side chat persistence (advisory + operational threads).

Covers the SQLite store methods directly and the FastAPI history endpoints, with
the two channels kept fully separate and the operational thread owner-scoped.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PIPELINE_DIR = PROJECT_ROOT / "services" / "dialogue-service" / "pipeline"


def _load(module_name: str, source_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_name} from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


state_manager_module = _load("pl_chat_state_manager", PIPELINE_DIR / "state_manager.py")
auth_store_module = _load("pl_chat_auth_store", PIPELINE_DIR / "auth_store.py")
main_module = _load("pl_chat_main", PROJECT_ROOT / "services" / "dialogue-service" / "main.py")

SQLiteStateManager = state_manager_module.SQLiteStateManager
SQLiteAuthStore = auth_store_module.SQLiteAuthStore
create_app = main_module.create_app

FULL_SIGNUP = {
    "email": "owner@example.com",
    "password": "password123",
    "company_name": "Atlas Logistique SARL",
    "legal_form": "SARL",
    "country": "Maroc",
    "city_region": "Casablanca",
    "primary_sector": "logistique industrielle",
    "representative_name": "Utilisateur Demo",
    "short_activity_description": "Operateur logistique B2B au Maroc.",
}


class ChatPersistenceStateManager(unittest.TestCase):
    """Validate the chat_messages store methods over real SQLite."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.manager = SQLiteStateManager(db_path=Path(self._tmp.name) / "chat.sqlite3")

    def tearDown(self) -> None:
        self.manager.close()
        self._tmp.cleanup()

    def test_append_and_list_preserves_chronological_order(self) -> None:
        self.manager.append_chat_message("s1", "operational", "user", "Bonjour", offre_id="o1")
        self.manager.append_chat_message("s1", "operational", "assistant", "Quel secteur ?", offre_id="o1")
        messages = self.manager.list_chat_messages(session_id="s1", channel="operational")
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual([m["content"] for m in messages], ["Bonjour", "Quel secteur ?"])
        self.assertTrue(all(m["message_id"] for m in messages))
        self.assertEqual(messages[0]["offre_id"], "o1")

    def test_channels_stay_separate(self) -> None:
        self.manager.append_chat_message("s1", "advisory", "user", "Question NDA")
        self.manager.append_chat_message("s1", "operational", "user", "Structurer offre", offre_id="o1")
        advisory = self.manager.list_chat_messages(session_id="s1", channel="advisory")
        operational = self.manager.list_chat_messages(session_id="s1", channel="operational")
        self.assertEqual([m["content"] for m in advisory], ["Question NDA"])
        self.assertEqual([m["content"] for m in operational], ["Structurer offre"])

    def test_list_filters_by_offre_id(self) -> None:
        self.manager.append_chat_message("s1", "operational", "user", "A", offre_id="o1")
        self.manager.append_chat_message("s1", "operational", "user", "B", offre_id="o2")
        only_o2 = self.manager.list_chat_messages(
            session_id="s1", channel="operational", offre_id="o2"
        )
        self.assertEqual([m["content"] for m in only_o2], ["B"])

    def test_invalid_channel_and_role_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.append_chat_message("s1", "marketing", "user", "x")
        with self.assertRaises(ValueError):
            self.manager.append_chat_message("s1", "advisory", "system", "x")
        with self.assertRaises(ValueError):
            self.manager.append_chat_message("", "advisory", "user", "x")

    def test_list_requires_a_filter(self) -> None:
        with self.assertRaises(ValueError):
            self.manager.list_chat_messages()


class _FakeDialogueService:
    """Fake dialogue orchestration backed by a real SQLite state manager."""

    def __init__(self, state_manager: Any) -> None:
        self.state_manager = state_manager
        self.nli_validator = type("V", (), {"model_name": "fake"})()

    def process_turn(
        self,
        session_id: str,
        message: str | None = None,
        form_payload: dict[str, Any] | None = None,
        offre_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "offre_id": offre_id or "offre-chat",
            "reply": f"Reponse a: {message or 'formulaire'}",
            "state": "collecting",
            "champs_manquants": [],
        }


class _FakeAdvisoryService:
    """Fake advisory service returning a deterministic pedagogical reply."""

    def process_turn(self, session_id: str, message: str | None = None) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "reply": f"Conseil sur: {message}",
            "mode": "advising",
            "sources": [],
        }

    def warm_index(self, *, force_rebuild: bool = False) -> int:
        return 0


class ChatPersistenceApi(unittest.TestCase):
    """Validate the chat history endpoints end-to-end over real stores."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        db_path = Path(self._tmp.name) / "chat_api.sqlite3"
        self.manager = SQLiteStateManager(db_path=db_path)
        self.auth = SQLiteAuthStore(
            db_path=db_path, token_secret="test-secret", token_ttl_seconds=3600
        )
        self.client = TestClient(
            create_app(
                _FakeDialogueService(self.manager),
                _FakeAdvisoryService(),
                self.auth,
            )
        )

    def tearDown(self) -> None:
        self.manager.close()
        self.auth.close()
        self._tmp.cleanup()

    def _register(self, **overrides: Any) -> dict[str, Any]:
        body = {**FULL_SIGNUP, **overrides}
        response = self.client.post("/api/auth/register", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _auth(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_operational_turn_is_persisted_and_reloadable(self) -> None:
        token = self._register()["access_token"]
        post = self.client.post(
            "/api/dialogue/message",
            json={"session_id": "op-1", "message": "Nous cherchons un distributeur."},
            headers=self._auth(token),
        )
        self.assertEqual(post.status_code, 200, post.text)

        history = self.client.get(
            "/api/dialogue/sessions/op-1/messages", headers=self._auth(token)
        )
        self.assertEqual(history.status_code, 200, history.text)
        payload = history.json()
        self.assertEqual([m["role"] for m in payload], ["user", "assistant"])
        self.assertEqual(payload[0]["content"], "Nous cherchons un distributeur.")
        self.assertEqual(payload[0]["channel"], "operational")
        self.assertTrue(payload[1]["content"].startswith("Reponse a:"))

    def test_advisory_turn_is_persisted_and_public_to_reload(self) -> None:
        # Advisory is read-only and unauthenticated, matching the product model:
        # both the write and the read are intentionally public (pre-login channel).
        post = self.client.post(
            "/api/advisory/message",
            json={"session_id": "adv-1", "message": "Faut-il un NDA avant une LOI ?"},
        )
        self.assertEqual(post.status_code, 200, post.text)

        # No Authorization header is required to reload the thread.
        history = self.client.get("/api/advisory/sessions/adv-1/messages")
        self.assertEqual(history.status_code, 200, history.text)
        payload = history.json()
        self.assertEqual([m["role"] for m in payload], ["user", "assistant"])
        self.assertTrue(all(m["channel"] == "advisory" for m in payload))

    def test_advisory_history_is_public_session_scoped_not_account_level(self) -> None:
        # Explicit, assumed MVP contract: advisory is NOT owner/account-scoped. It
        # is keyed only by the (unguessable) client session id, so any caller that
        # holds the session id can read it -- including a *different* authenticated
        # company. This is the deliberate inverse of the operational thread, which
        # is owner-scoped (see test_operational_history_requires_auth_and_blocks_*).
        self.client.post(
            "/api/advisory/message",
            json={"session_id": "adv-public", "message": "Question publique"},
        )
        other_company = self._register(
            email="other@example.com", company_name="Other Co"
        )["access_token"]
        as_other = self.client.get(
            "/api/advisory/sessions/adv-public/messages",
            headers=self._auth(other_company),
        )
        anonymous = self.client.get("/api/advisory/sessions/adv-public/messages")
        self.assertEqual(as_other.status_code, 200, as_other.text)
        self.assertEqual(anonymous.status_code, 200, anonymous.text)
        self.assertEqual(as_other.json(), anonymous.json())
        self.assertEqual(len(anonymous.json()), 2)

    def test_repeated_turns_append_without_per_turn_duplication(self) -> None:
        # Each turn must persist exactly one user + one assistant row. Combined with
        # the frontend hydration that REPLACES (never appends to) the local
        # transcript, this guarantees a reload cannot duplicate messages.
        for _ in range(2):
            self.client.post(
                "/api/advisory/message",
                json={"session_id": "adv-dup", "message": "Meme question"},
            )
        history = self.client.get("/api/advisory/sessions/adv-dup/messages").json()
        self.assertEqual(len(history), 4)
        self.assertEqual([m["role"] for m in history], ["user", "assistant", "user", "assistant"])
        # Stable identifiers (no accidental duplicate ids from a double write).
        self.assertEqual(len({m["message_id"] for m in history}), 4)

    def test_advisory_and_operational_threads_do_not_leak(self) -> None:
        token = self._register()["access_token"]
        self.client.post(
            "/api/advisory/message",
            json={"session_id": "shared", "message": "Question conseil"},
        )
        self.client.post(
            "/api/dialogue/message",
            json={"session_id": "shared", "message": "Action offre"},
            headers=self._auth(token),
        )
        advisory = self.client.get("/api/advisory/sessions/shared/messages").json()
        operational = self.client.get(
            "/api/dialogue/sessions/shared/messages", headers=self._auth(token)
        ).json()
        self.assertEqual([m["content"] for m in advisory], ["Question conseil", "Conseil sur: Question conseil"])
        self.assertEqual([m["content"] for m in operational][0], "Action offre")
        self.assertTrue(all(m["channel"] == "advisory" for m in advisory))
        self.assertTrue(all(m["channel"] == "operational" for m in operational))

    def test_operational_history_requires_auth_and_blocks_other_owner(self) -> None:
        owner_token = self._register()["access_token"]
        intruder_token = self._register(
            email="intruder@example.com", company_name="Intruder Co"
        )["access_token"]
        self.client.post(
            "/api/dialogue/message",
            json={"session_id": "owned", "message": "Mon offre"},
            headers=self._auth(owner_token),
        )

        # No bearer token at all -> 401.
        self.assertEqual(
            self.client.get("/api/dialogue/sessions/owned/messages").status_code, 401
        )
        # A different authenticated company cannot read the thread -> 403.
        forbidden = self.client.get(
            "/api/dialogue/sessions/owned/messages", headers=self._auth(intruder_token)
        )
        self.assertEqual(forbidden.status_code, 403, forbidden.text)

    def test_unknown_session_returns_empty_history(self) -> None:
        token = self._register()["access_token"]
        history = self.client.get(
            "/api/dialogue/sessions/never-used/messages", headers=self._auth(token)
        )
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(history.json(), [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
