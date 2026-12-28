"""Real local integration tests for Dialogue -> NER -> Matching handoffs."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(module_name: str, module_path: Path, extra_sys_path: Path | None = None) -> Any:
    """Load one module from a file path while registering it in `sys.modules`."""
    if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
        sys.path.insert(0, str(extra_sys_path))

    module_spec = importlib.util.spec_from_file_location(module_name, module_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")

    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    module_spec.loader.exec_module(module)
    return module


def _runtime_supports_live_dialogue_integration() -> bool:
    """Return `True` when dependencies and local model artifacts are available."""
    required_modules = (
        "transformers",
        "chromadb",
        "sentence_transformers",
    )
    for module_name in required_modules:
        try:
            __import__(module_name)
        except ImportError:
            return False

    configured_ner_path = str(os.getenv("NER_MODEL_PATH") or "").strip()
    ner_model_path = (
        Path(configured_ner_path).expanduser()
        if configured_ner_path
        else PROJECT_ROOT / "services" / "nlp-service" / "models" / "camembert-ner-ft"
    )
    if not ner_model_path.is_dir():
        return False

    configured_e5_path = str(os.getenv("MATCHING_E5_MODEL_PATH") or "").strip()
    if configured_e5_path:
        return Path(configured_e5_path).expanduser().is_dir()

    cache_roots = [Path.home() / ".cache" / "huggingface"]
    if os.getenv("HF_HOME"):
        cache_roots.insert(0, Path(os.environ["HF_HOME"]).expanduser())
    if os.getenv("LOCALAPPDATA"):
        cache_roots.append(Path(os.environ["LOCALAPPDATA"]) / "huggingface")
    if os.getenv("APPDATA"):
        cache_roots.append(Path(os.environ["APPDATA"]) / "huggingface")

    return any(
        any(snapshot_path.is_dir() for snapshot_path in snapshot_root.iterdir())
        for cache_root in cache_roots
        if (snapshot_root := cache_root / "hub" / "models--intfloat--multilingual-e5-base" / "snapshots").is_dir()
    )


DIALOGUE_SERVICE_MODULE = _load_module(
    "dialogue_service_integration",
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "dialogue_service.py",
)
DOWNSTREAM_CLIENTS_MODULE = _load_module(
    "dialogue_downstream_clients_integration",
    PROJECT_ROOT / "services" / "dialogue-service" / "pipeline" / "downstream_clients.py",
)

DialogueService = DIALOGUE_SERVICE_MODULE.DialogueService
MatchingServiceClient = DOWNSTREAM_CLIENTS_MODULE.MatchingServiceClient
NERServiceClient = DOWNSTREAM_CLIENTS_MODULE.NERServiceClient


class FakeNLIValidator:
    """Small fake NLI validator that keeps the live integration focused downstream."""

    model_name = "fake-nli"

    def validate_coherence(self, secteur: str, description: str) -> dict[str, Any]:
        """Always return a coherent result for the integration scenarios."""
        return {
            "coherent": True,
            "entailment_score": 0.92,
            "alerte": None,
            "model_name": self.model_name,
        }


class FakeResponseGenerator:
    """Small deterministic response generator used to keep tests offline."""

    def generate_response(
        self,
        mode: str,
        message_utilisateur: str = "",
        contexte_offre: dict[str, Any] | None = None,
        champs_manquants: list[str] | None = None,
        pending_question: str | None = None,
        alerts: list[str] | None = None,
        validation_nli: dict[str, Any] | None = None,
        signaux_contractuels: dict[str, Any] | None = None,
    ) -> str:
        """Return one simple reply per mode."""
        if mode in {"collecting", "clarifying"} and pending_question:
            return pending_question
        if mode == "confirming":
            return "Votre offre semble complète. Voulez-vous confirmer cette offre ?"
        if mode == "offer_review":
            return "Voici le resume de votre offre. Repondez par lancer la recherche, generer un document ou modifier l'offre."
        if mode == "complete":
            return "Votre offre est prête pour l'étape suivante."
        if mode in {"collecting", "clarifying"} and champs_manquants:
            return f"Question ciblée sur {champs_manquants[0]}."
        return mode


@unittest.skipUnless(
    _runtime_supports_live_dialogue_integration(),
    "Live Dialogue integration requires the Python dependencies plus local NER and E5 artifacts.",
)
class TestDialogueIntegration(unittest.TestCase):
    """Validate the real local handoff from Dialogue to NER to Matching."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the real NER and Matching apps and build the Matching indexes once."""
        cls.ner_main = _load_module(
            "ner_main_integration",
            PROJECT_ROOT / "services" / "nlp-service" / "main.py",
            extra_sys_path=PROJECT_ROOT / "services" / "nlp-service",
        )
        cls.matching_main = _load_module(
            "matching_main_integration",
            PROJECT_ROOT / "services" / "matching-service" / "main.py",
        )
        cls.ner_transport = TestClient(cls.ner_main.app)
        cls.matching_transport = TestClient(cls.matching_main.app)

        index_response = cls.matching_transport.post("/api/matching/index", json={})
        if index_response.status_code != 200:
            raise RuntimeError(
                f"Matching index rebuild failed during integration setup: {index_response.text}"
            )

    def _build_service(self) -> Any:
        """Create one Dialogue service wired to the real NER and Matching routes."""
        return DialogueService(
            nli_validator=FakeNLIValidator(),
            response_generator=FakeResponseGenerator(),
            ner_client=NERServiceClient(transport=self.ner_transport),
            matching_client=MatchingServiceClient(transport=self.matching_transport),
        )

    def test_chat_flow_reaches_canonical_ner_payload_and_matching_result(self) -> None:
        """A complete chat flow should produce a real canonical NER payload before Matching."""
        service = self._build_service()

        first_turn = service.process_turn(
            session_id="integration-chat",
            message=(
                "Nous sommes une entreprise de logistique industrielle basée à Tanger "
                "et nous recherchons un distributeur pour développer notre activité au Maroc."
            ),
            form_payload={
                "org": "Atlas Logistique SARL",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        confirmed_turn = service.process_turn(
            session_id="integration-chat",
            message="lancer la recherche",
        )

        self.assertEqual(first_turn["state"], "offer_review")
        self.assertEqual(confirmed_turn["state"], "complete")
        self.assertTrue(confirmed_turn["should_call_ner"])
        self.assertTrue(confirmed_turn["should_call_matching"])
        self.assertIsNotNone(confirmed_turn["matching_payload"])
        self.assertIsNotNone(confirmed_turn["matching_result"])
        self.assertGreater(confirmed_turn["matching_result"]["nb_final"], 0)

        matching_payload = confirmed_turn["matching_payload"]
        # The handoff is now driven by partner-requirement slots (not a raw
        # re-extraction of NER offsets), so entities carry valeur/score/source.
        secteur_entity = matching_payload["entites"]["secteur"][0]
        self.assertIn("valeur", secteur_entity)
        self.assertGreaterEqual(float(secteur_entity["score"]), 0.70)
        self.assertTrue(matching_payload["entites"]["zone"])
        self.assertTrue(matching_payload["entites"]["partenaire"])
        # No partner certification was required, and the company's own ISO 9001
        # must NOT leak into the partner-matching signal.
        self.assertEqual(matching_payload["entites"]["certif"], [])

    def test_form_flow_uses_the_same_canonical_handoff_contract(self) -> None:
        """A structured form flow should still finalize through real NER before Matching."""
        service = self._build_service()

        first_turn = service.process_turn(
            session_id="integration-form",
            form_payload={
                "secteur": "logistique industrielle",
                "zone": "Tanger",
                "partenaire": "distributeur",
                "org": "Atlas Logistique SARL",
                "certifications_entreprise": "ISO 9001",
                "exigences_sectorielles_partenaire": "Aucune exigence sectorielle specifique",
                "certifications_requises_partenaire": "Aucune certification requise",
                "taille_effectif": "120 employes",
                "chiffre_affaires_annuel_mad": "5000000 MAD",
                "duree_partenariat": "12 mois",
                "budget_partenariat_mad": "500000 MAD",
            },
        )
        confirmed_turn = service.process_turn(
            session_id="integration-form",
            message="lancer la recherche",
        )

        self.assertEqual(first_turn["state"], "offer_review")
        self.assertEqual(confirmed_turn["state"], "complete")
        self.assertTrue(confirmed_turn["should_call_matching"])
        self.assertIsNotNone(confirmed_turn["offre_json"])
        self.assertIsNotNone(confirmed_turn["matching_payload"])
        self.assertGreater(confirmed_turn["matching_result"]["nb_final"], 0)

        matching_payload = confirmed_turn["matching_payload"]
        self.assertEqual(matching_payload["offre_id"], confirmed_turn["offre_id"])
        # Zone is the requirement-side target zone, carried with valeur/score.
        zone_entity = matching_payload["entites"]["zone"][0]
        self.assertEqual(zone_entity["valeur"], "Tanger")
        self.assertGreaterEqual(float(zone_entity["score"]), 0.70)
        self.assertEqual(matching_payload["entites"]["certif"], [])


if __name__ == "__main__":
    unittest.main()
