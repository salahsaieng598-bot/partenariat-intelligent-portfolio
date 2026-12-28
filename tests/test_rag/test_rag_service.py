"""Regression tests for deterministic NDA/LOI post-processing."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.rag.rag_service import RAGService


class TestRAGServicePostProcessing(unittest.TestCase):
    """Validate deterministic cleanup for post-selection legal drafts."""

    def setUp(self) -> None:
        """Create one lightweight service instance without starting heavy dependencies."""
        self.service = object.__new__(RAGService)

    def test_shared_legal_corpus_is_indexed_once(self) -> None:
        """Reports sharing legal retrieval should not embed the same corpus twice."""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.service.data_root = Path(temp_dir)
            (self.service.data_root / "legal").mkdir()
            self.service.indexer = Mock()
            self.service.indexer.index_directory.return_value = {"chunks_indexed": 10}
            result = self.service.index_documents(["rapport_matching", "grille_evaluation"])

        self.service.indexer.index_directory.assert_called_once()
        self.assertEqual(result["indexed"]["rapport_matching"], result["indexed"]["grille_evaluation"])

    def test_normalize_final_document_rebuilds_clean_nda(self) -> None:
        """NDA normalization should remove invented facts, revision banners, and noisy lists."""
        context = {
            "entreprise_a": "Smart automation Technology",
            "entreprise_b": "",
            "date_generation": "2026-06-02",
            "document_fields": {
                "nda_purpose": "l'evaluation d'un partenariat technologique",
                "nda_confidential_scope": (
                    "documents techniques, informations commerciales et projections financieres"
                ),
                "nda_duration": "24 mois",
                "nda_return_destroy_obligation": (
                    "la restitution ou la destruction des informations sous 15 jours"
                ),
                "nda_type": "mutuel",
            },
        }
        noisy_document = "\n".join(
            (
                "REVISION REQUISE",
                "",
                "Page 1",
                "ACCORD DE CONFIDENTIALITE",
                "Casablanca",
                "systemes de gestion systemes de gestion systemes de gestion",
            )
        )

        normalized = self.service._normalize_final_document(
            doc_type="nda",
            document=noisy_document,
            context=context,
            retrieved_clauses=[
                {
                    "source": "NDA1.pdf",
                    "chunk_id": "NDA1_chunk_0002",
                }
            ],
            llm_model="meta/llama-3.1-8b-instruct",
        )

        self.assertIn("ACCORD DE CONFIDENTIALITE", normalized)
        self.assertIn("Phase : MODELE A COMPLETER", normalized)
        self.assertIn(
            "a la restitution ou a la destruction des informations confidentielles dans un delai de 15 jours",
            normalized,
        )
        self.assertIn(
            'representee par [A COMPLETER] en qualite de [A COMPLETER] (ci-apres denommee la Partie A).',
            normalized,
        )
        self.assertIn("**Pied de page de tracabilite**", normalized)
        self.assertNotIn("REVISION REQUISE", normalized)
        self.assertNotIn("Casablanca", normalized)
        self.assertNotIn("systemes de gestion", normalized)
        self.assertNotIn("Ť", normalized)

    def test_normalize_final_document_rewrites_short_yes_delay_nda_clause(self) -> None:
        """Short yes-style answers should become a proper NDA restitution clause."""
        context = {
            "entreprise_a": "Smart automation Technology",
            "entreprise_b": "",
            "date_generation": "2026-06-03",
            "document_fields": {
                "nda_purpose": "l'evaluation d'un partenariat technologique",
                "nda_confidential_scope": (
                    "documents techniques, informations commerciales et projections financieres"
                ),
                "nda_duration": "24 mois",
                "nda_return_destroy_obligation": "oui sous 15 jours",
                "nda_type": "mutuel",
            },
        }

        normalized = self.service._normalize_final_document(
            doc_type="nda",
            document="ACCORD DE CONFIDENTIALITE",
            context=context,
            retrieved_clauses=[
                {
                    "source": "NDA1.pdf",
                    "chunk_id": "NDA1_chunk_0001",
                }
            ],
            llm_model="meta/llama-3.1-8b-instruct",
        )

        self.assertIn(
            "il sera procede a la restitution ou a la destruction des informations confidentielles dans un delai de 15 jours.",
            normalized,
        )
        self.assertNotIn("mesure suivante : oui sous 15 jours", normalized)

    def test_normalize_final_document_rebuilds_clean_loi(self) -> None:
        """LOI normalization should avoid invented commitments, UUIDs, and bad footers."""
        context = {
            "entreprise_a": "Smart automation Technology",
            "entreprise_b": "EuroFrost Distribution",
            "date_generation": "2026-06-02",
            "document_fields": {
                "loi_object": "ouvrir une cooperation commerciale sur l'Europe",
                "binding_scope": "non contraignante sauf confidentialite",
                "loi_validity_period": "30 jours",
            },
        }
        noisy_document = "\n".join(
            (
                "LETTRE D'INTENTION",
                "LOI DE LETTRE D'INTENTION",
                "Page 2",
                "REVISION REQUISE.",
                "Casablanca",
                "15 jours",
                "offre n 44d346a4-2d50-44e7-ac61-c62795359701",
            )
        )

        normalized = self.service._normalize_final_document(
            doc_type="loi",
            document=noisy_document,
            context=context,
            retrieved_clauses=[
                {
                    "source": "letter_intent.pdf",
                    "chunk_id": "letter_intent_chunk_0001",
                }
            ],
            llm_model="meta/llama-3.1-8b-instruct",
        )

        self.assertIn("LETTRE D'INTENTION", normalized)
        self.assertIn("Phase : PARTENAIRE IDENTIFIE", normalized)
        self.assertIn("ouvrir une cooperation commerciale sur l'Europe", normalized)
        self.assertIn("La presente lettre d'intention demeure valable pendant 30 jours.", normalized)
        self.assertIn("engagements operationnels, financiers et calendaires", normalized)
        self.assertIn("**Pied de page de tracabilite**", normalized)
        self.assertNotIn("LOI DE LETTRE D'INTENTION", normalized)
        self.assertNotIn("REVISION REQUISE", normalized)
        self.assertNotIn("Casablanca", normalized)
        self.assertNotIn("15 jours", normalized)
        self.assertNotIn("44d346a4-2d50-44e7-ac61-c62795359701", normalized)


if __name__ == "__main__":
    unittest.main()
