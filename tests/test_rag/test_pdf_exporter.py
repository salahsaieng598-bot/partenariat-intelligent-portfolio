"""Regression tests for DocGen PDF exporter cleanup."""

from __future__ import annotations

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTLAB_AVAILABLE = find_spec("reportlab") is not None

if REPORTLAB_AVAILABLE:
    from services.rag.pdf_exporter import PDFExporter


@unittest.skipUnless(REPORTLAB_AVAILABLE, "reportlab is required for PDF exporter tests")
class TestPDFExporter(unittest.TestCase):
    """Validate that PDF rendering does not reintroduce dirty headers or footers."""

    def setUp(self) -> None:
        """Create one exporter instance per test."""
        self.exporter = PDFExporter()
        self.nda_config = {
            "title": "ACCORD DE CONFIDENTIALITE",
            "subtitle": "Non-Disclosure Agreement (NDA)",
        }

    def test_strip_render_header_removes_duplicate_title_and_phase_block(self) -> None:
        """The PDF body should not keep the normalized document header block."""
        document = "\n".join(
            (
                "ACCORD DE CONFIDENTIALITE",
                "Non-Disclosure Agreement (NDA)",
                "CONFIDENTIEL - Usage restreint",
                "Phase : MODELE A COMPLETER | Genere le : 2026-06-02 | Module Partenariat Intelligent",
                "",
                "Entre :",
                "Smart Automation Technology, siege social : [A COMPLETER]",
            )
        )

        stripped = self.exporter._strip_render_header(document, self.nda_config)

        self.assertEqual(
            stripped,
            "Entre :\nSmart Automation Technology, siege social : [A COMPLETER]",
        )

    def test_extract_phase_line_prefers_document_phase_over_static_config(self) -> None:
        """The PDF header should reuse the cleaned document phase line when available."""
        document = (
            "CONFIDENTIEL - Usage restreint\n"
            "Phase : MODELE A COMPLETER | Genere le : 2026-06-02 | Module Partenariat Intelligent"
        )

        phase_line = self.exporter._extract_phase_line(
            document=document,
            fallback_phase="POST-SELECTION",
            generation_date="2026-06-02",
        )

        self.assertEqual(
            phase_line,
            "Phase : MODELE A COMPLETER | Genere le : 2026-06-02 | Module Partenariat Intelligent",
        )

    def test_is_section_heading_detects_legal_structure_lines(self) -> None:
        """Legal labels and article lines should stay as visible section headings in the PDF."""
        self.assertTrue(self.exporter._is_section_heading("Entre :"))
        self.assertTrue(self.exporter._is_section_heading("Et :"))
        self.assertTrue(self.exporter._is_section_heading("Article 1 : Objet de l'accord"))
        self.assertTrue(self.exporter._is_section_heading("Mention de portee"))

    def test_is_party_label_detects_entre_and_et(self) -> None:
        """Party labels should be rendered as dedicated legal blocks."""
        self.assertTrue(self.exporter._is_party_label("Entre :"))
        self.assertTrue(self.exporter._is_party_label("Et :"))
        self.assertFalse(self.exporter._is_party_label("Article 1 : Objet"))


if __name__ == "__main__":
    unittest.main()
