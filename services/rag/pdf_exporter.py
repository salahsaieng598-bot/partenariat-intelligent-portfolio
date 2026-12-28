"""ReportLab-based PDF export for generated DocGen documents."""

from __future__ import annotations

import io
import re
from datetime import date
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from services.rag.pdf_styles import (
    BLUE,
    GRAY,
    LIGHT_GRAY,
    NAVY,
    TEAL,
    VERY_LIGHT_GRAY,
    WHITE,
    get_pdf_styles,
)

PDF_DOC_CONFIG: dict[str, dict[str, Any]] = {
    "nda": {
        "title": "ACCORD DE CONFIDENTIALITE",
        "subtitle": "Non-Disclosure Agreement (NDA)",
        "header_color": NAVY,
        "confidential": True,
        "phase": "POST-SELECTION",
    },
    "loi": {
        "title": "LETTRE D'INTENTION",
        "subtitle": "Letter of Intent (LOI)",
        "header_color": BLUE,
        "confidential": True,
        "phase": "POST-SELECTION",
    },
    "contrat_st": {
        "title": "CONTRAT DE SOUS-TRAITANCE",
        "subtitle": "Partenariat industriel - Droit marocain",
        "header_color": TEAL,
        "confidential": True,
        "phase": "POST-SELECTION",
    },
    "ebf": {
        "title": "EXPRESSION DE BESOIN FORMALISEE",
        "subtitle": "Document interne confidentiel",
        "header_color": NAVY,
        "confidential": True,
        "phase": "PRE-PUBLICATION",
    },
    "rfp": {
        "title": "APPEL A CANDIDATURES",
        "subtitle": "Request for Partnership (RFP)",
        "header_color": BLUE,
        "confidential": False,
        "phase": "PRE-PUBLICATION",
    },
    "contrat_jv": {
        "title": "CONTRAT DE JOINT VENTURE",
        "subtitle": "Accord de cooperation industrielle",
        "header_color": TEAL,
        "confidential": True,
        "phase": "POST-SELECTION",
    },
    "contrat_franchise": {
        "title": "CONTRAT DE FRANCHISE",
        "subtitle": "Accord de franchise - Droit marocain",
        "header_color": TEAL,
        "confidential": True,
        "phase": "POST-SELECTION",
    },
}


class PDFExporter:
    """Convert one generated DocGen document into a professional PDF."""

    def __init__(self) -> None:
        self.styles = get_pdf_styles()

    def export(
        self,
        doc_type: str,
        document: str,
        metadata: dict[str, Any],
        context: dict[str, Any] | None = None,
        output_path: str | Path | None = None,
    ) -> bytes:
        """Generate PDF bytes from a DocGen output payload."""
        config = PDF_DOC_CONFIG.get(
            doc_type.lower(),
            {
                "title": doc_type.upper(),
                "subtitle": "Document genere par le module DocGen",
                "header_color": NAVY,
                "confidential": False,
                "phase": "DOCUMENT",
            },
        )

        buffer = io.BytesIO()
        pdf = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=2.2 * cm,
            rightMargin=2.2 * cm,
            topMargin=2.2 * cm,
            bottomMargin=2.0 * cm,
            title=config["title"],
            author="Partenariat Intelligent - DocGen",
        )

        story = []
        story.extend(self._build_header(config, metadata, context or {}, document=document))
        story.extend(self._build_body(document, config))
        story.extend(self._build_footer(metadata, context or {}))

        pdf.build(
            story,
            onFirstPage=self._draw_page_frame,
            onLaterPages=self._draw_page_frame,
        )

        pdf_bytes = buffer.getvalue()
        if output_path is not None:
            Path(output_path).write_bytes(pdf_bytes)
        return pdf_bytes

    def _build_header(
        self,
        config: dict[str, Any],
        metadata: dict[str, Any],
        context: dict[str, Any],
        document: str,
    ) -> list[Any]:
        elements: list[Any] = []
        styles = self.styles

        title_table = Table(
            [[Paragraph(self._as_paragraph_text(config["title"]), styles["title"])]],
            colWidths=[16.2 * cm],
        )
        title_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), config["header_color"]),
                    ("TEXTCOLOR", (0, 0), (-1, -1), WHITE),
                    ("TOPPADDING", (0, 0), (-1, -1), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        elements.append(title_table)
        elements.append(Spacer(1, 0.18 * cm))
        elements.append(Paragraph(self._as_paragraph_text(config["subtitle"]), styles["subtitle"]))

        if config.get("confidential"):
            elements.append(Paragraph("CONFIDENTIEL - Usage restreint", styles["confidential"]))

        generation_date = str(context.get("date_generation") or metadata.get("date_generation") or date.today().isoformat())
        phase_line = self._extract_phase_line(
            document=document,
            fallback_phase=str(config["phase"]),
            generation_date=generation_date,
        )
        meta_table = Table([[Paragraph(self._as_paragraph_text(phase_line), styles["meta"])]], colWidths=[16.2 * cm])
        meta_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), VERY_LIGHT_GRAY),
                    ("BOX", (0, 0), (-1, -1), 0.5, LIGHT_GRAY),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(meta_table)
        elements.append(Spacer(1, 0.35 * cm))
        return elements

    def _build_body(self, document: str, config: dict[str, Any]) -> list[Any]:
        elements: list[Any] = []
        body_text = self._strip_render_footer(document)
        body_text = self._strip_render_header(body_text, config)
        body_text = self._normalize_body_text(body_text)
        body_text = re.sub(r"(?im)^\s*CONFIDENTIEL\s*-\s*Usage interne uniquement\s*$\n?", "", body_text).strip()

        lines = body_text.splitlines()
        index = 0
        while index < len(lines):
            raw_line = lines[index].strip()

            if not raw_line:
                elements.append(Spacer(1, 0.12 * cm))
                index += 1
                continue

            if self._is_redundant_title(raw_line, config):
                index += 1
                continue

            if self._is_party_label(raw_line):
                elements.append(Paragraph(self._as_paragraph_text(raw_line), self.styles["label"]))
                index += 1
                if index < len(lines):
                    candidate = lines[index].strip()
                    if candidate and not self._is_section_heading(candidate) and not self._is_bullet_line(candidate):
                        elements.append(Paragraph(self._as_paragraph_text(candidate), self.styles["party"]))
                        index += 1
                continue

            if self._is_section_heading(raw_line):
                heading = self._normalize_heading_text(raw_line)
                elements.append(Spacer(1, 0.1 * cm))
                elements.append(HRFlowable(width="100%", thickness=1, color=LIGHT_GRAY, spaceAfter=4))
                elements.append(Paragraph(self._as_paragraph_text(heading), self.styles["section"]))
                index += 1
                continue

            if self._is_bullet_line(raw_line):
                bullet = self._normalize_bullet_text(raw_line)
                if self._should_promote_bullet_to_heading(bullet):
                    elements.append(Spacer(1, 0.1 * cm))
                    elements.append(HRFlowable(width="100%", thickness=1, color=LIGHT_GRAY, spaceAfter=4))
                    elements.append(Paragraph(self._as_paragraph_text(bullet), self.styles["section"]))
                    index += 1
                    continue
                style = self.styles["placeholder"] if "[A COMPLETER]" in bullet else self.styles["bullet"]
                elements.append(Paragraph(self._as_paragraph_text(f"- {bullet}"), style))
                index += 1
                continue

            paragraph_lines = [raw_line]
            index += 1
            while index < len(lines):
                candidate = lines[index].strip()
                if not candidate or self._is_section_heading(candidate) or self._is_bullet_line(candidate):
                    break
                paragraph_lines.append(candidate)
                index += 1

            paragraph_text = " ".join(paragraph_lines).strip()
            style = self.styles["placeholder"] if "[A COMPLETER]" in paragraph_text else self.styles["body"]
            elements.append(Paragraph(self._as_paragraph_text(paragraph_text), style))

        return elements

    def _build_footer(self, metadata: dict[str, Any], context: dict[str, Any]) -> list[Any]:
        elements: list[Any] = []
        generation_date = str(context.get("date_generation") or metadata.get("date_generation") or date.today().isoformat())
        llm_model = str(metadata.get("llm_model") or metadata.get("model_version") or "—")
        clause_sources = self._extract_clause_sources(metadata)

        elements.append(Spacer(1, 0.5 * cm))
        elements.append(HRFlowable(width="100%", thickness=1, color=GRAY, spaceAfter=5))

        footer_lines = [
            "Pied de page de tracabilite",
            f"date_generation : {generation_date}",
            f"model_version : {llm_model}",
            f"clause_sources_utilisees : {clause_sources}",
        ]
        for line in footer_lines:
            elements.append(Paragraph(self._as_paragraph_text(line), self.styles["footer"]))

        return elements

    def _draw_page_frame(self, canvas: Any, doc: Any) -> None:
        """Draw a light frame and the page number on every page."""
        canvas.saveState()
        canvas.setFillColor(BLUE)
        canvas.rect(1.0 * cm, 1.4 * cm, 0.18 * cm, A4[1] - 2.8 * cm, fill=1, stroke=0)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRAY)
        canvas.drawRightString(A4[0] - 1.4 * cm, 0.9 * cm, f"Page {doc.page}")
        canvas.restoreState()

    def _extract_clause_sources(self, metadata: dict[str, Any]) -> str:
        retrieved_clauses = metadata.get("retrieved_clauses")
        if isinstance(retrieved_clauses, list) and retrieved_clauses:
            sources = [
                f"{clause.get('source', '-')} | {clause.get('chunk_id', '-')}"
                for clause in retrieved_clauses
            ]
            return ", ".join(sources)
        return "-"

    def _strip_render_footer(self, document: str) -> str:
        normalized = document.replace("\r\n", "\n").replace("\r", "\n")
        footer_patterns = (
            r"(?is)\*\*Pied de page de tracabilite\*\*.*$",
            r"(?im)^\s*[•*-]?\s*Pied de page de tracabilit[eé].*$",
            r"(?im)^\s*[•*-]?\s*date_generation\s*:.*$",
            r"(?im)^\s*[•*-]?\s*model_version\s*:.*$",
            r"(?im)^\s*[•*-]?\s*clause_sources_utilisees\s*:.*$",
            r"(?im)^\s*[•*-]?\s*Systeme d'aide a la decision.*$",
            r"(?im)^\s*[•*-]?\s*Droit applicable de reference\s*:.*$",
        )
        stripped = normalized
        for pattern in footer_patterns:
            stripped = re.sub(pattern, "", stripped)
        return stripped.strip()

    def _strip_render_header(self, document: str, config: dict[str, Any]) -> str:
        """Remove duplicated title and meta lines before the PDF body is rendered."""
        normalized = document.replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.splitlines()
        cleaned_lines: list[str] = []
        skipping_header = True

        for line in lines:
            raw_line = line.strip()
            if skipping_header:
                if not raw_line:
                    continue
                if self._is_redundant_title(raw_line, config):
                    continue
                if re.match(r"(?i)^CONFIDENTIEL\s*-\s*Usage\s+restreint(?:\s+Phase\s*:.*)?$", raw_line):
                    continue
                if re.match(r"(?i)^Phase\s*:.*\|\s*Genere le\s*:.*\|\s*Module Partenariat Intelligent\s*$", raw_line):
                    continue
                skipping_header = False
            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip()

    def _extract_phase_line(self, document: str, fallback_phase: str, generation_date: str) -> str:
        """Reuse the normalized document phase line when available."""
        normalized = document.replace("\r\n", "\n").replace("\r", "\n")
        match = re.search(
            r"(?im)(Phase\s*:\s*.+?\|\s*Genere le\s*:\s*.+?\|\s*Module Partenariat Intelligent)",
            normalized,
        )
        if match:
            return " ".join(match.group(1).split())
        return (
            f"Phase : {fallback_phase} | "
            f"Genere le : {generation_date} | "
            "Module Partenariat Intelligent"
        )

    def _normalize_body_text(self, document: str) -> str:
        """Clean small model artifacts before PDF rendering."""
        normalized = document
        replacements = (
            ("\u2022", "* "),
            ("\uf0b7", "* "),
            ("\x7f", ""),
        )
        for old, new in replacements:
            normalized = normalized.replace(old, new)

        # Remove technical context labels that should never appear in the final PDF.
        normalized = re.sub(r"\(\s*entreprise_a\s*\)", "", normalized, flags=re.IGNORECASE)
        normalized = re.sub(r"\(\s*entreprise_b\s*\)", "", normalized, flags=re.IGNORECASE)

        # Turn inline pseudo-lists into proper lines before the PDF parser sees them.
        inline_break_patterns = (
            (r"\s*:-\s*(?=Entreprise\s+[AB]\s*:)", "\n- "),
            (r"\s*:-\s*(?=D[ée]finition\b)", "\n- "),
            (r"\s*:-\s*(?=Obligations?\b)", "\n- "),
            (r"\s*:-\s*(?=Duree\b)", "\n- "),
            (r"\s*:-\s*(?=Droit applicable\b)", "\n- "),
            (r"\.\s*-\s*(?=[A-ZÉÈÊÎÔÂ])", ".\n- "),
            (r";\s*-\s*", ";\n- "),
        )
        for pattern, replacement in inline_break_patterns:
            normalized = re.sub(pattern, replacement, normalized)

        normalized = re.sub(r"(?m)\s+\+\s*", "\n- ", normalized)
        normalized = re.sub(r"(?m)^\s*\+\s*", "- ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def _is_section_heading(self, line: str) -> bool:
        if line.startswith("**") and line.endswith("**"):
            return True
        if re.match(r"(?i)^Article\s+\d+\s*:", line):
            return True
        normalized = line.strip().lower().rstrip(":").strip()
        textual_headings = {
            "entre",
            "et",
            "objet de l'intention",
            "points d'accord preliminaires",
            "engagements mutuels",
            "conditions suspensives",
            "duree de validite de la loi",
            "droit applicable marocain",
            "mention non contraignante",
            "mention de portee",
        }
        if normalized in textual_headings:
            return True
        return bool(re.match(r"^\d+\.\s+\*\*.+\*\*$", line))

    def _is_party_label(self, line: str) -> bool:
        """Return True when the line is one legal party label."""
        normalized = line.strip().lower().rstrip(":").strip()
        return normalized in {"entre", "et"}

    def _is_bullet_line(self, line: str) -> bool:
        return line.startswith("- ") or line.startswith("* ") or bool(re.match(r"^\d+\.\s+", line))

    def _is_redundant_title(self, line: str, config: dict[str, Any]) -> bool:
        normalized = re.sub(r"[*#:]", "", line).strip().lower()
        title = str(config["title"]).strip().lower()
        subtitle = str(config["subtitle"]).strip().lower()
        return normalized in {title, subtitle}

    def _normalize_heading_text(self, line: str) -> str:
        text = re.sub(r"^\d+\.\s*", "", line).strip()
        return text.strip("* ").strip()

    def _normalize_bullet_text(self, line: str) -> str:
        text = re.sub(r"^[-*]\s*", "", line).strip()
        text = re.sub(r"^\d+\.\s*", "", text).strip()
        return text

    def _should_promote_bullet_to_heading(self, bullet_text: str) -> bool:
        """Detect when the model emitted a section title as a bullet line."""
        normalized = bullet_text.strip().lower().rstrip(":")
        heading_keywords = {
            "identification des parties",
            "definition des informations confidentielles",
            "obligations de confidentialite",
            "duree et exceptions",
            "sanctions et voies de recours en cas de violation",
            "droit applicable marocain",
            "parties",
            "objet",
            "confidentialite",
            "contact",
            "mentions finales",
        }
        if normalized in heading_keywords:
            return True
        return len(bullet_text) <= 60 and bullet_text.endswith(":")

    def _as_paragraph_text(self, text: str) -> str:
        escaped = escape(text, {'"': "&quot;"})
        escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
        escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
        return escaped
