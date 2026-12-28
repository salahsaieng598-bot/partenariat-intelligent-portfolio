"""Shared ReportLab styles for DocGen PDF export."""

from __future__ import annotations

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

NAVY = colors.HexColor("#0D1B3E")
BLUE = colors.HexColor("#1D4ED8")
TEAL = colors.HexColor("#0F766E")
RED = colors.HexColor("#B91C1C")
GRAY = colors.HexColor("#64748B")
LIGHT_GRAY = colors.HexColor("#E2E8F0")
VERY_LIGHT_GRAY = colors.HexColor("#F8FAFC")
WHITE = colors.white
BLACK = colors.black


def get_pdf_styles() -> dict[str, ParagraphStyle]:
    """Return the shared style dictionary used by the PDF exporter."""
    base = getSampleStyleSheet()

    return {
        "title": ParagraphStyle(
            "doc_title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            alignment=TA_CENTER,
            textColor=WHITE,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "doc_subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=12,
            alignment=TA_CENTER,
            textColor=GRAY,
            spaceAfter=4,
        ),
        "confidential": ParagraphStyle(
            "confidential",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=11,
            alignment=TA_CENTER,
            textColor=RED,
            spaceAfter=6,
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            alignment=TA_LEFT,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "label": ParagraphStyle(
            "label",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            alignment=TA_LEFT,
            textColor=NAVY,
            spaceBefore=6,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_JUSTIFY,
            textColor=BLACK,
            spaceBefore=2,
            spaceAfter=3,
        ),
        "party": ParagraphStyle(
            "party",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_LEFT,
            textColor=BLACK,
            leftIndent=12,
            spaceBefore=1,
            spaceAfter=5,
        ),
        "party_placeholder": ParagraphStyle(
            "party_placeholder",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=10,
            leading=14,
            alignment=TA_LEFT,
            textColor=GRAY,
            leftIndent=12,
            spaceBefore=1,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            alignment=TA_LEFT,
            textColor=BLACK,
            leftIndent=14,
            spaceBefore=1,
            spaceAfter=2,
        ),
        "placeholder": ParagraphStyle(
            "placeholder",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=10,
            leading=14,
            alignment=TA_LEFT,
            textColor=GRAY,
            spaceBefore=2,
            spaceAfter=3,
        ),
        "meta": ParagraphStyle(
            "meta",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=GRAY,
            spaceBefore=1,
            spaceAfter=1,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=GRAY,
            spaceBefore=1,
            spaceAfter=1,
        ),
    }
