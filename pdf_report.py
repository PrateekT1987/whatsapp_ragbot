"""PDF table reports for WhatsApp delivery.

ReportLab is pure Python, so the Docker image needs no extra system libraries.
The bot uses this module when a question asks for details "in a PDF" or
"in a table": the rows come either from the structured SQLite directory or from
a Markdown table produced by the model.
"""

from __future__ import annotations

import logging
import re
from io import BytesIO
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

logger = logging.getLogger(__name__)

# Long cells are truncated so one stray field cannot blow up a whole page.
MAX_CELL_CHARS = 300

# Relative column widths for the member directory; unknown keys default to 1.
_COLUMN_WEIGHTS = {
    "s_no": 0.6,
    "name": 3.0,
    "mobile": 1.7,
    "address": 4.2,
    "district": 1.6,
    "pin": 0.9,
}

_XML_ESCAPES = (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"))


def _xml(value: Any) -> str:
    """Escape a cell for ReportLab's mini-HTML parser."""
    text = "" if value is None else str(value)
    for char, entity in _XML_ESCAPES:
        text = text.replace(char, entity)
    if len(text) > MAX_CELL_CHARS:
        text = text[:MAX_CELL_CHARS].rstrip() + "…"
    return text


def _column_widths(columns: Sequence[Tuple[str, str]], available: float) -> List[float]:
    weights = [max(0.1, _COLUMN_WEIGHTS.get(key, 1.0)) for key, _ in columns]
    total = sum(weights) or 1.0
    return [available * weight / total for weight in weights]


def _page_number(canvas: Canvas, doc: SimpleDocTemplate) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#66707a"))
    canvas.drawRightString(doc.pagesize[0] - 12 * mm, 8 * mm, f"Page {doc.page}")
    canvas.drawString(12 * mm, 8 * mm, "WhatsApp RAG bot")
    canvas.restoreState()


def build_table_pdf(
    title: str,
    columns: Sequence[Tuple[str, str]],
    rows: Iterable[Dict[str, Any]],
    subtitle: Optional[str] = None,
) -> bytes:
    """Render *rows* as a titled PDF table and return the file bytes.

    ``columns`` is a sequence of ``(key, label)`` pairs; each row is a mapping
    from those keys to values. Missing values render as empty cells.
    """
    buffer = BytesIO()
    pagesize = landscape(A4) if len(columns) > 5 else A4
    doc = SimpleDocTemplate(
        buffer,
        pagesize=pagesize,
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title=title,
        author="WhatsApp RAG bot",
        subject=subtitle or title,
    )

    styles = getSampleStyleSheet()
    head_style = ParagraphStyle(
        "TableHead",
        parent=styles["BodyText"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=9,
    )

    story: List[Any] = [Paragraph(_xml(title), styles["Title"])]
    if subtitle:
        story.append(Paragraph(_xml(subtitle), styles["Normal"]))
    story.append(Spacer(1, 6))

    data: List[List[Any]] = [
        [Paragraph(_xml(label), head_style) for _, label in columns]
    ]
    count = 0
    for row in rows:
        data.append(
            [Paragraph(_xml(row.get(key, "")), cell_style) for key, _ in columns]
        )
        count += 1

    if count == 0:
        story.append(Paragraph("No records found.", styles["Normal"]))
    else:
        table = Table(
            data,
            colWidths=_column_widths(columns, doc.width),
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b4")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#f2f5f8")],
                    ),
                    ("LEFTPADDING", (0, 0), (-1, -1), 3),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ]
            )
        )
        story.append(table)

    doc.build(story, onFirstPage=_page_number, onLaterPages=_page_number)
    return buffer.getvalue()


_SEPARATOR = re.compile(r"^[\s:|-]+$")
_MARKDOWN_EMPHASIS = re.compile(r"(\*\*|__|\*|_|`)")


def _clean_cell(value: str) -> str:
    return _MARKDOWN_EMPHASIS.sub("", value).strip()


def _split_row(line: str) -> List[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [_clean_cell(cell) for cell in line.split("|")]


def parse_markdown_table(
    text: str,
) -> Optional[Tuple[List[str], List[List[str]]]]:
    """Return ``(headers, rows)`` for the first Markdown table in *text*.

    Returns ``None`` when the answer contains no usable table, which lets the
    caller fall back to plain text.
    """
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) < 2:
        return None

    headers = _split_row(lines[0])
    body = lines[1:]
    if body and _SEPARATOR.match(body[0].replace("|", "")):
        body = body[1:]

    rows: List[List[str]] = []
    for line in body:
        cells = _split_row(line)
        if len(cells) != len(headers):
            continue
        if not any(cells):
            continue
        rows.append(cells)

    if not headers or not rows:
        return None
    return headers, rows
