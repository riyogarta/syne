"""PDF ability for Syne.

Provides:
- make_from_text: Generate a readable PDF from plain text/markdown-ish text.
- make_from_url: Download URL (PDF or HTML) and produce a PDF.
- read_from_url: Download a PDF and extract text.
- make_comparison: Generate a landscape PDF containing a real table (Platypus Table)
  for a Syne vs OpenClaw plus/minus comparison (option A).

Notes:
- Designed to be loadable by Syne dynamic ability loader: module must expose a
  public Ability subclass.
- Output files are written to self.get_output_dir().
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx

from syne.abilities.base import Ability, _get_workspace_root
from syne.abilities import _inline_md, _media

logger = logging.getLogger("syne.ability.pdf")


# -----------------------------
# Helpers
# -----------------------------

def _now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")



def _session_tag(context) -> str:
    """Session id of the call, digits only ('0' when unknown)."""
    sid = "".join(ch for ch in str((context or {}).get("session_id") or "") if ch.isdigit())
    return sid or "0"

def _safe_filename(name: str, default: str = "document") -> str:
    name = (name or "").strip() or default
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name[:120] or default


def _ensure_pdf_ext(name: str) -> str:
    """Ensure a filename ends with exactly one .pdf extension."""
    n = (name or "").strip() or "output"
    # Remove one or more trailing .pdf (case-insensitive)
    while n.lower().endswith(".pdf"):
        n = n[:-4]
    n = n.rstrip(". ")
    return (n or "output") + ".pdf"


def _is_http_url(url: str) -> bool:
    return url.startswith("http://") or url.startswith("https://")


def _download(
    url: str,
    timeout_s: int = 20,
    verify_ssl: bool = True,
    max_bytes: int = 25 * 1024 * 1024,
) -> tuple[bytes, str]:
    if not _is_http_url(url):
        raise ValueError("Only http(s) URLs are allowed")

    with httpx.Client(
        follow_redirects=True,
        timeout=timeout_s,
        verify=verify_ssl,
        headers={"User-Agent": "SynePDF/1.0"},
    ) as client:
        r = client.get(url)
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
        content = r.content

    if len(content) > max_bytes:
        raise ValueError(f"Download too large: {len(content)} bytes (max {max_bytes})")

    return content, ctype


def _extract_readable_text_from_html(html_bytes: bytes) -> str:
    # Lazy imports (keep module import light)
    from readability import Document
    from bs4 import BeautifulSoup

    html = html_bytes.decode("utf-8", errors="replace")
    doc = Document(html)
    content_html = doc.summary(html_partial=True)
    soup = BeautifulSoup(content_html, "lxml")
    text = soup.get_text("\n")
    # Clean up excessive whitespace
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def _rl_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _md_inline_to_rl(text: str) -> str:
    """Convert inline markup to ReportLab Paragraph mini-HTML.

    Parsing is shared with the Office ability (syne.abilities._inline_md):
    nested **bold *italic***, links inside bold, `code`, ~~strike~~ and
    backslash escapes. The syntax (markdown / whatsapp) comes from the active
    _inline_md.syntax_scope(). HTML-special chars are escaped so raw < > & in
    user text don't break ReportLab's mini-HTML parser.
    """
    out: list[str] = []
    for seg in _inline_md.parse_inline(text):
        piece = _rl_escape(seg.text)
        if seg.code:
            piece = f'<font face="Courier" backColor="#f3f3f3">&nbsp;{piece}&nbsp;</font>'
        if seg.strike:
            piece = f"<strike>{piece}</strike>"
        if seg.italic:
            piece = f"<i>{piece}</i>"
        if seg.bold:
            piece = f"<b>{piece}</b>"
        if seg.link:
            href = _rl_escape(seg.link).replace('"', "&quot;")
            piece = f'<link href="{href}" color="#1a73e8"><u>{piece}</u></link>'
        out.append(piece)
    return "".join(out)


def _md_is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2


def _md_is_table_separator(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    core = s.strip("|")
    cells = [c.strip() for c in core.split("|")]
    if not cells:
        return False
    return all(re.fullmatch(r":?-{1,}:?", c or "") for c in cells)


def _split_table_row(line: str) -> list:
    s = line.strip()
    # handle escaped pipes \| -> placeholder
    s = s.replace("\\|", "\x00")
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip().replace("\x00", "|") for c in s.split("|")]


def _parse_pdf_table_alignments(separator_line: str) -> list[str]:
    """Return per-column alignment ('LEFT'|'CENTER'|'RIGHT') for the separator row."""
    s = (separator_line or "").strip().strip("|")
    out: list[str] = []
    for c in s.split("|"):
        c = c.strip()
        if c.startswith(":") and c.endswith(":"):
            out.append("CENTER")
        elif c.endswith(":"):
            out.append("RIGHT")
        else:
            out.append("LEFT")
    return out


def _make_md_table(header: list, rows: list, styles: dict, separator_line: str = ""):
    from reportlab.platypus import Table, TableStyle, Paragraph
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm

    base = styles["body"]
    ncols = max(1, len(header))
    aligns = _parse_pdf_table_alignments(separator_line)
    while len(aligns) < ncols:
        aligns.append("LEFT")

    # Per-column cell styles so the inner Paragraph aligns its own text — needed
    # because ReportLab's TableStyle ALIGN only positions atom cells, not the
    # wrapped flowables we use here.
    cell_styles = [
        ParagraphStyle(
            f"TCell{i}", parent=base, fontSize=9, leading=12, spaceAfter=0,
            alignment={"LEFT": 0, "CENTER": 1, "RIGHT": 2}[aligns[i]],
        )
        for i in range(ncols)
    ]
    head_styles = [
        ParagraphStyle(
            f"THead{i}", parent=base, fontName="Helvetica-Bold",
            fontSize=9.5, leading=12, spaceAfter=0,
            alignment={"LEFT": 0, "CENTER": 1, "RIGHT": 2}[aligns[i]],
        )
        for i in range(ncols)
    ]

    header_cells = (header + [""] * ncols)[:ncols]
    data = [[Paragraph(_md_inline_to_rl(c), head_styles[i]) for i, c in enumerate(header_cells)]]
    for r in rows:
        cells = (r + [""] * ncols)[:ncols]
        data.append([Paragraph(_md_inline_to_rl(c), cell_styles[i]) for i, c in enumerate(cells)])

    usable = 17 * cm  # A4 portrait minus ~2cm margins each side
    col_w = usable / ncols
    tbl = Table(data, colWidths=[col_w] * ncols, repeatRows=1)
    style_cmds = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#999999")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFEFEF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    # Column-level ALIGN as belt-and-suspenders for any non-Paragraph atoms
    for col_idx, align in enumerate(aligns):
        style_cmds.append(("ALIGN", (col_idx, 0), (col_idx, -1), align))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def _md_is_block_start(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if s.startswith("#") and re.match(r"^#{1,6}\s+", s):
        return True
    if s.startswith("```"):
        return True
    if re.fullmatch(r"[-_*]{3,}", s):
        return True
    if re.match(r"^[-*]\s+", s):
        return True
    if re.match(r"^\d+\.\s+", s):
        return True
    if s.startswith(">"):
        return True
    if s.startswith("|") and s.count("|") >= 2:
        return True
    if _media.is_image_line(s):
        return True
    return False


def _make_image_flowables(info: dict, styles: dict, images: dict) -> list:
    """Build ReportLab flowables for one markdown image line.

    Returns [Image, (caption), Spacer] on success, or a placeholder Paragraph
    when the image cannot be resolved — a broken image never aborts the PDF.
    """
    from reportlab.platypus import Image as RLImage, Paragraph, Spacer

    src = info["src"]
    path, reason = images.get(src, (None, "image was not resolved"))
    if not path:
        logger.warning("PDF image skipped (%s): %s", src, reason)
        safe = (reason or "unavailable").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return [
            Paragraph(f"<i>[image unavailable: {safe}]</i>", styles["quote"]),
            Spacer(1, 4),
        ]

    avail_w = styles.get("_avail_w", 450.0)
    avail_h = styles.get("_avail_h", 650.0)
    w, h = _media.fit_box(path, avail_w, avail_h, info.get("width"))

    out: list = []
    try:
        img = RLImage(path, width=w, height=h)
        img.hAlign = "CENTER"
        out.append(img)
    except Exception as e:
        logger.warning("PDF image render failed (%s): %s", src, e)
        return [
            Paragraph("<i>[image could not be rendered]</i>", styles["quote"]),
            Spacer(1, 4),
        ]

    alt = (info.get("alt") or "").strip()
    if alt:
        out.append(Spacer(1, 3))
        out.append(Paragraph(_md_inline_to_rl(alt), styles["caption"]))
    out.append(Spacer(1, 8))
    return out


def _md_to_rl_story(text: str, styles: dict, images: dict | None = None) -> list:
    """Parse markdown text into ReportLab flowables.

    ``images`` maps an image src (as written in the markdown) to
    ``(local_path | None, reason)`` from ``_media.resolve_image_map``.
    """
    from reportlab.platypus import (
        Paragraph,
        Spacer,
        Preformatted,
        ListFlowable,
        ListItem,
    )
    try:
        from reportlab.platypus.flowables import HRFlowable
    except ImportError:  # very old reportlab
        HRFlowable = None  # type: ignore

    story: list = []
    lines = (text or "").splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        s = line.strip()

        # Blank line — paragraph separator, just advance
        if not s:
            i += 1
            continue

        # Fenced code block
        if s.startswith("```"):
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            if i < n:
                i += 1  # skip closing fence
            story.append(Preformatted("\n".join(buf), styles["code"]))
            story.append(Spacer(1, 4))
            continue

        # Standalone image — ![alt](src) with optional {width=NN%}
        img_info = _media.parse_image_line(s)
        if img_info:
            story.extend(_make_image_flowables(img_info, styles, images or {}))
            i += 1
            continue

        # Horizontal rule
        if re.fullmatch(r"[-_*]{3,}", s):
            if HRFlowable is not None:
                story.append(HRFlowable(
                    width="100%", thickness=0.5, color="#999999",
                    spaceBefore=4, spaceAfter=6,
                ))
            i += 1
            continue

        # Heading
        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            level = min(len(m.group(1)), 4)
            style = styles.get(f"h{level}", styles["body"])
            story.append(Paragraph(_md_inline_to_rl(m.group(2).strip()), style))
            i += 1
            continue

        # Blockquote
        if s.startswith(">"):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            story.append(Paragraph(
                _md_inline_to_rl(" ".join(ql.strip() for ql in quote_lines)),
                styles["quote"],
            ))
            story.append(Spacer(1, 4))
            continue

        # Table (pipe-style markdown)
        if _md_is_table_row(line) and (i + 1) < n and _md_is_table_separator(lines[i + 1]):
            header = _split_table_row(line)
            separator_line = lines[i + 1]
            i += 2  # skip header + separator
            rows: list = []
            while i < n and _md_is_table_row(lines[i]):
                rows.append(_split_table_row(lines[i]))
                i += 1
            story.append(_make_md_table(header, rows, styles, separator_line))
            story.append(Spacer(1, 6))
            continue

        # Bullet list
        if re.match(r"^[-*]\s+", s):
            items: list[str] = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            list_items = [
                ListItem(Paragraph(_md_inline_to_rl(it.strip()), styles["body"]),
                         leftIndent=14)
                for it in items
            ]
            story.append(ListFlowable(
                list_items, bulletType="bullet", start="•",
                leftIndent=18, bulletFontSize=10,
            ))
            story.append(Spacer(1, 4))
            continue

        # Numbered list
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+\.\s+", "", lines[i]))
                i += 1
            list_items = [
                ListItem(Paragraph(_md_inline_to_rl(it.strip()), styles["body"]),
                         leftIndent=14)
                for it in items
            ]
            story.append(ListFlowable(
                list_items, bulletType="1", leftIndent=18, bulletFontSize=10,
            ))
            story.append(Spacer(1, 4))
            continue

        # Regular paragraph — collect until blank line or next block
        para_lines = [line]
        i += 1
        while i < n and lines[i].strip() and not _md_is_block_start(lines[i]):
            para_lines.append(lines[i])
            i += 1
        para_text = " ".join(pl.strip() for pl in para_lines)
        story.append(Paragraph(_md_inline_to_rl(para_text), styles["body"]))
        story.append(Spacer(1, 4))

    return story


def _make_pdf_from_text_platypus(
    out_path: str,
    title: str | None,
    text: str,
    pagesize,
    images: dict | None = None,
) -> None:
    # Lazy imports
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.units import cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

    doc = SimpleDocTemplate(
        out_path,
        pagesize=pagesize,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=title or "Document",
    )

    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "Body", parent=base["Normal"],
        fontName="Helvetica", fontSize=10.5, leading=14, spaceAfter=6,
    )
    h1 = ParagraphStyle(
        "H1", parent=base["Heading1"],
        fontName="Helvetica-Bold", fontSize=16, leading=20,
        spaceBefore=8, spaceAfter=8,
    )
    h2 = ParagraphStyle(
        "H2", parent=base["Heading2"],
        fontName="Helvetica-Bold", fontSize=13, leading=17,
        spaceBefore=6, spaceAfter=6,
    )
    h3 = ParagraphStyle(
        "H3", parent=base["Heading3"],
        fontName="Helvetica-Bold", fontSize=11.5, leading=15,
        spaceBefore=4, spaceAfter=4,
    )
    h4 = ParagraphStyle(
        "H4", parent=base["Heading4"],
        fontName="Helvetica-Bold", fontSize=10.5, leading=14,
        spaceBefore=4, spaceAfter=4,
    )
    code = ParagraphStyle(
        "Code", parent=base["Code"],
        fontName="Courier", fontSize=9, leading=12,
        leftIndent=8, rightIndent=8,
        backColor="#f3f3f3", borderPadding=4,
        spaceBefore=4, spaceAfter=4,
    )
    quote = ParagraphStyle(
        "Quote", parent=body,
        leftIndent=14, textColor="#555555",
        borderColor="#cccccc", borderWidth=0,
        spaceBefore=4, spaceAfter=4,
    )
    caption = ParagraphStyle(
        "Caption", parent=body,
        fontSize=9, leading=12, textColor="#666666",
        alignment=1,  # centered under the image
        spaceBefore=0, spaceAfter=0,
    )
    md_styles = {"body": body, "h1": h1, "h2": h2, "h3": h3, "h4": h4,
                 "code": code, "quote": quote, "caption": caption}
    # Printable area (points) — images are scaled to fit inside this box.
    md_styles["_avail_w"] = float(doc.width)
    md_styles["_avail_h"] = float(doc.height) * 0.85

    story = []
    if title:
        # Title is plain text — escape in case it contains < > &, no markdown.
        safe_title = (title.replace("&", "&amp;")
                            .replace("<", "&lt;")
                            .replace(">", "&gt;"))
        story.append(Paragraph(safe_title, h1))
        story.append(Spacer(1, 10))

    raw = (text or "").strip()
    if not raw:
        raw = "(empty)"

    story.extend(_md_to_rl_story(raw, md_styles, images))

    doc.build(story)


@dataclass
class _CmpRow:
    aspect: str
    syne_plus: str
    syne_minus: str
    openclaw_plus: str
    openclaw_minus: str


def _comparison_rows() -> list[_CmpRow]:
    # Concise but meaningful; intended for landscape table readability.
    return [
        _CmpRow(
            "Fokus",
            "Asisten self-host + ops-minded",
            "Lebih opinionated",
            "Produk/community-first, multi-platform",
            "Bisa terasa besar",
        ),
        _CmpRow(
            "Channel",
            "Telegram native + kontrol grup/user",
            "Telegram only, no other channels",
            "Signal, WhatsApp, Discord, Telegram, iMessage, IRC, Slack, Google Chat (dll)",
            "Kompleksitas integrasi",
        ),
        _CmpRow(
            "Memory",
            "PostgreSQL-native, persistent across restarts",
            "Fitur baru belum mature (observability/confidence)",
            "memU built-in + ekosistem plugin",
            "File-based + plugin, bukan native DB",
        ),
        _CmpRow(
            "LLM Providers",
            "Codex, Google, Together, OpenAI",
            "Jumlah provider lebih sedikit",
            "Banyak provider OOTB (Anthropic, OpenAI, Google, Groq, Together, dll)",
            "Konfigurasi bisa lebih ramai",
        ),
        _CmpRow(
            "Cost",
            "Bisa zero cost (via OAuth; tergantung use-case)",
            "Bisa tetap ada cost kalau pakai API berbayar",
            "Subscription-based (seringnya pakai Anthropic API key)",
            "Cost cenderung fixed/berulang",
        ),
        _CmpRow(
            "Maturity",
            "Masih berkembang, fokus stabilisasi core",
            "Fitur baru bisa berubah",
            "Lebih mature, komunitas aktif, update rutin",
            "Perubahan cepat bisa bikin breaking changes",
        ),
        _CmpRow(
            "Tools",
            "Ability/tooling modular",
            "Perlu governance izin",
            "Ecosystem skill luas",
            "Konsistensi bervariasi",
        ),
        _CmpRow(
            "OAuth/Ops",
            "Refresh hardened + status",
            "Maintenance provider",
            "UX onboarding kuat",
            "Ops detail bisa tersembunyi",
        ),
        _CmpRow(
            "Automation",
            "Scheduler once/interval/cron",
            "Risk spam jika salah",
            "Automasi via skill/integrasi",
            "Tidak selalu native",
        ),
        _CmpRow(
            "Deployment",
            "Ringan untuk VPS personal",
            "Butuh disiplin backup/config",
            "Onboarding komunitas",
            "Footprint/moving parts",
        ),
    ]


def _make_comparison_pdf(out_path: str, title: str | None = None) -> None:
    # Lazy imports
    from reportlab.lib.pagesizes import landscape, A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors

    pagesize = landscape(A4)

    doc = SimpleDocTemplate(
        out_path,
        pagesize=pagesize,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title=title or "Syne vs OpenClaw",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        spaceAfter=10,
    )
    cell = ParagraphStyle(
        "Cell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=12,
    )
    head = ParagraphStyle(
        "Head",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=12,
    )

    story: list[Any] = []
    story.append(Paragraph(title or "Perbandingan Syne vs OpenClaw", h1))
    story.append(Spacer(1, 6))

    # Build table data with Paragraph cells (wrap)
    data: list[list[Any]] = [
        [
            Paragraph("Aspek", head),
            Paragraph("Syne (+)", head),
            Paragraph("Syne (-)", head),
            Paragraph("OpenClaw (+)", head),
            Paragraph("OpenClaw (-)", head),
        ]
    ]

    for r in _comparison_rows():
        data.append(
            [
                Paragraph(r.aspect, cell),
                Paragraph(r.syne_plus, cell),
                Paragraph(r.syne_minus, cell),
                Paragraph(r.openclaw_plus, cell),
                Paragraph(r.openclaw_minus, cell),
            ]
        )

    # Column widths tuned for A4 landscape (in points). Total width ~ 770.
    col_widths = [80, 170, 170, 170, 170]
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.6, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFEFEF")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    story.append(tbl)
    doc.build(story)


# -----------------------------
# Ability implementation
# -----------------------------


class PdfAbility(Ability):
    name = "pdf"
    description = "Create and read PDFs from text, URL, or uploaded document."
    version = "1.7"
    # 0o660 — owner + family rw. No x bit → no consent gate (additive:
    # creates new PDF, never overwrites existing user files).
    permission = 0o440

    # Priority pre-processing: when user uploads a PDF, extract text automatically
    # so the LLM gets the content as text in the message context.
    priority = True

    # PDF input limits
    _MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB
    _MAX_TEXT_CHARS = 50_000  # ~12k tokens — safe for any LLM context + fast response

    # Page classification thresholds
    _VISION_MIN_TEXT_CHARS = 30  # below this → page treated as image-only
    _DRAWING_MIN_VECTORS = 20  # above this → page has technical drawing (CAD-like)
    _DRAWING_MAX_TEXT_CHARS = 800  # if also < this much text → drawing dominates
    _MIXED_MIN_IMAGE_COVER = 0.25  # text page whose embedded images cover >= this share → also vision
    # v1.23.92: a full-page image with only this much text is a scan with a
    # stamp or header layer (court filings, fax headers), not an OCR'd page.
    _FULLPAGE_SCAN_MAX_TEXT_CHARS = 200

    # Vision budget
    _VISION_MAX_PAGES = 10  # max pages to send to vision (cost/time guard)
    _VISION_DPI = 150  # render resolution — balance quality vs size
    _VISION_CONCURRENCY = 5  # parallel vision calls (avoid provider rate limit)
    # Per page, all retries included, counted from the moment the page gets a
    # vision slot (queue time is not counted). Default: 3 attempts x 120 s
    # (longest HTTP timeout in image_analysis, the Ollama driver) + retry delays.
    _VISION_PAGE_TIMEOUT = 400
    # Whole vision pass of one PDF (review v1.23.38-77: with only the per-page
    # limit a 10-page PDF could take ~12 min). Pages still running when it
    # ends get a "not read" note; finished pages are kept.
    _VISION_TOTAL_TIMEOUT = 600
    _VISION_RETRIES = 3  # attempts per page for transient errors (429/5xx/timeout)
    _VISION_RETRY_DELAY = 2.0  # seconds before the 2nd attempt, doubled after

    # Owner-tunable limits: abilities.config of 'pdf' (key -> attr, type, min, max, scale).
    # Set with update_ability(action='config', name='pdf', config='{"vision_max_pages": 20}').
    # Defaults are seeded into the DB by schema.sql (missing keys only), so a
    # key removed from the config comes back on the next `syne update`.
    # Keep schema.sql in sync when a default here changes.
    _CONFIG_KEYS = {
        "max_pdf_mb": ("_MAX_PDF_BYTES", int, 1, 200, 1024 * 1024),
        "max_text_chars": ("_MAX_TEXT_CHARS", int, 5_000, 500_000, 1),
        "vision_min_text_chars": ("_VISION_MIN_TEXT_CHARS", int, 0, 1_000, 1),
        "drawing_min_vectors": ("_DRAWING_MIN_VECTORS", int, 1, 10_000, 1),
        "drawing_max_text_chars": ("_DRAWING_MAX_TEXT_CHARS", int, 0, 100_000, 1),
        "mixed_min_image_cover": ("_MIXED_MIN_IMAGE_COVER", float, 0.0, 1.0, 1),
        "vision_max_pages": ("_VISION_MAX_PAGES", int, 0, 200, 1),
        "vision_dpi": ("_VISION_DPI", int, 72, 300, 1),
        "vision_concurrency": ("_VISION_CONCURRENCY", int, 1, 20, 1),
        "vision_page_timeout": ("_VISION_PAGE_TIMEOUT", int, 10, 3_600, 1),
        "vision_total_timeout": ("_VISION_TOTAL_TIMEOUT", int, 30, 7_200, 1),
        "vision_retries": ("_VISION_RETRIES", int, 1, 10, 1),
        "vision_retry_delay": ("_VISION_RETRY_DELAY", float, 0.0, 60.0, 1),
    }

    def _apply_config(self, config: dict | None) -> None:
        """Apply owner overrides from abilities.config onto this instance."""
        cfg = config if isinstance(config, dict) else {}
        for key in getattr(self, "_cfg_applied", set()):
            self.__dict__.pop(self._CONFIG_KEYS[key][0], None)
        applied: set[str] = set()
        for key, (attr, typ, lo, hi, scale) in self._CONFIG_KEYS.items():
            if key not in cfg:
                continue
            raw = cfg[key]
            try:
                if isinstance(raw, bool):
                    raise TypeError("bool")
                val = typ(raw)
                if val != val:  # NaN passes both range checks below
                    raise ValueError("nan")
            except (TypeError, ValueError, OverflowError):
                logger.warning(f"pdf config {key}={raw!r} is not {typ.__name__}; using default")
                continue
            if val < lo or val > hi:
                clamped = min(max(val, lo), hi)
                logger.warning(f"pdf config {key}={val} out of range {lo}-{hi}; using {clamped}")
                val = clamped
            setattr(self, attr, val * scale if scale != 1 else val)
            applied.add(key)
        self._cfg_applied = applied

    async def _load_config_from_db(self) -> dict:
        try:
            import json
            from ..db.connection import get_connection
            async with get_connection() as conn:
                row = await conn.fetchrow("SELECT config FROM abilities WHERE name = $1", "pdf")
                if row and row["config"]:
                    c = row["config"]
                    return json.loads(c) if isinstance(c, str) else dict(c)
        except Exception as e:
            logger.debug(f"pdf: could not load config from DB: {e}")
        return {}

    # Prompts (specialized per page type)
    _PROMPT_OCR = (
        "Transcribe ALL visible text in this PDF page verbatim, top-to-bottom. "
        "Tables: transcribe every row and every cell, do not skip rows. "
        "Do NOT summarize, do NOT describe what the document is about, "
        "do NOT write things like 'the table lists ...'. Output the text itself. "
        "Only for a pure picture without text, give a one-line description."
    )
    _PROMPT_DRAWING = (
        "This page contains a technical/architectural drawing (CAD, blueprint, floor plan, schematic). "
        "Read and report ALL of the following that are visible: "
        "dimensions and measurements (with units), scale notation, "
        "labels for rooms / parts / sections, "
        "overall dimensions of the structure, layout description "
        "(how rooms/parts are arranged relative to each other), "
        "any annotations, notes, or revision marks. "
        "Be precise with numbers. List items, do not narrate."
    )

    def handles_input_type(self, input_type: str) -> bool:
        return input_type == "document"

    async def pre_process(
        self, input_type: str, input_data: dict, user_prompt: str,
        config: dict | None = None,
    ) -> str | None:
        """Extract text from an uploaded PDF document.

        Returns the extracted text (with page-count header) so the LLM can
        process the PDF content as plain text. Returns None only for non-PDF
        input; any failure raises and is shown to the user as-is.
        """
        mime = (input_data.get("mime_type") or "").lower()
        filename = input_data.get("filename") or ""
        # Only handle PDFs — let other docs fall through
        if "pdf" not in mime and not filename.lower().endswith(".pdf"):
            return None
        self._apply_config(config)

        # Channels hand over either base64 or a saved file path (WhatsApp and
        # Discord store large files on disk), same contract as office.
        b64 = input_data.get("base64", "")
        path = input_data.get("path", "")
        if not b64 and not path:
            raise ValueError(f"PDF '{filename}' has no data")

        try:
            if b64:
                import base64
                content = base64.b64decode(b64)
            else:
                # Check the size on disk first: a huge file must not be read
                # into memory just to be refused afterwards.
                import os as _os
                _size = _os.path.getsize(path)
                if _size > self._MAX_PDF_BYTES:
                    return f"[PDF too large: {_size / 1024 / 1024:.1f} MB, max {self._MAX_PDF_BYTES // 1024 // 1024} MB]"
                with open(path, "rb") as f:
                    content = f.read()
        except Exception as e:
            logger.warning(f"PDF pre_process: read failed: {e}")
            raise

        if len(content) > self._MAX_PDF_BYTES:
            return f"[PDF too large: {len(content) / 1024 / 1024:.1f} MB, max {self._MAX_PDF_BYTES // 1024 // 1024} MB]"

        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.warning("PDF pre_process: PyMuPDF (fitz) not installed")
            raise

        try:
            doc = fitz.open(stream=content, filetype="pdf")
            pages = doc.page_count

            # Phase 1: extract text + classify each page
            # Page modes: "text" (text-only), "image" (no text, vision OCR),
            # "drawing" (has text + many vectors → text + vision drawing prompt)
            per_page_text: list[str] = []
            per_page_mode: list[str] = []
            per_page_vector_count: list[int] = []
            for i in range(pages):
                page = doc.load_page(i)
                t = page.get_text("text").strip()
                per_page_text.append(t)

                # Count vector drawing elements (cheap call)
                vec_count = 0
                try:
                    vec_count = len(page.get_drawings())
                except Exception:
                    pass
                per_page_vector_count.append(vec_count)

                # Share of the page covered by embedded raster images
                # (scanned tables, screenshots, photos of text).
                img_cover = 0.0
                full_page_img = False
                try:
                    page_area = page.rect.get_area() or 1.0
                    for info in page.get_image_info():
                        r = fitz.Rect(info["bbox"]) & page.rect
                        # A full-page image under a text layer is a slide
                        # background, letterhead or a scan already OCR'd:
                        # the text is there, vision adds cost only.
                        if r.is_empty:
                            continue
                        if r.get_area() < 0.9 * page_area:
                            img_cover += r.get_area()
                        else:
                            full_page_img = True
                    img_cover = min(img_cover / page_area, 1.0)
                except Exception:
                    pass

                # Classify
                if len(t) < self._VISION_MIN_TEXT_CHARS:
                    per_page_mode.append("image")  # image-only → OCR
                elif vec_count >= self._DRAWING_MIN_VECTORS and len(t) < self._DRAWING_MAX_TEXT_CHARS:
                    per_page_mode.append("drawing")  # technical drawing → text + vision
                elif img_cover >= self._MIXED_MIN_IMAGE_COVER or (
                        full_page_img and len(t) < self._FULLPAGE_SCAN_MAX_TEXT_CHARS):
                    per_page_mode.append("mixed")  # text + large image → text + vision OCR
                else:
                    per_page_mode.append("text")  # regular text page

            # Phase 2: vision processing for image + drawing pages (within budget)
            # Prioritize: drawing pages by vector count desc, then image pages
            drawing_idx = [i for i, m in enumerate(per_page_mode) if m == "drawing"]
            image_idx = [i for i, m in enumerate(per_page_mode) if m == "image"]
            mixed_idx = [i for i, m in enumerate(per_page_mode) if m == "mixed"]
            drawing_idx.sort(key=lambda i: per_page_vector_count[i], reverse=True)
            vision_queue: list[tuple[int, str]] = [(i, "drawing") for i in drawing_idx] + \
                                                  [(i, "image") for i in image_idx] + \
                                                  [(i, "mixed") for i in mixed_idx]
            vision_budget = vision_queue[: self._VISION_MAX_PAGES]
            vision_skipped = len(vision_queue) - len(vision_budget)

            per_page_vision: dict[int, str] = {}
            vision_used = 0
            if vision_budget:
                per_page_vision = await self._describe_pages_via_vision(
                    doc, vision_budget, hint=user_prompt or "",
                    partial_ok=bool(input_data.get("vision_partial_ok")),
                    image_dir=input_data.get("page_image_dir") or "",
                )
                vision_used = sum(
                    1 for v in per_page_vision.values()
                    if v and not v.startswith("[Vision failed")
                )

            doc.close()

            # Build final text: text + [Drawing/Vision] block per page
            parts = []
            for i in range(pages):
                t = per_page_text[i]
                v = per_page_vision.get(i, "")
                mode = per_page_mode[i]
                section = []
                if t.strip():
                    section.append(t)
                if v.strip():
                    label = {
                        "drawing": "Drawing",
                        "mixed": "Vision OCR (page has images)",
                    }.get(mode, "Vision OCR")
                    section.append(f"[{label}]\n{v}")
                if section:
                    parts.append(f"--- Page {i + 1} ---\n" + "\n\n".join(section))
            full_text = "\n\n".join(parts)
        except Exception as e:
            logger.warning(f"PDF pre_process: extraction failed: {e}")
            raise

        if not full_text.strip():
            return f"[PDF '{filename or 'document.pdf'}' ({pages} pages): no extractable text]"

        truncated = ""
        if len(full_text) > self._MAX_TEXT_CHARS:
            full_text = full_text[: self._MAX_TEXT_CHARS]
            truncated = f"\n\n[... truncated at {self._MAX_TEXT_CHARS} chars]"

        # Header with stats
        n_text = sum(1 for m in per_page_mode if m == "text")
        n_drawing = sum(1 for m in per_page_mode if m == "drawing")
        n_image = sum(1 for m in per_page_mode if m == "image")
        n_mixed = sum(1 for m in per_page_mode if m == "mixed")
        stats = [f"{pages} pages", f"{len(full_text)} chars"]
        if n_text:
            stats.append(f"{n_text} text")
        if n_drawing:
            stats.append(f"{n_drawing} drawing")
        if n_image:
            stats.append(f"{n_image} image")
        if n_mixed:
            stats.append(f"{n_mixed} text+image")
        if vision_used:
            stats.append(f"{vision_used} via vision")
        if vision_skipped:
            stats.append(f"{vision_skipped} skipped (vision limit {self._VISION_MAX_PAGES})")
        header = f"PDF: {filename or 'document.pdf'} ({', '.join(stats)})"
        _img_dir = input_data.get("page_image_dir") or ""
        if _img_dir and vision_budget:
            header += (
                f"\nPage images: {_img_dir}/page<N>.png "
                "(read one closer: image_analysis(image_path=...))"
            )
        return f"{header}\n\n{full_text}{truncated}"

    async def _describe_pages_via_vision(
        self, doc, page_jobs: list[tuple[int, str]], hint: str = "",
        partial_ok: bool = False, image_dir: str = "",
    ) -> dict[int, str]:
        """Render PDF pages as images and send to image_analysis ability in parallel.

        Args:
            doc: open fitz Document
            page_jobs: list of (page_index, mode) where mode is "drawing" or "image"
                       (selects the vision prompt).

        Returns dict {page_index: description}. Raises if any page fails.
        Bounded by _VISION_CONCURRENCY (parallelism) + _VISION_PAGE_TIMEOUT per page.
        """
        import base64 as _b64
        from .image_analysis import ImageAnalysisAbility

        ia = ImageAnalysisAbility()

        # Pre-render all images sequentially (CPU-bound, fast)
        import fitz
        rendered: list[tuple[int, str, str]] = []  # (page_index, mode, image_b64)
        for idx, mode in page_jobs:
            try:
                page = doc.load_page(idx)
                zoom = self._VISION_DPI / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                img_bytes = pix.tobytes("png")
                if image_dir:
                    try:
                        with open(os.path.join(image_dir, f"page{idx + 1}.png"), "wb") as fh:
                            fh.write(img_bytes)
                    except OSError:
                        pass
                img_b64 = _b64.b64encode(img_bytes).decode("ascii")
                rendered.append((idx, mode, img_b64))
            except Exception as e:
                raise RuntimeError(f"PDF page {idx + 1} render failed: {e}") from e

        # Parallel vision calls with concurrency cap
        sem = asyncio.Semaphore(self._VISION_CONCURRENCY)

        hint = (hint or "").strip()[:500]

        def _transient(err: str) -> bool:
            return bool(re.search(
                r"HTTP (429|5\d\d)|timeout|timed out|unavailable|overloaded|rate limit",
                err or "", re.IGNORECASE,
            ))

        async def _attempts(idx: int, prompt: str, img_b64: str) -> tuple[int, str | None, str | None]:
            err = "empty vision result"
            for attempt in range(self._VISION_RETRIES):
                try:
                    result = await ia.execute(
                        params={
                            "image_base64": img_b64,
                            "mime_type": "image/png",
                            "prompt": prompt,
                        },
                        context={},
                    )
                    if result.get("success") and result.get("result"):
                        return idx, str(result["result"]).strip(), None
                    err = result.get("error") or "empty vision result"
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                if attempt == self._VISION_RETRIES - 1 or not _transient(err):
                    break
                logger.info(f"PDF vision page {idx + 1}: {err[:120]}; retry {attempt + 2}")
                await asyncio.sleep(self._VISION_RETRY_DELAY * (2 ** attempt))
            return idx, None, err

        async def _one(idx: int, mode: str, img_b64: str) -> tuple[int, str | None, str | None]:
            prompt = self._PROMPT_DRAWING if mode == "drawing" else self._PROMPT_OCR
            if hint:
                prompt += (
                    f"\n\nThe reader is looking for: {hint}\n"
                    "Transcribe every part related to that in full."
                )
            # The time limit is per page and starts once the page has a slot:
            # queued pages are not penalised, and one slow page can no longer
            # throw away pages that already succeeded.
            async with sem:
                try:
                    return await asyncio.wait_for(
                        _attempts(idx, prompt, img_b64),
                        timeout=self._VISION_PAGE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    return idx, None, f"timed out after {self._VISION_PAGE_TIMEOUT}s"

        tasks = [asyncio.ensure_future(_one(idx, mode, b64)) for idx, mode, b64 in rendered]
        try:
            done, pending = await asyncio.wait(tasks, timeout=self._VISION_TOTAL_TIMEOUT)
        except asyncio.CancelledError:
            # v1.23.93: asyncio.wait does not cancel its tasks; a cancelled
            # turn left up to 10 vision calls running (and billed).
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        outputs = []
        for t, (idx, _mode, _b64) in zip(tasks, rendered):
            if t in done and not t.cancelled() and t.exception() is None:
                outputs.append(t.result())
            else:
                outputs.append((idx, None,
                                f"not read: PDF vision time limit ({self._VISION_TOTAL_TIMEOUT}s)"))
        mode_of = dict(page_jobs)
        errors = [
            f"page {idx + 1}: {err}" for idx, _desc, err in outputs
            if err and mode_of.get(idx) != "mixed"
        ]
        # An upload fails only when no page got through (review v1.23.38-77:
        # one bad scanned page used to fail the whole PDF); a stored PDF
        # (partial_ok) never does. Failed pages carry a note below.
        if errors and not partial_ok and not any(desc for _i, desc, _e in outputs):
            raise RuntimeError("PDF vision failed — " + "; ".join(errors))
        out = {idx: desc for idx, desc, _err in outputs if desc}
        for idx, _desc, err in outputs:
            if err:
                note = f"[Vision failed after retries: {err}]"
                if image_dir:
                    page_png = os.path.join(image_dir, f"page{idx + 1}.png")
                    note += f" Page image saved: {page_png} (read it with image_analysis(image_path=...))"
                out[idx] = note
        return out

    # pip package name → import name mapping
    _DEPS = {
        "reportlab": "reportlab",
        "readability-lxml": "readability",
        "beautifulsoup4": "bs4",
        "PyMuPDF": "fitz",
    }

    async def ensure_dependencies(self) -> tuple[bool, str]:
        """Install PDF dependencies (reportlab, readability-lxml, beautifulsoup4, PyMuPDF)."""
        missing_pkgs = []
        for pip_name, import_name in self._DEPS.items():
            try:
                __import__(import_name)
            except ImportError:
                missing_pkgs.append(pip_name)

        if not missing_pkgs:
            return True, ""

        logger.info(f"Installing PDF deps: {', '.join(missing_pkgs)}")
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "pip", "install", *missing_pkgs,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=1800)
        except asyncio.TimeoutError:
            return False, f"Installation timed out after 30 minutes. Try installing manually:\n  pip install {' '.join(missing_pkgs)}"
        if proc.returncode != 0:
            err = stderr.decode().strip()
            return False, f"Failed to install PDF deps: {err}"

        return True, f"Installed: {', '.join(missing_pkgs)}"

    def get_schema(self) -> dict:
        return {
            "name": "pdf",
            "description": "Create/read PDFs from text or URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "make_from_text",
                            "make_from_url",
                            "read_from_url",
                            "read_from_base64",
                            "make_comparison",
                        ],
                    },
                    "title": {"type": "string"},
                    "text": {
                        "type": "string",
                        "description": (
                            "Body text (markdown-ish) for make_from_text. "
                            "Embed images on their own line with "
                            "![Caption](source) where source is a filename in "
                            "workspace/ (e.g. photo.jpg), an https:// URL, or a "
                            "data:image/...;base64 URI. Optional size: "
                            "![Caption](photo.jpg){width=60%}."
                        ),
                    },
                    "syntax": {
                        "type": "string",
                        "enum": ["markdown", "whatsapp"],
                        "description": (
                            "Inline markup of `text` for make_from_text. 'markdown' "
                            "(default): **bold**, *italic* or _italic_, ~~strike~~, "
                            "nesting allowed. 'whatsapp': *bold*, _italic_, ~strike~ "
                            "- use when the text was copied from a WhatsApp chat."
                        ),
                    },
                    "url": {"type": "string"},
                    "pdf_base64": {"type": "string", "description": "Base64-encoded PDF (for read_from_base64)"},
                    "path": {"type": "string", "description": "read_from_base64 in a node CLI session, instead of pdf_base64: path of the PDF on the user's machine"},
                    "prompt": {"type": "string", "description": "For read_from_base64: what to look for; scanned pages are transcribed with this in focus"},
                    "out_name": {"type": "string"},
                    "timeout_s": {"type": "integer", "default": 20},
                    "verify_ssl": {"type": "boolean", "default": True},
                },
                "required": ["action"],
            },
        }



    def get_guide(self, enabled: bool, config: dict) -> str:
        if not enabled:
            return (
                "- Status: **disabled**\n"
                "- Enable: `update_ability(action='enable', name='pdf')`"
            )

        # Dependency check kept lightweight (imports only, no heavy work)
        missing = []
        for mod in ("reportlab", "readability", "bs4", "fitz"):
            try:
                __import__(mod)
            except Exception:
                missing.append(mod)

        if missing:
            return (
                f"- Status: **not ready** (missing deps: {', '.join(missing)})\n"
                "- Use after deps installed: `pdf(action='make_from_text', title='...', text='...')`\n"
                "- Note: `read_from_url` requires PyMuPDF (`fitz`)"
            )

        return (
            "- Status: **ready**\n"
            "- Auto-extracts text from PDFs uploaded by users (priority pre-process)\n"
            "- Make from text: `pdf(action='make_from_text', title='...', text='...')`\n"
            "- Text copied from WhatsApp (*bold* _italic_ ~strike~): add `syntax='whatsapp'`\n"
            "- Embed image (own line): `![Caption](photo.jpg)` — file in workspace/, "
            "https:// URL, or data: URI. Size: `{width=60%}`\n"
            "- Make from URL: `pdf(action='make_from_url', url='https://...', out_name='file.pdf')`\n"
            "- Read PDF URL: `pdf(action='read_from_url', url='https://.../file.pdf')`\n"
            "- Read PDF base64: `pdf(action='read_from_base64', pdf_base64='...')`\n"
            "- Comparison PDF: `pdf(action='make_comparison', title='...')`\n"
            "- Reading limits (owner): `update_ability(action='config', name='pdf', "
            "config='{\"vision_max_pages\": 20}')`. Keys: "
            + ", ".join(self._CONFIG_KEYS) + ". Defaults are seeded by schema.sql."
        )


    async def execute(self, params: dict, context: dict) -> dict:
        action = (params.get("action") or "").strip()
        title = params.get("title")
        text = params.get("text")
        url = params.get("url")
        out_name = params.get("out_name")
        timeout_s = int(params.get("timeout_s") or 20)
        verify_ssl = bool(params.get("verify_ssl") if params.get("verify_ssl") is not None else True)

        session_id = str(context.get("session_id") or "")
        out_dir = self.get_output_dir(session_id=session_id)
        os.makedirs(out_dir, exist_ok=True)

        try:
            if action == "make_from_text":
                from reportlab.lib.pagesizes import A4

                name = _ensure_pdf_ext(_safe_filename(out_name or title or f"text_{_now_ts()}"))
                out_path = self.output_path(out_dir, name)
                body = text or ""
                syntax = _inline_md.normalize_syntax(params.get("syntax"))
                # Resolve embedded ![alt](src) images before the (sync) build.
                images = await _media.resolve_image_map(_media.collect_image_srcs(body))
                with _inline_md.syntax_scope(syntax):
                    _make_pdf_from_text_platypus(
                        out_path, title, body, pagesize=A4, images=images
                    )
                result = {"file_path": out_path}
                embedded = sum(1 for pth, _ in images.values() if pth)
                if images:
                    result["images_embedded"] = embedded
                    failed = {s: r for s, (pth, r) in images.items() if not pth}
                    if failed:
                        result["images_failed"] = failed
                return {"success": True, "result": result, "media": out_path}

            if action == "make_from_url":
                if not url:
                    raise ValueError("url is required")

                content, ctype = _download(url, timeout_s=timeout_s, verify_ssl=verify_ssl)

                # If it's already a PDF, just save it
                if ctype == "application/pdf" or url.lower().endswith(".pdf"):
                    name = _ensure_pdf_ext(_safe_filename(out_name or title or f"download_{_now_ts()}"))
                    out_path = self.output_path(out_dir, name)
                    with open(out_path, "wb") as f:
                        f.write(content)
                    return {"success": True, "result": {"file_path": out_path, "source": "pdf"}, "media": out_path}

                # Otherwise treat as HTML and create PDF from extracted readable text
                from reportlab.lib.pagesizes import A4

                extracted = _extract_readable_text_from_html(content)
                name = _ensure_pdf_ext(_safe_filename(out_name or title or f"url_{_now_ts()}"))
                out_path = self.output_path(out_dir, name)
                # Put URL on top for traceability
                combined = f"Source URL:\n{url}\n\n" + (extracted or "")
                _make_pdf_from_text_platypus(out_path, title or "From URL", combined, pagesize=A4)
                return {"success": True, "result": {"file_path": out_path, "source": "html"}, "media": out_path}

            if action == "read_from_url":
                if not url:
                    raise ValueError("url is required")

                content, ctype = _download(url, timeout_s=timeout_s, verify_ssl=verify_ssl)
                if not (ctype == "application/pdf" or url.lower().endswith(".pdf")):
                    raise ValueError(f"URL does not look like a PDF (content-type={ctype})")

                # Extract text
                import fitz  # PyMuPDF

                doc = fitz.open(stream=content, filetype="pdf")
                texts = []
                for i in range(doc.page_count):
                    page = doc.load_page(i)
                    texts.append(page.get_text("text").strip())
                full_text = "\n\n".join([t for t in texts if t])

                return {
                    "success": True,
                    "result": {
                        "page_count": doc.page_count,
                        "text": full_text,
                    },
                }

            if action == "read_from_base64":
                pdf_b64 = params.get("pdf_base64") or ""
                if not pdf_b64 and params.get("path"):  # v1.24.70: file on the user's machine
                    import base64 as _b64p
                    pdf_b64 = _b64p.b64encode(self.read_local_file(params["path"])).decode("ascii")
                    params = {**params, "filename": params.get("filename") or os.path.basename(params["path"])}
                if not pdf_b64:
                    raise ValueError("pdf_base64 or path is required")
                cfg = context.get("config")
                if cfg is None:
                    cfg = await self._load_config_from_db()
                self._apply_config(cfg)
                import base64
                content = base64.b64decode(pdf_b64)
                if len(content) > self._MAX_PDF_BYTES:
                    raise ValueError(f"PDF too large: {len(content)} bytes")

                import fitz  # PyMuPDF
                doc = fitz.open(stream=content, filetype="pdf")
                pages = doc.page_count
                doc.close()

                # Same pipeline as an uploaded PDF: text per page, plus vision
                # for scanned (image-only) pages and technical drawings.
                # Without this, a scanned PDF stored in memory read as empty.
                filename = params.get("filename") or "document.pdf"
                # Stored PDFs: one bad page must not hide the others, and the
                # rendered pages stay on disk so a page can be re-read closer.
                image_dir = ""
                try:
                    stem = _safe_filename(os.path.splitext(filename)[0]) or "pdf"
                    # v1.24.72: on a node they stay on the user's machine
                    # until the CLI closes
                    image_dir = self.node_temp_dir(f"pdfpages_{stem}") if self.node_dir else os.path.join(
                        _get_workspace_root(), "temp",
                        # v1.23.93: the session is in the name, so only that
                        # session (or the owner) can read the pages back.
                        f"pdfpages_s{_session_tag(context)}_{stem}_{_now_ts()}"
                    )
                    os.makedirs(image_dir, exist_ok=True)
                except Exception:
                    image_dir = ""
                full_text = await self.pre_process(
                    "document",
                    {
                        "base64": pdf_b64, "filename": filename,
                        "mime_type": "application/pdf",
                        "vision_partial_ok": True, "page_image_dir": image_dir,
                    },
                    params.get("prompt") or "",
                    config=cfg,
                ) or ""
                truncated = "[... truncated at" in full_text

                return {
                    "success": True,
                    "result": {
                        "page_count": pages,
                        "text": full_text,
                        "truncated": truncated,
                    },
                }

            if action == "make_comparison":
                name = _ensure_pdf_ext(_safe_filename(out_name or title or f"syne_vs_openclaw_{_now_ts()}"))
                out_path = self.output_path(out_dir, name)
                _make_comparison_pdf(out_path, title=title)
                return {"success": True, "result": {"file_path": out_path}, "media": out_path}

            raise ValueError(f"Unknown action: {action}")

        except Exception as e:
            return {"success": False, "error": str(e)}


# v1.24.71: scanned pages are read by the vision model through the server
PdfAbility.needs_relay = True
