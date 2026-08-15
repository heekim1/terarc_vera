"""Render chat message markdown (especially tables) for room exports."""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


# ReportLab Helvetica cannot draw Hangul/Han — register a Unicode font once.
_EXPORT_PDF_FONT: Optional[str] = None
_EXPORT_PDF_FONT_BOLD: Optional[str] = None

_CJK_TTF_CANDIDATES = (
    # Override via env for custom deploys.
    # Common Linux (fonts-noto-cjk)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansCJKkr-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    # macOS — broad Unicode coverage for KO + ZH + Latin
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
)


@dataclass(frozen=True)
class _TextBlock:
    lines: List[str]


@dataclass(frozen=True)
class _TableBlock:
    header: List[str]
    rows: List[List[str]]


ExportBlock = _TextBlock | _TableBlock


def _cjk_font_search_paths() -> List[str]:
    paths: List[str] = []
    env_path = (os.getenv("CHAT_EXPORT_PDF_FONT") or "").strip()
    if env_path:
        paths.append(env_path)
    paths.extend(_CJK_TTF_CANDIDATES)
    return paths


def ensure_export_pdf_fonts() -> Tuple[str, str]:
    """
    Register a Unicode-capable font for chat PDF export.

    Helvetica (ReportLab default) replaces Hangul/Han with blanks/garbage.
    Prefer a system TTF/OTF/TTC (Noto CJK, Arial Unicode); fall back to
    ReportLab Asian CID fonts (Korean or Chinese) when no TTF is available.
    """
    global _EXPORT_PDF_FONT, _EXPORT_PDF_FONT_BOLD
    if _EXPORT_PDF_FONT and _EXPORT_PDF_FONT_BOLD:
        return _EXPORT_PDF_FONT, _EXPORT_PDF_FONT_BOLD

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    family = "PredSciExportCJK"
    for path in _cjk_font_search_paths():
        if not path or not os.path.isfile(path):
            continue
        try:
            # TTC collections: try subfontIndex 0 (usually SC/regular).
            if path.lower().endswith(".ttc"):
                pdfmetrics.registerFont(TTFont(family, path, subfontIndex=0))
            else:
                pdfmetrics.registerFont(TTFont(family, path))
            pdfmetrics.registerFontFamily(
                family,
                normal=family,
                bold=family,
                italic=family,
                boldItalic=family,
            )
            _EXPORT_PDF_FONT = family
            _EXPORT_PDF_FONT_BOLD = family
            return _EXPORT_PDF_FONT, _EXPORT_PDF_FONT_BOLD
        except Exception:
            continue

    # Built-in Asian fonts (no external file). Prefer Korean CID when Hangul
    # is common; STSong covers Simplified Chinese. Register both for callers
    # that may switch; default to Korean for mixed/unknown exports.
    for cid_name in ("HYSMyeongJo-Medium", "STSong-Light"):
        try:
            pdfmetrics.registerFont(UnicodeCIDFont(cid_name))
        except Exception:
            continue
    if "HYSMyeongJo-Medium" in pdfmetrics.getRegisteredFontNames():
        _EXPORT_PDF_FONT = "HYSMyeongJo-Medium"
        _EXPORT_PDF_FONT_BOLD = "HYSMyeongJo-Medium"
    elif "STSong-Light" in pdfmetrics.getRegisteredFontNames():
        _EXPORT_PDF_FONT = "STSong-Light"
        _EXPORT_PDF_FONT_BOLD = "STSong-Light"
    else:
        _EXPORT_PDF_FONT = "Helvetica"
        _EXPORT_PDF_FONT_BOLD = "Helvetica-Bold"
    return _EXPORT_PDF_FONT, _EXPORT_PDF_FONT_BOLD


def pick_export_pdf_fonts_for_text(text: str) -> Tuple[str, str]:
    """Choose CID fallback by script when no broad TTF was registered."""
    normal, bold = ensure_export_pdf_fonts()
    if normal not in ("HYSMyeongJo-Medium", "STSong-Light"):
        return normal, bold
    # Broad TTF unavailable — pick CID by dominant CJK script.
    has_hangul = bool(re.search(r"[\uac00-\ud7a3]", text or ""))
    has_han = bool(re.search(r"[\u4e00-\u9fff]", text or ""))
    from reportlab.pdfbase import pdfmetrics

    names = set(pdfmetrics.getRegisteredFontNames())
    if has_hangul and "HYSMyeongJo-Medium" in names:
        return "HYSMyeongJo-Medium", "HYSMyeongJo-Medium"
    if has_han and "STSong-Light" in names:
        return "STSong-Light", "STSong-Light"
    return normal, bold


def configure_export_pdf_styles(styles: Any, text: str = "") -> Tuple[str, str]:
    """Rewrite SampleStyleSheet fontNames to a Unicode-capable family."""
    normal, bold = pick_export_pdf_fonts_for_text(text)
    for style_name in list(getattr(styles, "byName", {}) or {}):
        try:
            style = styles[style_name]
        except Exception:
            continue
        current = str(getattr(style, "fontName", "") or "")
        if "Bold" in current or style_name in {
            "Title",
            "Heading1",
            "Heading2",
            "Heading3",
            "Heading4",
            "Heading5",
            "Heading6",
        }:
            style.fontName = bold
        else:
            style.fontName = normal
    return normal, bold


def _is_markdown_table_row(line: str) -> bool:
    t = line.strip()
    if not t or "|" not in t:
        return False
    return t.startswith("|") or t.endswith("|") or len(t.split("|")) >= 2


def _parse_markdown_table_row(line: str) -> List[str]:
    t = line.strip()
    if t.startswith("|"):
        t = t[1:]
    if t.endswith("|"):
        t = t[:-1]
    return [cell.strip() for cell in t.split("|")]


def _is_markdown_table_separator(line: str) -> bool:
    cells = _parse_markdown_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def split_export_blocks(content: str) -> List[ExportBlock]:
    from charts.chart_spec import extract_chart_specs_from_markdown

    # Replace ```chart fences with a short title marker; keep following markdown tables.
    cleaned, _charts = extract_chart_specs_from_markdown(content or "")
    lines = cleaned.splitlines()
    blocks: List[ExportBlock] = []
    text_buffer: List[str] = []
    i = 0

    def flush_text() -> None:
        nonlocal text_buffer
        if text_buffer:
            blocks.append(_TextBlock(lines=list(text_buffer)))
            text_buffer = []

    while i < len(lines):
        line = lines[i]
        if not _is_markdown_table_row(line):
            text_buffer.append(line)
            i += 1
            continue

        table_lines = [line]
        j = i + 1
        while j < len(lines) and _is_markdown_table_row(lines[j]):
            table_lines.append(lines[j])
            j += 1

        if len(table_lines) >= 2:
            flush_text()
            header = _parse_markdown_table_row(table_lines[0])
            data_start = 2 if len(table_lines) > 1 and _is_markdown_table_separator(table_lines[1]) else 1
            rows = [_parse_markdown_table_row(row_line) for row_line in table_lines[data_start:]]
            blocks.append(_TableBlock(header=header, rows=rows))
            i = j
            continue

        text_buffer.append(line)
        i += 1

    flush_text()
    return blocks


def _normalize_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> tuple[List[str], List[List[str]]]:
    col_count = max(len(header), *(len(row) for row in rows), 1)
    norm_header = [str(header[i]) if i < len(header) else "" for i in range(col_count)]
    norm_rows = [
        [str(row[i]) if i < len(row) else "" for i in range(col_count)]
        for row in rows
    ]
    return norm_header, norm_rows


def _safe_href(url: str) -> str | None:
    u = (url or "").strip()
    if not u:
        return None
    if u.startswith("/source-file"):
        return html.escape(u, quote=True)
    if u.startswith("http://") or u.startswith("https://"):
        return html.escape(u, quote=True)
    return None


_INLINE_MD_PATTERN = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|_[^_]+_|`[^`]+`|\[[^\]]+\]\([^)]+\))"
)

_SOURCES_HDR_CORE = r"📚\s*(?:\*\*)?\s*sources?\s*(?:\*\*)?\s*:+\s*(?:\*\*)?\s*"
_SOURCES_HDR_LINE = re.compile(rf"^\s*{_SOURCES_HDR_CORE}$", re.IGNORECASE)


def _inline_md_to_html(text: str) -> str:
    raw = text or ""
    if not raw:
        return ""

    parts: List[str] = []
    last = 0
    for m in _INLINE_MD_PATTERN.finditer(raw):
        if m.start() > last:
            parts.append(html.escape(raw[last : m.start()]))
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            parts.append(f"<strong>{html.escape(token[2:-2])}</strong>")
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            parts.append(f"<em>{html.escape(token[1:-1])}</em>")
        elif token.startswith("_") and token.endswith("_") and len(token) > 2:
            parts.append(f"<em>{html.escape(token[1:-1])}</em>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(f"<code>{html.escape(token[1:-1])}</code>")
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            label_end = token.index("](")
            label = token[1:label_end]
            href = token[label_end + 2 : -1]
            safe = _safe_href(href)
            if safe:
                parts.append(
                    f'<a href="{safe}" target="_blank" rel="noreferrer">{html.escape(label)}</a>'
                )
            else:
                parts.append(html.escape(token))
        else:
            parts.append(html.escape(token))
        last = m.end()
    if last < len(raw):
        parts.append(html.escape(raw[last:]))
    return "".join(parts)


def _inline_md_to_pdf_markup(text: str) -> str:
    """ReportLab Paragraph markup for inline markdown."""
    raw = text or ""
    if not raw:
        return ""

    parts: List[str] = []
    last = 0
    for m in _INLINE_MD_PATTERN.finditer(raw):
        if m.start() > last:
            parts.append(html.escape(raw[last : m.start()]))
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            parts.append(f"<b>{html.escape(token[2:-2])}</b>")
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            parts.append(f"<i>{html.escape(token[1:-1])}</i>")
        elif token.startswith("_") and token.endswith("_") and len(token) > 2:
            parts.append(f"<i>{html.escape(token[1:-1])}</i>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(
                f'<font face="Courier">{html.escape(token[1:-1])}</font>'
            )
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            label_end = token.index("](")
            label = token[1:label_end]
            href = token[label_end + 2 : -1]
            safe = _safe_href(href)
            if safe:
                parts.append(
                    f'<a href="{safe}" color="blue">{html.escape(label)}</a>'
                )
            else:
                parts.append(html.escape(token))
        else:
            parts.append(html.escape(token))
        last = m.end()
    if last < len(raw):
        parts.append(html.escape(raw[last:]))
    return "".join(parts)


def _inline_md_to_plain(text: str) -> str:
    """Strip inline markdown markers for plain-text export."""
    raw = text or ""
    if not raw:
        return ""

    parts: List[str] = []
    last = 0
    for m in _INLINE_MD_PATTERN.finditer(raw):
        if m.start() > last:
            parts.append(raw[last : m.start()])
        token = m.group(0)
        if token.startswith("**") and token.endswith("**"):
            parts.append(token[2:-2])
        elif token.startswith("*") and token.endswith("*") and len(token) > 2:
            parts.append(token[1:-1])
        elif token.startswith("_") and token.endswith("_") and len(token) > 2:
            parts.append(token[1:-1])
        elif token.startswith("`") and token.endswith("`"):
            parts.append(token[1:-1])
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            label_end = token.index("](")
            parts.append(token[1:label_end])
        else:
            parts.append(token)
        last = m.end()
    if last < len(raw):
        parts.append(raw[last:])
    return "".join(parts)


def _render_line_plain(line: str) -> str:
    stripped = line.strip()
    if _SOURCES_HDR_LINE.match(stripped):
        return "📚 Sources:"
    heading = re.match(r"^(#{1,6})\s+(.*)", stripped)
    if heading:
        return _inline_md_to_plain(heading.group(2))
    if re.fullmatch(r"(---|\*\*\*|___)", stripped):
        return "-" * 48
    blockquote = re.match(r"^>\s*(.*)", stripped)
    if blockquote:
        return f"» {_inline_md_to_plain(blockquote.group(1))}"
    bullet = re.match(r"^\s*[-*•]\s+(.*)", line)
    if bullet:
        return f"• {_inline_md_to_plain(bullet.group(1))}"
    numbered = re.match(r"^\s*(\d+)\.\s+(.*)", line)
    if numbered:
        return f"{numbered.group(1)}. {_inline_md_to_plain(numbered.group(2))}"
    return _inline_md_to_plain(line)


def _render_text_block_plain(lines: Sequence[str]) -> str:
    if not lines:
        return ""
    return "\n".join(_render_line_plain(line) for line in lines)


def _render_line_html(line: str) -> str:
    stripped = line.strip()
    if _SOURCES_HDR_LINE.match(stripped):
        return "<div class='sources-header'>📚 <strong>Sources:</strong></div>"
    h = re.match(r"^(#{1,6})\s+(.*)", stripped)
    if h:
        level = min(len(h.group(1)) + 1, 6)
        return f"<h{level}>{_inline_md_to_html(h.group(2))}</h{level}>"
    if re.fullmatch(r"(---|\*\*\*|___)", line.strip()):
        return "<hr>"
    blockquote = re.match(r"^>\s*(.*)", line.strip())
    if blockquote:
        return f"<blockquote class='export-blockquote'>{_inline_md_to_html(blockquote.group(1))}</blockquote>"
    ul = re.match(r"^\s*[-*•]\s+(.*)", line)
    if ul:
        return f"<div class='list-item'>• {_inline_md_to_html(ul.group(1))}</div>"
    ol = re.match(r"^\s*(\d+)\.\s+(.*)", line)
    if ol:
        return f"<div class='list-item'>{ol.group(1)}. {_inline_md_to_html(ol.group(2))}</div>"
    return _inline_md_to_html(line)


def _render_text_block_html(lines: Sequence[str]) -> str:
    if not lines:
        return ""
    out: List[str] = []
    for line in lines:
        if not line.strip():
            out.append("<br>")
            continue
        out.append(_render_line_html(line) + "<br>")
    return "\n".join(out)


def render_table_html(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    norm_header, norm_rows = _normalize_table(header, rows)
    head_cells = "".join(f"<th>{_inline_md_to_html(cell)}</th>" for cell in norm_header)
    body_rows = []
    for row in norm_rows:
        cells = "".join(f"<td>{_inline_md_to_html(cell)}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return (
        '<div class="export-table-wrap"><table class="export-table">'
        f"<thead><tr>{head_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )


def message_content_to_html(content: str) -> str:
    parts: List[str] = []
    for block in split_export_blocks(content):
        if isinstance(block, _TableBlock):
            parts.append(render_table_html(block.header, block.rows))
        else:
            rendered = _render_text_block_html(block.lines)
            if rendered:
                parts.append(f'<div class="msg-text">{rendered}</div>')
    if not parts:
        return '<div class="msg-text"></div>'
    return "\n".join(parts)


def format_table_plain(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    norm_header, norm_rows = _normalize_table(header, rows)
    plain_header = [_inline_md_to_plain(cell) for cell in norm_header]
    plain_rows = [[_inline_md_to_plain(cell) for cell in row] for row in norm_rows]
    all_rows = [plain_header, *plain_rows]
    widths = [
        max(len(row[col]) for row in all_rows if col < len(row))
        for col in range(len(plain_header))
    ]

    def fmt_row(row: Sequence[str]) -> str:
        return " | ".join(
            (row[col] if col < len(row) else "").ljust(widths[col])
            for col in range(len(plain_header))
        )

    lines = [fmt_row(plain_header), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt_row(row) for row in plain_rows)
    return "\n".join(lines)


def message_content_to_plain(content: str) -> str:
    parts: List[str] = []
    for block in split_export_blocks(content):
        if isinstance(block, _TableBlock):
            parts.append(format_table_plain(block.header, block.rows))
        else:
            parts.append(_render_text_block_plain(block.lines))
    return "\n\n".join(part for part in parts if part).strip()


def pdf_table_column_widths(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    available_width: float,
    *,
    min_col_width: float = 36.0,
) -> List[float]:
    """Distribute page width across columns using relative content weight."""
    norm_header, norm_rows = _normalize_table(header, rows)
    col_count = len(norm_header)
    if col_count == 0:
        return []
    if col_count == 1:
        return [float(available_width)]

    weights: List[float] = []
    for col in range(col_count):
        cells = [norm_header[col], *(row[col] for row in norm_rows)]
        max_chars = max(len(cell) for cell in cells)
        avg_chars = sum(len(cell) for cell in cells) / max(len(cells), 1)
        weights.append(max(1.0, min(float(max_chars), avg_chars * 1.35)))

    total_weight = sum(weights) or 1.0
    widths = [
        max(min_col_width, (weight / total_weight) * available_width) for weight in weights
    ]
    total = sum(widths)
    if total > available_width:
        scale = available_width / total
        widths = [width * scale for width in widths]
    return widths


def build_pdf_table_flowable(
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    available_width: float,
    styles: Any,
) -> Any:
    """
    ReportLab flowable for export tables: wrapped cells, fitted widths, page breaks.
    """
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import LongTable, Paragraph, TableStyle

    norm_header, norm_rows = _normalize_table(header, rows)
    col_count = len(norm_header)
    if col_count == 0:
        from reportlab.platypus import Spacer

        return Spacer(1, 0)

    base_font = 7 if col_count >= 6 else 8
    font_name, font_bold = ensure_export_pdf_fonts()
    cell_style = ParagraphStyle(
        "ExportTableCell",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=base_font,
        leading=base_font + 2,
        wordWrap="CJK",
    )
    header_style = ParagraphStyle(
        "ExportTableHeader",
        parent=cell_style,
        fontName=font_bold,
    )

    def _cell_paragraph(text: str, *, is_header: bool = False) -> Paragraph:
        body = _inline_md_to_pdf_markup(str(text or "")).replace("\n", "<br/>")
        return Paragraph(body, header_style if is_header else cell_style)

    data: List[List[Paragraph]] = [[_cell_paragraph(cell, is_header=True) for cell in norm_header]]
    data.extend([[_cell_paragraph(cell) for cell in row] for row in norm_rows])

    col_widths = pdf_table_column_widths(norm_header, norm_rows, available_width)
    table = LongTable(
        data,
        colWidths=col_widths,
        repeatRows=1,
        splitByRow=1,
        splitInRow=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f3f4f6")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#fafafa")],
                ),
            ]
        )
    )
    return table


def build_pdf_text_flowables(lines: Sequence[str], styles: Any) -> List[Any]:
    """Turn a markdown text block into styled ReportLab paragraphs."""
    from reportlab.platypus import Paragraph, Spacer

    flowables: List[Any] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            flowables.append(Spacer(1, 6))
            continue

        if _SOURCES_HDR_LINE.match(stripped):
            flowables.append(
                Paragraph("📚 <b>Sources:</b>", styles["Heading4"])
            )
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)", stripped)
        if heading:
            level = len(heading.group(1))
            if level == 1:
                style = styles["Heading2"]
            elif level == 2:
                style = styles["Heading3"]
            elif level == 3:
                style = styles["Heading4"]
            else:
                style = styles["Heading4"]
            flowables.append(
                Paragraph(_inline_md_to_pdf_markup(heading.group(2)), style)
            )
            continue

        if re.fullmatch(r"(---|\*\*\*|___)", stripped):
            flowables.append(Spacer(1, 4))
            flowables.append(Paragraph("<font size='6' color='#999999'>────────</font>", styles["Normal"]))
            flowables.append(Spacer(1, 4))
            continue

        blockquote = re.match(r"^>\s*(.*)", stripped)
        if blockquote:
            flowables.append(
                Paragraph(
                    f"» {_inline_md_to_pdf_markup(blockquote.group(1))}",
                    styles["Normal"],
                )
            )
            continue

        bullet = re.match(r"^\s*[-*•]\s+(.*)", line)
        if bullet:
            flowables.append(
                Paragraph(
                    f"• {_inline_md_to_pdf_markup(bullet.group(1))}",
                    styles["Normal"],
                )
            )
            continue

        numbered = re.match(r"^\s*(\d+)\.\s+(.*)", line)
        if numbered:
            flowables.append(
                Paragraph(
                    f"{numbered.group(1)}. {_inline_md_to_pdf_markup(numbered.group(2))}",
                    styles["Normal"],
                )
            )
            continue

        flowables.append(Paragraph(_inline_md_to_pdf_markup(line), styles["Normal"]))

    return flowables


EXPORT_HTML_STYLES = """
body{font-family:"Noto Sans CJK KR","Noto Sans CJK SC","Apple SD Gothic Neo","PingFang SC","Microsoft YaHei","Arial Unicode MS",Arial,sans-serif;margin:24px;line-height:1.45;color:#111;}
h1{margin:0 0 8px;}h2{margin-top:28px;}
.meta{color:#555;margin:4px 0;}
.msg{margin:14px 0;padding:10px 12px;border:1px solid #ddd;border-radius:8px;}
.role{font-weight:700;margin-bottom:6px;}.time{color:#666;font-size:12px;margin-bottom:8px;}
.msg-text{white-space:normal;word-break:break-word;}
.export-table-wrap{overflow-x:auto;margin:12px 0;}
.export-table{border-collapse:collapse;width:100%;font-size:13px;}
.export-table th,.export-table td{border:1px solid #ccc;padding:6px 8px;text-align:left;vertical-align:top;}
.export-table th{background:#f3f4f6;font-weight:700;}
.export-table tbody tr:nth-child(even){background:#fafafa;}
.list-item{margin:0.15em 0;padding-left:0.2em;}
.sources-header{margin:0.6em 0 0.25em;font-weight:700;}
blockquote,.export-blockquote{margin:0.35em 0;padding:0.35em 0.75em;border-left:3px solid #ccc;color:#444;}
hr{border:none;border-top:1px solid #ddd;margin:0.75em 0;}
code{background:#f4f4f4;padding:1px 4px;border-radius:4px;font-size:0.92em;}
""".strip()
