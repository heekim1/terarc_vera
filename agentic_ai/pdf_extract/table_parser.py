from __future__ import annotations

import os
import re
from typing import Any, List, Optional, Sequence, Tuple

try:
    from .models import TableResult
except ImportError:
    from models import TableResult

BBox = Tuple[float, float, float, float]


def _camelot_pdf_bbox_to_fitz(bbox: BBox, page_height: float) -> BBox:
    """
    Camelot table bboxes are in PDF user space (origin bottom-left, y increases upward).
    PyMuPDF uses top-left origin with y increasing downward — required for correct get_pixmap clips.
    """
    if page_height <= 1.0:
        return bbox
    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    lx, rx = min(x0, x1), max(x0, x1)
    y_lo, y_hi = min(y0, y1), max(y0, y1)
    top = page_height - y_hi
    bottom = page_height - y_lo
    top = max(0.0, min(top, page_height))
    bottom = max(0.0, min(bottom, page_height))
    if bottom <= top + 1.0:
        return bbox
    return (lx, top, rx, bottom)


def _clean_cell(v: Any) -> str:
    return str(v if v is not None else "").replace("\r", " ").replace("\n", " ").strip()


def _rows_to_markdown(rows: Sequence[Sequence[Any]], max_rows: int = 80) -> Tuple[str, int, int]:
    if not rows:
        return "", 0, 0

    norm_rows: List[List[str]] = [[_clean_cell(c) for c in r] for r in rows]
    norm_rows = [r for r in norm_rows if any(c for c in r)]
    if not norm_rows:
        return "", 0, 0

    col_count = max(len(r) for r in norm_rows)
    padded = [r + [""] * (col_count - len(r)) for r in norm_rows[:max_rows]]
    header = padded[0]
    body = padded[1:] if len(padded) > 1 else []
    sep = ["---"] * col_count

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in body:
        lines.append("| " + " | ".join(r) + " |")
    if len(norm_rows) > max_rows:
        lines.append(f"\n_... truncated {len(norm_rows) - max_rows} row(s)_")
    return "\n".join(lines), len(norm_rows), col_count


def _markdown_to_rows(markdown: str) -> List[List[str]]:
    """Parse markdown-table text back into rows (excluding separator rows)."""
    rows: List[List[str]] = []
    for ln in (markdown or "").splitlines():
        line = ln.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if parts and all(re.fullmatch(r"-{2,}", p or "") for p in parts):
            continue
        rows.append(parts)
    return rows


def _df_like_to_rows(df: Any) -> List[List[str]]:
    try:
        columns = [str(c) for c in list(getattr(df, "columns", []))]
    except Exception:
        columns = []
    try:
        values = getattr(df, "values", None)
        data_rows = values.tolist() if values is not None and hasattr(values, "tolist") else []
    except Exception:
        data_rows = []
    rows: List[List[str]] = []
    if columns:
        rows.append(columns)
    for r in data_rows:
        try:
            rows.append([_clean_cell(c) for c in r])
        except Exception:
            rows.append([_clean_cell(r)])
    return rows


def _guess_caption_from_markdown(markdown: str, row_count: int, col_count: int) -> str:
    """
    Build a compact table explanation from parsed markdown content.
    """
    lines = [ln.strip() for ln in (markdown or "").splitlines() if ln.strip()]
    header_cells: List[str] = []
    if lines:
        first = lines[0]
        if first.startswith("|") and first.endswith("|"):
            parts = [p.strip() for p in first.strip("|").split("|")]
            header_cells = [p for p in parts if p]
    header_text = ", ".join(header_cells[:4]) if header_cells else ""
    if header_text:
        cap = f"Table with {row_count} rows x {col_count} cols. Columns/labels include: {header_text}."
    else:
        cap = f"Table with {row_count} rows x {col_count} cols."
    return re.sub(r"\s+", " ", cap).strip()[:260]


def _median_nonempty_cell_len(markdown: str) -> float:
    rows = _markdown_to_rows(markdown)
    lens: List[int] = []
    for row in rows:
        for c in row:
            t = (c or "").strip()
            if t:
                lens.append(len(t))
    if not lens:
        return 0.0
    lens.sort()
    return float(lens[len(lens) // 2])


def _max_row_word_span(markdown: str) -> int:
    """Largest word-count in any single markdown row (concatenated cells). Prose >> data tables."""
    parsed = _markdown_to_rows(markdown)
    max_w = 0
    for row in parsed:
        combined = " ".join((c or "").strip() for c in row if (c or "").strip())
        if not combined:
            continue
        max_w = max(max_w, len(combined.split()))
    return max_w


def _markdown_density_stats(markdown: str) -> Tuple[float, float, int]:
    """
    Return (non_empty_ratio, numericish_ratio, parsed_cell_count) from markdown table.
    """
    lines = [ln.strip() for ln in (markdown or "").splitlines() if ln.strip()]
    data_lines = [ln for ln in lines if ln.startswith("|") and ln.endswith("|")]
    cells: List[str] = []
    for ln in data_lines:
        parts = [p.strip() for p in ln.strip("|").split("|")]
        # Skip separator-like rows (---)
        if parts and all(re.fullmatch(r"-{2,}", p or "") for p in parts):
            continue
        cells.extend(parts)
    if not cells:
        return 0.0, 0.0, 0
    non_empty = [c for c in cells if c]
    non_empty_ratio = len(non_empty) / max(1, len(cells))
    numericish = 0
    for c in non_empty:
        if re.search(r"\d", c) or "%" in c:
            numericish += 1
    numericish_ratio = numericish / max(1, len(non_empty))
    return non_empty_ratio, numericish_ratio, len(cells)


def _is_false_positive_table(
    markdown: str,
    row_count: int,
    col_count: int,
    bbox: Optional[BBox] = None,
    page_height: Optional[float] = None,
    page_width: Optional[float] = None,
    method: str = "",
) -> bool:
    """
    Suppress obvious non-tables: header strips, heatmap artifacts, journal proof
    author queries, figure-legend prose, and shallow text bands mistaken for grids.
    """
    method_l = (method or "").lower()
    low = (markdown or "").lower()
    low = re.sub(r"\s+", " ", low).strip()
    compact = re.sub(r"[^a-z0-9]+", "", low)
    rows = _markdown_to_rows(markdown)

    journalish = any(
        k in low
        for k in (
            "www.",
            "http://",
            "https://",
            "nature.com",
            "scientificreports",
            "copyright",
            "all rights reserved",
            "doi",
        )
    )
    sparse = row_count <= 1 or (row_count <= 2 and col_count <= 2 and len(compact) < 80)

    non_empty_ratio, numericish_ratio, parsed_cells = _markdown_density_stats(markdown)
    med_cell_len = _median_nonempty_cell_len(markdown)
    pw = float(page_width or 0.0)
    ph = float(page_height or 0.0)

    tiny_top = False
    tiny_strip = False
    narrow_strip = False
    if bbox is not None:
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        y0 = float(bbox[1])
        near_top = page_height is not None and y0 <= float(page_height) * 0.12
        tiny_top = (h <= 42.0 and near_top) or (h <= 28.0)
        tiny_strip = h <= 38.0
        narrow_strip = w <= 220.0

    # Tiny top-of-page author/affiliation strips often get mistaken for tables.
    authorish_cells = 0
    total_cells = 0
    for row in rows:
        for cell in row:
            txt = (cell or "").strip()
            if not txt:
                continue
            total_cells += 1
            token_count = len(re.findall(r"[A-Za-z]+", txt))
            has_digits = bool(re.search(r"\d", txt))
            if token_count >= 1 and token_count <= 3 and len(txt) <= 24 and not has_digits:
                authorish_cells += 1
    author_strip = (
        tiny_top
        and row_count <= 3
        and col_count <= 6
        and total_cells > 0
        and (authorish_cells / total_cells) >= 0.60
        and numericish_ratio < 0.35
    )
    citationish = low.count(",") >= 2 or " et al" in low or " and " in low
    author_or_citation_strip = (
        tiny_strip
        and narrow_strip
        and row_count <= 4
        and col_count <= 6
        and total_cells > 0
        and ((authorish_cells / total_cells) >= 0.45 or citationish)
        and numericish_ratio < 0.50
    )

    # Heatmap / mutation-matrix artifact: many columns, sparse text occupancy.
    matrix_like_sparse = (
        col_count >= 12
        and row_count >= 6
        and parsed_cells >= 80
        and non_empty_ratio < 0.42
        and numericish_ratio < 0.70
    )
    # Stronger catch for grid-like heatmaps that look like "tables" to parser:
    # very high column count + very sparse occupancy should not be a true table.
    matrix_like_very_sparse = (
        col_count >= 20
        and row_count >= 8
        and parsed_cells >= 160
        and non_empty_ratio < 0.22
    )

    # Caption-fallback: col_count is often 0; drop proof/editorial prose masquerading as tables.
    if method_l == "caption_fallback":
        if re.search(r"\(\s*\d{1,2}\.\s*author\s*:", low):
            return True
        if re.search(
            r"\bauthor\s*:\s*(please|may|confirm|provide|change|edit|replace|clarify|indicate)\b",
            low,
        ):
            return True
        if "please provide" in low and len(low) > 100:
            return True
        if "may i add" in low or "per journal requirements" in low:
            return True
        return (
            (journalish and sparse)
            or (journalish and tiny_top)
            or author_strip
            or author_or_citation_strip
            or matrix_like_sparse
            or matrix_like_very_sparse
        )

    base_noise = (
        (journalish and sparse)
        or (journalish and tiny_top)
        or author_strip
        or author_or_citation_strip
        or matrix_like_sparse
        or matrix_like_very_sparse
    )
    if base_noise:
        return True

    # ── Journal corrected-proof prose / figure legends (PyMuPDF find_tables false positives) ──
    if re.search(r"\(\s*\d{1,2}\.\s*author\s*:", low):
        return True
    if re.search(
        r"\bauthor\s*:\s*(please|may|confirm|provide|change|edit|replace|clarify|indicate)\b",
        low,
    ):
        return True
    proofish = (
        "please provide",
        "please confirm",
        "may i add",
        "per journal requirements",
        "supporting data values",
        "values for all data points in graphs",
        "query ref",
        "author query",
    )
    if any(p in low for p in proofish):
        return True

    legend_stat = any(
        x in low
        for x in (
            "mean ±",
            "mean +/-",
            "mean ± sd",
            "student",
            "unpaired",
            "2-sided",
            "2 sided",
            "replicate determinations",
            "p, parental",
            "baseline ",
            "supplemental figure",
            "sirna",
            "shrna",
            "shtop2a",
            "transfected with",
            "cell lines expressing",
            "vector control",
            "sotorasib",
            "resistant cell lines",
        )
    )
    has_fig_ref = bool(
        re.search(r"\bfigure\s+\d", low)
        or re.search(r"\bsupplemental\s+figure\b", low)
    )
    panel_then_topic = bool(re.search(r"\(\s*[a-z]\s*\)\s+.*\b(baseline|mrna|protein)\b", low))
    has_table_heading = bool(
        re.search(r"\b(?:extended\s+data\s+)?table\s+\d+", low[:700])
    )

    looks_like_grid = col_count >= 5 and row_count >= 5 and parsed_cells >= 25
    max_row_words = _max_row_word_span(markdown)

    # Proof highlights can fragment running text into many pseudo-cells → looks_like_grid True.
    running_figure_prose = any(
        p in low
        for p in (
            "similar results were",
            "these results clearly",
            "were also generated in the same cell lines",
            "but not in the vector",
            "not in the vector control",
            "control cells exposed to",
        )
    )
    # Do not use numericish_ratio here: "(Figure 7E)", "9B", "Calu-1" etc. inflate digit hits in prose.
    if looks_like_grid and has_fig_ref and not has_table_heading:
        if running_figure_prose:
            return True
        if legend_stat and max_row_words >= 24:
            return True
        # Multiple figure call-outs + gene/cell-line prose ⇒ results paragraph, not a grid.
        if legend_stat and len(re.findall(r"\bfigure\s+\d", low)) >= 2:
            return True

    # Figure-panel legends, stats boilerplate, gene/cell-line prose (still not a grid).
    if not looks_like_grid:
        if legend_stat and (has_fig_ref or panel_then_topic) and numericish_ratio < 0.44:
            return True
        if legend_stat and med_cell_len > 32.0 and row_count <= 14 and col_count <= 8:
            if has_fig_ref or panel_then_topic:
                return True

    # Shallow full-width strips of body text (one–few lines).
    if bbox is not None and pw > 1.0 and ph > 1.0:
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        area = w * h
        aspect = w / max(h, 1.0)
        # Tiny proof-annotation / symbol boxes mistaken for tables (e.g. single digit + Δ).
        if not looks_like_grid:
            if area < 5500.0 and parsed_cells < 12:
                return True
            if h < 46.0 and w < 310.0 and area < 16000.0 and parsed_cells <= 10:
                return True
        if not looks_like_grid:
            if h < 52.0 and w >= pw * 0.46 and aspect > 12.0 and numericish_ratio < 0.33:
                return True
            if h < 92.0 and w >= pw * 0.40 and row_count <= 8 and col_count <= 6:
                if med_cell_len > 78.0 and numericish_ratio < 0.30:
                    return True

    # Long narrative "cells" with few digits — not a data table.
    if not looks_like_grid:
        if med_cell_len > 105.0 and numericish_ratio < 0.28:
            return True
        if med_cell_len > 82.0 and numericish_ratio < 0.20 and row_count <= 12:
            return True

    # Figure call-outs without "Table N" — drop when it reads as caption/body (digits break numeric filter).
    if has_fig_ref and not has_table_heading and row_count <= 18:
        if running_figure_prose or (legend_stat and max_row_words >= 20):
            return True
        if med_cell_len > 40.0 and numericish_ratio < 0.38 and row_count <= 16:
            return True

    return False


def _extract_with_pymupdf(page: Any, page_number: int) -> List[TableResult]:
    out: List[TableResult] = []
    if not hasattr(page, "find_tables"):
        return out
    try:
        tf = page.find_tables()
    except Exception:
        return out

    tables = getattr(tf, "tables", []) or []
    for t in tables:
        rows = []
        if hasattr(t, "extract"):
            try:
                rows = t.extract() or []
            except Exception:
                rows = []
        if not rows and hasattr(t, "to_pandas"):
            try:
                rows = _df_like_to_rows(t.to_pandas())
            except Exception:
                rows = []
        markdown, row_count, col_count = _rows_to_markdown(rows)
        if not markdown:
            continue
        bbox = getattr(t, "bbox", None)
        if bbox and len(bbox) == 4:
            b = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        else:
            b = (0.0, 0.0, 0.0, 0.0)
        pw = float(getattr(page.rect, "width", 0.0) or 0.0)
        ph = float(getattr(page.rect, "height", 0.0) or 0.0)
        if _is_false_positive_table(
            markdown,
            row_count,
            col_count,
            bbox=b,
            page_height=ph,
            page_width=pw,
            method="pymupdf.find_tables",
        ):
            continue
        out.append(
            TableResult(
                page=page_number,
                bbox=b,
                method="pymupdf.find_tables",
                markdown=markdown,
                row_count=row_count,
                col_count=col_count,
                image_file="",
                caption_guess=_guess_caption_from_markdown(markdown, row_count, col_count),
            )
        )
    return out


def _extract_with_camelot(pdf_path: str, page_number: int, page: Any) -> List[TableResult]:
    out: List[TableResult] = []
    try:
        import camelot  # type: ignore
    except Exception:
        return out

    try:
        page_height = float(getattr(getattr(page, "rect", None), "height", 0.0) or 0.0)
        page_width = float(getattr(getattr(page, "rect", None), "width", 0.0) or 0.0)
    except Exception:
        page_height = 0.0
        page_width = 0.0
    convert_camelot = os.getenv("PDF_CAMELOT_BBOX_CONVERT", "true").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )

    for flavor in ("lattice", "stream"):
        try:
            tables = camelot.read_pdf(pdf_path, pages=str(page_number), flavor=flavor)
        except Exception:
            continue
        for t in tables or []:
            try:
                rows = _df_like_to_rows(t.df)
            except Exception:
                rows = []
            markdown, row_count, col_count = _rows_to_markdown(rows)
            if not markdown:
                continue
            bbox_raw = getattr(t, "_bbox", None) or (0.0, 0.0, 0.0, 0.0)
            try:
                b = (
                    float(bbox_raw[0]),
                    float(bbox_raw[1]),
                    float(bbox_raw[2]),
                    float(bbox_raw[3]),
                )
            except Exception:
                b = (0.0, 0.0, 0.0, 0.0)
            b_check = b
            if convert_camelot and page_height > 1.0 and b != (0.0, 0.0, 0.0, 0.0):
                b_check = _camelot_pdf_bbox_to_fitz(b, page_height)
            if _is_false_positive_table(
                markdown,
                row_count,
                col_count,
                bbox=b_check,
                page_height=page_height or None,
                page_width=page_width or None,
                method=f"camelot.{flavor}",
            ):
                continue
            if convert_camelot and page_height > 1.0 and b != (0.0, 0.0, 0.0, 0.0):
                b = b_check
            out.append(
                TableResult(
                    page=page_number,
                    bbox=b,
                    method=f"camelot.{flavor}",
                    markdown=markdown,
                    row_count=row_count,
                    col_count=col_count,
                    image_file="",
                    caption_guess=_guess_caption_from_markdown(markdown, row_count, col_count),
                )
            )
        if out:
            return out
    return out


def _extract_with_tabula(pdf_path: str, page_number: int, page: Any) -> List[TableResult]:
    out: List[TableResult] = []
    try:
        import tabula  # type: ignore
    except Exception:
        return out
    try:
        pw = float(getattr(getattr(page, "rect", None), "width", 0.0) or 0.0)
        ph = float(getattr(getattr(page, "rect", None), "height", 0.0) or 0.0)
    except Exception:
        pw, ph = 0.0, 0.0
    try:
        dfs = tabula.read_pdf(pdf_path, pages=page_number, multiple_tables=True, guess=True)
    except Exception:
        return out
    for df in dfs or []:
        rows = _df_like_to_rows(df)
        markdown, row_count, col_count = _rows_to_markdown(rows)
        if not markdown:
            continue
        if _is_false_positive_table(
            markdown,
            row_count,
            col_count,
            bbox=None,
            page_height=ph or None,
            page_width=pw or None,
            method="tabula",
        ):
            continue
        out.append(
            TableResult(
                page=page_number,
                bbox=(0.0, 0.0, 0.0, 0.0),
                method="tabula",
                markdown=markdown,
                row_count=row_count,
                col_count=col_count,
                image_file="",
                caption_guess=_guess_caption_from_markdown(markdown, row_count, col_count),
            )
        )
    return out


def _merge_fragmented_tables(tables: List[TableResult]) -> List[TableResult]:
    """
    Merge contiguous strip-like table fragments that belong to the same table.
    Common in some PDFs where each row is detected as a separate table.
    """
    if not tables:
        return tables

    def _dims(b: BBox) -> Tuple[float, float]:
        return max(0.0, b[2] - b[0]), max(0.0, b[3] - b[1])

    def _x_overlap_ratio(a: BBox, b: BBox) -> float:
        aw, _ = _dims(a)
        bw, _ = _dims(b)
        ov = min(a[2], b[2]) - max(a[0], b[0])
        if ov <= 0:
            return 0.0
        return ov / max(1.0, min(aw, bw))

    def _caption_table_id(cap: str) -> str:
        txt = (cap or "").strip().lower()
        # Only treat as a strong identity when the text looks like a true caption
        # heading (e.g., "TABLE 3." / "Table 2:").
        m = re.search(r"^\s*table\s+(\d+)\s*[\.:]", txt)
        if m:
            return f"table:{m.group(1)}"
        # No explicit table id: do not force textual identity, rely on geometry.
        return ""

    def _can_merge(a: TableResult, b: TableResult) -> bool:
        if a.page != b.page:
            return False
        if a.method != b.method:
            return False
        # Require similar schema width.
        if abs(int(a.col_count) - int(b.col_count)) > 1:
            return False
        ax0, ay0, ax1, ay1 = a.bbox
        bx0, by0, bx1, by1 = b.bbox
        _, ah = _dims(a.bbox)
        _, bh = _dims(b.bbox)
        # Keep merging for multi-strip tables where each strip is thin, including
        # already-merged prefixes that now have >4 rows.
        a_strip_like = (ah <= 230.0 and a.row_count <= 10 and a.col_count >= 6)
        b_strip_like = (bh <= 230.0 and b.row_count <= 10 and b.col_count >= 6)
        if not (a_strip_like and b_strip_like):
            return False
        # Strong horizontal alignment.
        if _x_overlap_ratio(a.bbox, b.bbox) < 0.90:
            return False
        if abs(ax0 - bx0) > 34.0 or abs(ax1 - bx1) > 34.0:
            return False
        # Vertically adjacent (or slight overlap due detection jitter).
        v_gap = by0 - ay1
        if v_gap < -10.0 or v_gap > 70.0:
            return False
        # Enforce caption identity only when both chunks expose explicit Table N ids.
        ida = _caption_table_id(a.caption_guess)
        idb = _caption_table_id(b.caption_guess)
        if ida and idb and ida != idb:
            return False
        return True

    def _merge_two(a: TableResult, b: TableResult) -> TableResult:
        rows_a = _markdown_to_rows(a.markdown)
        rows_b = _markdown_to_rows(b.markdown)
        rows = rows_a + rows_b
        merged_md, merged_rc, merged_cc = _rows_to_markdown(rows, max_rows=500)
        cap_a = (a.caption_guess or "").strip()
        cap_b = (b.caption_guess or "").strip()
        if cap_a.lower().startswith("table "):
            cap = cap_a
        elif cap_b.lower().startswith("table "):
            cap = cap_b
        else:
            cap = cap_a or cap_b
        return TableResult(
            page=a.page,
            bbox=(
                min(a.bbox[0], b.bbox[0]),
                min(a.bbox[1], b.bbox[1]),
                max(a.bbox[2], b.bbox[2]),
                max(a.bbox[3], b.bbox[3]),
            ),
            method=a.method,
            markdown=merged_md,
            row_count=merged_rc,
            col_count=max(int(a.col_count), int(b.col_count), merged_cc),
            image_file="",
            caption_guess=cap,
        )

    ordered = sorted(
        tables,
        key=lambda t: (int(t.page), float(t.bbox[1]), float(t.bbox[0]), -float(t.bbox[3] - t.bbox[1])),
    )
    out: List[TableResult] = []
    i = 0
    while i < len(ordered):
        cur = ordered[i]
        j = i + 1
        while j < len(ordered) and _can_merge(cur, ordered[j]):
            cur = _merge_two(cur, ordered[j])
            j += 1
        out.append(cur)
        i = j
    return out


def extract_page_tables(
    pdf_path: str,
    page: Any,
    page_number: int,
    parser_preference: str = "auto",
    max_tables_per_page: int = 8,
) -> List[TableResult]:
    """
    Extract tables from one PDF page using adaptive backends:
    1) PyMuPDF native table detection (best when available)
    2) Camelot (vector/text PDFs)
    3) Tabula (fallback, Java-based)
    """
    pref = (parser_preference or "auto").strip().lower()

    def _cap(items: List[TableResult]) -> List[TableResult]:
        return items[: max(0, int(max_tables_per_page))]

    if pref == "pymupdf":
        return _cap(_merge_fragmented_tables(_extract_with_pymupdf(page, page_number)))
    if pref == "camelot":
        return _cap(_merge_fragmented_tables(_extract_with_camelot(pdf_path, page_number, page)))
    if pref == "tabula":
        return _cap(_merge_fragmented_tables(_extract_with_tabula(pdf_path, page_number, page)))

    # auto
    out = _extract_with_pymupdf(page, page_number)
    if out:
        return _cap(_merge_fragmented_tables(out))
    out = _extract_with_camelot(pdf_path, page_number, page)
    if out:
        return _cap(_merge_fragmented_tables(out))
    out = _extract_with_tabula(pdf_path, page_number, page)
    return _cap(_merge_fragmented_tables(out))

