from __future__ import annotations

import os
import re
from typing import List, Optional, Set, Tuple
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None

try:
    from .config import ExtractConfig
    from .models import TextBlock, FigureResult, PageText, TableResult
    from .context import get_context_for_bbox
    from .table_parser import extract_page_tables, _is_false_positive_table
    from .table_fallback import (
        expand_table_bbox_with_caption,
        extract_caption_fallback_tables,
        find_nearest_table_caption,
        has_table_caption_signal,
        is_table_bbox_candidate,
    )
except ImportError:
    from config import ExtractConfig
    from models import TextBlock, FigureResult, PageText, TableResult
    from context import get_context_for_bbox
    from table_parser import extract_page_tables, _is_false_positive_table
    from table_fallback import (
        expand_table_bbox_with_caption,
        extract_caption_fallback_tables,
        find_nearest_table_caption,
        has_table_caption_signal,
        is_table_bbox_candidate,
    )

BBox = Tuple[float, float, float, float]
_TABLE_CAPTION_KEY_RE = re.compile(
    r"\b((?:extended\s+data\s+)?table)\s*[\u00a0\u202f:.\-]*\s*(\d+[a-z]?)\b",
    re.IGNORECASE,
)


# ── Geometry helpers ────────────────────────────────────────────────────

def _ensure_dirs(cfg: ExtractConfig) -> Tuple[str, str]:
    os.makedirs(cfg.out_dir, exist_ok=True)
    img_dir = os.path.join(cfg.out_dir, cfg.images_subdir)
    os.makedirs(img_dir, exist_ok=True)
    return cfg.out_dir, img_dir


def _bboxes_overlap(a: BBox, b: BBox, margin: float = 5.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (
        ax1 + margin < bx0
        or bx1 + margin < ax0
        or ay1 + margin < by0
        or by1 + margin < ay0
    )


def _merge_bboxes(bboxes: List[BBox], margin: float = 10.0) -> List[BBox]:
    """Merge overlapping / adjacent bboxes into larger regions."""
    if not bboxes:
        return []
    merged = list(bboxes)
    changed = True
    while changed:
        changed = False
        new_merged: List[BBox] = []
        used: Set[int] = set()
        for i in range(len(merged)):
            if i in used:
                continue
            cur = merged[i]
            for j in range(i + 1, len(merged)):
                if j in used:
                    continue
                if _bboxes_overlap(cur, merged[j], margin=margin):
                    cur = (
                        min(cur[0], merged[j][0]),
                        min(cur[1], merged[j][1]),
                        max(cur[2], merged[j][2]),
                        max(cur[3], merged[j][3]),
                    )
                    used.add(j)
                    changed = True
            new_merged.append(cur)
            used.add(i)
        merged = new_merged
    return merged


def _area(b: BBox) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _intersection_area(a: BBox, b: BBox) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _overlap_ratio(inner: BBox, outer: BBox) -> float:
    """Coverage of inner bbox overlapped by outer bbox."""
    ia = _intersection_area(inner, outer)
    denom = max(1.0, _area(inner))
    return ia / denom


def _is_visually_contained_text(
    text_bbox: BBox,
    drawing_rects: Optional[List[BBox]] = None,
    raster_rects: Optional[List[BBox]] = None,
    min_overlap_ratio: float = 0.30,
) -> bool:
    """
    Detect text that is likely part of a visual panel/diagram (inside or tightly
    overlapping drawing/raster evidence). Such text should not be trimmed as
    article body prose.
    """
    candidates = (drawing_rects or []) + (raster_rects or [])
    if not candidates:
        return False
    return any(_overlap_ratio(text_bbox, c) >= min_overlap_ratio for c in candidates)


def _is_text_strip_artifact(bbox: BBox, text_blocks: List[TextBlock]) -> bool:
    """
    Detect wide/short text-only strips that are occasionally emitted as
    false-positive "figures" on poster layouts.
    """
    bx0, by0, bx1, by1 = bbox
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 0 or bh <= 0:
        return False

    # Narrowly target the known bad shape: very wide but short strip.
    if bw < 700 or bh > 230:
        return False

    box_area = bw * bh
    text_overlap_area = 0.0
    long_line_hits = 0
    for tb in text_blocks:
        ta = _intersection_area(bbox, tb.bbox)
        if ta <= 0:
            continue
        text_overlap_area += ta
        if len(tb.text.strip()) >= 50:
            long_line_hits += 1

    # Text-dominant + several long lines => likely not a figure.
    text_density = text_overlap_area / max(1.0, box_area)
    return text_density > 0.30 and long_line_hits >= 2


def _filter_tiny(bboxes: List[BBox], min_size: float = 30.0) -> List[BBox]:
    return [b for b in bboxes if (b[2] - b[0]) >= min_size and (b[3] - b[1]) >= min_size]


_FIG_CAPTION_LINE_RE = re.compile(
    r"(^|\n)\s*(?:extended\s+data\s+)?fig(?:ure)?\.?\s*\d+\b",
    re.IGNORECASE,
)


def _has_figure_caption_signal(text: str) -> bool:
    return _FIG_CAPTION_LINE_RE.search((text or "").strip()) is not None


def _should_fallback_to_full_page_image(
    doc_page_count: int,
    page: fitz.Page,
    raster_bboxes: List[BBox],
    text_blocks: List[TextBlock],
    page_tables: List[TableResult],
) -> bool:
    """
    For single-page image-like PDFs, prefer one full-page image over many crops.
    """
    if doc_page_count != 1 or page_tables:
        return False
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    total_raster_area = sum(_area(b) for b in raster_bboxes)
    largest_raster_area = max((_area(b) for b in raster_bboxes), default=0.0)
    text_chars = sum(len((tb.text or "").strip()) for tb in text_blocks)
    return (
        (largest_raster_area / page_area) >= 0.60
        or (total_raster_area / page_area) >= 0.72
    ) and text_chars <= 800


def _is_table_claimed_region(
    bbox: BBox,
    page_tables: List[TableResult],
    min_bbox_cov: float = 0.40,
    min_table_cov: float = 0.75,
) -> bool:
    """Return True when a would-be figure bbox is largely the same region as a detected table."""
    bbox_area = max(1.0, _area(bbox))
    for table in page_tables:
        overlap = _intersection_area(bbox, table.bbox)
        if overlap <= 0:
            continue
        table_area = max(1.0, _area(table.bbox))
        if (overlap / bbox_area) >= min_bbox_cov or (overlap / table_area) >= min_table_cov:
            return True
    return False


def _has_nearby_figure_caption_signal(
    bbox: BBox,
    text_blocks: List[TextBlock],
    max_gap: float = 260.0,
) -> bool:
    """
    Detect whether a figure-like caption is spatially near the region.
    Helps avoid suppressing true figures when table text is nearby.
    """
    bx0, by0, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    bh = max(1.0, by1 - by0)
    for tb in text_blocks:
        txt = (tb.text or "").strip()
        if not _has_figure_caption_signal(txt):
            continue
        tx0, ty0, tx1, ty1 = tb.bbox
        h_overlap = min(tx1, bx1) - max(tx0, bx0)
        v_overlap = min(ty1, by1) - max(ty0, by0)
        d_above = by0 - ty1
        d_below = ty0 - by1
        d_left = bx0 - tx1
        d_right = tx0 - bx1
        near_vertical = h_overlap >= bw * 0.08 and (
            (-12.0 <= d_above <= max_gap) or (-12.0 <= d_below <= max_gap)
        )
        near_horizontal = v_overlap >= bh * 0.10 and (
            (-12.0 <= d_left <= max_gap) or (-12.0 <= d_right <= max_gap)
        )
        if near_vertical or near_horizontal:
            return True
    return False


def _looks_like_figure_artifact_table(
    table: TableResult,
    nearby_table_caption: str,
) -> bool:
    """
    Filter parser table artifacts that are actually figure panels/legends.
    Keep this conservative: only trigger when no nearby table caption exists.
    """
    if has_table_caption_signal(nearby_table_caption or ""):
        return False
    if (table.method or "").lower() == "caption_fallback":
        return False

    low = re.sub(r"\s+", " ", (table.markdown or "").lower()).strip()
    if not low:
        return False
    has_table_heading = re.search(r"\b(?:extended\s+data\s+)?table\s+\d+\b", low) is not None
    has_figure_heading = re.search(r"\b(?:extended\s+data\s+)?fig(?:ure)?\.?\s*\d+\b", low) is not None

    # Figure caption text parsed as table.
    if has_figure_heading and not has_table_heading:
        return True

    # Common response-chart legends parsed as tiny "tables".
    chartish_tokens = (
        "recist", "ypcr", "non-ypcr", "cr", "pr", "sd", "pd",
        "t0", "t1", "t2", "t3", "t4", "ta", "tis",
        "best response", "progression of disease",
    )
    chartish_hits = sum(1 for tok in chartish_tokens if tok in low)
    x0, y0, x1, y1 = table.bbox
    h = max(0.0, y1 - y0)
    if (
        table.col_count >= 8
        and table.row_count <= 10
        and h <= 190.0
        and chartish_hits >= 2
    ):
        return True
    # Compact legend strip from waterfall/response figures can parse as 1x2.
    legendish_compact = (
        table.row_count <= 2
        and table.col_count <= 3
        and chartish_hits >= 2
        and (
            "best response" in low
            or "events" in low
            or "progression of disease" in low
            or "physician decision" in low
            or low.count(">") >= 4
        )
    )
    if legendish_compact:
        return True

    # Numeric-only strips in heatmaps/waterfalls.
    if (
        table.col_count >= 4
        and table.row_count >= 8
        and table.row_count <= 20
        and len(low) < 260
        and re.search(r"\b\d+(?:\.\d+)?\b", low) is not None
        and re.search(r"[a-z]{4,}", low) is None
    ):
        return True

    # Cohort legend/header strips from line charts often parse as 1-row "tables"
    # with many blank columns (e.g., "Divarasib (n=76) ... Cetuximab (n=21)").
    cohort_legend_strip = (
        table.row_count <= 2
        and table.col_count >= 5
        and low.count("|") >= 8
        and re.search(r"\bn\s*=\s*\d+\b", low) is not None
        and (
            "divarasib" in low
            or "cetuximab" in low
            or "concentration" in low
            or "time" in low
        )
    )
    if cohort_legend_strip:
        return True

    return False


def _table_caption_key(text: str) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip().lower()
    if not s:
        return ""
    m = _TABLE_CAPTION_KEY_RE.search(s)
    if not m:
        return ""
    head = "extended data table" if "extended data" in m.group(1) else "table"
    return f"{head} {m.group(2)}"


def _is_weak_parser_table_for_extended_data(
    table: TableResult,
    nearby_caption: str,
) -> bool:
    """
    Identify parser outputs that only capture a compact header/legend strip for
    an Extended Data table. In those cases, caption_fallback usually provides a
    more complete table region and text.
    """
    cap = re.sub(r"\s+", " ", (nearby_caption or table.caption_guess or "")).strip().lower()
    if "extended data table" not in cap:
        return False
    if (table.method or "").lower() == "caption_fallback":
        return False

    x0, y0, x1, y1 = table.bbox
    height = max(0.0, y1 - y0)
    return (
        table.row_count <= 2
        or (table.row_count <= 4 and table.col_count <= 3 and height <= 170.0)
        or (height <= 110.0 and len((table.markdown or "").strip()) <= 220)
    )


def _expand_bbox_with_caption_text(
    bbox: BBox,
    text_blocks: List[TextBlock],
    page_width: float,
    page_height: float,
    *,
    max_gap: float = 320.0,
    max_lines: int = 6,
) -> BBox:
    """
    Expand a figure crop to include the nearest figure caption block around it
    (above, below, left, or right).
    """
    bx0, by0, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    lines = sorted(text_blocks, key=lambda t: (t.bbox[1], t.bbox[0]))

    def _is_paragraph_like(tb: TextBlock) -> bool:
        tx0, ty0, tx1, ty1 = tb.bbox
        tw = tx1 - tx0
        th = ty1 - ty0
        txt = (tb.text or "").strip()
        return (
            th >= 34.0
            or (tw >= bw * 0.34 and len(txt) >= 120)
            or ("\n" in txt and len(txt) >= 80)
        )

    def _caption_bounds(start_idx: int) -> BBox:
        cx0, cy0, cx1, cy1 = lines[start_idx].bbox
        cap_w = max(1.0, cx1 - cx0)
        prev_y1 = cy1
        used = 1
        for j in range(start_idx + 1, len(lines)):
            if used >= max_lines:
                break
            nb = lines[j]
            ntx = (nb.text or "").strip()
            if not ntx:
                continue
            if _has_figure_caption_signal(ntx) or has_table_caption_signal(ntx):
                break
            if _is_paragraph_like(nb):
                break
            nx0, ny0, nx1, ny1 = nb.bbox
            v_gap = ny0 - prev_y1
            h_overlap = min(nx1, cx1) - max(nx0, cx0)
            if (
                v_gap > 24
                or abs(nx0 - cx0) > 40.0
                or h_overlap < min(cap_w * 0.40, 120.0)
            ):
                break
            cx0 = min(cx0, nx0)
            cy0 = min(cy0, ny0)
            cx1 = max(cx1, nx1)
            cy1 = max(cy1, ny1)
            prev_y1 = ny1
            used += 1
        return (cx0, cy0, cx1, cy1)

    best_idx = -1
    best_score = 10**9
    for i, tb in enumerate(lines):
        txt = (tb.text or "").strip()
        if not txt or not _has_figure_caption_signal(txt):
            continue
        tx0, ty0, tx1, ty1 = tb.bbox
        h_overlap = min(tx1, bx1) - max(tx0, bx0)
        v_overlap = min(ty1, by1) - max(ty0, by0)
        d_above = by0 - ty1
        d_below = ty0 - by1

        d_left = bx0 - tx1
        d_right = tx0 - bx1

        score: Optional[float] = None
        if h_overlap >= bw * 0.08 and -8 <= d_below <= max_gap:
            score = d_below - 4.0  # prefer below caption
        if h_overlap >= bw * 0.08 and -8 <= d_above <= max_gap:
            s = d_above
            score = s if score is None else min(score, s)
        if v_overlap >= max(18.0, (by1 - by0) * 0.10) and -8 <= d_right <= max_gap:
            s = d_right - 2.0  # slight preference for right-side captions
            score = s if score is None else min(score, s)
        if v_overlap >= max(18.0, (by1 - by0) * 0.10) and -8 <= d_left <= max_gap:
            s = d_left
            score = s if score is None else min(score, s)

        if score is None:
            continue
        if score < best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return bbox

    cx0, cy0, cx1, cy1 = _caption_bounds(best_idx)
    return (
        max(0.0, min(bx0, cx0 - 6.0)),
        max(0.0, min(by0, cy0 - 6.0)),
        min(page_width, max(bx1, cx1 + 6.0)),
        min(page_height, max(by1, cy1 + 6.0)),
    )


def _trim_body_text(
    bbox: BBox,
    text_blocks: List[TextBlock],
    drawing_rects: Optional[List[BBox]] = None,
    raster_rects: Optional[List[BBox]] = None,
    gap: float = 8.0,
) -> BBox:
    """
    Shrink a figure bbox from the top to exclude body text (section headers,
    paragraphs, bullet points), keeping only the graphical content + chart
    labels / legends.

    A text block is "body text" if it is in the upper 65% of the bbox AND:
      • wide (>35% of bbox) AND tall (>40px) — multi-line paragraph, OR
      • very wide (>60% of bbox) — single-line section header.

    Sub-figure labels like "A)  B)" are wide but SHORT, so they survive.
    """
    bx0, by0, bx1, by1 = bbox
    bw = bx1 - bx0
    bh = by1 - by0
    if bw < 1 or bh < 1:
        return bbox

    paragraph_w = bw * 0.35   # threshold for multi-line paragraphs
    header_w = bw * 0.60      # threshold for single-line headers
    min_para_h = 50.0         # minimum height to be a "paragraph"
    mid_y = by0 + bh * 0.65   # only inspect the upper portion
    top_band = by0 + bh * 0.25  # only trim blocks that start near top edge

    body_bottom = by0
    found_body = False

    for tb in text_blocks:
        tx0, ty0, tx1, ty1 = tb.bbox
        if tx0 > bx1 or tx1 < bx0 or ty0 > by1 or ty1 < by0:
            continue
        if _is_visually_contained_text(
            tb.bbox,
            drawing_rects=drawing_rects,
            raster_rects=raster_rects,
        ):
            continue
        if ty0 > mid_y:
            continue

        tw = tx1 - tx0
        th = ty1 - ty0

        is_paragraph = tw > paragraph_w and th > min_para_h
        # Header-like blocks in figures are usually short and very high up.
        is_header = tw > header_w and th <= 45
        txt = tb.text.strip()
        # Single bullet glyph at the top often leaks into crops as a stray dot.
        is_bullet_dot = txt in {"•", "·", "*", "-"} and th <= 30 and ty0 <= by0 + bh * 0.35

        if (is_paragraph or is_header or is_bullet_dot) and ty0 <= top_band:
            if ty1 > body_bottom:
                body_bottom = ty1
                found_body = True

    if not found_body:
        return bbox

    new_top = body_bottom + gap
    if by1 - new_top < 80:
        return bbox

    return (bx0, new_top, bx1, by1)


_LABEL_RE = re.compile(
    r'^[A-Z][.)]\s*$|^[A-Z][.)]\s|'           # "A." "B)" etc.
    r'\n[A-Z][.)]\s*$|\n[A-Z][.)]\s|'          # multiline
    r'^[A-Z]\s*$|'                              # single letter "A" "B"
    r'^(Gene|Protein|mRNA|Transcript)\b',       # common panel labels
    re.IGNORECASE | re.MULTILINE,
)


def _expand_raster_bbox_for_labels(
    bbox: BBox,
    text_blocks: List[TextBlock],
    max_above: float = 50.0,
    max_below_top: float = 25.0,
) -> BBox:
    """
    Expand a raster image bbox upward to include nearby sub-figure labels
    (e.g. "A", "B.", "C)") that sit just above or straddle the image top.
    """
    expanded = bbox
    for tb in text_blocks:
        tx0, ty0, tx1, ty1 = tb.bbox
        # Label must be near the image top:
        #   - not more than max_above px above
        #   - not more than max_below_top px below the top edge
        if ty0 > bbox[1] + max_below_top:
            continue
        if ty1 < bbox[1] - max_above:
            continue
        # Must horizontally overlap with the image
        h_overlap = min(tx1, bbox[2]) - max(tx0, bbox[0])
        if h_overlap < 0:
            continue
        # Must be short text AND match sub-figure label pattern
        if len(tb.text.strip()) <= 30 and _LABEL_RE.search(tb.text):
            expanded = (
                min(expanded[0], tx0),
                min(expanded[1], ty0),
                max(expanded[2], tx1),
                max(expanded[3], ty1),
            )
    return expanded


def _trim_top_text_artifacts(
    bbox: BBox,
    text_blocks: List[TextBlock],
    drawing_rects: Optional[List[BBox]] = None,
    raster_rects: Optional[List[BBox]] = None,
    top_band_px: float = 120.0,
    gap: float = 6.0,
) -> BBox:
    """
    Remove top-edge text artifacts from a detected figure region:
      - partial sentence lines crossing the crop top
      - isolated bullet glyphs ("•") that show up as a dot

    Keeps short sub-panel labels like "A)" / "B)".
    """
    bx0, by0, bx1, by1 = bbox
    bw = bx1 - bx0
    bh = by1 - by0
    if bw < 1 or bh < 1:
        return bbox

    # Poster-like wide figures often have long intro prose above the visual
    # content; inspect a deeper top band in that shape only.
    scan_px = top_band_px
    if bw >= 1000 and bh >= 500:
        scan_px = max(scan_px, 260.0)
    band_bottom = by0 + min(scan_px, bh * 0.65)
    artifact_bottom = by0
    heavy_prose_found = False

    for tb in text_blocks:
        tx0, ty0, tx1, ty1 = tb.bbox
        if tx0 > bx1 or tx1 < bx0 or ty0 > by1 or ty1 < by0:
            continue
        if _is_visually_contained_text(
            tb.bbox,
            drawing_rects=drawing_rects,
            raster_rects=raster_rects,
        ):
            continue
        if ty0 > band_bottom:
            continue

        txt = tb.text.strip()
        if not txt:
            continue

        tw = tx1 - tx0
        th = ty1 - ty0
        is_panel_label = len(txt) <= 30 and _LABEL_RE.search(txt) is not None
        if is_panel_label and th <= 45:
            continue

        # Prose line / paragraph at top edge.
        is_prose = (len(txt) >= 35 and " " in txt and tw > bw * 0.25)
        # Bullet dot / tiny symbol that leaks into top-left.
        is_dot = txt in {"•", "·", "*", "-"} and th <= 35

        if is_prose or is_dot:
            artifact_bottom = max(artifact_bottom, ty1)
            if is_prose and tw > bw * 0.50 and th > 80:
                heavy_prose_found = True

    if artifact_bottom <= by0:
        return bbox

    new_top = artifact_bottom + gap
    # Keep cleanup conservative by default, but allow deeper trim when a large
    # paragraph block is clearly detected at the top (poster intro text case).
    if heavy_prose_found and bw >= 1000:
        max_trim_ratio = 0.65
    else:
        max_trim_ratio = 0.55 if heavy_prose_found else 0.30
    new_top = min(new_top, by0 + bh * max_trim_ratio)
    if by1 - new_top < 80:
        return bbox
    return (bx0, new_top, bx1, by1)


# ── Method 1 + 2: Raster images (inline + XObject) ─────────────────────

def _get_raster_image_bboxes(page: fitz.Page) -> List[BBox]:
    bboxes: List[BBox] = []

    # Inline images
    page_dict = page.get_text("dict")
    for b in page_dict.get("blocks", []):
        if b.get("type") == 1:
            bboxes.append(tuple(b["bbox"]))

    # XObject images
    try:
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            try:
                for rect in page.get_image_rects(xref):
                    if not rect.is_empty and not rect.is_infinite:
                        bboxes.append((rect.x0, rect.y0, rect.x1, rect.y1))
            except Exception:
                pass
    except Exception:
        pass
    return bboxes


# ── Drawing-path analysis ───────────────────────────────────────────────

def _get_drawing_rects(page: fitz.Page) -> List[BBox]:
    """
    Return bounding rects of non-trivial drawing operations,
    excluding page-spanning backgrounds, borders, and hairlines.
    """
    pw, ph = page.rect.width, page.rect.height
    rects: List[BBox] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        return rects

    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        rect = fitz.Rect(r)
        if rect.is_empty or rect.is_infinite:
            continue
        w, h = rect.width, rect.height
        if w < 3 and h < 3:
            continue
        # Skip page-spanning backgrounds / header bars / footers.
        # Keep wide drawings if they have meaningful height (real figure content).
        if w > pw * 0.85:
            continue
        if w > pw * 0.7 and h < 80:
            continue
        if h > ph * 0.5 and w < 30:
            continue  # tall thin vertical border
        rects.append((rect.x0, rect.y0, rect.x1, rect.y1))
    return rects


def _find_drawing_top(
    drawing_rects: List[BBox],
    col_left: float,
    col_right: float,
    caption_y: float,
    search_above: float = 900,
) -> Optional[float]:
    """
    Among drawing paths within the column and above the caption, find the
    topmost y. Returns the figure's top boundary based on actual drawing paths.
    """
    tops: List[float] = []
    for rx0, ry0, rx1, ry1 in drawing_rects:
        if ry1 > caption_y + 5:
            continue
        if ry0 < caption_y - search_above:
            continue
        # Drawing must be at least partially inside the column
        # (center-x within column, or any overlap ≥ 5px)
        center_x = (rx0 + rx1) / 2
        in_column = (col_left <= center_x <= col_right) or (
            min(rx1, col_right) - max(rx0, col_left) >= 5
        )
        if not in_column:
            continue
        tops.append(ry0)
    return min(tops) if tops else None


def _expand_caption_column_bounds(
    col_left: float,
    col_right: float,
    caption_y: float,
    drawing_rects: List[BBox],
    already_covered: List[BBox],
    page_width: float,
    max_expand: float = 220.0,
    probe_pad: float = 120.0,
) -> Tuple[float, float]:
    """
    Expand caption-derived horizontal bounds using nearby visual evidence
    (drawing paths / raster boxes) to avoid clipping figure sides.
    Expansion is bounded to reduce cross-column bleed.
    """
    base_left = col_left
    base_right = col_right
    candidate_left = col_left
    candidate_right = col_right

    # Search just above the caption where figure content typically sits.
    y_min = caption_y - 520
    y_max = caption_y + 10
    probe_left = col_left - probe_pad
    probe_right = col_right + probe_pad

    for rx0, ry0, rx1, ry1 in list(drawing_rects) + list(already_covered):
        if ry1 < y_min or ry0 > y_max:
            continue
        h_overlap = min(rx1, probe_right) - max(rx0, probe_left)
        if h_overlap < 20:
            continue
        candidate_left = min(candidate_left, rx0 - 8)
        candidate_right = max(candidate_right, rx1 + 8)

    # Bound expansion so we don't absorb unrelated neighboring columns.
    new_left = max(0.0, max(base_left - max_expand, candidate_left))
    new_right = min(page_width, min(base_right + max_expand, candidate_right))
    if new_right - new_left < 40:
        return col_left, col_right
    return new_left, new_right


def _expand_bbox_by_neighbor_visuals(
    bbox: BBox,
    drawing_rects: List[BBox],
    raster_rects: List[BBox],
    page_width: float,
    side_gap: float = 170.0,
    max_side_expand: float = 280.0,
) -> BBox:
    """
    Expand left/right if strong visual evidence exists just outside current bbox.
    Helps avoid clipped side panels in multi-panel figures.
    """
    x0, y0, x1, y1 = bbox
    by_h = max(1.0, y1 - y0)
    candidates = list(drawing_rects) + list(raster_rects)
    left_target = x0
    right_target = x1
    for rx0, ry0, rx1, ry1 in candidates:
        v_ov = min(y1, ry1) - max(y0, ry0)
        if v_ov <= by_h * 0.22:
            continue
        # Neighbor on the right
        if rx0 >= x1 and (rx0 - x1) <= side_gap:
            right_target = max(right_target, rx1 + 8)
        # Visual strip that already straddles the right edge; allow extension.
        elif rx0 < x1 and rx1 > x1 and (rx1 - x1) >= 14.0:
            right_target = max(right_target, rx1 + 8)
        # Neighbor on the left
        if rx1 <= x0 and (x0 - rx1) <= side_gap:
            left_target = min(left_target, rx0 - 8)
        # Visual strip that straddles the left edge; allow extension.
        elif rx1 > x0 and rx0 < x0 and (x0 - rx0) >= 14.0:
            left_target = min(left_target, rx0 - 8)

    new_x0 = max(0.0, max(x0 - max_side_expand, left_target))
    new_x1 = min(page_width, min(x1 + max_side_expand, right_target))
    if new_x1 - new_x0 < 40:
        return bbox
    return (new_x0, y0, new_x1, y1)


def _expand_bbox_right_by_neighbor_text(
    bbox: BBox,
    text_blocks: List[TextBlock],
    page_width: float,
    *,
    side_gap: float = 180.0,
    max_expand: float = 260.0,
) -> BBox:
    """
    Conservative right-side expansion when figure legends/labels sit just
    outside the detected visual region.
    """
    x0, y0, x1, y1 = bbox
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)

    # Keep scope narrow: large visual blocks that are left-anchored and likely
    # to have a right-side legend area.
    if x0 > 6.0 or bh < 260.0 or (bw / max(1.0, page_width)) > 0.88:
        return bbox

    right_target = x1
    hits = 0
    for tb in text_blocks:
        tx0, ty0, tx1, ty1 = tb.bbox
        if tx0 < x1 or tx0 - x1 > side_gap:
            continue
        v_ov = min(y1, ty1) - max(y0, ty0)
        if v_ov <= 0:
            continue
        txt = (tb.text or "").strip()
        if not txt:
            continue
        tw = tx1 - tx0
        th = ty1 - ty0
        # Accept compact legend-ish blocks; reject body paragraphs.
        if th > 44.0:
            continue
        if tw > 260.0 and len(txt) > 100:
            continue
        if "\n" in txt and len(txt) > 80:
            continue
        right_target = max(right_target, tx1 + 8.0)
        hits += 1

    if hits < 2:
        return bbox
    new_x1 = min(page_width, min(x1 + max_expand, right_target))
    if new_x1 - x0 < 40:
        return bbox
    return (x0, y0, new_x1, y1)


def _is_tiny_top_logo_artifact(
    bbox: BBox,
    caption_guess: str,
    page_width: float,
    page_height: float,
) -> bool:
    """
    Suppress tiny top-page masthead/logo crops (e.g. publisher branding)
    that are not scientific figures.
    """
    if (caption_guess or "").strip():
        return False
    x0, y0, x1, y1 = bbox
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    return (
        y0 <= page_height * 0.10
        and h <= 95.0
        and w <= page_width * 0.55
    )


def _expand_bbox_hmargin(bbox: BBox, page: fitz.Page) -> BBox:
    """
    Add conservative horizontal margin for caption-derived figure crops to
    avoid clipping left/right panels and labels.
    """
    x0, y0, x1, y1 = bbox
    w = max(1.0, x1 - x0)
    pw = float(page.rect.width)
    # Wider multi-panel figures need a bit more margin.
    pad_x = 42.0 if (w / max(1.0, pw)) >= 0.65 else 24.0
    nx0 = max(0.0, x0 - pad_x)
    nx1 = min(pw, x1 + pad_x)
    return (nx0, y0, nx1, y1)


def _expand_bbox_table_safe(bbox: BBox, page: fitz.Page) -> BBox:
    """
    Table-friendly expansion: keep a little more room around grid boundaries
    without pulling in too much neighboring content.
    """
    x0, y0, x1, y1 = bbox
    pw = float(page.rect.width)
    ph = float(page.rect.height)
    nx0 = max(0.0, x0 - 24.0)
    nx1 = min(pw, x1 + 24.0)
    ny0 = max(0.0, y0 - 14.0)
    # Keep bottom anchored near caption boundary to avoid swallowing caption text.
    ny1 = min(ph, y1 + 4.0)
    return (nx0, ny0, nx1, ny1)


# ── Caption-based figure detection ──────────────────────────────────────

def _get_caption_figure_bboxes(
    page: fitz.Page,
    text_blocks: List[TextBlock],
    cfg: ExtractConfig,
    drawing_rects: List[BBox],
    already_covered: List[BBox],
) -> List[BBox]:
    """
    Detect figures by finding "Figure N" / "Fig. N" / "Table N" captions.
    Uses the caption's own x-span for column bounds (+ minor padding)
    and drawing paths to refine the figure's top edge.
    """
    bboxes: List[BBox] = []

    def _caption_kind(text_lower: str) -> Optional[str]:
        if has_table_caption_signal(text_lower):
            return "table"
        if _has_figure_caption_signal(text_lower):
            return "figure"
        return None

    for tb in text_blocks:
        low = tb.text.strip().lower()
        if not any(low.startswith(p) for p in cfg.caption_prefixes):
            continue
        # If table extraction is enabled, keep table handling in tables.json/image
        # pipeline only; do not duplicate table regions as generic figure images.
        if has_table_caption_signal(tb.text) and (cfg.enable_table_extraction or not cfg.include_table_images):
            continue
        this_kind = _caption_kind(low)

        caption_y = tb.bbox[1]
        # Use the caption's own x-range with small padding for column bounds
        # This avoids cross-column contamination
        col_left = max(0, tb.bbox[0] - 20)
        col_right = min(page.rect.width, tb.bbox[2] + 20)
        caption_w = max(1.0, tb.bbox[2] - tb.bbox[0])
        caption_chars = len(tb.text.strip())
        # Short/generic captions (e.g. "Fig. N (continued)") are weak column cues:
        # allow a wider visual probe and slightly larger bounded expansion.
        short_caption = caption_w < page.rect.width * 0.58 and caption_chars <= 48
        dyn_probe_pad = 240.0 if short_caption else 120.0
        dyn_max_expand = min(page.rect.width * 0.48, 320.0) if short_caption else 220.0
        col_left, col_right = _expand_caption_column_bounds(
            col_left,
            col_right,
            caption_y,
            drawing_rects,
            already_covered,
            page.rect.width,
            max_expand=dyn_max_expand,
            probe_pad=dyn_probe_pad,
        )

        # Skip if a raster image SUBSTANTIALLY covers this area
        # (require at least 25% overlap area, not just edge-touching)
        est = (col_left, caption_y - 300, col_right, caption_y)
        est_area = max(1, (est[2] - est[0]) * (est[3] - est[1]))
        skip_caption = False
        for ac in already_covered:
            ox0 = max(est[0], ac[0])
            oy0 = max(est[1], ac[1])
            ox1 = min(est[2], ac[2])
            oy1 = min(est[3], ac[3])
            if ox1 > ox0 and oy1 > oy0:
                overlap_area = (ox1 - ox0) * (oy1 - oy0)
                if overlap_area / est_area > 0.25:
                    skip_caption = True
                    break
        if skip_caption:
            continue

        # If there is another caption above in the same column, do not let
        # drawing search cross that boundary (prevents figure N from absorbing
        # figure N-1 on dense poster layouts).
        col_w = col_right - col_left
        nearest_caption_above_y: Optional[float] = None
        for other in text_blocks:
            if other is tb:
                continue
            other_low = other.text.strip().lower()
            if not any(other_low.startswith(p) for p in cfg.caption_prefixes):
                continue
            other_kind = _caption_kind(other_low)
            if this_kind and other_kind and other_kind != this_kind:
                continue
            if other.bbox[3] > caption_y - 5:
                continue
            h_overlap = min(other.bbox[2], col_right) - max(other.bbox[0], col_left)
            if h_overlap < col_w * 0.2:
                continue
            y_bottom = other.bbox[3]
            if nearest_caption_above_y is None or y_bottom > nearest_caption_above_y:
                nearest_caption_above_y = y_bottom

        max_search_above = 900.0
        if nearest_caption_above_y is not None:
            max_search_above = min(max_search_above, caption_y - nearest_caption_above_y - 5)

        # Figure top: prefer drawing-path analysis
        drawing_top = _find_drawing_top(
            drawing_rects, col_left, col_right, caption_y, search_above=max(60.0, max_search_above)
        )
        if drawing_top is not None:
            fig_top = drawing_top - 20  # generous padding for labels above chart
        else:
            # Guard: if no drawing top is found, only keep this caption-based
            # candidate when there's visible non-text evidence (drawing or raster)
            # in the expected figure region; otherwise this tends to become a
            # text-only strip on dense poster layouts.
            est_top = max(0, caption_y - 320)
            est_region = (col_left, est_top, col_right, caption_y)
            has_visual_evidence = any(
                _intersection_area(est_region, dr) > 1000 for dr in drawing_rects
            ) or any(
                _intersection_area(est_region, ac) > 1000 for ac in already_covered
            )
            if not has_visual_evidence:
                continue

            # Fallback: nearest non-caption text above in same column
            above = []
            for other in text_blocks:
                if other is tb or other.bbox[3] > caption_y - 5:
                    continue
                h_overlap = min(other.bbox[2], col_right) - max(other.bbox[0], col_left)
                if h_overlap < col_w * 0.2:
                    continue
                ol = other.text.strip().lower()
                if any(ol.startswith(p) for p in cfg.caption_prefixes):
                    continue
                above.append(other)
            above.sort(key=lambda t: t.bbox[3], reverse=True)
            fig_top = above[0].bbox[3] + 2 if above else max(0, caption_y - 400)

        if caption_y - fig_top < 60:
            fig_top = max(0, caption_y - 250)

        bboxes.append((col_left, fig_top, col_right, caption_y))

    return bboxes


# ── Main entry point ────────────────────────────────────────────────────

def extract_pdf_with_figure_context(
    pdf_path: str, cfg: ExtractConfig = ExtractConfig()
) -> Tuple[List[FigureResult], List[PageText], List[TableResult]]:
    if fitz is None:
        raise ModuleNotFoundError(
            "PyMuPDF is required for poster PDF extraction. Install with: pip install pymupdf"
        )
    out_dir, img_dir = _ensure_dirs(cfg)
    pdf_name = os.path.basename(pdf_path)

    doc = fitz.open(pdf_path)
    figures: List[FigureResult] = []
    pages_md: List[PageText] = []
    tables: List[TableResult] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_number = page_index + 1
        artifact_figure_bboxes: List[BBox] = []

        # ── Text blocks ──
        blocks = page.get_text("blocks")
        text_blocks = [
            TextBlock(
                bbox=(b[0], b[1], b[2], b[3]),
                text=(b[4] or "").strip(),
                block_type=b[6],
            )
            for b in blocks
            if (b[4] or "").strip()
        ]

        # ── Page text / tables markdown ──
        page_text = page.get_text("text").strip()
        page_tables: List[TableResult] = []
        if cfg.enable_table_extraction:
            page_tables = extract_page_tables(
                pdf_path=pdf_path,
                page=page,
                page_number=page_number,
                parser_preference=cfg.table_parser_preference,
                max_tables_per_page=cfg.table_max_per_page,
            )
            fallback_tables = extract_caption_fallback_tables(
                page=page,
                page_number=page_number,
                text_blocks=text_blocks,
                max_tables=cfg.table_max_per_page,
            )
            if not page_tables:
                page_tables = fallback_tables
            elif fallback_tables:
                fallback_by_key = {}
                for ft in fallback_tables:
                    k = _table_caption_key(ft.caption_guess or ft.markdown.splitlines()[0] if ft.markdown else "")
                    if not k:
                        continue
                    prev = fallback_by_key.get(k)
                    # Prefer richer fallback content when multiple are present.
                    if prev is None or len(ft.markdown or "") > len(prev.markdown or ""):
                        fallback_by_key[k] = ft
                if fallback_by_key:
                    merged_tables: List[TableResult] = []
                    seen_keys: Set[str] = set()
                    for t in page_tables:
                        nearby_caption = find_nearest_table_caption(t.bbox, text_blocks)
                        k = _table_caption_key(nearby_caption or t.caption_guess or "")
                        if k:
                            seen_keys.add(k)
                        fb = fallback_by_key.get(k or "")
                        if fb is not None and _is_weak_parser_table_for_extended_data(t, nearby_caption):
                            merged_tables.append(fb)
                        else:
                            merged_tables.append(t)
                    for k, fb in fallback_by_key.items():
                        if k not in seen_keys:
                            merged_tables.append(fb)
                    page_tables = merged_tables[: cfg.table_max_per_page]
            # Remove parser artifacts that look like figure fragments and have
            # no nearby 'Table N' caption evidence.
            sanitized_tables: List[TableResult] = []
            for t in page_tables:
                nearby_caption = find_nearest_table_caption(t.bbox, text_blocks)
                if _is_false_positive_table(
                    t.markdown,
                    t.row_count,
                    t.col_count,
                    bbox=t.bbox,
                    page_height=float(page.rect.height),
                    page_width=float(page.rect.width),
                    method=t.method or "",
                ):
                    continue
                if nearby_caption and not t.caption_guess:
                    t.caption_guess = nearby_caption
                if _looks_like_figure_artifact_table(t, nearby_caption):
                    artifact_figure_bboxes.append(t.bbox)
                    continue
                sanitized_tables.append(t)
            page_tables = sanitized_tables
            # Render table region crops so UI can display table images by page/source.
            for ti, t in enumerate(page_tables, start=1):
                try:
                    nearby_caption = find_nearest_table_caption(t.bbox, text_blocks)
                    if nearby_caption:
                        t.caption_guess = nearby_caption
                    if cfg.table_crop_expand_caption:
                        render_bbox = expand_table_bbox_with_caption(
                            t.bbox,
                            text_blocks,
                            page_width=float(page.rect.width),
                            page_height=float(page.rect.height),
                        )
                    else:
                        render_bbox = t.bbox
                    x0, y0, x1, y1 = render_bbox
                    if (x1 - x0) < 4 or (y1 - y0) < 4:
                        continue
                    clip = fitz.Rect(x0, y0, x1, y1) & page.rect
                    if clip.is_empty or clip.is_infinite or clip.width < 4 or clip.height < 4:
                        continue
                    zoom = float(cfg.zoom)
                    if cfg.max_image_dim > 0:
                        zoom = min(
                            zoom,
                            cfg.max_image_dim / clip.width,
                            cfg.max_image_dim / clip.height,
                        )
                        zoom = max(0.1, zoom)
                    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
                    img_name = f"page_{page_number:03d}_tbl_{ti:02d}.png"
                    img_path = os.path.join(img_dir, img_name)
                    pix.save(img_path)
                    t.image_file = os.path.relpath(img_path, out_dir)
                    t.bbox = render_bbox
                except Exception:
                    # Keep table markdown even if image crop fails.
                    continue
            tables.extend(page_tables)

        table_md = ""
        if cfg.table_include_in_markdown and page_tables:
            table_sections = []
            for ti, t in enumerate(page_tables, start=1):
                table_sections.append(
                    f"### Table {ti} (detected via {t.method})\n\n{t.markdown}"
                )
            table_md = "\n\n## Detected Tables\n\n" + "\n\n".join(table_sections)

        pages_md.append(
            PageText(
                page=page_number,
                markdown=f"## Page {page_number}\n\n{page_text}{table_md}\n",
            )
        )

        raster_bboxes: List[BBox] = []
        caption_bboxes: List[BBox] = []
        if len(doc) == 1 and not page_tables:
            final_bboxes = [(0.0, 0.0, float(page.rect.width), float(page.rect.height))]
        else:
            # ── Raster images ──
            raster_bboxes = _get_raster_image_bboxes(page)
            raster_bboxes = _filter_tiny(raster_bboxes)
            raster_bboxes = _merge_bboxes(raster_bboxes, margin=30)
            page_area = page.rect.width * page.rect.height
            raster_bboxes = [
                b for b in raster_bboxes
                if _area(b) / page_area >= 0.01
                or ((b[2] - b[0]) >= 100 and (b[3] - b[1]) >= 100)
            ]
            if _should_fallback_to_full_page_image(
                doc_page_count=len(doc),
                page=page,
                raster_bboxes=raster_bboxes,
                text_blocks=text_blocks,
                page_tables=page_tables,
            ):
                raster_bboxes = [(0.0, 0.0, float(page.rect.width), float(page.rect.height))]

            # ── Drawing rects (for refining caption-based bboxes) ──
            drawing_rects = _get_drawing_rects(page)

            # ── Caption-based detection ──
            caption_bboxes = _get_caption_figure_bboxes(
                page, text_blocks, cfg,
                drawing_rects=drawing_rects,
                already_covered=raster_bboxes,
            )
            caption_bboxes = _filter_tiny(caption_bboxes)

            # ── Combine: keep caption figures SEPARATE, only merge rasters into them ──
            caption_final: List[BBox] = []
            raster_final: List[BBox] = []
            used_raster: Set[int] = set()

            for cb in caption_bboxes:
                combined = cb
                for ri, rb in enumerate(raster_bboxes):
                    if _bboxes_overlap(combined, rb, margin=5):
                        combined = (
                            min(combined[0], rb[0]),
                            min(combined[1], rb[1]),
                            max(combined[2], rb[2]),
                            max(combined[3], rb[3]),
                        )
                        used_raster.add(ri)
                caption_final.append(combined)

            # Standalone raster images: skip non-figure sections, expand labels
            _SKIP_KW = ("references", "bibliography", "acknowledgment", "disclosures")
            _TABLE_CAPTION_RE = re.compile(
                r"^\s*(?:extended\s+data\s+)?table\s+\d+",
                re.IGNORECASE,
            )
            for ri, rb in enumerate(raster_bboxes):
                if ri in used_raster:
                    continue
                # Skip if nearby text signals a non-figure section
                skip = False
                for tb in text_blocks:
                    tx0, ty0, tx1, ty1 = tb.bbox
                    if ty1 < rb[1] - 60 or ty0 > rb[3] + 60:
                        continue
                    if tx0 > rb[2] + 100 or tx1 < rb[0] - 100:
                        continue
                    if any(kw in tb.text.lower() for kw in _SKIP_KW):
                        skip = True
                        break
                    if not cfg.include_table_images and _TABLE_CAPTION_RE.match(tb.text.strip()):
                        skip = True
                        break
                if skip:
                    continue
                expanded = _expand_raster_bbox_for_labels(rb, text_blocks)
                expanded = _expand_bbox_by_neighbor_visuals(
                    expanded,
                    drawing_rects=drawing_rects,
                    raster_rects=raster_bboxes,
                    page_width=float(page.rect.width),
                    side_gap=210.0,
                    max_side_expand=300.0,
                )
                expanded = _expand_bbox_right_by_neighbor_text(
                    expanded,
                    text_blocks=text_blocks,
                    page_width=float(page.rect.width),
                )
                raster_final.append(expanded)

            # Re-merge raster images that now overlap after label expansion
            raster_final = _merge_bboxes(raster_final, margin=10)
            # Conservative top cleanup for raster crops too (removes lingering prose
            # lines / bullet dots that can sit above the real figure area).
            raster_final = [
                _trim_top_text_artifacts(
                    b,
                    text_blocks,
                    drawing_rects=drawing_rects,
                    raster_rects=raster_bboxes,
                )
                for b in raster_final
            ]
            raster_final = _filter_tiny(raster_final)

            # Split caption-derived crops into figure-like vs table-like candidates.
            # Tables are trimmed more conservatively so headers/grid edges are preserved.
            caption_tables: List[BBox] = []
            caption_figures: List[BBox] = []
            for b in caption_final:
                if is_table_bbox_candidate(b, text_blocks):
                    caption_tables.append(_expand_bbox_table_safe(b, page))
                else:
                    b2 = _expand_bbox_hmargin(b, page)
                    b2 = _expand_bbox_by_neighbor_visuals(
                        b2,
                        drawing_rects=drawing_rects,
                        raster_rects=raster_bboxes,
                        page_width=float(page.rect.width),
                    )
                    caption_figures.append(b2)

            # Trim body/top text only for figure-like caption crops (raster bboxes are precise).
            caption_figures = [
                _trim_body_text(
                    b,
                    text_blocks,
                    drawing_rects=drawing_rects,
                    raster_rects=raster_bboxes,
                )
                for b in caption_figures
            ]
            caption_figures = [
                _trim_top_text_artifacts(
                    b,
                    text_blocks,
                    drawing_rects=drawing_rects,
                    raster_rects=raster_bboxes,
                )
                for b in caption_figures
            ]
            caption_figures = _filter_tiny(caption_figures)
            caption_tables = _filter_tiny(caption_tables)
            caption_final = caption_figures + caption_tables

            final_bboxes = caption_final + raster_final
            # Recover figure-like regions that were rejected from parser tables.
            if artifact_figure_bboxes:
                final_bboxes.extend(artifact_figure_bboxes)
                final_bboxes = _merge_bboxes(final_bboxes, margin=10)
                final_bboxes = _filter_tiny(final_bboxes)

            # ── Remove figures fully-contained or near-duplicate subregions ──
            deduped: List[BBox] = []
            for i, b in enumerate(final_bboxes):
                if _is_text_strip_artifact(b, text_blocks):
                    continue
                contained = False
                area_b = max(1.0, _area(b))
                for j, other in enumerate(final_bboxes):
                    if i == j:
                        continue
                    area_other = _area(other)
                    # b is inside other (with 10px tolerance)
                    if (other[0] - 10 <= b[0] and b[2] <= other[2] + 10
                            and other[1] - 10 <= b[1] and b[3] <= other[3] + 10):
                        # Keep the larger one (other), skip b
                        if area_other > area_b:
                            contained = True
                            break
                    # Also drop small near-duplicate crops when overlap coverage is high.
                    overlap = _intersection_area(b, other)
                    if overlap <= 0:
                        continue
                    overlap_cov = overlap / area_b
                    if overlap_cov >= 0.85 and area_other >= area_b * 1.15:
                            contained = True
                            break
                if not contained:
                    deduped.append(b)
            final_bboxes = deduped

        # ── Render ──
        for i, bbox in enumerate(final_bboxes, start=1):
            render_bbox = bbox
            render_bbox = _expand_bbox_with_caption_text(
                render_bbox,
                text_blocks,
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
            )
            ctx = get_context_for_bbox(render_bbox, text_blocks, cfg)
            has_fig_caption_signal = (
                _has_figure_caption_signal(ctx.caption_guess)
                or _has_nearby_figure_caption_signal(render_bbox, text_blocks)
            )
            if page_tables and (
                (has_table_caption_signal(ctx.caption_guess) and not has_fig_caption_signal)
                or (
                    _is_table_claimed_region(render_bbox, page_tables)
                    and not has_fig_caption_signal
                )
            ):
                continue
            if _is_tiny_top_logo_artifact(
                render_bbox,
                ctx.caption_guess,
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
            ):
                continue

            clip = fitz.Rect(render_bbox)
            zoom = float(cfg.zoom)
            if clip.width > 0 and clip.height > 0 and cfg.max_image_dim > 0:
                zoom = min(
                    zoom,
                    cfg.max_image_dim / clip.width,
                    cfg.max_image_dim / clip.height,
                )
                zoom = max(0.1, zoom)
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)

            img_name = f"page_{page_number:03d}_img_{i:02d}.png"
            img_path = os.path.join(img_dir, img_name)
            pix.save(img_path)

            figures.append(
                FigureResult(
                    page=page_number,
                    image_file=os.path.relpath(img_path, out_dir),
                    bbox=render_bbox,
                    context=ctx,
                )
            )

        if final_bboxes:
            print(
                f"[{pdf_name}] Page {page_number}: {len(final_bboxes)} figures "
                f"({len(raster_bboxes)} raster, {len(caption_bboxes)} caption-based)"
            )

    print(f"[{pdf_name}] 📊 Total: {len(figures)} figures from {len(doc)} pages\n")
    doc.close()
    return figures, pages_md, tables
