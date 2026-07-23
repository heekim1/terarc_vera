from __future__ import annotations

import re
from typing import Any, List, Tuple

try:
    from .models import TableResult, TextBlock
except ImportError:
    from models import TableResult, TextBlock

BBox = Tuple[float, float, float, float]

_TABLE_CAPTION_LINE_RE = re.compile(
    r"(^|\n)\s*(?:extended\s+data\s+)?table[\s\u00a0\u202f:.\-]*\d+[a-z]?\b",
    re.IGNORECASE,
)


def has_table_caption_signal(text: str) -> bool:
    """Match standalone table captions, not inline references like '(Table 1)'."""
    return _TABLE_CAPTION_LINE_RE.search((text or "").strip()) is not None


def _is_extended_data_table_caption(text: str) -> bool:
    return re.search(r"(^|\n)\s*extended\s+data\s+table[\s\u00a0\u202f:.\-]*\d+[a-z]?\b", (text or "").strip(), re.IGNORECASE) is not None


def _text_numeric_ratio(text: str) -> float:
    chars = [ch for ch in (text or "") if not ch.isspace()]
    if not chars:
        return 0.0
    numericish = sum(
        1 for ch in chars if ch.isdigit() or ch in {"%", ".", "(", ")", "-", "<", ">", "="}
    )
    return numericish / max(1, len(chars))


def _is_paragraph_like_block(tb: TextBlock, page_width: float) -> bool:
    tx0, ty0, tx1, ty1 = tb.bbox
    tw = tx1 - tx0
    th = ty1 - ty0
    txt = (tb.text or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    avg_len = sum(len(ln) for ln in lines) / max(1, len(lines))
    return (
        th >= 40.0
        or (tw >= page_width * 0.34 and len(txt) >= 140 and avg_len >= 40)
        or ("\n" in txt and len(txt) >= 120 and _text_numeric_ratio(txt) < 0.12)
    )


def _is_tableish_block(tb: TextBlock, page_width: float) -> bool:
    tx0, ty0, tx1, ty1 = tb.bbox
    tw = tx1 - tx0
    txt = (tb.text or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if not lines:
        return False
    low = txt.lower()
    numeric_ratio = _text_numeric_ratio(txt)
    keyword_hit = any(
        k in low for k in ("p-value", "hr (", "ci)", "confidence interval", "hazard ratio")
    )
    short_line_count = sum(1 for ln in lines if len(ln) <= 40)
    return (
        keyword_hit
        or numeric_ratio >= 0.16
        or (tw >= page_width * 0.58 and len(lines) >= 4 and short_line_count >= max(3, len(lines) // 2))
        or (len(lines) >= 8 and short_line_count >= max(5, len(lines) // 2))
    )


def extract_caption_fallback_tables(
    page: Any,
    page_number: int,
    text_blocks: List[TextBlock],
    max_tables: int,
) -> List[TableResult]:
    """
    Conservative fallback for parser misses:
    require a standalone 'Table N' caption line, then keep only wide/table-like
    blocks directly below it until normal body prose resumes.
    """
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)
    blocks = sorted(text_blocks, key=lambda t: (t.bbox[1], t.bbox[0]))
    results: List[TableResult] = []

    for i, tb in enumerate(blocks):
        cap_text = (tb.text or "").strip()
        if not has_table_caption_signal(cap_text):
            continue

        tx0, ty0, tx1, ty1 = tb.bbox
        bbox_left = max(0.0, min(tx0 - 8.0, 18.0))
        bbox_right = min(page_width, max(tx1 + 8.0, page_width - 18.0))
        bbox_top = max(0.0, ty0 - 4.0)
        bbox_bottom = ty1 + 8.0

        collected_lines: List[str] = []
        tableish_hits = 0
        for j in range(i + 1, len(blocks)):
            nb = blocks[j]
            ntx = (nb.text or "").strip()
            if not ntx:
                continue
            if has_table_caption_signal(ntx):
                break
            if nb.bbox[1] <= ty1:
                continue
            if nb.bbox[1] - bbox_bottom > 120.0:
                break
            if nb.bbox[1] - ty1 > 520.0:
                break

            nb_width = nb.bbox[2] - nb.bbox[0]
            h_overlap = min(nb.bbox[2], bbox_right) - max(nb.bbox[0], bbox_left)
            aligned_with_table = h_overlap >= max(40.0, nb_width * 0.60)
            if (
                nb_width < page_width * 0.54
                and not _is_tableish_block(nb, page_width)
                and not (tableish_hits > 0 and aligned_with_table)
            ):
                if tableish_hits > 0:
                    break
                continue

            if _is_paragraph_like_block(nb, page_width) and not _is_tableish_block(nb, page_width):
                if tableish_hits > 0:
                    break
                continue

            bbox_left = max(0.0, min(bbox_left, nb.bbox[0] - 6.0))
            bbox_right = min(page_width, max(bbox_right, nb.bbox[2] + 6.0))
            bbox_bottom = min(page_height, max(bbox_bottom, nb.bbox[3] + 4.0))
            collected_lines.extend([ln.strip() for ln in ntx.splitlines() if ln.strip()])
            if _is_tableish_block(nb, page_width):
                tableish_hits += 1

        # Extended Data tables can be compact; allow a lower threshold.
        is_extended_data = _is_extended_data_table_caption(cap_text)
        min_tableish_hits = 1 if is_extended_data else 2
        min_collected_lines = 4 if is_extended_data else 8
        if tableish_hits < min_tableish_hits or len(collected_lines) < min_collected_lines:
            continue

        markdown_lines = [cap_text] + collected_lines
        results.append(
            TableResult(
                page=page_number,
                bbox=(bbox_left, bbox_top, bbox_right, bbox_bottom),
                method="caption_fallback",
                markdown="\n".join(markdown_lines[:120]).strip(),
                row_count=len(markdown_lines),
                col_count=0,
                caption_guess=re.sub(r"\s+", " ", cap_text)[:320],
            )
        )
        if len(results) >= max_tables:
            break

    return results


def find_nearest_table_caption(
    bbox: BBox,
    text_blocks: List[TextBlock],
    max_gap: float = 320.0,
) -> str:
    """
    Find nearby text that looks like a table caption (e.g., 'Table 1 ...'),
    including multi-line captions above or below the table region.
    """
    bx0, by0, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    bcx = (bx0 + bx1) / 2.0
    best_text = ""
    best_score = 10**9
    blocks = sorted(text_blocks, key=lambda t: (t.bbox[1], t.bbox[0]))

    def _compose_caption(start_idx: int) -> str:
        parts = []
        base = blocks[start_idx]
        parts.append((base.text or "").strip())
        _, _, prev_x1, prev_y1 = base.bbox
        for j in range(start_idx + 1, min(len(blocks), start_idx + 5)):
            nb = blocks[j]
            ntx = (nb.text or "").strip()
            if not ntx:
                continue
            nlow = ntx.lower()
            if has_table_caption_signal(ntx) or nlow.startswith("fig") or nlow.startswith("figure"):
                break
            nx0, ny0, nx1, ny1 = nb.bbox
            v_gap = ny0 - prev_y1
            h_overlap = min(nx1, prev_x1) - max(nx0, bx0)
            if v_gap > 32 or h_overlap < bw * 0.12:
                break
            parts.append(ntx)
            prev_x1, prev_y1 = nx1, ny1
        return re.sub(r"\s+", " ", " ".join(parts)).strip()

    for i, tb in enumerate(blocks):
        txt = (tb.text or "").strip()
        if not has_table_caption_signal(txt):
            continue
        tx0, ty0, tx1, ty1 = tb.bbox
        tw = max(1.0, tx1 - tx0)
        tcx = (tx0 + tx1) / 2.0
        max_dx = max(56.0, bw * 0.20) + min(90.0, tw * 0.35)
        if abs(tcx - bcx) > max_dx:
            continue
        h_overlap = min(tx1, bx1) - max(tx0, bx0)
        if h_overlap < bw * 0.18:
            continue
        d_above = by0 - ty1
        d_below = ty0 - by1
        d = min(abs(d_above), abs(d_below))
        if d > max_gap:
            continue
        below_bias = -6.0 if d_below >= -8 and d_below <= max_gap else 0.0
        score = d + below_bias
        if score < best_score:
            best_score = score
            best_text = _compose_caption(i)[:320]
    return best_text


def expand_table_bbox_with_caption(
    bbox: BBox,
    text_blocks: List[TextBlock],
    page_width: float,
    page_height: float,
    max_gap: float = 320.0,
) -> BBox:
    """
    Expand a table crop to include the nearest standalone table caption above or below.
    """
    bx0, by0, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    blocks = sorted(text_blocks, key=lambda t: (t.bbox[1], t.bbox[0]))
    best_idx = -1
    best_score = 10**9

    def _caption_bounds(start_idx: int) -> BBox:
        cap = blocks[start_idx].bbox
        cx0, cy0, cx1, cy1 = cap
        prev_y1 = cy1
        for j in range(start_idx + 1, min(len(blocks), start_idx + 5)):
            nb = blocks[j]
            ntx = (nb.text or "").strip()
            if not ntx:
                continue
            nlow = ntx.lower()
            if has_table_caption_signal(ntx) or nlow.startswith("fig") or nlow.startswith("figure"):
                break
            nx0, ny0, nx1, ny1 = nb.bbox
            v_gap = ny0 - prev_y1
            h_overlap = min(nx1, cx1) - max(nx0, cx0)
            if v_gap > 32 or h_overlap < max(24.0, (cx1 - cx0) * 0.10):
                break
            cx0 = min(cx0, nx0)
            cy0 = min(cy0, ny0)
            cx1 = max(cx1, nx1)
            cy1 = max(cy1, ny1)
            prev_y1 = ny1
        return (cx0, cy0, cx1, cy1)

    bcx = (bx0 + bx1) / 2.0
    for i, tb in enumerate(blocks):
        txt = (tb.text or "").strip()
        if not has_table_caption_signal(txt):
            continue
        tx0, ty0, tx1, ty1 = tb.bbox
        tw = max(1.0, tx1 - tx0)
        tcx = (tx0 + tx1) / 2.0
        # Avoid binding a table to an unrelated "Table N" line (multi-column proofs).
        max_dx = max(56.0, bw * 0.20) + min(90.0, tw * 0.35)
        if abs(tcx - bcx) > max_dx:
            continue
        h_overlap = min(tx1, bx1) - max(tx0, bx0)
        if h_overlap < bw * 0.18:
            continue
        d_above = by0 - ty1
        d_below = ty0 - by1
        d = min(abs(d_above), abs(d_below))
        if d > max_gap:
            continue
        below_bias = -6.0 if -8 <= d_below <= max_gap else 0.0
        score = d + below_bias
        if score < best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        return bbox

    cx0, cy0, cx1, cy1 = _caption_bounds(best_idx)
    nx0 = max(0.0, min(bx0, cx0 - 6.0))
    ny0 = max(0.0, min(by0, cy0 - 6.0))
    nx1 = min(page_width, max(bx1, cx1 + 6.0))
    ny1 = min(page_height, max(by1, cy1 + 6.0))
    orig_area = max(1.0, (bx1 - bx0) * (by1 - by0))
    orig_h = max(1.0, by1 - by0)
    new_area = max(1.0, (nx1 - nx0) * (ny1 - ny0))
    new_h = ny1 - ny0
    # Merging the wrong caption can balloon the crop across the page.
    if new_area > orig_area * 3.5:
        return bbox
    if new_h > orig_h * 3.0 and orig_h > 45.0:
        return bbox
    return (nx0, ny0, nx1, ny1)


def is_table_bbox_candidate(bbox: BBox, text_blocks: List[TextBlock]) -> bool:
    """
    Infer whether a caption-derived bbox corresponds to a table by checking
    for a nearby 'Table ...' caption directly below with horizontal overlap.
    """
    bx0, _, bx1, by1 = bbox
    bw = max(1.0, bx1 - bx0)
    for tb in text_blocks:
        txt = (tb.text or "").strip()
        if not has_table_caption_signal(txt):
            continue
        dy = tb.bbox[1] - by1
        if dy < -12 or dy > 90:
            continue
        h_overlap = min(tb.bbox[2], bx1) - max(tb.bbox[0], bx0)
        if h_overlap >= bw * 0.18:
            return True
    return False
