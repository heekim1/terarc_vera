import re
from typing import List
try:
    from .models import BBox, TextBlock, ImageContext
    from .config import ExtractConfig
except ImportError:
    from models import BBox, TextBlock, ImageContext
    from config import ExtractConfig

def get_context_for_bbox(img_bbox: BBox, text_blocks: List[TextBlock], cfg: ExtractConfig) -> ImageContext:
    x0, y0, x1, y1 = img_bbox
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)

    above, below, left, right, inside = [], [], [], [], []
    for tb in text_blocks:
        tx0, ty0, tx1, ty1 = tb.bbox
        overlaps = not (tx1 < x0 or tx0 > x1 or ty1 < y0 or ty0 > y1)
        if overlaps:
            inside.append(tb)
        if ty1 <= y0:
            above.append(tb)
        elif ty0 >= y1:
            below.append(tb)
        elif tx1 <= x0:
            left.append(tb)
        elif tx0 >= x1:
            right.append(tb)

    above_sorted = sorted(above, key=lambda t: abs(t.bbox[3] - y0))
    below_sorted = sorted(below, key=lambda t: abs(t.bbox[1] - y1))
    left_sorted = sorted(left, key=lambda t: abs(t.bbox[2] - x0))
    right_sorted = sorted(right, key=lambda t: abs(t.bbox[0] - x1))

    above_text = "\n".join(t.text for t in above_sorted[: cfg.above_blocks]).strip()
    below_text = "\n".join(t.text for t in below_sorted[: cfg.below_blocks]).strip()

    caption = ""
    scan_below = below_sorted[: cfg.caption_scan_blocks]
    scan_above = above_sorted[: cfg.caption_scan_blocks]
    scan_left = left_sorted[: cfg.caption_scan_blocks]
    scan_right = right_sorted[: cfg.caption_scan_blocks]

    caption_re = re.compile(
        r"^\s*(?:extended\s+data\s+)?(?:fig(?:ure)?|table)\.?\s*\d+\b",
        re.IGNORECASE,
    )

    def is_caption_line(s: str) -> bool:
        s2 = s.strip().lower()
        return bool(caption_re.search(s2)) or any(s2.startswith(p) for p in cfg.caption_prefixes)

    candidates = [t for t in (inside + scan_below + scan_above + scan_left + scan_right) if is_caption_line(t.text)]
    if candidates:
        def _score(tb: TextBlock) -> float:
            tx0, ty0, tx1, ty1 = tb.bbox
            h_overlap = max(0.0, min(tx1, x1) - max(tx0, x0))
            v_overlap = max(0.0, min(ty1, y1) - max(ty0, y0))
            h_ratio = h_overlap / bw
            v_ratio = v_overlap / bh

            if not (tx1 < x0 or tx0 > x1 or ty1 < y0 or ty0 > y1):
                dist = 0.0
                side_bias = -8.0  # strongest: caption already inside crop
                align_penalty = 0.0
            elif ty0 >= y1:
                dist = ty0 - y1
                side_bias = -3.0  # slight preference for below
                align_penalty = 120.0 if h_ratio < 0.08 else (32.0 if h_ratio < 0.20 else 0.0)
            elif ty1 <= y0:
                dist = y0 - ty1
                side_bias = 0.0
                align_penalty = 120.0 if h_ratio < 0.08 else (36.0 if h_ratio < 0.20 else 0.0)
            elif tx0 >= x1:
                dist = tx0 - x1
                side_bias = -2.0  # common layout: caption on right
                align_penalty = 120.0 if v_ratio < 0.10 else (30.0 if v_ratio < 0.22 else 0.0)
            else:
                dist = x0 - tx1
                side_bias = 0.0
                align_penalty = 120.0 if v_ratio < 0.10 else (30.0 if v_ratio < 0.22 else 0.0)

            return dist + side_bias + align_penalty

        best = min(candidates, key=_score)
        caption = (best.text or "").strip()

    return ImageContext(caption_guess=caption, text_above=above_text, text_below=below_text)