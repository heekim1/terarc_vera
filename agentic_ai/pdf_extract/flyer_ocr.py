"""
Rasterize PDF pages and OCR them for image-only / scanned flyer PDFs.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple
from urllib.parse import quote


def rasterize_and_ocr_pdf_pages(
    pdf_path: str,
    out_dir: str,
    *,
    zoom: int = 2,
    tesseract_config: str = "--oem 3 --psm 3",
    page_header_suffix: str = "flyer PDF — OCR",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns:
      - pages: [{"page": 1-based int, "markdown": str}, ...]
      - figures: list of dicts for figures.json (full-page PNG per page)
    """
    try:
        import fitz  # PyMuPDF
    except Exception as e:  # pragma: no cover
        raise ModuleNotFoundError("PyMuPDF is required. pip install pymupdf") from e
    try:
        import cv2  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ModuleNotFoundError(
            "OpenCV required for flyer PDF OCR. pip install opencv-python-headless"
        ) from e
    try:
        import pytesseract  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ModuleNotFoundError(
            "pytesseract required (and tesseract binary on PATH)."
        ) from e

    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    source_bn = os.path.basename(pdf_path)
    safe_q = quote(source_bn, safe="")
    src_url = f"/source-file?name={safe_q}"

    z = max(1, min(int(zoom), 4))
    mat = fitz.Matrix(z, z)
    cfg = (tesseract_config or "").strip() or "--oem 3 --psm 3"

    pages_out: List[Dict[str, Any]] = []
    figures_out: List[Dict[str, Any]] = []

    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image_file = f"images/page_{i:03d}_full.png"
            out_png = os.path.join(out_dir, image_file)
            pix.save(out_png)

            img = cv2.imread(out_png)
            if img is None:
                body = ""
            else:
                body = (pytesseract.image_to_string(img, config=cfg) or "").strip()
                if not body:
                    body = (
                        pytesseract.image_to_string(img, config="--oem 3 --psm 1") or ""
                    ).strip()

            display = (body or "[no OCR text]").strip()
            suffix = (page_header_suffix or "").strip()
            if suffix:
                header = f"## Page {i} ({suffix})\n\n"
            else:
                header = f"## Page {i}\n\n"
            pages_out.append(
                {
                    "page": i,
                    "markdown": f"{header}{display}",
                }
            )
            figures_out.append(
                {
                    "page": i,
                    "image_file": image_file,
                    "source_basename": source_bn,
                    "source_document_url": src_url,
                    "bbox": [0, 0, float(page.rect.width), float(page.rect.height)],
                    "context": {
                        "caption_guess": "",
                        "text_above": "",
                        "text_below": "",
                    },
                }
            )
    finally:
        doc.close()

    return pages_out, figures_out
