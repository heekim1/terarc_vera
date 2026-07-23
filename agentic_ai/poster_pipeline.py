import json
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
from urllib.parse import quote

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from pdf_extract.config import AIExtractConfig
from pdf_extract.ai_pipeline import run_ai_extraction
from pdf_extract.flyer_ocr import rasterize_and_ocr_pdf_pages
from resources_layout import CLASSIFIER_JSON_NAME

POSTER_INDEX_VERSION = 1
POSTER_PNG_INDEX_VERSION = 1
POSTER_DOC_INDEX_VERSION = 2
FLYER_PDF_INDEX_VERSION = 1
FLYER_PNG_INDEX_VERSION = 1
FLYER_DOC_INDEX_VERSION = 1


def _ingest_skip_uses_file_stamp() -> bool:
    """When false (default), skip re-extract/embed if the file is recorded in the tracker AND
    on-disk outputs exist — stamp value is ignored.  Safe for cross-VM copies where mtime changes.
    Set INGEST_USE_FILE_STAMP_FOR_SKIP=true to restore strict mtime/size matching."""
    return os.getenv("INGEST_USE_FILE_STAMP_FOR_SKIP", "false").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _load_embedding_tracker(tracker_file: str) -> dict:
    """
    Load incremental-embed tracker JSON. Empty files (e.g. touch before first run),
    whitespace-only, or invalid JSON are treated as a fresh tracker — no crash.
    """
    if not os.path.isfile(tracker_file):
        return {"version": 0, "files": {}}
    try:
        with open(tracker_file, "r", encoding="utf-8") as f:
            raw = f.read()
        if not raw.strip():
            return {"version": 0, "files": {}}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {"version": 0, "files": {}}
        files = data.get("files")
        if not isinstance(files, dict):
            data["files"] = {}
        return data
    except (json.JSONDecodeError, OSError, UnicodeDecodeError, TypeError):
        return {"version": 0, "files": {}}


def _safe_id(name: str) -> str:
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return stem or "poster"


def _file_stamp(path: str) -> str:
    st = os.stat(path)
    return f"{st.st_mtime_ns}-{st.st_size}"


def _tracker_entry_stamp(entry: Any) -> str:
    """Stamp from tracker value (legacy str or categorized dict)."""
    if isinstance(entry, dict):
        return str(entry.get("stamp") or "")
    return str(entry or "")


def _make_tracker_entry(stamp: str, *, category: Optional[str] = None, inp: Any = None) -> Any:
    """Categorized tracker entry; legacy pipelines may still store plain stamp strings."""
    meta: Dict[str, Any] = {"stamp": stamp}
    if inp is not None:
        meta["category"] = getattr(inp, "category", None)
        meta["resource_type"] = getattr(inp, "resource_type", None)
        meta["conference"] = getattr(inp, "conference", None)
        meta["year"] = getattr(inp, "year", None)
        meta["document_id"] = getattr(inp, "document_id", None)
        meta["content_type"] = getattr(inp, "content_type", None)
    elif category:
        meta["category"] = category
    return meta


def _tracked_stamp_with_filename_fallback(tracked: Dict[str, Any], current_path: str) -> str:
    """
    Resolve a tracked file stamp with a filename fallback.
    This keeps incremental checks stable when absolute roots change
    (e.g., host path vs /app path inside Docker).
    """
    if current_path in tracked:
        return _tracker_entry_stamp(tracked[current_path])
    filename = os.path.basename(current_path)
    matches = [
        _tracker_entry_stamp(stamp)
        for path, stamp in tracked.items()
        if os.path.basename(path) == filename
    ]
    matches = [m for m in matches if m]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1 and len(set(matches)) == 1:
        return matches[0]
    return ""


def _corpus_tracker_key(resource_type: str, category: str, source_path: str) -> str:
    from resources_layout import corpus_tracker_key

    return corpus_tracker_key(resource_type, category, source_path)


def _migrate_tracked_entry(tracked: Dict[str, Any], tracker_key: str, abs_path: str) -> None:
    """Move a legacy absolute-path tracker entry onto the stable corpus key."""
    if tracker_key in tracked:
        return
    if abs_path in tracked:
        tracked[tracker_key] = tracked.pop(abs_path)
        return
    filename = os.path.basename(abs_path)
    legacy_keys = [k for k in tracked if os.path.basename(str(k)) == filename and "|" not in str(k)]
    if len(legacy_keys) == 1:
        tracked[tracker_key] = tracked.pop(legacy_keys[0])


def _tracked_stamp_for_corpus(
    tracked: Dict[str, Any],
    *,
    tracker_key: str,
    abs_path: str,
) -> str:
    _migrate_tracked_entry(tracked, tracker_key, abs_path)
    if tracker_key in tracked:
        return _tracker_entry_stamp(tracked[tracker_key])
    if abs_path in tracked:
        return _tracker_entry_stamp(tracked[abs_path])
    return _tracked_stamp_with_filename_fallback(tracked, abs_path)


def _file_in_tracker(tracked: Dict[str, Any], path: str) -> bool:
    """True if the file has any recorded entry (by path or filename) in the tracker.
    Used in presence-only skip mode: re-ingest only when the file is completely absent
    from the tracker, regardless of stamp value.  Cross-VM safe."""
    return bool(_tracked_stamp_with_filename_fallback(tracked, path))


def _corpus_file_in_tracker(
    tracked: Dict[str, Any], *, tracker_key: str, abs_path: str
) -> bool:
    """Corpus-variant: presence check using stable tracker_key with abs_path fallback."""
    return bool(_tracked_stamp_for_corpus(tracked, tracker_key=tracker_key, abs_path=abs_path))


_EXTRACTED_PAGE_HEADER_RE = re.compile(r"^## Page \d+\s*\n?", re.MULTILINE)
_SLIDE_BOILERPLATE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"Content of this presentation is the property of the author.*?reuse\.?\s*",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"Presented\s+By\s+.+?\s+at\s+.+?(?:Symposium|Meeting|Congress|Annual\s+Meeting|ASCO|ESMO|AACR)[^\n]*",
        re.IGNORECASE,
    ),
    re.compile(
        r"Copyright\s+©\s+.+?(?:\.|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:Slide|SLIDE)\s+\d+\s*$",
        re.MULTILINE,
    ),
    re.compile(
        r"^\s*(?:Background|Conclusions?|Acknowledgments?|Study\s+Design|Methods?|Results?)\s*:?\s*$",
        re.MULTILINE | re.IGNORECASE,
    ),
)
# PowerPoint/InDesign PDFs often emit one bullet glyph per list item in the text layer.
_GLYPH_ONLY_LINE_RE = re.compile(
    r"^[\s●•·\*\-–—▪▫◦‣⁃○◎□■►｜|，。、；：""''（）【】《》]+$"
)
_BULLET_CHARS = frozenset("●•·▪▫◦‣⁃")


def _markdown_body_text(markdown: str) -> str:
    """Text content excluding per-page ## Page N headers."""
    parts: List[str] = []
    for part in re.split(r"\n(?=## Page \d+)", markdown or ""):
        part = part.strip()
        if not part:
            continue
        part = _EXTRACTED_PAGE_HEADER_RE.sub("", part, count=1).strip()
        if part:
            parts.append(part)
    return "\n\n".join(parts).strip()


def _strip_slide_deck_boilerplate(text: str) -> str:
    """Remove common conference slide footers/labels that are not poster body text."""
    body = (text or "").strip()
    for pat in _SLIDE_BOILERPLATE_PATTERNS:
        body = pat.sub(" ", body)
    body = re.sub(r"<br\s*/?>", " ", body, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", body).strip()


def _page_markdown_body_normalized(markdown: str) -> str:
    """Per-page body with slide-deck boilerplate and HTML breaks removed."""
    return _strip_slide_deck_boilerplate(_markdown_body_text(markdown))


def _markdown_has_extracted_body(markdown: str, *, min_chars: int = 40) -> bool:
    return len(_markdown_body_text(markdown)) >= min_chars


def _page_texts_have_body(page_texts: list, *, min_chars: int = 40) -> bool:
    combined = "\n\n".join(
        _markdown_body_text(
            (p.get("markdown") if isinstance(p, dict) else getattr(p, "markdown", "")) or ""
        )
        for p in (page_texts or [])
    )
    return len(combined.strip()) >= min_chars


def _substantive_page_bodies(page_texts: list, *, min_page_chars: int = 40) -> List[str]:
    """Per-page text after removing headers and conference-slide boilerplate."""
    bodies: List[str] = []
    for p in page_texts or []:
        md = (p.get("markdown") if isinstance(p, dict) else getattr(p, "markdown", "")) or ""
        norm = _page_markdown_body_normalized(md)
        if len(norm) >= min_page_chars:
            bodies.append(norm)
    return bodies


def _page_texts_glyph_spam_line_ratio(page_texts: list) -> float:
    """Share of non-empty lines that are only decorative glyphs (common in light extract)."""
    line_count = 0
    glyph_lines = 0
    for p in page_texts or []:
        md = (p.get("markdown") if isinstance(p, dict) else getattr(p, "markdown", "")) or ""
        body = _markdown_body_text(md)
        for ln in body.splitlines():
            stripped = ln.strip()
            if not stripped:
                continue
            line_count += 1
            if len(stripped) <= 6 and _GLYPH_ONLY_LINE_RE.match(stripped):
                glyph_lines += 1
    if line_count == 0:
        return 0.0
    return glyph_lines / line_count


def _text_bullet_char_ratio(text: str) -> float:
    if not text:
        return 0.0
    bullets = sum(1 for c in text if c in _BULLET_CHARS)
    return bullets / len(text)


def _page_texts_extract_glyph_spam(page_texts: list) -> bool:
    """True when extract is mostly PyMuPDF bullet-glyph noise, not readable prose."""
    max_line_ratio = float(
        os.getenv("INGEST_EXTRACT_MAX_GLYPH_LINE_RATIO", "0.12") or "0.12"
    )
    max_char_ratio = float(
        os.getenv("INGEST_EXTRACT_MAX_BULLET_CHAR_RATIO", "0.35") or "0.35"
    )
    if _page_texts_glyph_spam_line_ratio(page_texts) > max_line_ratio:
        return True
    combined = "\n\n".join(
        _markdown_body_text(
            (p.get("markdown") if isinstance(p, dict) else getattr(p, "markdown", "")) or ""
        )
        for p in (page_texts or [])
    )
    return _text_bullet_char_ratio(combined) > max_char_ratio


def _page_texts_extract_quality_ok(page_texts: list) -> bool:
    """
    True when extract likely includes slide bodies, not only titles + repeated footers.

    PowerPoint/conference PDFs often expose only the slide title and a repeated
    'Presented By … at … Symposium' (or ASCO reuse) line; charts/bullets are images.
    """
    if not _page_texts_have_body(page_texts):
        return False

    if _page_texts_extract_glyph_spam(page_texts):
        return False

    page_count = len(page_texts or [])
    bodies = _substantive_page_bodies(page_texts)
    if not bodies:
        return False

    lengths = sorted(len(b) for b in bodies)
    total = sum(lengths)
    median = lengths[len(lengths) // 2]
    longest = lengths[-1]

    # Whole document still too thin after stripping boilerplate.
    min_total = int(os.getenv("INGEST_EXTRACT_MIN_TOTAL_CHARS", "800") or "800")
    if total < max(200, min_total):
        return False

    # One long title slide + empty "Slide N" pages (common on ASCO/GI decks).
    if page_count >= 3 and len(bodies) < max(2, page_count // 3):
        return False

    if page_count >= 3:
        # Later slides need real paragraphs, not lone section titles (≥100 chars each).
        tail = _substantive_page_bodies(page_texts[1:], min_page_chars=100)
        tail_total = sum(len(b) for b in tail)
        min_tail = int(os.getenv("INGEST_EXTRACT_MIN_TAIL_CHARS", "400") or "400")
        if tail_total < min_tail or len(tail) < max(1, (page_count - 1) // 4):
            return False

    min_longest = int(os.getenv("INGEST_EXTRACT_MIN_LONGEST_PAGE_CHARS", "280") or "280")
    if longest < min_longest:
        return False

    # Many pages with only a short repeated footer line after stripping.
    if page_count >= 4 and median < 100 and longest < 600:
        return False

    return True


def _page_texts_total_body_chars(page_texts: list) -> int:
    total = 0
    for p in page_texts or []:
        md = (p.get("markdown") if isinstance(p, dict) else getattr(p, "markdown", "")) or ""
        total += len(_markdown_body_text(md))
    return total


def _ingest_pdf_ocr_zoom_escalate_enabled() -> bool:
    """Bump raster zoom (e.g. 3→4) when OCR text is still thin (all PDF ingest paths)."""
    raw = os.getenv("INGEST_PDF_OCR_ZOOM_ESCALATE")
    if raw is None or str(raw).strip() == "":
        raw = os.getenv("POSTER_PDF_OCR_ZOOM_ESCALATE", "true")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def resolve_ingest_pdf_ocr_zoom(requested: Optional[int] = None) -> int:
    """
    Starting OCR raster zoom for corpus ingest (capped 1–4).

    Env: INGEST_PDF_OCR_ZOOM, else POSTER_PDF_ZOOM (default 3).
    """
    if requested is not None:
        try:
            z = int(requested)
        except (TypeError, ValueError):
            z = 3
    else:
        raw = (os.getenv("INGEST_PDF_OCR_ZOOM") or os.getenv("POSTER_PDF_ZOOM") or "3").strip()
        try:
            z = int(raw or "3")
        except ValueError:
            z = 3
    return max(1, min(z, 4))


def resolve_flyer_pdf_ocr_zoom(requested: Optional[int] = None) -> int:
    """Flyer-specific override (FLYER_PDF_OCR_ZOOM), else same as resolve_ingest_pdf_ocr_zoom."""
    if (os.getenv("FLYER_PDF_OCR_ZOOM") or "").strip():
        try:
            return max(1, min(int(os.getenv("FLYER_PDF_OCR_ZOOM", "2").strip() or "2"), 4))
        except ValueError:
            pass
    return resolve_ingest_pdf_ocr_zoom(requested)


def _ocr_needs_higher_zoom(
    pdf_path: str,
    pages_md: list,
    *,
    zoom: int,
    max_zoom: int,
) -> bool:
    """True when we should try a higher raster zoom despite passing generic quality heuristics."""
    if zoom >= max_zoom:
        return False
    return not _page_texts_extract_quality_ok(pages_md)


def _ingest_pdf_ocr_zoom_max() -> int:
    raw = (os.getenv("INGEST_PDF_OCR_ZOOM_MAX") or os.getenv("POSTER_PDF_OCR_ZOOM_MAX") or "4").strip()
    try:
        z = int(raw or "4")
    except ValueError:
        z = 4
    return max(1, min(z, 4))


def _raster_ocr_pdf_with_zoom_escalation(
    pdf_path: str,
    out_dir: str,
    zoom: Optional[int] = None,
    *,
    page_header_suffix: str = "",
    tesseract_config: str = "--oem 3 --psm 3",
    label: str = "PDF",
) -> Tuple[List[Any], List[Any]]:
    """
    Rasterize + Tesseract OCR, retrying at higher zoom when extract is still thin.

    Used for posters, publications, flyers, and any OCR fallback after light/AI extract.
    """
    max_zoom = _ingest_pdf_ocr_zoom_max()
    escalate = _ingest_pdf_ocr_zoom_escalate_enabled()
    z_start = resolve_ingest_pdf_ocr_zoom(zoom)
    z = z_start
    basename = os.path.basename(pdf_path)
    pages_md, figures = rasterize_and_ocr_pdf_pages(
        pdf_path,
        out_dir,
        zoom=z,
        page_header_suffix=page_header_suffix,
        tesseract_config=tesseract_config,
    )
    while escalate and _ocr_needs_higher_zoom(pdf_path, pages_md, zoom=z, max_zoom=max_zoom):
        reason = "thin"
        z += 1
        print(
            f"   ↳ {label} OCR {reason} at zoom={z - 1}, retry at zoom={z}: {basename}",
            flush=True,
        )
        pages_md, figures = rasterize_and_ocr_pdf_pages(
            pdf_path,
            out_dir,
            zoom=z,
            page_header_suffix=page_header_suffix,
            tesseract_config=tesseract_config,
        )
    if escalate and z > z_start and _page_texts_extract_quality_ok(pages_md):
        print(f"   ✓ {label} OCR ok at zoom={z}: {basename}", flush=True)
    return pages_md, figures


def _corpus_extracted_text_ready(out_dir: str) -> bool:
    """True when extracted_text.md exists with substantive text (not titles/footers only)."""
    path = os.path.join(out_dir, "extracted_text.md")
    if not os.path.isfile(path):
        return False
    try:
        pages = _load_corpus_page_texts_from_disk(os.path.dirname(path))
    except OSError:
        return False
    return _page_texts_extract_quality_ok(pages)


def _stamp_size_changed(saved_stamp: str, current_stamp: str) -> bool:
    """True when file size in tracker stamp differs (content replace; ignore mtime-only drift)."""
    saved = (saved_stamp or "").strip()
    current = (current_stamp or "").strip()
    if not saved or saved == current:
        return False

    def _size(stamp: str) -> Optional[int]:
        try:
            return int(stamp.split("-", 1)[1])
        except (IndexError, ValueError):
            return None

    saved_size = _size(saved)
    current_size = _size(current)
    if saved_size is None or current_size is None:
        return True
    return saved_size != current_size


def _corpus_source_changed_since_indexed(
    *,
    saved_stamp: str,
    current_stamp: str,
) -> tuple[bool, str]:
    """Detect replaced corpus files by size only (mtime ignored for cross-VM copies)."""
    if _stamp_size_changed(saved_stamp, current_stamp):
        return True, "PDF size changed"
    return False, ""


def _version_series_key(category: str, document_id: str) -> tuple[str, str]:
    """Category + logical series (groups delfi_lung and delfi_lung_v1.0)."""
    from resources_layout import logical_document_series

    return (str(category or "").strip(), logical_document_series(str(document_id or "").strip()))


def _older_version_still_indexed(
    agent_instance: Any,
    *,
    inp: Any,
    tracker_key: str,
    tracked: Dict[str, Any],
    hf_tracked: Optional[Dict[str, Any]],
) -> bool:
    """True when an older version still has tracker, out/, or Chroma rows to remove."""
    if tracker_key in tracked:
        return True
    if hf_tracked and tracker_key in hf_tracked:
        return True
    if os.path.isdir(str(inp.out_dir)):
        return True
    if agent_instance is None:
        return False
    try:
        from corpus_purge import chroma_profiles_still_indexed

        return (
            chroma_profiles_still_indexed(
                agent_instance,
                document_id=inp.document_id,
                source_path=inp.app_source_path,
                local_abs_path=str(inp.abs_path.resolve()),
            )
            > 0
        )
    except Exception:
        return False


def _load_corpus_page_texts_from_disk(out_dir: str) -> List[Dict[str, Any]]:
    """Rebuild chunk input from persisted extracted_text.md (re-embed without re-extract)."""
    text_md = os.path.join(out_dir, "extracted_text.md")
    if not os.path.isfile(text_md):
        return []
    with open(text_md, "r", encoding="utf-8") as f:
        body = f.read()
    if not body.strip():
        return []
    if "## Page " in body:
        pages: List[Dict[str, Any]] = []
        for part in re.split(r"\n(?=## Page \d+)", body):
            part = part.strip()
            if not part:
                continue
            match = re.match(r"## Page (\d+)", part)
            page_num = int(match.group(1)) if match else len(pages) + 1
            pages.append({"page": page_num, "markdown": part})
        if pages:
            return pages
    return [{"page": 1, "markdown": body}]


def _read_classifier_metadata(out_dir: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(out_dir, CLASSIFIER_JSON_NAME)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None


def _profile_tracker_stamp_ok(
    *,
    tracked: Dict[str, Any],
    tracker_key: str,
    abs_path: str,
    stamp: str,
    tracker_version: int,
    index_version: int,
) -> bool:
    if not _ingest_skip_uses_file_stamp():
        return False
    saved = _tracked_stamp_for_corpus(tracked, tracker_key=tracker_key, abs_path=abs_path)
    return tracker_version == index_version and bool(saved) and saved == stamp


def _extract_skip_ok(
    *,
    outputs_ok: bool,
    stamp: str,
    tracker_key: str,
    abs_path: str,
    tracker_version: int,
    index_version: int,
    tracked: Dict[str, Any],
    hf_tracked: Optional[Dict[str, Any]] = None,
    hf_tracker_version: int = 0,
) -> bool:
    """Skip PDF/PNG extraction when on-disk text exists and HF or profile tracker agrees."""
    if not outputs_ok:
        return False
    if not _ingest_skip_uses_file_stamp():
        # Presence-only mode: skip only if the file is recorded in the tracker.
        return _corpus_file_in_tracker(tracked, tracker_key=tracker_key, abs_path=abs_path)
    if _profile_tracker_stamp_ok(
        tracked=tracked,
        tracker_key=tracker_key,
        abs_path=abs_path,
        stamp=stamp,
        tracker_version=tracker_version,
        index_version=index_version,
    ):
        return True
    if hf_tracked is not None:
        hf_saved = _tracked_stamp_for_corpus(
            hf_tracked, tracker_key=tracker_key, abs_path=abs_path
        )
        if hf_tracker_version == index_version and hf_saved == stamp:
            return True
    return False


def _write_extracted_text_md(out_dir: str, page_texts: list) -> None:
    text_md = os.path.join(out_dir, "extracted_text.md")
    parts: List[str] = []
    for p in page_texts:
        if isinstance(p, dict):
            parts.append((p.get("markdown") or "").strip())
        else:
            parts.append((getattr(p, "markdown", "") or "").strip())
    with open(text_md, "w", encoding="utf-8") as f:
        f.write("\n\n".join(p for p in parts if p) if parts else "\n")


def _env_flag(name: str, *, default: str = "false") -> bool:
    """Parse common truthy env values; anything else (including unset) uses default."""
    raw = os.getenv(name, default).strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default.strip().lower() in ("1", "true", "yes", "on")


def _poster_pdf_ai_extract_enabled() -> bool:
    """OpenAI vision/table poster PDF extract during ingest (default off)."""
    return _env_flag("POSTER_PDF_AI_EXTRACT", default="false")


def _ingest_pdf_light_extract() -> bool:
    """
    Text-only PDF ingest (PyMuPDF get_text) — avoids table parsers, figure crops,
    and pixmap rasterization that spike RAM on Docker Desktop (exit 137).

    Default on. Set INGEST_PDF_LIGHT_EXTRACT=false and POSTER_PDF_AI_EXTRACT=true
    for full AI/table/figure extract.
    """
    return _env_flag("INGEST_PDF_LIGHT_EXTRACT", default="true")


def _ingest_poster_pdf_ocr_first() -> bool:
    """
    Poster PDFs: rasterize + Tesseract before PyMuPDF light extract.

    Avoids thousands of lone bullet glyphs (●) from PowerPoint text layers.
    Set INGEST_POSTER_PDF_OCR_FIRST=false to restore light→OCR→AI order.
    """
    return _env_flag("INGEST_POSTER_PDF_OCR_FIRST", default="true")


def _ingest_publication_pdf_ocr_first() -> bool:
    """Force OCR-first for all Publication PDFs (slower; use for scan-heavy corpora)."""
    return _env_flag("INGEST_PUBLICATION_PDF_OCR_FIRST", default="false")


def _ingest_pdf_ocr_if_no_text_layer() -> bool:
    """When PyMuPDF finds almost no text, skip light extract and OCR raster (Poster/Publication/…)."""
    return _env_flag("INGEST_PDF_OCR_IF_NO_TEXT_LAYER", default="true")


def _pdf_has_minimal_text_layer(pdf_path: str) -> bool:
    """True for image-only / scanned PDFs (no usable text layer)."""
    try:
        min_chars = int(os.getenv("INGEST_PDF_MIN_TEXT_LAYER_CHARS", "40") or "40")
    except ValueError:
        min_chars = 40
    pages_md = _extract_corpus_pdf_text_light(pdf_path)
    return _page_texts_total_body_chars(pages_md) < max(0, min_chars)


def _use_ocr_first_pdf_extract(resource_type: str, pdf_path: str) -> bool:
    rt = (resource_type or "").strip().lower()
    if rt == "poster" and _ingest_poster_pdf_ocr_first():
        return True
    if rt == "publication" and _ingest_publication_pdf_ocr_first():
        return True
    if _ingest_pdf_ocr_if_no_text_layer() and _pdf_has_minimal_text_layer(pdf_path):
        return True
    return False


def _extract_corpus_pdf_text_light(pdf_path: str) -> List[Dict[str, Any]]:
    """Minimal extraction for vector search ingest (no images/tables on disk)."""
    try:
        import fitz
    except ImportError as exc:
        raise ModuleNotFoundError(
            "PyMuPDF is required for PDF ingest. Install with: pip install pymupdf"
        ) from exc

    pages_md: List[Dict[str, Any]] = []
    doc = fitz.open(pdf_path)
    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            page_number = page_index + 1
            page_text = (page.get_text("text") or "").strip()
            pages_md.append(
                {
                    "page": page_number,
                    "markdown": (
                        f"## Page {page_number}\n\n{page_text}\n"
                        if page_text
                        else f"## Page {page_number}\n\n"
                    ),
                }
            )
    finally:
        doc.close()
    return pages_md


def _ingest_pdf_ai_fallback_enabled() -> bool:
    """
    Run AI extract after light/OCR when quality is poor (default on).

    Independent of POSTER_PDF_AI_EXTRACT (global ingest AI mode). Set
    INGEST_PDF_AI_FALLBACK_ON_EMPTY=false to disable.
    """
    return _env_flag("INGEST_PDF_AI_FALLBACK_ON_EMPTY", default="true")


def _openai_api_key_configured() -> bool:
    return bool((os.getenv("OPENAI_API_KEY") or "").strip())


def _corpus_ai_extract_config(
    out_dir: str,
    zoom: int,
    *,
    force_ai_extract: bool = False,
) -> AIExtractConfig:
    """AIExtractConfig tuned for bulk corpus ingest (lower RAM than dev poster CLI)."""
    ai_pdf_extract = force_ai_extract or _poster_pdf_ai_extract_enabled()
    enable_tables = os.getenv("INGEST_PDF_ENABLE_TABLES", "false").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if force_ai_extract:
        enable_tables = True
    use_openai = "openai" if ai_pdf_extract else "none"
    return AIExtractConfig(
        out_dir=out_dir,
        zoom=zoom,
        figure_provider=use_openai,
        table_provider=use_openai,
        extraction_provider=use_openai,
        figure_model=os.getenv("POSTER_PDF_FIGURE_MODEL", "gpt-4o"),
        extraction_model=os.getenv("POSTER_PDF_EXTRACTION_MODEL", "gpt-4o"),
        table_model=os.getenv("POSTER_PDF_EXTRACTION_MODEL", "gpt-4o"),
        enable_table_extraction=enable_tables,
        table_max_per_page=int(os.getenv("INGEST_PDF_TABLE_MAX_PER_PAGE", "4") or "4"),
    )


def _extract_corpus_pdf_ai_for_ingest(
    pdf_path: str,
    out_dir: str,
    *,
    zoom: int,
    basename: str,
    page_texts_hint: Optional[List[Any]] = None,
) -> List[Any]:
    """
    OpenAI poster extract when light/OCR text is missing or thin.

    Uses force_ai_extract=True so this runs even when POSTER_PDF_AI_EXTRACT=false.
    page_texts_hint: in-memory OCR/light pages when extracted_text.md is not on disk yet.
    """
    if not _ingest_pdf_ai_fallback_enabled():
        return []
    if not _openai_api_key_configured():
        print(
            f"⚠️  AI extract fallback skipped for {basename} (OPENAI_API_KEY not set)",
            flush=True,
        )
        return []
    print(
        f"🤖 AI extract fallback: {basename} (POSTER_PDF_AI_EXTRACT may be false)",
        flush=True,
    )
    cfg = _corpus_ai_extract_config(out_dir, zoom, force_ai_extract=True)
    hint_pages = page_texts_hint if page_texts_hint is not None else _load_corpus_page_texts_from_disk(out_dir)
    skip_base = _page_texts_extract_quality_ok(hint_pages)
    if skip_base:
        print(
            f"   ↳ AI enrich using existing OCR/text in {out_dir} (skip PyMuPDF re-extract)",
            flush=True,
        )
    try:
        result = run_ai_extraction(pdf_path, cfg, skip_base_extract=skip_base)
        raw_pages = result.get("base_pages", []) or []
        pages_md: List[Any] = []
        for i, p in enumerate(raw_pages):
            if isinstance(p, dict):
                pages_md.append(
                    {"page": p.get("page", i + 1), "markdown": p.get("markdown", "")}
                )
            else:
                pages_md.append(
                    {
                        "page": getattr(p, "page", i + 1),
                        "markdown": getattr(p, "markdown", ""),
                    }
                )
        if not pages_md and skip_base:
            pages_md = list(hint_pages or _load_corpus_page_texts_from_disk(out_dir))
        elif hint_pages and _page_texts_total_body_chars(hint_pages) > _page_texts_total_body_chars(
            pages_md
        ):
            # Image-only PDFs: PyMuPDF base inside AI is empty; keep richer OCR hint.
            pages_md = list(hint_pages)
        if _page_texts_extract_quality_ok(pages_md):
            _write_extracted_text_md(out_dir, pages_md)
            return pages_md
        if pages_md and _page_texts_total_body_chars(pages_md) >= 200:
            _write_extracted_text_md(out_dir, pages_md)
            print(
                f"⚠️  AI extract below quality bar but keeping best text for {basename}",
                flush=True,
            )
            return pages_md
        print(f"⚠️  AI extract returned thin text for {basename}", flush=True)
    except Exception as extract_err:
        print(
            f"⚠️  AI extract fallback failed for {basename}: {extract_err}",
            flush=True,
        )
    return []


def _extract_ocr_first_pdf_for_ingest(
    pdf_path: str,
    out_dir: str,
    *,
    zoom: int,
    label: str = "pdf",
) -> List[Any]:
    """
    OCR-first PDF ingest (posters, scanned publications, image-only PDFs).

    Rasterize + Tesseract, zoom escalation, then optional AI enrich if still thin.
    """
    os.makedirs(out_dir, exist_ok=True)
    basename = os.path.basename(pdf_path)
    print(f"📸 {label} OCR extract: {basename}", flush=True)
    pages_md, _figures = _raster_ocr_pdf_with_zoom_escalation(
        pdf_path, out_dir, zoom, label=label
    )
    if _page_texts_extract_quality_ok(pages_md):
        _write_extracted_text_md(out_dir, pages_md)
        return pages_md
    print(
        f"⚠️  poster OCR thin for {basename} — AI extract fallback",
        flush=True,
    )
    ai_pages = _extract_corpus_pdf_ai_for_ingest(
        pdf_path,
        out_dir,
        zoom=zoom,
        basename=basename,
        page_texts_hint=pages_md,
    )
    if ai_pages:
        return ai_pages
    _write_extracted_text_md(out_dir, pages_md)
    return pages_md


def _extract_corpus_pdf_for_ingest(
    pdf_path: str,
    out_dir: str,
    *,
    zoom: int,
    resource_type: str = "",
) -> List[Any]:
    """
    Extract PDF text for Chroma ingest.

    Posters (INGEST_POSTER_PDF_OCR_FIRST): OCR → AI fallback.
    Publications: light PyMuPDF first unless OCR-first / no text layer (see env below).
    """
    os.makedirs(out_dir, exist_ok=True)
    basename = os.path.basename(pdf_path)
    rt = (resource_type or "").strip().lower()
    if _use_ocr_first_pdf_extract(rt, pdf_path):
        return _extract_ocr_first_pdf_for_ingest(
            pdf_path, out_dir, zoom=zoom, label=rt or "pdf"
        )

    if _ingest_pdf_light_extract():
        print(f"📄 light extract: {basename}", flush=True)
        pages_md = _extract_corpus_pdf_text_light(pdf_path)
        if _page_texts_extract_quality_ok(pages_md):
            _write_extracted_text_md(out_dir, pages_md)
            return pages_md
        if _page_texts_extract_glyph_spam(pages_md):
            print(
                f"⚠️  light extract glyph-spam for {basename} — OCR raster fallback",
                flush=True,
            )
        else:
            print(
                f"⚠️  light extract thin/empty for {basename} — OCR raster fallback",
                flush=True,
            )
        pages_md, _figures = _raster_ocr_pdf_with_zoom_escalation(
            pdf_path, out_dir, zoom, label=rt or "corpus"
        )
        if _page_texts_extract_quality_ok(pages_md):
            _write_extracted_text_md(out_dir, pages_md)
            return pages_md
        ai_pages = _extract_corpus_pdf_ai_for_ingest(
            pdf_path,
            out_dir,
            zoom=zoom,
            basename=basename,
            page_texts_hint=pages_md,
        )
        if ai_pages:
            return ai_pages
        _write_extracted_text_md(out_dir, pages_md)
        return pages_md

    cfg = _corpus_ai_extract_config(out_dir, zoom)
    try:
        result = run_ai_extraction(pdf_path, cfg)
        pages_md = result.get("base_pages", [])
        if not _page_texts_extract_quality_ok(pages_md):
            print(
                f"⚠️  AI extract thin for {basename} — OCR raster fallback",
                flush=True,
            )
            pages_md, _figures = _raster_ocr_pdf_with_zoom_escalation(
                pdf_path, out_dir, zoom, label=rt or "corpus"
            )
        if not os.path.isfile(os.path.join(out_dir, "extracted_text.md")):
            _write_extracted_text_md(out_dir, pages_md)
        return pages_md
    except Exception as extract_err:
        msg = str(extract_err)
        if "bandwriter" not in msg.lower():
            raise
        print(f"⚠️  PDF extract fallback (OCR) for {basename}: {msg}", flush=True)
        pages_md, _figures = _raster_ocr_pdf_with_zoom_escalation(
            pdf_path, out_dir, zoom, label=rt or "corpus"
        )
        if not _page_texts_extract_quality_ok(pages_md):
            ai_pages = _extract_corpus_pdf_ai_for_ingest(
                pdf_path,
                out_dir,
                zoom=zoom,
                basename=basename,
                page_texts_hint=pages_md,
            )
            if ai_pages:
                return ai_pages
        _write_extracted_text_md(out_dir, pages_md)
        return pages_md


def _catalog_classifier_stale(out_dir: str) -> bool:
    """True when classifier.json is missing or not catalog.json-shaped."""
    path = os.path.join(out_dir, CLASSIFIER_JSON_NAME)
    if not os.path.isfile(path):
        return True
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, TypeError):
        return True
    if not isinstance(data, dict):
        return True
    return not (
        data.get("document_id")
        and data.get("source_path")
        and data.get("content_type")
    )


def _write_catalog_classifier_json(out_dir: str, inp: Any) -> Dict[str, Any]:
    from resources_layout import build_classifier_catalog_item, write_classifier_json

    item = build_classifier_catalog_item(inp)
    write_classifier_json(out_dir, item)
    return item


def _prune_extraction_sidecars(out_dir: str) -> None:
    """Drop figure/table/image artifacts after embed; keep extracted_text.md + classifier.json."""
    for name in (
        "figures.json",
        "tables.json",
        "chunk_image_index.json",
        "base_figures.json",
        "base_tables.json",
    ):
        sidecar = os.path.join(out_dir, name)
        try:
            if os.path.isfile(sidecar):
                os.remove(sidecar)
        except OSError:
            pass
    images_dir = os.path.join(out_dir, "images")
    if os.path.isdir(images_dir):
        shutil.rmtree(images_dir, ignore_errors=True)


def _save_embedding_tracker(tracker_file: str, version: int, files: Dict[str, Any]) -> None:
    categories: Dict[str, int] = {}
    for entry in files.values():
        if isinstance(entry, dict):
            cat = (entry.get("category") or "").strip()
            if cat:
                categories[cat] = categories.get(cat, 0) + 1
    payload: Dict[str, Any] = {"version": version, "files": files}
    if categories:
        payload["categories"] = categories
    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _extract_corpus_docx_for_ingest(docx_path: str) -> List[Dict[str, Any]]:
    """Extract paragraph text from a Word document for corpus ingest."""
    from chat_attachments import extract_bytes

    with open(docx_path, "rb") as f:
        text = extract_bytes(os.path.basename(docx_path), f.read())
    text = (text or "").strip()
    if not text:
        text = f"Word document: {os.path.basename(docx_path)}"
    full_md = f"## {os.path.basename(docx_path)}\n\n{text}"
    return [{"page": 1, "markdown": full_md}]


def _faq_markdown_sections(markdown: str) -> Optional[List[str]]:
    """
    Split FAQ-style markdown at Q1:/Q2:/… boundaries so each Q&A block
    is chunked independently (avoids splitting one answer across chunks).
    """
    text = (markdown or "").strip()
    if not text:
        return None
    if len(re.findall(r"^Q\d+:\s", text, flags=re.MULTILINE)) < 2:
        return None
    parts = re.split(r"(?=^Q\d+:\s)", text, flags=re.MULTILINE)
    sections: List[str] = []
    preamble = (parts[0] or "").strip()
    if preamble:
        sections.append(preamble)
    for part in parts[1:]:
        block = (part or "").strip()
        if block:
            sections.append(block)
    return sections or None


def _markdown_chunk_units(markdown: str) -> List[str]:
    """Return logical units to feed the text splitter (FAQ Q-blocks when detected)."""
    sections = _faq_markdown_sections(markdown)
    if sections:
        return sections
    return [markdown]


def _purge_embeddings_before_reembed(
    agent_instance: Optional[Any],
    inp: Any,
    *,
    embedding_profile: Optional[str] = None,
) -> None:
    """Drop prior Chroma chunks for the active profile before re-embed."""
    if agent_instance is None:
        return
    from corpus_purge import purge_corpus_document_embeddings
    from model_registry import normalize_embedding_profile

    profiles = None
    if embedding_profile:
        profiles = [normalize_embedding_profile(embedding_profile)]
    purge_corpus_document_embeddings(
        agent_instance,
        document_id=inp.document_id,
        source_path=inp.app_source_path,
        embedding_profiles=profiles,
    )


def _tracker_version_for(resource_type: str, media_bucket: str) -> int:
    rt = (resource_type or "").strip().lower()
    if rt == "flyer":
        if media_bucket == "pdf":
            return FLYER_PDF_INDEX_VERSION
        if media_bucket == "doc":
            return FLYER_DOC_INDEX_VERSION
        return FLYER_PNG_INDEX_VERSION
    if media_bucket == "pdf":
        return POSTER_INDEX_VERSION
    if media_bucket == "doc":
        return POSTER_DOC_INDEX_VERSION
    return POSTER_PNG_INDEX_VERSION


def _link_source_file_into_images(source_path: str, out_dir: str) -> str:
    """
    Create out_dir/images/<basename> as a symlink to the absolute source file
    (relative link from images/ so the tree is relocatable).

    Falls back to shutil.copy2 if symlinks are not permitted (e.g. some Windows setups).
    Returns posix-style path for figures.json, e.g. images/poster.pdf.
    """
    source_path = os.path.abspath(os.path.realpath(source_path))
    if not os.path.isfile(source_path):
        raise FileNotFoundError(f"Cannot link missing source: {source_path}")
    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    basename = os.path.basename(source_path)
    link_path = os.path.join(images_dir, basename)
    rel_target = os.path.relpath(source_path, start=os.path.abspath(images_dir))
    rel_target = rel_target.replace("\\", "/")

    if os.path.lexists(link_path):
        try:
            if os.path.islink(link_path):
                cur = os.readlink(link_path)
                if os.path.normpath(cur) == os.path.normpath(rel_target):
                    return f"images/{basename}".replace("\\", "/")
            os.remove(link_path)
        except OSError:
            try:
                os.remove(link_path)
            except OSError:
                pass

    try:
        os.symlink(rel_target, link_path)
    except OSError as e:
        print(f"⚠️  Symlink in images/ failed ({e}); copying file instead.")
        shutil.copy2(source_path, link_path)
    return f"images/{basename}".replace("\\", "/")


def _is_new_poster_pdf_input(tracked: Dict[str, str], pdf_path: str) -> bool:
    """
    True only for PDFs not yet present in the tracker (by full path or basename).
    Source-PDF links for single-page posters apply only here so existing embedded
    posters keep their prior full-page raster unless explicitly re-opted via env.
    """
    if pdf_path in tracked:
        return False
    filename = os.path.basename(pdf_path)
    return not any(os.path.basename(path) == filename for path in tracked)


def _page_to_image_urls(
    visuals: list,
    poster_id: str,
    kind: str = "pdf",
    *,
    assets_mount: str = "/publication-assets",
    asset_rel_prefix: Optional[str] = None,
) -> Dict[int, List[str]]:
    base = (assets_mount or "/publication-assets").rstrip("/")
    page_urls: Dict[int, List[str]] = {}
    for item in visuals:
        if isinstance(item, dict):
            page = int(item.get("page", 1))
            image_file = item.get("image_file", "")
            doc_url = str(item.get("document_url", "") or "").strip()
        else:
            page = int(getattr(item, "page", 1))
            image_file = getattr(item, "image_file", "")
            doc_url = ""
        # PDF / document link (e.g. single-page poster → no duplicated full-page PNG)
        if doc_url:
            url = doc_url if doc_url.startswith("/") else f"/{doc_url.lstrip('/')}"
            page_urls.setdefault(page, [])
            if url not in page_urls[page]:
                page_urls[page].append(url)
            continue
        if not image_file:
            continue
        if asset_rel_prefix:
            rel = os.path.join(asset_rel_prefix, image_file).replace(os.sep, "/")
        else:
            rel = os.path.join(kind, poster_id, image_file).replace(os.sep, "/")
        url = f"{base}/{rel}"
        page_urls.setdefault(page, [])
        if url not in page_urls[page]:
            page_urls[page].append(url)
        # Optional link back to the original PDF (full-page PNG fallback is a raster duplicate).
        if isinstance(item, dict):
            src_doc = str(item.get("source_document_url", "") or "").strip()
            if src_doc:
                u2 = src_doc if src_doc.startswith("/") else f"/{src_doc.lstrip('/')}"
                if u2 not in page_urls[page]:
                    page_urls[page].append(u2)
    return page_urls


def _synthesize_page_figures_from_pdf(
    pdf_path: str,
    out_dir: str,
    zoom: int = 2,
) -> list:
    """
    Fallback for posters where extractor returns zero figures.
    Create one rendered image per page so poster chunks still carry image links.
    """
    try:
        import fitz  # PyMuPDF
    except Exception:
        return []

    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    figures = []
    source_bn = os.path.basename(pdf_path)
    safe_q = quote(source_bn, safe="")
    src_url = f"/source-file?name={safe_q}"
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc, start=1):
            mat = fitz.Matrix(max(1, int(zoom)), max(1, int(zoom)))
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image_file = f"images/page_{i:03d}_full.png"
            out_path = os.path.join(out_dir, image_file)
            pix.save(out_path)
            figures.append(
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
    return figures


def _single_page_pdf_figure_as_source_link(pdf_path: str, out_dir: str) -> list:
    """
    For one-page PDF posters: place a symlink under out_dir/images/ to the source PDF
    (no duplicate raster). Chunks use /publication-assets/.../images/<file>.pdf like other figures.
    """
    image_file = _link_source_file_into_images(pdf_path, out_dir)
    return [
        {
            "page": 1,
            "image_file": image_file,
            "context": {
                "caption_guess": "",
                "text_above": "",
                "text_below": "",
            },
        }
    ]


def _pdf_page_count(pdf_path: str) -> int:
    try:
        import fitz  # PyMuPDF
    except Exception:
        return 0
    try:
        doc = fitz.open(pdf_path)
        try:
            return len(doc)
        finally:
            doc.close()
    except Exception:
        return 0


def _cleanup_images_keep_only(out_dir: str, keep_rel_paths: List[str]) -> None:
    """Remove PNG files under out_dir/images that are not in keep_rel_paths."""
    img_dir = os.path.join(out_dir, "images")
    if not os.path.isdir(img_dir):
        return
    keep_abs = {
        os.path.normpath(os.path.join(out_dir, rel_path))
        for rel_path in keep_rel_paths
        if rel_path
    }
    for name in os.listdir(img_dir):
        if not name.lower().endswith(".png"):
            continue
        abs_path = os.path.normpath(os.path.join(img_dir, name))
        if abs_path in keep_abs:
            continue
        try:
            os.remove(abs_path)
        except OSError:
            pass


def _collect_poster_image_files(poster_root: str) -> List[str]:
    files: List[str] = []
    d = os.path.join(poster_root, "png")
    if not os.path.isdir(d):
        return files
    for name in os.listdir(d):
        low = name.lower()
        if low.endswith(".png") or low.endswith(".jpg") or low.endswith(".jpeg"):
            files.append(os.path.join(d, name))
    return sorted(files)


def _collect_flyer_image_files(flyer_root: str) -> List[str]:
    """Images under Flyers/png (same layout as Publications/png)."""
    return _collect_poster_image_files(flyer_root)


def _ocr_blocks(image_bgr: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """OCR text blocks for caption anchors and prose masking."""
    try:
        import pytesseract  # type: ignore
    except Exception:
        return "", []

    data = pytesseract.image_to_data(
        image_bgr,
        output_type=pytesseract.Output.DICT,
        config="--oem 3 --psm 11",
    )
    n = len(data.get("text", []))
    grouped: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    all_text_bits: List[str] = []
    for i in range(n):
        txt = (data["text"][i] or "").strip()
        conf = data.get("conf", ["-1"] * n)[i]
        try:
            c = float(conf)
        except Exception:
            c = -1.0
        if not txt or c < 25:
            continue
        all_text_bits.append(txt)
        key = (
            int(data.get("block_num", [0] * n)[i]),
            int(data.get("par_num", [0] * n)[i]),
            int(data.get("line_num", [0] * n)[i]),
        )
        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])
        if key not in grouped:
            grouped[key] = {"x1": x, "y1": y, "x2": x + w, "y2": y + h, "words": [txt]}
        else:
            g = grouped[key]
            g["x1"] = min(g["x1"], x)
            g["y1"] = min(g["y1"], y)
            g["x2"] = max(g["x2"], x + w)
            g["y2"] = max(g["y2"], y + h)
            g["words"].append(txt)

    blocks: List[Dict[str, Any]] = []
    for g in grouped.values():
        text = " ".join(g["words"]).strip()
        blocks.append(
            {
                "x": int(g["x1"]),
                "y": int(g["y1"]),
                "w": int(g["x2"] - g["x1"]),
                "h": int(g["y2"] - g["y1"]),
                "text": text,
                "word_count": len(g["words"]),
            }
        )
    full_text = " ".join(all_text_bits).strip()
    return full_text, blocks


def _detect_caption_anchors(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    anchors = []
    rx = re.compile(r"\bfig(?:ure)?\.?\s*(\d{1,2})\b", re.IGNORECASE)
    for b in blocks:
        txt = b.get("text", "")
        m = rx.search(txt or "")
        if not m:
            continue
        anchors.append(
            {
                "fig_num": int(m.group(1)),
                "caption": txt.strip(),
                "x": int(b["x"] + b["w"] // 2),
                "y": int(b["y"] + b["h"] // 2),
                "bbox": [int(b["x"]), int(b["y"]), int(b["x"] + b["w"]), int(b["y"] + b["h"])],
            }
        )
    anchors.sort(key=lambda a: a["fig_num"])
    return anchors


def _ai_extract_caption_anchors(image_path: str) -> List[Dict[str, Any]]:
    """
    AI-assisted OCR fallback:
    Extract Figure N caption text from the full poster image.
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return []
    try:
        import base64
        import mimetypes
    except Exception:
        return []

    model = os.getenv("POSTER_PNG_OCR_MODEL", "gpt-4o-mini")
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        return []
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    llm = ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        temperature=0.0,
        max_completion_tokens=1200,
    )
    schema_hint = (
        'Return JSON only: {"figures":[{"fig_num":1,"caption":"Figure 1 ..."}, ...]}. '
        "If none found, return {\"figures\":[]}."
    )
    msg = [
        SystemMessage(
            content=(
                "You are an OCR/caption extractor for scientific posters. "
                "Extract explicit figure captions with their figure numbers."
            )
        ),
        HumanMessage(
            content=[
                {"type": "text", "text": schema_hint},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]
        ),
    ]
    try:
        raw = llm.invoke(msg).content
        if isinstance(raw, list):
            raw = "".join(str(x) for x in raw)
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        data = json.loads(text)
    except Exception:
        return []

    out: List[Dict[str, Any]] = []
    for row in (data or {}).get("figures", []) or []:
        try:
            n = int(row.get("fig_num"))
        except Exception:
            continue
        cap = str(row.get("caption", "") or "").strip()
        if n <= 0 or not cap:
            continue
        out.append({"fig_num": n, "caption": cap})
    out.sort(key=lambda a: a["fig_num"])
    print(
        f"   [poster/png][ai-ocr] {os.path.basename(image_path)} "
        f"model={model} anchors={len(out)}"
    )
    return out


def _split_by_whitespace_gutters(bin_mask: Any, box: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = box
    crop = bin_mask[y1:y2, x1:x2]
    if crop.size == 0:
        return [box]
    h, w = crop.shape[:2]
    if h < 40 or w < 40:
        return [box]

    col = (crop > 0).sum(axis=0) / max(1, h)
    row = (crop > 0).sum(axis=1) / max(1, w)
    vx = [i for i, v in enumerate(col) if v < 0.01]
    hy = [i for i, v in enumerate(row) if v < 0.01]

    def _best_cut(idxs: List[int], total: int) -> int:
        if not idxs:
            return -1
        runs: List[Tuple[int, int]] = []
        s = idxs[0]
        p = idxs[0]
        for k in idxs[1:]:
            if k == p + 1:
                p = k
                continue
            runs.append((s, p))
            s = k
            p = k
        runs.append((s, p))
        runs = [r for r in runs if (r[1] - r[0] + 1) >= max(8, int(0.02 * total))]
        if not runs:
            return -1
        # prefer central, wide gutters
        runs.sort(key=lambda r: (-(r[1] - r[0] + 1), abs(((r[0] + r[1]) // 2) - total // 2)))
        return (runs[0][0] + runs[0][1]) // 2

    cx = _best_cut(vx, w)
    cy = _best_cut(hy, h)
    if cx > 0 and (cy < 0 or abs(cx - w // 2) < abs(cy - h // 2)):
        c = x1 + cx
        return [(x1, y1, c, y2), (c, y1, x2, y2)]
    if cy > 0:
        c = y1 + cy
        return [(x1, y1, x2, c), (x1, c, x2, y2)]
    return [box]


def _panel_boxes_from_image(image_bgr: Any, text_blocks: List[Dict[str, Any]]) -> List[Tuple[int, int, int, int]]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    edges = cv2.Canny(gray, 60, 140)
    fg = cv2.bitwise_or(thr, edges)

    prose_mask = np.zeros((h, w), dtype=np.uint8)
    for b in text_blocks:
        bw = int(b.get("w", 0))
        bh = int(b.get("h", 0))
        wc = int(b.get("word_count", 0))
        txt = (b.get("text", "") or "").strip()
        if not txt:
            continue
        wide = bw >= int(0.22 * w)
        paragraph_like = wc >= 6 or (len(txt) >= 45 and " " in txt)
        if wide and paragraph_like:
            x = int(max(0, b["x"] - 2))
            y = int(max(0, b["y"] - 2))
            x2 = int(min(w, b["x"] + bw + 2))
            y2 = int(min(h, b["y"] + bh + 2))
            prose_mask[y:y2, x:x2] = 255
    fg[prose_mask > 0] = 0

    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    boxes: List[Tuple[int, int, int, int]] = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(bw * bh)
        if bw < 80 or bh < 80:
            continue
        if area < 0.012 * img_area:
            continue
        boxes.append((x, y, x + bw, y + bh))

    # split giant / over-merged panels by whitespace gutters
    split_boxes: List[Tuple[int, int, int, int]] = []
    for b in boxes:
        x1, y1, x2, y2 = b
        if (x2 - x1) * (y2 - y1) > 0.35 * img_area:
            split_boxes.extend(_split_by_whitespace_gutters(fg, b))
        else:
            split_boxes.append(b)
    boxes = split_boxes

    # merge over-split neighboring boxes
    merged: List[Tuple[int, int, int, int]] = []
    boxes = sorted(boxes, key=lambda t: (t[1], t[0]))
    for b in boxes:
        bx1, by1, bx2, by2 = b
        did_merge = False
        for i, m in enumerate(merged):
            mx1, my1, mx2, my2 = m
            ix1, iy1 = max(bx1, mx1), max(by1, my1)
            ix2, iy2 = min(bx2, mx2), min(by2, my2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_b = max(1, (bx2 - bx1) * (by2 - by1))
            area_m = max(1, (mx2 - mx1) * (my2 - my1))
            iou = inter / float(area_b + area_m - inter)
            close = abs(bx1 - mx2) < 25 or abs(mx1 - bx2) < 25 or abs(by1 - my2) < 25 or abs(my1 - by2) < 25
            if iou > 0.15 or (close and inter > 0):
                merged[i] = (min(mx1, bx1), min(my1, by1), max(mx2, bx2), max(my2, by2))
                did_merge = True
                break
        if not did_merge:
            merged.append(b)
    return merged


def _caption_for_box(box: Tuple[int, int, int, int], anchors: List[Dict[str, Any]]) -> str:
    x1, y1, x2, y2 = box
    if not anchors:
        return ""
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    best = None
    best_score = 10**9
    for a in anchors:
        ax = int(a["x"])
        ay = int(a["y"])
        x_overlap = not (ax < x1 or ax > x2)
        vertical_penalty = abs(cy - ay)
        horiz_penalty = abs(cx - ax)
        score = vertical_penalty + (0 if x_overlap else 1200 + horiz_penalty)
        if score < best_score:
            best_score = score
            best = a
    return (best or {}).get("caption", "") if best else ""


def _extract_png_panels_with_ocr(image_path: str, out_dir: str, use_ai_ocr: bool = False) -> Tuple[list, str]:
    """OCR + panel detection pipeline for flattened PNG/JPEG posters."""
    try:
        import cv2  # type: ignore
    except Exception:
        # Fallback when OpenCV is unavailable: symlink original into images/ (no full copy).
        image_file = _link_source_file_into_images(image_path, out_dir)
        text = f"Poster image: {os.path.basename(image_path)}"
        figures = [
            {
                "page": 1,
                "image_file": image_file,
                "bbox": [0, 0, 0, 0],
                "context": {"caption_guess": "", "text_above": "", "text_below": ""},
            }
        ]
        return figures, text

    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        return [], ""

    full_text, blocks = _ocr_blocks(img)
    h, w = img.shape[:2]
    # Single full-image input: symlink source into images/ instead of re-encoding PNG.
    image_file = _link_source_file_into_images(image_path, out_dir)
    figures = [
        {
            "page": 1,
            "image_file": image_file,
            "bbox": [0, 0, int(w), int(h)],
            "context": {"caption_guess": "", "text_above": "", "text_below": ""},
        }
    ]
    return figures, full_text

def _sanitize_embedding_text(text: str, *, max_chars: int) -> str:
    """Normalize chunk text before vector embedding (avoids NUL/control-char issues)."""
    if not text:
        return ""
    cleaned = "".join(
        ch for ch in str(text) if ch in ("\n", "\t") or ord(ch) >= 32
    ).replace("\x00", "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned.strip()


def _embedding_max_chunk_chars(chunk_size: int) -> int:
    env_cap = int(os.getenv("EMBED_MAX_CHUNK_CHARS", "0") or "0")
    if env_cap > 0:
        return env_cap
    return max(int(chunk_size) * 10, 8000)


def _log_embed_input_stats(docs: List[Document], *, label: str) -> None:
    if not docs:
        return
    lengths = [len(d.page_content or "") for d in docs]
    print(
        f"   ↳ embed input [{label}]: chunks={len(docs)} "
        f"total_chars={sum(lengths)} max_chunk={max(lengths)}",
        flush=True,
    )


def _maybe_flush_embed_docs(
    out_docs: List[Document],
    *,
    flush_callback: Optional[Any],
    flush_every: int,
) -> None:
    if not flush_callback or flush_every <= 0:
        return
    while len(out_docs) >= flush_every:
        batch = out_docs[:flush_every]
        del out_docs[:flush_every]
        flush_callback(batch)


def _flush_embed_docs_for_file(
    out_docs: List[Document],
    *,
    flush_callback: Optional[Any],
    flush_every: int,
    flush_each_file: bool,
) -> None:
    """Flush pending chunks after each file (low RAM) and/or when batch threshold is hit."""
    if not flush_callback:
        return
    if flush_each_file:
        if flush_every > 0:
            _maybe_flush_embed_docs(
                out_docs,
                flush_callback=flush_callback,
                flush_every=flush_every,
            )
        if out_docs:
            batch = out_docs[:]
            out_docs.clear()
            flush_callback(batch)
        return
    _maybe_flush_embed_docs(
        out_docs,
        flush_callback=flush_callback,
        flush_every=flush_every,
    )


def _build_documents(
    source_path: str,
    poster_id: str,
    page_texts: list,
    page_image_urls: Dict[int, List[str]],
    chunk_size: int,
    chunk_overlap: int,
    content_type: str = "poster_pdf",
    classifier_metadata: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max(100, int(chunk_size)),
        chunk_overlap=max(0, min(int(chunk_overlap), max(99, int(chunk_size) - 1))),
    )
    docs: List[Document] = []

    for page in page_texts:
        if isinstance(page, dict):
            page_num = int(page.get("page", 1))
            markdown = (page.get("markdown", "") or "")
        else:
            page_num = int(getattr(page, "page", 1))
            markdown = getattr(page, "markdown", "") or ""
        if not markdown.strip():
            continue
        units = _markdown_chunk_units(markdown)
        for unit_idx, unit_text in enumerate(units, start=1):
            chunks = splitter.split_text(unit_text)
            urls = page_image_urls.get(page_num, [])
            has_image = bool(urls)
            image_urls_str = "||".join(urls)

            for idx, chunk in enumerate(chunks, start=1):
                chunk_text = _sanitize_embedding_text(
                    chunk,
                    max_chars=_embedding_max_chunk_chars(chunk_size),
                )
                if not chunk_text:
                    continue
                unit_suffix = f"_u{unit_idx}" if len(units) > 1 else ""
                meta: Dict[str, Any] = {
                    "source": source_path,
                    "page": max(0, page_num - 1),
                    "poster_id": poster_id,
                    "content_type": content_type,
                    "chunk_id": f"{poster_id}_p{page_num}{unit_suffix}_{idx}",
                    "has_image": has_image,
                    "image_urls": image_urls_str,
                    "image_count": len(urls),
                }
                if classifier_metadata:
                    meta["classifier"] = json.dumps(classifier_metadata, ensure_ascii=False)
                    for key in (
                        "resource_type",
                        "category",
                        "conference",
                        "year",
                        "title",
                    ):
                        val = classifier_metadata.get(key)
                        if val is not None:
                            meta[key] = val
                    label = classifier_metadata.get("source")
                    if label is not None:
                        meta["source_label"] = label
                    doc_id = classifier_metadata.get("document_id")
                    if doc_id is not None:
                        meta["document_id"] = doc_id
                    sp = classifier_metadata.get("source_path")
                    if sp is not None:
                        meta["source_path"] = sp
                    if not meta.get("title") and doc_id:
                        from resources_layout import title_from_document_id

                        meta["title"] = title_from_document_id(str(doc_id))
                docs.append(Document(page_content=chunk_text, metadata=meta))
    return docs


def _write_chunk_index(out_dir: str, docs: List[Document]) -> None:
    rows = []
    for d in docs:
        raw_urls = d.metadata.get("image_urls", "") or ""
        urls = [u for u in str(raw_urls).split("||") if u]
        rows.append(
            {
                "chunk_id": d.metadata.get("chunk_id", ""),
                "source": d.metadata.get("source", ""),
                "page": d.metadata.get("page", 0),
                "has_image": bool(d.metadata.get("has_image", False)),
                "image_urls": urls,
                "text": d.page_content,
            }
        )
    with open(os.path.join(out_dir, "chunk_image_index.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def process_poster_pdfs_incrementally(
    poster_root: str,
    tracker_file: str,
    chunk_size: int,
    chunk_overlap: int,
    zoom: int = 3,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Batch process Poster/pdf and return chunk Documents with optional image URL metadata.
    """
    poster_pdf_dir = os.path.join(poster_root, "pdf")
    poster_out_pdf_dir = os.path.join(poster_root, "out", "pdf")
    os.makedirs(poster_pdf_dir, exist_ok=True)
    os.makedirs(poster_out_pdf_dir, exist_ok=True)

    tracker = _load_embedding_tracker(tracker_file)
    tracked = tracker.get("files", {})
    tracker_version = int(tracker.get("version", 0) or 0)

    pdf_files = sorted(
        os.path.join(poster_pdf_dir, f)
        for f in os.listdir(poster_pdf_dir)
        if f.lower().endswith(".pdf")
    )

    out_docs: List[Document] = []
    processed = 0
    skipped = 0
    failed = 0
    updated_tracking: Dict[str, str] = {}

    ai_pdf_extract = _poster_pdf_ai_extract_enabled()
    figure_provider = "openai" if ai_pdf_extract else "none"
    extraction_provider = "openai" if ai_pdf_extract else "none"
    figure_model = os.getenv("POSTER_PDF_FIGURE_MODEL", "gpt-4o")
    extraction_model = os.getenv("POSTER_PDF_EXTRACTION_MODEL", "gpt-4o")
    print(
        f"🧠 Poster/pdf extractor mode: ai_extract={ai_pdf_extract} "
        f"figure_model={figure_model if ai_pdf_extract else 'disabled'} "
        f"extraction_model={extraction_model if ai_pdf_extract else 'disabled'}"
    )
    # Full-page raster fallback only: default 1× to limit disk size vs vector PDF (see POSTER_PDF_ZOOM for extract).
    try:
        fullpage_zoom = int(os.getenv("POSTER_PDF_FULLPAGE_ZOOM", "1").strip() or "1")
    except ValueError:
        fullpage_zoom = 1
    fullpage_zoom = max(1, min(fullpage_zoom, 4))

    for pdf_path in pdf_files:
        try:
            stamp = _file_stamp(pdf_path)
            poster_id = _safe_id(pdf_path)
            out_dir = os.path.join(poster_out_pdf_dir, poster_id)
            figures_json = os.path.join(out_dir, "figures.json")
            text_md = os.path.join(out_dir, "extracted_text.md")
            tables_json = os.path.join(out_dir, "tables.json")
            outputs_ok = (
                os.path.exists(figures_json)
                and os.path.exists(text_md)
                and os.path.exists(tables_json)
            )
            if _ingest_skip_uses_file_stamp():
                already_ok = (
                    tracker_version == POSTER_INDEX_VERSION
                    and outputs_ok
                    and _tracked_stamp_with_filename_fallback(tracked, pdf_path) == stamp
                )
            else:
                # Presence-only mode (default): skip if file is recorded in tracker AND outputs exist.
                # Stamp is ignored — safe for cross-VM copies where mtime/size differ.
                already_ok = outputs_ok and _file_in_tracker(tracked, pdf_path)
            if already_ok:
                # Stamp mode: tracker version + outputs + mtime/size match.
                # Presence mode (default): tracker entry exists + outputs exist.
                # Missing chunk_image_index.json still skips; delete out dir to force rebuild.
                chunk_idx = os.path.join(out_dir, "chunk_image_index.json")
                if not os.path.exists(chunk_idx):
                    print(
                        f"⚠️  Tracker marks {os.path.basename(pdf_path)} as done but "
                        "chunk_image_index.json is missing — skipping reprocess per tracker."
                    )
                skipped += 1
                updated_tracking[pdf_path] = stamp
                continue

            cfg = AIExtractConfig(
                out_dir=out_dir,
                zoom=zoom,
                figure_provider=figure_provider,
                extraction_provider=extraction_provider,
                figure_model=figure_model,
                extraction_model=extraction_model,
            )
            result = run_ai_extraction(pdf_path, cfg)
            figures = result.get("base_figures", [])
            tables = result.get("base_tables", [])
            pages_md = result.get("base_pages", [])
            page_count = _pdf_page_count(pdf_path)
            single_page_full_fallback = os.getenv(
                "POSTER_PDF_SINGLE_PAGE_FULLPAGE", "true"
            ).strip().lower() in ("1", "true", "yes", "on")
            single_page_raster = os.getenv(
                "POSTER_PDF_SINGLE_PAGE_RASTER", "false"
            ).strip().lower() in ("1", "true", "yes", "on")
            use_single_page_source_link = (
                not single_page_raster and _is_new_poster_pdf_input(tracked, pdf_path)
            )

            if single_page_full_fallback and page_count <= 1:
                if single_page_raster:
                    print(
                        f"🖼️  Single-page PDF detected for {os.path.basename(pdf_path)}; "
                        "using one full-page raster fallback (POSTER_PDF_SINGLE_PAGE_RASTER)."
                    )
                    figures = _synthesize_page_figures_from_pdf(pdf_path, out_dir, zoom=fullpage_zoom)
                elif use_single_page_source_link:
                    print(
                        f"🔗 Single-page PDF (new): {os.path.basename(pdf_path)} — "
                        "linking chunks to source PDF (no full-page PNG duplicate)."
                    )
                    figures = _single_page_pdf_figure_as_source_link(pdf_path, out_dir)
                else:
                    print(
                        f"🖼️  Single-page PDF (existing tracker entry): {os.path.basename(pdf_path)}; "
                        "using full-page raster (legacy)."
                    )
                    figures = _synthesize_page_figures_from_pdf(pdf_path, out_dir, zoom=fullpage_zoom)
                with open(figures_json, "w", encoding="utf-8") as f:
                    json.dump(figures, f, ensure_ascii=False, indent=2)
                # Keep single-page poster output focused on one visual reference.
                with open(tables_json, "w", encoding="utf-8") as f:
                    json.dump([], f, ensure_ascii=False, indent=2)
                _cleanup_images_keep_only(
                    out_dir,
                    [str(fig.get("image_file", "")) for fig in figures if isinstance(fig, dict)],
                )

            if not figures:
                force_full_fallback = os.getenv("POSTER_PDF_FORCE_FULLPAGE_FALLBACK", "false").strip().lower() in ("1", "true", "yes", "on")
                if force_full_fallback or page_count <= 1:
                    if page_count <= 1 and use_single_page_source_link:
                        print(
                            f"⚠️  No figures detected for {os.path.basename(pdf_path)}; "
                            "using source PDF link (single-page, new input)."
                        )
                        figures = _single_page_pdf_figure_as_source_link(pdf_path, out_dir)
                    else:
                        print(f"⚠️  No figures detected for {os.path.basename(pdf_path)}; using full-page image fallback.")
                        figures = _synthesize_page_figures_from_pdf(pdf_path, out_dir, zoom=fullpage_zoom)
                    # Keep figures.json aligned with what is embedded.
                    with open(figures_json, "w", encoding="utf-8") as f:
                        json.dump(figures, f, ensure_ascii=False, indent=2)
                else:
                    print(f"⚠️  No figures detected for {os.path.basename(pdf_path)}; skip multi-page full-page fallback.")

            # Include both figure and table crops so source chunks can link to
            # Extended Data Tables (and all other extracted tables).
            page_image_urls = _page_to_image_urls(
                list(figures) + list(tables),
                poster_id,
                kind="pdf",
            )
            docs = _build_documents(
                source_path=pdf_path,
                poster_id=poster_id,
                page_texts=pages_md,
                page_image_urls=page_image_urls,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                content_type="poster_pdf",
            )
            _write_chunk_index(out_dir, docs)
            out_docs.extend(docs)
            processed += 1
            updated_tracking[pdf_path] = stamp
        except Exception as e:
            failed += 1
            print(f"   ✗ Poster/pdf failed: {os.path.basename(pdf_path)} -> {e}")

    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump({"version": POSTER_INDEX_VERSION, "files": updated_tracking}, f, indent=2)

    return out_docs, {
        "total_pdfs": len(pdf_files),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks": len(out_docs),
    }


def process_poster_png_incrementally(
    poster_root: str,
    tracker_file: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Batch process Poster/img and return chunk Documents
    with OCR text + per-figure image URL metadata.
    """
    poster_out_png_dir = os.path.join(poster_root, "out", "png")
    os.makedirs(poster_out_png_dir, exist_ok=True)

    tracker = _load_embedding_tracker(tracker_file)
    tracked = tracker.get("files", {})
    tracker_version = int(tracker.get("version", 0) or 0)

    image_files = _collect_poster_image_files(poster_root)
    out_docs: List[Document] = []
    processed = 0
    skipped = 0
    failed = 0
    updated_tracking: Dict[str, str] = {}

    use_ai_ocr = os.getenv("POSTER_PNG_AI_OCR", "true").strip().lower() in ("1", "true", "yes", "on")
    ai_model = os.getenv("POSTER_PNG_OCR_MODEL", "gpt-4o-mini")
    print(
        f"🧠 Poster/png OCR mode: ai_ocr={use_ai_ocr} "
        f"model={ai_model if use_ai_ocr else 'disabled'}"
    )

    for img_path in image_files:
        try:
            stamp = _file_stamp(img_path)
            poster_id = _safe_id(img_path)
            out_dir = os.path.join(poster_out_png_dir, poster_id)
            os.makedirs(out_dir, exist_ok=True)
            figures_json = os.path.join(out_dir, "figures.json")
            text_md = os.path.join(out_dir, "extracted_text.md")
            outputs_ok = os.path.exists(figures_json) and os.path.exists(text_md)
            if _ingest_skip_uses_file_stamp():
                already_ok = (
                    tracker_version == POSTER_PNG_INDEX_VERSION
                    and outputs_ok
                    and _tracked_stamp_with_filename_fallback(tracked, img_path) == stamp
                )
            else:
                already_ok = outputs_ok and _file_in_tracker(tracked, img_path)
            if already_ok:
                chunk_idx = os.path.join(out_dir, "chunk_image_index.json")
                if not os.path.exists(chunk_idx):
                    print(
                        f"⚠️  Tracker marks {os.path.basename(img_path)} as done but "
                        "chunk_image_index.json is missing — skipping reprocess per tracker."
                    )
                skipped += 1
                updated_tracking[img_path] = stamp
                continue

            figures, ocr_text = _extract_png_panels_with_ocr(
                img_path,
                out_dir,
                use_ai_ocr=use_ai_ocr,
            )
            with open(figures_json, "w", encoding="utf-8") as f:
                json.dump(figures, f, ensure_ascii=False, indent=2)
            page_text = (ocr_text or "").strip()
            if not page_text:
                page_text = f"Poster image: {os.path.basename(img_path)}"
            with open(text_md, "w", encoding="utf-8") as f:
                f.write("## Page 1\n\n")
                f.write(page_text + "\n")

            page_image_urls = _page_to_image_urls(figures, poster_id, kind="png")
            docs = _build_documents(
                source_path=img_path,
                poster_id=poster_id,
                page_texts=[{"page": 1, "markdown": page_text}],
                page_image_urls=page_image_urls,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                # Keep poster search compatibility with existing filter.
                content_type="poster_pdf",
            )
            _write_chunk_index(out_dir, docs)
            out_docs.extend(docs)
            print(f"✅ Poster/png embedded: {os.path.basename(img_path)} ({len(docs)} chunks)")
            processed += 1
            updated_tracking[img_path] = stamp
        except Exception as e:
            failed += 1
            print(f"   ✗ Poster/png failed: {os.path.basename(img_path)} -> {e}")

    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump({"version": POSTER_PNG_INDEX_VERSION, "files": updated_tracking}, f, indent=2)

    return out_docs, {
        "total_images": len(image_files),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks": len(out_docs),
    }


def process_flyer_pdfs_incrementally(
    flyer_root: str,
    tracker_file: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Flyers/pdf: skip vector text extraction; rasterize each page, OCR, one full-page image per page.
    Output under Flyers/out/pdf/<id>/; chunks use content_type=flyer_pdf and /flyer-assets URLs.
    """
    flyer_pdf_dir = os.path.join(flyer_root, "pdf")
    flyer_out_pdf_dir = os.path.join(flyer_root, "out", "pdf")
    os.makedirs(flyer_pdf_dir, exist_ok=True)
    os.makedirs(flyer_out_pdf_dir, exist_ok=True)

    tracker = _load_embedding_tracker(tracker_file)
    tracked = tracker.get("files", {})
    tracker_version = int(tracker.get("version", 0) or 0)

    pdf_files = sorted(
        os.path.join(flyer_pdf_dir, f)
        for f in os.listdir(flyer_pdf_dir)
        if f.lower().endswith(".pdf")
    )

    out_docs: List[Document] = []
    processed = 0
    skipped = 0
    failed = 0
    updated_tracking: Dict[str, str] = {}

    ocr_zoom = resolve_flyer_pdf_ocr_zoom()
    tess_cfg = os.getenv("FLYER_PDF_TESSERACT_CONFIG", "--oem 3 --psm 3").strip() or "--oem 3 --psm 3"

    for pdf_path in pdf_files:
        try:
            stamp = _file_stamp(pdf_path)
            poster_id = _safe_id(pdf_path)
            out_dir = os.path.join(flyer_out_pdf_dir, poster_id)
            os.makedirs(out_dir, exist_ok=True)
            figures_json = os.path.join(out_dir, "figures.json")
            text_md = os.path.join(out_dir, "extracted_text.md")
            tables_json = os.path.join(out_dir, "tables.json")
            outputs_ok = (
                os.path.exists(figures_json)
                and os.path.exists(text_md)
                and os.path.exists(tables_json)
            )
            if _ingest_skip_uses_file_stamp():
                already_ok = (
                    tracker_version == FLYER_PDF_INDEX_VERSION
                    and outputs_ok
                    and _tracked_stamp_with_filename_fallback(tracked, pdf_path) == stamp
                )
            else:
                already_ok = outputs_ok and _file_in_tracker(tracked, pdf_path)
            if already_ok:
                chunk_idx = os.path.join(out_dir, "chunk_image_index.json")
                if not os.path.exists(chunk_idx):
                    print(
                        f"⚠️  Flyer/pdf tracker marks {os.path.basename(pdf_path)} done but "
                        "chunk_image_index.json missing — skipping reprocess."
                    )
                skipped += 1
                updated_tracking[pdf_path] = stamp
                continue

            print(f"📸 Flyer/pdf OCR: {os.path.basename(pdf_path)} (start zoom={ocr_zoom})")
            pages_md, figures = _raster_ocr_pdf_with_zoom_escalation(
                pdf_path,
                out_dir,
                ocr_zoom,
                tesseract_config=tess_cfg,
                label="flyer",
            )
            with open(figures_json, "w", encoding="utf-8") as f:
                json.dump(figures, f, ensure_ascii=False, indent=2)
            with open(tables_json, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            with open(text_md, "w", encoding="utf-8") as f:
                f.write("\n\n".join((p.get("markdown") or "") for p in pages_md))
            _cleanup_images_keep_only(
                out_dir,
                [str(fg.get("image_file", "")) for fg in figures if isinstance(fg, dict)],
            )

            page_image_urls = _page_to_image_urls(
                figures,
                poster_id,
                kind="pdf",
                assets_mount="/flyer-assets",
            )
            docs = _build_documents(
                source_path=pdf_path,
                poster_id=poster_id,
                page_texts=pages_md,
                page_image_urls=page_image_urls,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                content_type="flyer_pdf",
            )
            _write_chunk_index(out_dir, docs)
            out_docs.extend(docs)
            processed += 1
            updated_tracking[pdf_path] = stamp
            print(f"✅ Flyer/pdf embedded: {os.path.basename(pdf_path)} ({len(docs)} chunks)")
        except Exception as e:
            failed += 1
            print(f"   ✗ Flyer/pdf failed: {os.path.basename(pdf_path)} -> {e}")

    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump({"version": FLYER_PDF_INDEX_VERSION, "files": updated_tracking}, f, indent=2)

    return out_docs, {
        "total_pdfs": len(pdf_files),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks": len(out_docs),
    }


def process_flyer_png_incrementally(
    flyer_root: str,
    tracker_file: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Flyers/png: OCR full image, single page, one image URL link per file.
    """
    flyer_out_png_dir = os.path.join(flyer_root, "out", "png")
    os.makedirs(flyer_out_png_dir, exist_ok=True)

    tracker = _load_embedding_tracker(tracker_file)
    tracked = tracker.get("files", {})
    tracker_version = int(tracker.get("version", 0) or 0)

    image_files = _collect_flyer_image_files(flyer_root)
    out_docs: List[Document] = []
    processed = 0
    skipped = 0
    failed = 0
    updated_tracking: Dict[str, str] = {}

    use_ai_ocr = os.getenv("FLYER_PNG_AI_OCR", os.getenv("POSTER_PNG_AI_OCR", "false")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    for img_path in image_files:
        try:
            stamp = _file_stamp(img_path)
            poster_id = _safe_id(img_path)
            out_dir = os.path.join(flyer_out_png_dir, poster_id)
            os.makedirs(out_dir, exist_ok=True)
            figures_json = os.path.join(out_dir, "figures.json")
            text_md = os.path.join(out_dir, "extracted_text.md")
            outputs_ok = os.path.exists(figures_json) and os.path.exists(text_md)
            if _ingest_skip_uses_file_stamp():
                already_ok = (
                    tracker_version == FLYER_PNG_INDEX_VERSION
                    and outputs_ok
                    and _tracked_stamp_with_filename_fallback(tracked, img_path) == stamp
                )
            else:
                already_ok = outputs_ok and _file_in_tracker(tracked, img_path)
            if already_ok:
                chunk_idx = os.path.join(out_dir, "chunk_image_index.json")
                if not os.path.exists(chunk_idx):
                    print(
                        f"⚠️  Flyer/png tracker marks {os.path.basename(img_path)} done but "
                        "chunk_image_index.json missing — skipping reprocess."
                    )
                skipped += 1
                updated_tracking[img_path] = stamp
                continue

            figures, ocr_text = _extract_png_panels_with_ocr(
                img_path,
                out_dir,
                use_ai_ocr=use_ai_ocr,
            )
            with open(figures_json, "w", encoding="utf-8") as f:
                json.dump(figures, f, ensure_ascii=False, indent=2)
            page_text = (ocr_text or "").strip()
            if not page_text:
                page_text = f"Flyer image: {os.path.basename(img_path)}"
            full_md = f"## Flyer image (OCR)\n\n{page_text}"
            with open(text_md, "w", encoding="utf-8") as f:
                f.write(full_md + "\n")

            page_image_urls = _page_to_image_urls(
                figures,
                poster_id,
                kind="png",
                assets_mount="/flyer-assets",
            )
            docs = _build_documents(
                source_path=img_path,
                poster_id=poster_id,
                page_texts=[{"page": 1, "markdown": full_md}],
                page_image_urls=page_image_urls,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                content_type="flyer_png",
            )
            _write_chunk_index(out_dir, docs)
            out_docs.extend(docs)
            processed += 1
            updated_tracking[img_path] = stamp
            print(f"✅ Flyer/png embedded: {os.path.basename(img_path)} ({len(docs)} chunks)")
        except Exception as e:
            failed += 1
            print(f"   ✗ Flyer/png failed: {os.path.basename(img_path)} -> {e}")

    with open(tracker_file, "w", encoding="utf-8") as f:
        json.dump({"version": FLYER_PNG_INDEX_VERSION, "files": updated_tracking}, f, indent=2)

    return out_docs, {
        "total_images": len(image_files),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks": len(out_docs),
    }


# Backward-compatible alias
def process_poster_image_incrementally(
    poster_root: str,
    tracker_file: str,
    chunk_size: int,
    chunk_overlap: int,
) -> Tuple[List[Document], Dict[str, int]]:
    return process_poster_png_incrementally(
        poster_root=poster_root,
        tracker_file=tracker_file,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def process_resources_incrementally(
    resources_root: str,
    tracker_dir: str,
    chunk_size: int,
    chunk_overlap: int,
    zoom: int = 3,
    *,
    embedding_profile: str = "huggingface",
    reembed_if_index_missing: bool = False,
    defer_tracker_commit: bool = False,
    embed_flush_callback: Optional[Any] = None,
    embed_flush_chunk_threshold: int = 0,
    embed_flush_each_file: bool = False,
    agent_instance: Optional[Any] = None,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Ingest PDFs, PNGs, and DOCX under resources/{ResourceType}/{category}/.

    Each category has three media folders: pdf/, png/, doc/.
    Extract output: …/{category}/out/{pdf|png|doc}/<document_id>/.

  Tracker files (under tracker_dir, default resources/):
    - huggingface profile (Chroma: chroma_db/anthropic/): .posters_pdf_embedded_files.json
    - openai-small: .posters_pdf_embedded_files.openai.json (embed state for OpenAI Chroma)

  Non-HF profiles reuse HF trackers to skip re-extraction when extracted_text.md exists,
  then chunk + embed into that profile's Chroma index.
    """
    from model_registry import EXTRACT_TRACKER_PROFILE, normalize_embedding_profile
    from resources_layout import (
        discover_all_resources,
        discover_resources,
        discover_tracker_groups_with_entries,
        embedding_tracker_filename,
        ingest_keep_latest_version_enabled,
        media_tracker_bucket,
        partition_corpus_inputs_by_latest_grouped,
        resolve_embedding_tracker_path,
    )

    profile_id = normalize_embedding_profile(embedding_profile)
    use_hf_extract_tracker = profile_id != EXTRACT_TRACKER_PROFILE

    chroma_has_document_chunks = None
    ensure_document_purged_from_chroma = None
    purge_corpus_input_artifacts = None
    purge_orphan_tracker_entries = None
    if agent_instance is not None:
        from corpus_purge import (
            chroma_has_document_chunks as _chroma_has_document_chunks,
            ensure_document_purged_from_chroma as _ensure_document_purged_from_chroma,
            purge_corpus_input_artifacts as _purge_corpus_input_artifacts,
            purge_orphan_tracker_entries as _purge_orphan_tracker_entries,
        )

        chroma_has_document_chunks = _chroma_has_document_chunks
        ensure_document_purged_from_chroma = _ensure_document_purged_from_chroma
        purge_corpus_input_artifacts = _purge_corpus_input_artifacts
        purge_orphan_tracker_entries = _purge_orphan_tracker_entries

    keep_latest = ingest_keep_latest_version_enabled()
    if keep_latest:
        all_inputs = discover_all_resources(resources_root)
        grouped, older_by_group = partition_corpus_inputs_by_latest_grouped(all_inputs)
        inputs = [inp for group in grouped.values() for inp in group]
    else:
        inputs = discover_resources(resources_root)
        grouped = {}
        for inp in inputs:
            bucket = media_tracker_bucket(inp.media_format)
            grouped.setdefault((inp.resource_type, bucket), []).append(inp)
        older_by_group = {key: [] for key in grouped}

        older_by_group = {key: [] for key in grouped}

    for key in discover_tracker_groups_with_entries(tracker_dir, embedding_profile=profile_id):
        grouped.setdefault(key, [])
        older_by_group.setdefault(key, [])

    if not grouped:
        return [], {"total_files": 0, "processed": 0, "skipped": 0, "failed": 0, "chunks": 0}

    out_docs: List[Document] = []
    processed = skipped = failed = 0

    ai_pdf_extract = _poster_pdf_ai_extract_enabled()
    figure_provider = "openai" if ai_pdf_extract else "none"
    extraction_provider = "openai" if ai_pdf_extract else "none"
    figure_model = os.getenv("POSTER_PDF_FIGURE_MODEL", "gpt-4o")
    extraction_model = os.getenv("POSTER_PDF_EXTRACTION_MODEL", "gpt-4o")

    tracker_commit_plan: list[dict[str, Any]] = []
    purged_older_versions = 0
    for (resource_type, media_bucket), group_inputs in grouped.items():
        older_version_inputs = list(older_by_group.get((resource_type, media_bucket), []))

        tracker_file = resolve_embedding_tracker_path(
            tracker_dir,
            resource_type,
            media_bucket,
            embedding_profile=profile_id,
        )
        tracker = _load_embedding_tracker(tracker_file)
        tracked: Dict[str, Any] = dict(tracker.get("files") or {})
        tracker_version = int(tracker.get("version", 0) or 0)
        index_version = _tracker_version_for(resource_type, media_bucket)
        updated_tracking: Dict[str, Any] = {}

        hf_tracked: Dict[str, Any] = {}
        hf_tracker_version = 0
        if use_hf_extract_tracker:
            hf_tracker_file = resolve_embedding_tracker_path(
                tracker_dir,
                resource_type,
                media_bucket,
                embedding_profile=EXTRACT_TRACKER_PROFILE,
            )
            hf_tracker = _load_embedding_tracker(hf_tracker_file)
            hf_tracked = dict(hf_tracker.get("files") or {})
            hf_tracker_version = int(hf_tracker.get("version", 0) or 0)

        if (
            agent_instance is not None
            and purge_corpus_input_artifacts is not None
            and purge_orphan_tracker_entries is not None
            and (older_version_inputs or tracked)
        ):
            for inp in older_version_inputs:
                if not Path(inp.abs_path).is_file():
                    continue
                old_key = _corpus_tracker_key(
                    inp.resource_type, inp.category, str(inp.abs_path.resolve())
                )
                if not _older_version_still_indexed(
                    agent_instance,
                    inp=inp,
                    tracker_key=old_key,
                    tracked=tracked,
                    hf_tracked=hf_tracked if use_hf_extract_tracker else None,
                ):
                    continue
                purge_corpus_input_artifacts(
                    agent_instance,
                    inp,
                    resources_root=resources_root,
                    media_bucket=media_bucket,
                    tracked=tracked,
                    hf_tracked=hf_tracked if use_hf_extract_tracker else None,
                )
                if ensure_document_purged_from_chroma is not None:
                    ensure_document_purged_from_chroma(
                        agent_instance,
                        document_id=inp.document_id,
                        source_path=inp.app_source_path,
                        local_abs_path=str(inp.abs_path.resolve()),
                    )
                purged_older_versions += 1
                print(
                    f"🗑️  removed older version: {inp.resource_type}/{inp.category}/"
                    f"{os.path.basename(str(inp.abs_path))} "
                    f"(chunks + tracker + out/{inp.document_id}/)",
                    flush=True,
                )

            active_keys = {
                _corpus_tracker_key(inp.resource_type, inp.category, str(inp.abs_path.resolve()))
                for inp in group_inputs
            }
            orphans = purge_orphan_tracker_entries(
                agent_instance,
                resources_root=resources_root,
                resource_type=resource_type,
                media_bucket=media_bucket,
                tracked=tracked,
                hf_tracked=hf_tracked if use_hf_extract_tracker else None,
                active_tracker_keys=active_keys,
                active_inputs=group_inputs,
            )
            purged_older_versions += len(orphans)
            for item in orphans:
                reason = item.get("reason") or "orphan"
                print(
                    f"🗑️  removed {reason} from index: {item.get('tracker_key')}",
                    flush=True,
                )
            if older_version_inputs or orphans:
                _save_embedding_tracker(tracker_file, index_version, tracked)
            if use_hf_extract_tracker and (older_version_inputs or orphans):
                _save_embedding_tracker(hf_tracker_file, hf_tracker_version, hf_tracked)

        for inp in group_inputs:
            path = str(inp.abs_path.resolve())
            tracker_key = _corpus_tracker_key(inp.resource_type, inp.category, path)

            def _persist_tracker_entry() -> None:
                if not defer_tracker_commit or tracker_key not in updated_tracking:
                    return
                tracked[tracker_key] = updated_tracking[tracker_key]
                _save_embedding_tracker(tracker_file, index_version, tracked)

            try:
                stamp = _file_stamp(path)
                poster_id = inp.document_id
                out_dir = str(inp.out_dir)
                os.makedirs(out_dir, exist_ok=True)
                outputs_ok = _corpus_extracted_text_ready(out_dir)
                saved_stamp = _tracked_stamp_for_corpus(
                    tracked, tracker_key=tracker_key, abs_path=path
                )
                if _ingest_skip_uses_file_stamp():
                    embed_skip = (
                        tracker_version == index_version
                        and outputs_ok
                        and saved_stamp == stamp
                    )
                    extract_skip = _extract_skip_ok(
                        outputs_ok=outputs_ok,
                        stamp=stamp,
                        tracker_key=tracker_key,
                        abs_path=path,
                        tracker_version=tracker_version,
                        index_version=index_version,
                        tracked=tracked,
                        hf_tracked=hf_tracked if use_hf_extract_tracker else None,
                        hf_tracker_version=hf_tracker_version,
                    )
                else:
                    # Presence-only mode (default): skip if file is in tracker AND outputs exist.
                    # Stamp value is ignored — safe for cross-VM copies where mtime changes.
                    # embed_skip: check profile-specific tracker (openai.json for openai profiles)
                    # extract_skip: accept either profile tracker OR hf_tracked (extraction source)
                    in_tracker = _corpus_file_in_tracker(
                        tracked, tracker_key=tracker_key, abs_path=path
                    )
                    hf_in_tracker = (
                        _corpus_file_in_tracker(
                            hf_tracked, tracker_key=tracker_key, abs_path=path
                        )
                        if use_hf_extract_tracker
                        else False
                    )
                    embed_skip = outputs_ok and in_tracker
                    extract_skip = outputs_ok and (in_tracker or hf_in_tracker)
                if embed_skip and agent_instance is not None and chroma_has_document_chunks is not None:
                    if not chroma_has_document_chunks(
                        agent_instance,
                        profile_id,
                        document_id=poster_id,
                        source_path=inp.app_source_path,
                    ):
                        embed_skip = False
                        print(
                            f"🔄 re-embed (tracker ok but Chroma missing): "
                            f"{inp.resource_type}/{inp.category}/{os.path.basename(path)}",
                            flush=True,
                        )
                if embed_skip or extract_skip:
                    source_changed, change_reason = _corpus_source_changed_since_indexed(
                        saved_stamp=saved_stamp,
                        current_stamp=stamp,
                    )
                    if source_changed:
                        embed_skip = False
                        extract_skip = False
                        print(
                            f"🔄 re-ingest ({change_reason}): "
                            f"{inp.resource_type}/{inp.category}/{os.path.basename(path)}",
                            flush=True,
                        )
                if embed_skip and not (reembed_if_index_missing and outputs_ok):
                    _prune_extraction_sidecars(out_dir)
                    if _catalog_classifier_stale(out_dir):
                        _write_catalog_classifier_json(out_dir, inp)
                    skipped += 1
                    updated_tracking[tracker_key] = _make_tracker_entry(stamp, inp=inp)
                    _persist_tracker_entry()
                    continue
                if extract_skip or (reembed_if_index_missing and outputs_ok):
                    _prune_extraction_sidecars(out_dir)
                    if _catalog_classifier_stale(out_dir):
                        catalog_item = _write_catalog_classifier_json(out_dir, inp)
                    else:
                        catalog_item = _read_classifier_metadata(out_dir)
                        if catalog_item is None:
                            catalog_item = _write_catalog_classifier_json(out_dir, inp)
                    page_texts = _load_corpus_page_texts_from_disk(out_dir)
                    if not _page_texts_extract_quality_ok(page_texts):
                        print(
                            f"🔄 re-extract (thin/empty extracted_text.md): "
                            f"{inp.resource_type}/{inp.category}/{os.path.basename(path)}",
                            flush=True,
                        )
                        page_texts = _extract_corpus_pdf_for_ingest(
                            path,
                            out_dir,
                            zoom=zoom,
                            resource_type=inp.resource_type,
                        )
                    if not _page_texts_extract_quality_ok(page_texts):
                        raise RuntimeError(
                            f"extracted_text.md insufficient after extract: {out_dir}"
                        )
                    _purge_embeddings_before_reembed(
                        agent_instance, inp, embedding_profile=profile_id
                    )
                    docs = _build_documents(
                        source_path=path,
                        poster_id=poster_id,
                        page_texts=page_texts,
                        page_image_urls={},
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        content_type=inp.content_type,
                        classifier_metadata=catalog_item,
                    )
                    out_docs.extend(docs)
                    processed += 1
                    updated_tracking[tracker_key] = _make_tracker_entry(stamp, inp=inp)
                    _log_embed_input_stats(
                        docs,
                        label=os.path.basename(path),
                    )
                    print(
                        f"🔁 re-embed ({profile_id}): resources/{inp.resource_type}/"
                        f"{inp.category}/{os.path.basename(path)} ({len(docs)} chunks)"
                    )
                    _flush_embed_docs_for_file(
                        out_docs,
                        flush_callback=embed_flush_callback,
                        flush_every=embed_flush_chunk_threshold,
                        flush_each_file=embed_flush_each_file,
                    )
                    _persist_tracker_entry()
                    continue
                if outputs_ok and saved_stamp and saved_stamp != stamp:
                    print(
                        f"🔄 re-extract (file changed): {inp.resource_type}/{inp.category}/"
                        f"{os.path.basename(path)}"
                    )
                elif outputs_ok and tracker_version == index_version and not saved_stamp:
                    print(
                        f"🔄 re-extract (not in tracker): {inp.resource_type}/{inp.category}/"
                        f"{os.path.basename(path)}"
                    )
                elif not outputs_ok and saved_stamp:
                    print(
                        f"🔄 re-extract (outputs incomplete): {inp.resource_type}/"
                        f"{inp.category}/{os.path.basename(path)} out={out_dir}"
                    )

                rt = inp.resource_type.lower()
                page_texts: List[Any]

                if inp.media_format == "pdf" and rt == "flyer":
                    pages_md, _figures = _raster_ocr_pdf_with_zoom_escalation(
                        path,
                        out_dir,
                        resolve_flyer_pdf_ocr_zoom(zoom),
                        label="flyer",
                    )
                    _write_extracted_text_md(out_dir, pages_md)
                    page_texts = pages_md
                elif inp.media_format == "pdf":
                    page_texts = _extract_corpus_pdf_for_ingest(
                        path,
                        out_dir,
                        zoom=zoom,
                        resource_type=inp.resource_type,
                    )
                    if not os.path.isfile(os.path.join(out_dir, "extracted_text.md")):
                        _write_extracted_text_md(out_dir, page_texts or [])
                elif inp.media_format in ("doc", "docx"):
                    page_texts = _extract_corpus_docx_for_ingest(path)
                    _write_extracted_text_md(out_dir, page_texts)
                else:
                    use_ai_ocr = os.getenv("POSTER_PNG_AI_OCR", "false").strip().lower() in (
                        "1",
                        "true",
                        "yes",
                        "on",
                    )
                    _figures, ocr_text = _extract_png_panels_with_ocr(
                        path,
                        out_dir,
                        use_ai_ocr=use_ai_ocr,
                    )
                    page_text = (ocr_text or "").strip() or f"Image: {os.path.basename(path)}"
                    full_md = f"## {inp.resource_type} image (OCR)\n\n{page_text}"
                    _write_extracted_text_md(out_dir, [{"page": 1, "markdown": full_md}])
                    page_texts = [{"page": 1, "markdown": full_md}]

                catalog_item = _write_catalog_classifier_json(out_dir, inp)
                _purge_embeddings_before_reembed(
                    agent_instance, inp, embedding_profile=profile_id
                )
                docs = _build_documents(
                    source_path=path,
                    poster_id=poster_id,
                    page_texts=page_texts,
                    page_image_urls={},
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    content_type=inp.content_type,
                    classifier_metadata=catalog_item,
                )
                _prune_extraction_sidecars(out_dir)
                out_docs.extend(docs)
                processed += 1
                updated_tracking[tracker_key] = _make_tracker_entry(stamp, inp=inp)
                _log_embed_input_stats(docs, label=os.path.basename(path))
                print(
                    f"✅ resources/{inp.resource_type}/{inp.category}: "
                    f"{os.path.basename(path)} ({len(docs)} chunks)"
                )
                _flush_embed_docs_for_file(
                    out_docs,
                    flush_callback=embed_flush_callback,
                    flush_every=embed_flush_chunk_threshold,
                    flush_each_file=embed_flush_each_file,
                )
                _persist_tracker_entry()
            except Exception as e:
                failed += 1
                print(f"   ✗ resources failed: {path} -> {e}")

        tracked.update(updated_tracking)
        if defer_tracker_commit:
            tracker_commit_plan.append(
                {
                    "tracker_file": tracker_file,
                    "index_version": index_version,
                    "tracked": dict(tracked),
                }
            )
        else:
            _save_embedding_tracker(tracker_file, index_version, tracked)

    stats: Dict[str, Any] = {
        "total_files": len(inputs),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks": len(out_docs),
        "purged_older_versions": purged_older_versions,
    }
    if defer_tracker_commit:
        stats["tracker_commit_plan"] = tracker_commit_plan
    return out_docs, stats


def commit_deferred_tracker_updates(tracker_commit_plan: Any) -> None:
    """
    Persist tracker updates only after embedding succeeds.

    This prevents a crash during embedding from marking resources as already
    embedded and incorrectly skipping them on the next ingest run.
    """
    if not isinstance(tracker_commit_plan, list):
        return
    for item in tracker_commit_plan:
        if not isinstance(item, dict):
            continue
        tracker_file = str(item.get("tracker_file") or "").strip()
        if not tracker_file:
            continue
        index_version = int(item.get("index_version", 0) or 0)
        tracked = item.get("tracked") or {}
        if not isinstance(tracked, dict):
            tracked = {}
        _save_embedding_tracker(tracker_file, index_version, tracked)

