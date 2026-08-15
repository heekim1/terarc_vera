"""Discover corpus files under a resources/ tree (Flyer, Poster, Publication, …).

Hierarchy (each resource type has categories; each category has three media folders):

    resources/
      <ResourceType>/              # e.g. Publication, Poster, Flyer, Guideline
        <Category>/                # e.g. AACR-2025, journal, Internal-only
          pdf/   → *.pdf
          png/   → *.png, *.jpg, *.jpeg, *.webp
          doc/   → *.docx
          out/
            pdf/<document_id>/extracted_text.md, classifier.json
            png/<document_id>/…
            doc/<document_id>/…
          (figures.json, images/, tables.json removed after embed to save disk)

Tracker JSON files live at resources/ root, one per (resource_type, media bucket).
Examples: .publications_pdf_embedded_files.json, .posters_doc_embedded_files.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

# Fallback only when CORPUS_BUILTIN_RESOURCE_TYPES / CORPUS_PUBLIC_RESOURCE_TYPES unset.
_DEFAULT_BUILTIN_RESOURCE_TYPES = ("Flyer", "Poster", "Publication", "Document")

_BUILTIN_ENV_KEYS = ("CORPUS_BUILTIN_RESOURCE_TYPES", "CORPUS_PUBLIC_RESOURCE_TYPES")


def builtin_resource_types() -> Tuple[str, ...]:
    """Public/built-in resource types for deploy (env).

    Set ``CORPUS_BUILTIN_RESOURCE_TYPES`` (or ``CORPUS_PUBLIC_RESOURCE_TYPES``) to a
    comma-separated list, e.g. ``Flyer,Poster,Publication,Document``. Names must match
    ``resources/<Type>/`` folder names. Read on each call so tests can monkeypatch
    and VMs can differ without code changes. Default if unset:
    Flyer, Poster, Publication, Document.
    """
    raw = ""
    for key in _BUILTIN_ENV_KEYS:
        raw = (os.getenv(key) or "").strip()
        if raw:
            break
    if not raw:
        return _DEFAULT_BUILTIN_RESOURCE_TYPES
    parts: List[str] = []
    seen: Set[str] = set()
    for piece in raw.split(","):
        name = piece.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        parts.append(name)
    return tuple(parts) if parts else _DEFAULT_BUILTIN_RESOURCE_TYPES


def __getattr__(name: str) -> Any:
    """Compat: ``RESOURCE_TYPES`` / ``DEFAULT_RESOURCE_TYPES`` resolve to current builtins."""
    if name in ("RESOURCE_TYPES", "DEFAULT_RESOURCE_TYPES"):
        return builtin_resource_types()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
_MEDIA_EXTS_PDF = (".pdf",)
_MEDIA_EXTS_IMAGE = (".png", ".jpg", ".jpeg", ".webp")
_MEDIA_EXTS_DOC = (".docx",)

_RESERVED_RESOURCE_DIRS = frozenset({"out", "Catalog", "tmp", "temp"})

_CATEGORY_RE = re.compile(
    r"^(?P<conf>[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*)[-_\s]+(?P<year>20\d{2})$",
    re.IGNORECASE,
)
_CATEGORY_SKIP_DIRS = frozenset({"out", "pdf", "png", "doc"})

CLASSIFIER_JSON_NAME = "classifier.json"
ADMIN_LOCK_FILENAME = ".admin_lock"

# Per resource-type ingest trackers (host bind-mount to /app/). All plural: posters, publications, flyers.
TRACKER_BASENAMES = {
    ("Poster", "pdf"): ".posters_pdf_embedded_files.json",
    ("Poster", "png"): ".posters_png_embedded_files.json",
    ("Poster", "doc"): ".posters_doc_embedded_files.json",
    ("Publication", "pdf"): ".publications_pdf_embedded_files.json",
    ("Publication", "png"): ".publications_png_embedded_files.json",
    ("Publication", "doc"): ".publications_doc_embedded_files.json",
    ("Flyer", "pdf"): ".flyers_pdf_embedded_files.json",
    ("Flyer", "png"): ".flyers_png_embedded_files.json",
    ("Flyer", "doc"): ".flyers_doc_embedded_files.json",
}

# Older singular names — read fallback only (migrate host files to plural).
LEGACY_TRACKER_ALIASES = {
    ".posters_pdf_embedded_files.json": [".poster_pdf_embedded_files.json"],
    ".posters_png_embedded_files.json": [".poster_png_embedded_files.json"],
    ".publications_pdf_embedded_files.json": [".publication_pdf_embedded_files.json"],
    ".publications_png_embedded_files.json": [".publication_png_embedded_files.json"],
    ".flyers_pdf_embedded_files.json": [".flyer_pdf_embedded_files.json"],
    ".flyers_png_embedded_files.json": [".flyer_png_embedded_files.json"],
}


def _is_unicode_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_unicode_alnum(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def _is_valid_resource_type_name(rt: str) -> bool:
    """English PascalCase or Unicode letters (Hangul/CJK), plus digits/_/- after the first char."""
    if not rt or len(rt) > 80:
        return False
    first = rt[0]
    if not _is_unicode_letter(first):
        return False
    # English names stay PascalCase; Hangul/CJK have no case.
    if "a" <= first <= "z":
        return False
    for ch in rt[1:]:
        if ch in "_-" or _is_unicode_alnum(ch):
            continue
        return False
    return True


def _is_valid_category_name(cat: str) -> bool:
    """Letters (any script) or digits, plus . _ - after the first char."""
    if not cat or len(cat) > 121:
        return False
    first = cat[0]
    if not _is_unicode_alnum(first):
        return False
    for ch in cat[1:]:
        if ch in "._-" or _is_unicode_alnum(ch):
            continue
        return False
    return True


def media_tracker_bucket(media_format: str) -> str:
    """pdf | png | doc (images other than pdf map to png bucket)."""
    mf = (media_format or "").strip().lower()
    if mf == "pdf":
        return "pdf"
    if mf in ("doc", "docx"):
        return "doc"
    return "png"


def validate_resource_type_name(name: str, *, for_create: bool = False) -> str:
    rt = (name or "").strip()
    if not rt:
        raise ValueError("resource type name is required")
    if rt in _RESERVED_RESOURCE_DIRS or rt.lower() in {"pdf", "png", "doc", "out"}:
        raise ValueError(f"invalid resource type name: {rt}")
    if not _is_valid_resource_type_name(rt):
        raise ValueError(
            "resource type must start with a letter and use only letters, digits, "
            "underscores, or hyphens (e.g. ClinicalReport, 임상보고서, 临床报告). "
            "English names must start with a capital letter"
        )
    return rt


def list_resource_type_dirs(resources_root: Optional[str] = None) -> List[str]:
    root_s = resources_root or resolve_resources_root()
    if not root_s:
        return []
    root = Path(root_s)
    out: List[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if entry.name in _RESERVED_RESOURCE_DIRS:
            continue
        try:
            validate_resource_type_name(entry.name)
        except ValueError:
            continue
        out.append(entry.name)
    return out


def list_all_resource_types(resources_root: Optional[str] = None) -> List[str]:
    """Built-in types first (even if folder missing), then custom dirs on disk."""
    on_disk = list_resource_type_dirs(resources_root)
    ordered: List[str] = []
    for rt in builtin_resource_types():
        if rt not in ordered:
            ordered.append(rt)
    for rt in on_disk:
        if rt not in ordered:
            ordered.append(rt)
    return ordered


def tracker_basename_for_resource_type(resource_type: str, media_bucket: str) -> str:
    key = (resource_type.strip(), media_bucket)
    if key in TRACKER_BASENAMES:
        return TRACKER_BASENAMES[key]
    raw = resource_type.strip()
    ascii_slug = re.sub(r"[^a-z0-9]+", "", raw.lower())
    if ascii_slug:
        slug = ascii_slug
    else:
        # Hangul/CJK-only names: stable hash so trackers don't all collapse to "resource"
        slug = "rt" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f".{slug}_{media_bucket}_embedded_files.json"


def iter_tracker_paths_for_bucket(
    resources_root: str,
    resource_type: str,
    media_bucket: str,
) -> List[Path]:
    """Tracker JSON paths for one resource section + pdf|png at resources/ root."""
    base = tracker_basename_for_resource_type(resource_type, media_bucket)
    stem = base[:-5] if base.endswith(".json") else base
    root = Path(resources_root)
    paths = sorted(root.glob(f"{stem}*.json"))
    if not paths and (root / base).is_file():
        paths = [root / base]
    return paths


_TRACKER_MEDIA_BUCKET_RE = re.compile(r"_(pdf|png|doc)_embedded_files")


def tracker_filename_matches_embedding_profile(filename: str, *, embedding_profile: str) -> bool:
    """True when a tracker JSON basename belongs to the given embedding profile."""
    from model_registry import embedding_tracker_suffix, normalize_embedding_profile

    name = os.path.basename(filename or "")
    if not name.endswith(".json") or "_embedded_files" not in name:
        return False
    suffix = embedding_tracker_suffix(normalize_embedding_profile(embedding_profile))
    stem = name[:-5]
    if suffix:
        return stem.endswith(suffix)
    return not stem.endswith(".openai") and ".openai-" not in stem


def media_bucket_from_tracker_filename(filename: str) -> Optional[str]:
    m = _TRACKER_MEDIA_BUCKET_RE.search(os.path.basename(filename or ""))
    return m.group(1) if m else None


def resource_type_from_tracker_keys(files: Dict[str, Any]) -> Optional[str]:
    for key in files:
        parts = str(key).split("|")
        if len(parts) >= 3 and parts[0].strip():
            return parts[0].strip()
    return None


def discover_tracker_groups_with_entries(
    tracker_dir: str,
    *,
    embedding_profile: str = "huggingface",
) -> List[Tuple[str, str]]:
    """
    (resource_type, media_bucket) pairs that still have tracker rows on disk.

    Used during ingest so orphan purge runs even when a type/category folder was
    removed and discover_resources() no longer returns any files for it.
    """
    root = Path(tracker_dir)
    if not root.is_dir():
        return []
    groups: Dict[Tuple[str, str], bool] = {}
    for path in sorted(root.glob(".*_*_embedded_files*.json")):
        if not tracker_filename_matches_embedding_profile(
            path.name, embedding_profile=embedding_profile
        ):
            continue
        media_bucket = media_bucket_from_tracker_filename(path.name)
        if not media_bucket:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
            continue
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, dict) or not files:
            continue
        resource_type = resource_type_from_tracker_keys(files)
        if not resource_type:
            continue
        groups[(resource_type, media_bucket)] = True
    return sorted(groups.keys())


def embedding_tracker_filename(
    resource_type: str,
    media_format: str,
    *,
    embedding_profile: str = "huggingface",
) -> str:
    bucket = media_tracker_bucket(media_format)
    base = tracker_basename_for_resource_type(resource_type, bucket)

    from model_registry import embedding_tracker_suffix, normalize_embedding_profile

    suffix = embedding_tracker_suffix(normalize_embedding_profile(embedding_profile))
    if not suffix:
        return base
    return base.replace(".json", f"{suffix}.json")


def embedding_tracker_path(
    tracker_dir: str,
    resource_type: str,
    media_format: str,
    *,
    embedding_profile: str = "huggingface",
) -> str:
    return str(
        Path(tracker_dir)
        / embedding_tracker_filename(
            resource_type, media_format, embedding_profile=embedding_profile
        )
    )


def resolve_embedding_tracker_path(
    tracker_dir: str,
    resource_type: str,
    media_format: str,
    *,
    embedding_profile: str = "huggingface",
) -> str:
    """Primary tracker path, with legacy alias file if primary is missing."""
    primary = embedding_tracker_path(
        tracker_dir, resource_type, media_format, embedding_profile=embedding_profile
    )
    if os.path.isfile(primary):
        return primary
    for legacy in LEGACY_TRACKER_ALIASES.get(os.path.basename(primary), []):
        alt = str(Path(tracker_dir) / legacy)
        if os.path.isfile(alt):
            return alt
    return primary


@dataclass
class CorpusInput:
    """One ingestible file (PDF, image, or Word doc) under resources/{type}/{category}/."""

    abs_path: Path
    resource_type: str
    category: str
    conference: Optional[str]
    year: Optional[int]
    media_format: str  # pdf | png | docx | jpg | ...
    content_type: str  # poster_pdf | flyer_png | ...
    document_id: str
    out_dir: Path
    app_source_path: str
    classifier: Dict[str, Any] = field(default_factory=dict)

    def asset_url_prefix(self, resources_root: str) -> str:
        """Path segment under /resource-assets for image URLs (…/out/pdf|png/<doc_id>/…)."""
        root = Path(resources_root).resolve()
        try:
            return self.out_dir.resolve().relative_to(root).as_posix()
        except ValueError:
            return (
                f"{self.resource_type}/{self.category}/out/"
                f"{'pdf' if self.media_format == 'pdf' else 'doc' if self.media_format in ('doc', 'docx') else 'png'}/{self.document_id}"
            )


def resolve_resources_root() -> Optional[str]:
    raw = (os.getenv("RESOURCES_ROOT") or "").strip()
    if raw:
        p = Path(raw).expanduser().resolve()
        if p.is_dir():
            return str(p)
    docker_default = Path("/app/resources")
    if docker_default.is_dir():
        return str(docker_default)
    sibling = Path(__file__).resolve().parent.parent.parent.parent / "terarc_vera_data" / "resources"
    if sibling.is_dir():
        return str(sibling)
    return None


def is_resources_layout_active() -> bool:
    return resolve_resources_root() is not None


def parse_category_folder(name: str) -> Tuple[str, Optional[str], Optional[int]]:
    """
    Parse admin category folder (e.g. AACR-2025) into (category_label, conference, year).
    """
    label = (name or "").strip()
    if not label:
        return "uncategorized", None, None
    m = _CATEGORY_RE.match(label.replace("_", "-"))
    if m:
        conf = m.group("conf").replace("_", "-").upper()
        if conf.startswith("ASCO-"):
            conf = "ASCO-" + conf.split("-", 1)[-1] if "-" in conf[5:] else conf
        return label, _normalize_conference(conf), int(m.group("year"))
    ym = re.search(r"(20\d{2})", label)
    year = int(ym.group(1)) if ym else None
    return label, None, year


def _normalize_conference(raw: str) -> str:
    u = raw.strip().upper().replace(" ", "")
    aliases = {
        "ASCOGU": "ASCO-GU",
        "ASCO-GU": "ASCO-GU",
        "AACR": "AACR",
    }
    return aliases.get(u, raw.strip())


def content_type_for(resource_type: str, media_format: str) -> str:
    rt = resource_type.strip().lower()
    mf = media_format.strip().lower()
    allowed = ("pdf", "png", "jpg", "jpeg", "webp", "docx")
    if rt == "flyer":
        return f"flyer_{mf}" if mf in allowed else "flyer_pdf"
    if rt == "publication":
        return f"publication_{mf}" if mf in allowed else "publication_pdf"
    if rt == "poster":
        return f"poster_{mf}" if mf in allowed else "poster_pdf"
    slug = re.sub(r"[^a-z0-9]+", "_", rt).strip("_") or "resource"
    return f"{slug}_{mf}" if mf in allowed else f"{slug}_pdf"


def venue_type_for(resource_type: str) -> str:
    rt = resource_type.strip().lower()
    if rt == "flyer":
        return "flyer"
    if rt == "publication":
        return "journal_article"
    return "poster"


def _stem_document_id(path: Path) -> str:
    """Stable document_id from filename stem; keeps Hangul/CJK letters."""
    stem = unicodedata.normalize("NFC", path.stem)
    # Unicode letters/digits + ._- ; strip path-hostile / other punctuation.
    stem = re.sub(r"[^\w.\-]+", "_", stem, flags=re.UNICODE).strip("._")
    return stem or "document"


def safe_document_id_from_name(name: str) -> str:
    """Public helper for pipeline/scanner: document_id from a path or basename."""
    return _stem_document_id(Path(name))


# Trailing version tag: FAQ_v1.0b, report_v2, spec_v1.0.1a
_FILENAME_VERSION_TAIL_RE = re.compile(
    r"_v(\d+(?:\.\d+)*)([a-z]\d*)?$",
    re.IGNORECASE,
)


def logical_document_series(stem: str) -> str:
    """Group versioned filenames (…_v1.0b, …_v1.1) under one logical series name."""
    s = (stem or "").strip()
    if not s:
        return s
    m = _FILENAME_VERSION_TAIL_RE.search(s)
    if not m:
        return s
    base = s[: m.start()].rstrip("_")
    return base or s


def filename_has_version_suffix(stem: str) -> bool:
    """True when the filename stem ends with a version tag (_v1.0, _v2.1b, …)."""
    return bool(_FILENAME_VERSION_TAIL_RE.search((stem or "").strip()))


def is_superseded_version_file(inp: CorpusInput, winner: CorpusInput) -> bool:
    """
    True when inp should be purged because winner is a newer versioned file in the same series.
    Unversioned files (e.g. defil_fragmentomic) are never purged unless a versioned winner
    shares their logical series (e.g. delfi_lung.pdf when delfi_lung_v1.0.pdf wins).
    """
    if inp.document_id == winner.document_id:
        return False
    if not filename_has_version_suffix(winner.document_id):
        return False
    return logical_document_series(inp.document_id) == logical_document_series(
        winner.document_id
    )


def filename_version_sort_key(stem: str) -> tuple:
    """Sortable version key from a filename stem; non-versioned files sort first."""
    s = (stem or "").strip()
    m = _FILENAME_VERSION_TAIL_RE.search(s)
    if not m:
        return (0,)
    nums = tuple(int(part) for part in m.group(1).split("."))
    suffix = (m.group(2) or "").lower()
    return (1,) + nums + ((suffix,) if suffix else ())


def pick_latest_version_inputs(inputs: List[CorpusInput]) -> tuple[List[CorpusInput], List[CorpusInput]]:
    """
    Within one resource type + media bucket, keep only the newest file per version series
    (same category + logical_document_series).
    """
    by_series: Dict[tuple[str, str], List[CorpusInput]] = {}
    for inp in inputs:
        series_key = (inp.category, logical_document_series(inp.document_id))
        by_series.setdefault(series_key, []).append(inp)

    active: List[CorpusInput] = []
    older_versions: List[CorpusInput] = []
    for group in by_series.values():
        if len(group) == 1:
            active.append(group[0])
            continue
        ordered = sorted(
            group,
            key=lambda i: (
                filename_version_sort_key(i.document_id),
                _path_version_tiebreak_stamp(i.abs_path),
            ),
        )
        winner = ordered[-1]
        if not filename_has_version_suffix(winner.document_id):
            # No _v* winner — unrelated files sharing a series name; keep all.
            active.extend(group)
            continue
        active.append(winner)
        for inp in ordered[:-1]:
            if is_superseded_version_file(inp, winner):
                older_versions.append(inp)
            else:
                active.append(inp)
    return active, older_versions


def _group_corpus_inputs_by_tracker_bucket(
    inputs: List[CorpusInput],
) -> Dict[Tuple[str, str], List[CorpusInput]]:
    grouped: Dict[Tuple[str, str], List[CorpusInput]] = {}
    for inp in inputs:
        bucket = media_tracker_bucket(inp.media_format)
        grouped.setdefault((inp.resource_type, bucket), []).append(inp)
    return grouped


def partition_corpus_inputs_by_latest(
    inputs: List[CorpusInput],
) -> tuple[List[CorpusInput], List[CorpusInput]]:
    """Newest file per version series (active) vs superseded older versions."""
    active: List[CorpusInput] = []
    older: List[CorpusInput] = []
    for group in _group_corpus_inputs_by_tracker_bucket(inputs).values():
        group_active, group_older = pick_latest_version_inputs(group)
        active.extend(group_active)
        older.extend(group_older)
    return active, older


def partition_corpus_inputs_by_latest_grouped(
    inputs: List[CorpusInput],
) -> tuple[Dict[Tuple[str, str], List[CorpusInput]], Dict[Tuple[str, str], List[CorpusInput]]]:
    """Per (resource_type, media_bucket): active inputs and superseded older versions."""
    active_grouped: Dict[Tuple[str, str], List[CorpusInput]] = {}
    older_grouped: Dict[Tuple[str, str], List[CorpusInput]] = {}
    for key, group in _group_corpus_inputs_by_tracker_bucket(inputs).items():
        group_active, group_older = pick_latest_version_inputs(group)
        active_grouped[key] = group_active
        older_grouped[key] = group_older
    return active_grouped, older_grouped


def _path_version_tiebreak_stamp(path: Path) -> str:
    try:
        st = path.stat()
        return f"{st.st_mtime_ns}-{st.st_size}"
    except OSError:
        return "0-0"


def corpus_tracker_key(resource_type: str, category: str, source_path: str) -> str:
    """Stable tracker key for resources/{type}/{category}/… files."""
    return f"{resource_type.strip()}|{category.strip()}|{os.path.basename(source_path)}"


def ingest_keep_latest_version_enabled() -> bool:
    """When true (default), ingest only the newest file per version series (_v1.0, _v1.1, …)."""
    raw = os.getenv("INGEST_KEEP_LATEST_VERSION", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _to_app_path(local_abs: Path, data_root: Optional[Path], app_prefix: str = "/app") -> str:
    ap = local_abs.resolve()
    if data_root is None:
        return str(ap)
    try:
        rel = ap.relative_to(data_root.resolve())
        root = (app_prefix or "/app").rstrip("/") or "/app"
        return f"{root}/{rel.as_posix()}"
    except ValueError:
        return str(ap)


def _load_sidecar_yaml(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        import yaml
    except ImportError:
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else None
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        return None


def _coerce_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []


def is_corpus_file_path(label: str) -> bool:
    """True when a metadata label is a filesystem path or bare filename, not a venue name."""
    s = (label or "").strip()
    if not s:
        return False
    if "/" in s or "\\" in s:
        return True
    if s.lower().startswith("/app"):
        return True
    return bool(re.search(r"\.(?:pdf|docx?|png|jpe?g|webp)$", s, re.IGNORECASE))


def venue_label_from_layout(
    *,
    resource_type: Optional[str] = None,
    category: Optional[str] = None,
    conference: Optional[str] = None,
    source_path: Optional[str] = None,
    venue_type: Optional[str] = None,
) -> str:
    """
    Human venue prefix for Sources lines (AACR, ESMO, Journal, …) from corpus layout paths.
    """
    conf = (conference or "").strip()
    if conf and not is_corpus_file_path(conf):
        return conf

    rt = (resource_type or "").strip()
    cat = (category or "").strip()
    sp = (source_path or "").strip().replace("\\", "/")
    if sp and not rt:
        m = re.search(r"/resources/([^/]+)/([^/]+)/", sp, re.IGNORECASE)
        if m:
            rt, cat = m.group(1), m.group(2)

    rt_l = rt.lower()
    cat_l = cat.lower()
    if rt_l == "guideline" and cat_l.startswith("internal"):
        return "INTERNAL"
    if rt_l == "publication":
        if cat_l in ("journal", "journals"):
            return "Journal"
        if cat:
            return cat.replace("_", " ").strip().title()

    if cat:
        _label, conf_parsed, _year = parse_category_folder(cat)
        if conf_parsed and not is_corpus_file_path(conf_parsed):
            return conf_parsed
        if "-" in cat:
            head = cat.split("-", 1)[0].strip()
            if head:
                return head.upper() if len(head) <= 8 else head.title()
        return cat.replace("_", " ").strip().title()

    vt = (venue_type or "").strip().lower()
    if vt == "journal_article":
        return "Journal"
    if vt == "flyer":
        return "Flyer"
    if vt == "poster" and cat:
        return cat.split("-", 1)[0].upper() if "-" in cat else cat.title()
    return ""


_MEETING_FILENAME_TOKENS: Tuple[str, ...] = (
    "ASCO-GU",
    "ASCO-GI",
    "ASCO-SITC",
    "AACR-NCI-EORTC",
    "ASCO",
    "AACR",
    "ESMO",
    "SABCS",
    "WCLC",
    "ASH",
    "EAU",
    "JCA",
    "AUA",
    "AAN",
    "SITC",
    "ASTRO",
    "SGO",
    "SUO",
)


def _meeting_tokens_longest_first() -> List[str]:
    return sorted(_MEETING_FILENAME_TOKENS, key=len, reverse=True)


def _split_camel_and_digits(text: str) -> str:
    s = (text or "").replace("_", " ").replace(".", " ")
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def looks_like_packed_filename_label(label: str) -> bool:
    """True when a catalog title is a glued PDF basename rather than a readable title."""
    s = (label or "").strip()
    if not s:
        return True
    if re.search(r"\.(?:pdf|docx?|png|jpe?g|webp)$", s, re.IGNORECASE):
        return True
    base = Path(s).stem if "." in s else s
    if base.count(" ") >= 4 and not re.match(r"^20\d{2}[A-Za-z]", base):
        return False
    if re.match(r"^20\d{2}[A-Za-z]", base):
        return True
    if re.match(r"^[A-Za-z]{2,12}20\d{2}", base):
        return True
    if len(base) > 36 and base.count(" ") <= 1:
        return True
    return False


def _polish_spaced_title(title: str) -> str:
    """Fix common glued words after camelCase / hyphen splitting."""
    s = (title or "").strip()
    if not s:
        return s
    s = re.sub(r"^A(?=Non[-_\s])", "", s, flags=re.IGNORECASE)
    s = re.sub(r"([A-Z]{2,})([A-Z][a-z])", r"\1 \2", s)
    s = re.sub(r"(?<=[a-z])(DNA|RNA)(?=[A-Z])", r" \1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[a-z])(MRD|NGS|WES|HR\+|HER2)\b", r" \1", s, flags=re.IGNORECASE)
    for glue in ("for", "and", "with", "in", "of", "to", "the", "on", "by"):
        s = re.sub(rf"(?<=[a-z]){glue}(?=[A-Z])", f" {glue} ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _strip_meeting_prefix_from_stem(stem: str) -> str:
    """Remove leading year + conference tokens from a poster PDF stem."""
    rest = (stem or "").strip()
    if not rest:
        return ""
    tokens = _meeting_tokens_longest_first()
    for tok in tokens:
        esc = re.escape(tok).replace(r"\-", r"[-_]?")
        m = re.match(rf"^(?P<conf>{esc})(?P<year>20\d{{2}})(?P<title>.*)$", rest, re.IGNORECASE)
        if m:
            return m.group("title")
    ym = re.match(r"^(?P<year>20\d{2})(?P<tail>.*)$", rest)
    if ym:
        tail = ym.group("tail")
        for tok in tokens:
            if tail.upper().startswith(tok.upper()):
                return tail[len(tok) :]
        return tail
    m = re.match(r"^(?:20\d{2})[_-]+([A-Za-z0-9-]+)[_-]+(.+)$", rest)
    if m:
        return m.group(2)
    return rest


def title_from_packed_filename(filename_or_stem: str) -> str:
    """Readable title from poster-style packed PDF basenames (no catalog LLM title)."""
    base = Path(filename_or_stem).stem if filename_or_stem else ""
    if not base:
        return ""
    rest = _strip_meeting_prefix_from_stem(base)
    rest = re.sub(
        r"^(?:Abstract\s*)?(?:\d{3,5}[-_]\d{0,3}[-_]?|\d{3,4}P[-_]?|abstract\d+[-_]?)",
        "",
        rest,
        flags=re.IGNORECASE,
    )
    rest = re.sub(
        r"^(?:poster|PDF|final|draft|modified|FINAL|v\d+)\s*",
        "",
        rest,
        flags=re.IGNORECASE,
    )
    title = _polish_spaced_title(_split_camel_and_digits(rest.replace("-", " ")))
    if title:
        return title[:240]
    return _polish_spaced_title(_split_camel_and_digits(base))[:240]


def catalog_display_title(
    *,
    title: Optional[str] = None,
    document_id: Optional[str] = None,
    source_path: Optional[str] = None,
) -> str:
    """Best human-readable label for catalog / sql_query list rows."""
    raw_title = (title or "").strip()
    doc_id = (document_id or "").strip()
    basename = os.path.basename((source_path or "").strip())
    stem = Path(basename).stem if basename else doc_id

    if raw_title and not looks_like_packed_filename_label(raw_title):
        return raw_title

    derived = title_from_document_id(doc_id)
    if derived and not looks_like_packed_filename_label(derived):
        return derived

    packed = title_from_packed_filename(stem or raw_title)
    if packed:
        return packed

    return raw_title or stem or "Untitled"


def title_from_document_id(document_id: str) -> str:
    """
    Human-readable title from stable document_id when catalog title is missing.
    e.g. 2025_AACR_Genome-wide_cfDNA_... → Genome-wide cfDNA ...
    """
    s = (document_id or "").strip()
    if not s:
        return ""
    m = re.match(r"^\d{4}_([A-Za-z0-9-]+)_(.+)$", s)
    if m:
        s = m.group(2)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s[:240] if s else (document_id or "").strip()


def catalog_item_from_corpus_input(
    inp: CorpusInput,
    *,
    data_root: Optional[Path] = None,
    app_prefix: str = "/app",
) -> Dict[str, Any]:
    """
    One catalog.json row from layout paths and optional <stem>.meta.yaml only (no LLM).
    Title/authors are filled by corpus_catalog_scanner.py or manual sidecar edits.
    """
    dr = data_root
    if dr is None:
        rr = resolve_resources_root()
        dr = Path(rr).resolve().parent if rr else inp.abs_path.parent.parent
    md_path = inp.out_dir / "extracted_text.md"
    sidecar = inp.abs_path.with_name(inp.abs_path.stem + ".meta.yaml")
    sidecar_data = _load_sidecar_yaml(sidecar)

    title: Optional[str] = None
    authors: List[str] = []
    organizations: List[str] = []
    year: Optional[int] = inp.year
    source: Optional[str] = inp.conference
    venue_type: Optional[str] = venue_type_for(inp.resource_type)

    if sidecar_data:
        if sidecar_data.get("title") is not None:
            title = str(sidecar_data["title"]).strip() or None
        authors = _coerce_str_list(sidecar_data.get("authors"))
        if sidecar_data.get("organizations") is not None:
            organizations = _coerce_str_list(sidecar_data.get("organizations"))
        elif sidecar_data.get("organization") is not None:
            organizations = _coerce_str_list(sidecar_data.get("organization"))
        if sidecar_data.get("year") is not None:
            try:
                y = int(sidecar_data["year"])
                if 1990 <= y <= 2100:
                    year = y
            except (TypeError, ValueError):
                pass
        sc_src = sidecar_data.get("source") or sidecar_data.get("conference")
        if sc_src is not None:
            s = str(sc_src).strip()
            if s:
                source = s
        if sidecar_data.get("venue_type") is not None:
            venue_type = str(sidecar_data["venue_type"]).strip() or venue_type

    fn_hints = {
        "year": year,
        "source": source,
        "category": inp.category,
        "resource_type": inp.resource_type,
    }

    if not title and inp.document_id:
        title = title_from_document_id(inp.document_id) or None

    return {
        "document_id": inp.document_id,
        "source_path": inp.app_source_path,
        "content_type": inp.content_type,
        "year": year,
        "source": source,
        "title": title,
        "authors": authors,
        "organizations": organizations,
        "venue_type": venue_type,
        "sidecar_path": _to_app_path(sidecar, dr, app_prefix) if sidecar.is_file() else None,
        "extracted_text_path": _to_app_path(md_path, dr, app_prefix) if md_path.is_file() else None,
        "filename_hints": fn_hints,
        "resource_type": inp.resource_type,
        "category": inp.category,
        "conference": inp.conference,
    }


def load_classifier_catalog_item(out_dir: os.PathLike | str) -> Optional[Dict[str, Any]]:
    """Load ingest-written classifier.json if it matches catalog.json row shape."""
    path = Path(out_dir) / CLASSIFIER_JSON_NAME
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if not (data.get("document_id") and data.get("source_path") and data.get("content_type")):
        return None
    return data


def write_classifier_json(out_dir: os.PathLike | str, catalog_item: Dict[str, Any]) -> str:
    """Write one catalog.json-shaped record next to extracted_text.md."""
    path = Path(out_dir) / CLASSIFIER_JSON_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(catalog_item, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return str(path)


def validate_category_name(name: str) -> str:
    cat = (name or "").strip()
    if not cat:
        raise ValueError("category name is required")
    if cat.startswith(".") or cat in _RESERVED_RESOURCE_DIRS or cat in _CATEGORY_SKIP_DIRS:
        raise ValueError(f"invalid category name: {cat}")
    if not _is_valid_category_name(cat):
        raise ValueError(
            "category must start with a letter or digit and use only letters, digits, "
            "dots, underscores, or hyphens (e.g. AACR-2025, 학술대회-2025, 会议-2025)"
        )
    return cat


def category_path(resources_root: str, resource_type: str, category: str) -> Path:
    return Path(resources_root) / validate_resource_type_name(resource_type) / validate_category_name(category)


def media_path(resources_root: str, resource_type: str, category: str, bucket: str) -> Path:
    b = (bucket or "").strip().lower()
    if b not in ("pdf", "png", "doc"):
        raise ValueError("media bucket must be pdf, png, or doc")
    return category_path(resources_root, resource_type, category) / b


def corpus_input_for_media_file(
    resources_root: str,
    resource_type: str,
    category: str,
    bucket: str,
    filename: str,
    *,
    data_root: Optional[Path] = None,
    app_prefix: str = "/app",
) -> CorpusInput:
    """Build a CorpusInput for one uploaded file under resources/{type}/{category}/{bucket}/."""
    rt = validate_resource_type_name(resource_type)
    cat = validate_category_name(category)
    b = (bucket or "").strip().lower()
    if b not in ("pdf", "png", "doc"):
        raise ValueError("media bucket must be pdf, png, or doc")
    fname = os.path.basename((filename or "").strip())
    if not fname or fname.startswith("."):
        raise ValueError("invalid filename")

    root = Path(resources_root).expanduser().resolve()
    media_file = media_path(str(root), rt, cat, b) / fname
    if not media_file.is_file():
        raise ValueError(f"file not found: {fname}")

    category_dir = root / rt / cat
    category_label, conference, year = parse_category_folder(category_dir.name)
    if b == "pdf":
        mf = "pdf"
        out_sub = "pdf"
    elif b == "doc":
        mf = "docx"
        out_sub = "doc"
    else:
        mf = media_file.suffix.lower().lstrip(".") or "png"
        if mf == "jpeg":
            mf = "jpg"
        out_sub = "png"

    doc_id = _stem_document_id(media_file)
    out_dir = category_dir / "out" / out_sub / doc_id
    dr = data_root or root.parent
    app_path = _to_app_path(media_file, dr, app_prefix)
    return CorpusInput(
        abs_path=media_file.resolve(),
        resource_type=rt,
        category=category_label,
        conference=conference,
        year=year,
        media_format=mf,
        content_type=content_type_for(rt, mf),
        document_id=doc_id,
        out_dir=out_dir.resolve(),
        app_source_path=app_path,
    )


def create_resource_type_dir(resources_root: str, resource_type: str) -> Path:
    rt = validate_resource_type_name(resource_type, for_create=True)
    path = Path(resources_root) / rt
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_category_dirs(resources_root: str, resource_type: str, category: str) -> Path:
    validate_resource_type_name(resource_type)
    cat = validate_category_name(category)
    base = Path(resources_root) / resource_type.strip() / cat
    (base / "pdf").mkdir(parents=True, exist_ok=True)
    (base / "png").mkdir(parents=True, exist_ok=True)
    (base / "doc").mkdir(parents=True, exist_ok=True)
    return base


def list_category_dirs(resources_root: str, resource_type: str) -> List[str]:
    rt_dir = Path(resources_root) / validate_resource_type_name(resource_type)
    if not rt_dir.is_dir():
        return []
    out: List[str] = []
    for entry in sorted(rt_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if entry.name in _CATEGORY_SKIP_DIRS:
            continue
        try:
            validate_category_name(entry.name)
        except ValueError:
            continue
        out.append(entry.name)
    return out


def _tracker_key_prefix(resource_type: str, category: str) -> str:
    return f"{resource_type.strip()}|{validate_category_name(category)}|"


def resource_type_admin_lock_path(resources_root: str, resource_type: str) -> Path:
    rt = validate_resource_type_name(resource_type)
    return Path(resources_root) / rt / ADMIN_LOCK_FILENAME


def category_admin_lock_path(resources_root: str, resource_type: str, category: str) -> Path:
    rt = validate_resource_type_name(resource_type)
    cat = validate_category_name(category)
    return Path(resources_root) / rt / cat / ADMIN_LOCK_FILENAME


def is_resource_type_admin_locked(resources_root: str, resource_type: str) -> bool:
    return resource_type_admin_lock_path(resources_root, resource_type).is_file()


def is_category_admin_locked(resources_root: str, resource_type: str, category: str) -> bool:
    if is_resource_type_admin_locked(resources_root, resource_type):
        return True
    return is_category_directly_locked(resources_root, resource_type, category)


def is_category_directly_locked(resources_root: str, resource_type: str, category: str) -> bool:
    return category_admin_lock_path(resources_root, resource_type, category).is_file()


def set_resource_type_admin_locked(
    resources_root: str,
    resource_type: str,
    *,
    locked: bool,
) -> bool:
    path = resource_type_admin_lock_path(resources_root, resource_type)
    path.parent.mkdir(parents=True, exist_ok=True)
    if locked:
        path.write_text("locked\n", encoding="utf-8")
        return True
    if path.is_file():
        path.unlink()
    return False


def set_category_admin_locked(
    resources_root: str,
    resource_type: str,
    category: str,
    *,
    locked: bool,
) -> bool:
    cat_dir = Path(resources_root) / validate_resource_type_name(resource_type) / validate_category_name(category)
    if not cat_dir.is_dir():
        raise ValueError(f"category not found: {category}")
    path = category_admin_lock_path(resources_root, resource_type, category)
    if locked:
        path.write_text("locked\n", encoding="utf-8")
        return True
    if path.is_file():
        path.unlink()
    return False


def category_has_ingested_files(resources_root: str, resource_type: str, category: str) -> bool:
    """True when tracker entries or classifier.json indicate prior ingest for this category."""
    rt = validate_resource_type_name(resource_type)
    cat = validate_category_name(category)
    cat_dir = Path(resources_root) / rt / cat
    if not cat_dir.is_dir():
        return False
    out_root = cat_dir / "out"
    if out_root.is_dir():
        for _ in out_root.rglob(CLASSIFIER_JSON_NAME):
            return True
    prefix = _tracker_key_prefix(rt, cat)
    root = Path(resources_root)
    for bucket in ("pdf", "png", "doc"):
        for tp in iter_tracker_paths_for_bucket(str(root), rt, bucket):
            if not tp.is_file():
                continue
            try:
                data = json.loads(tp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for key in (data.get("files") or {}):
                if str(key).startswith(prefix):
                    return True
    return False


def resource_type_has_ingested_files(resources_root: str, resource_type: str) -> bool:
    for cat in list_category_dirs(resources_root, resource_type):
        if category_has_ingested_files(resources_root, resource_type, cat):
            return True
    return False


def pending_ingest_file_count(resources_root: Optional[str] = None) -> int:
    """Corpus files that still need extract/embed/catalog metadata."""
    return len(list_pending_ingest_files(resources_root))


def corpus_input_needs_ingest(inp: CorpusInput) -> bool:
    """True when extract/embed should run for this file (new upload or replaced source)."""
    clf = inp.out_dir / CLASSIFIER_JSON_NAME
    if not clf.is_file():
        return True
    text_md = inp.out_dir / "extracted_text.md"
    if not text_md.is_file():
        return True
    try:
        if inp.abs_path.stat().st_mtime > clf.stat().st_mtime:
            return True
    except OSError:
        return True
    return False


def _pending_ingest_record(inp: CorpusInput) -> Dict[str, Any]:
    parts = inp.abs_path.parts
    cat_folder = parts[-3] if len(parts) >= 3 else inp.category
    return {
        "resource_type": inp.resource_type,
        "category": cat_folder,
        "filename": inp.abs_path.name,
        "media_format": inp.media_format,
        "document_id": inp.document_id,
    }


def _corpus_input_has_tracker_entry(inp: CorpusInput, tracker_keys: Set[str]) -> bool:
    key = corpus_tracker_key(inp.resource_type, inp.category, str(inp.abs_path.resolve()))
    return key in tracker_keys


def _pending_file_still_on_disk(
    resources_root: str,
    resource_type: str,
    category: str,
    filename: str,
) -> bool:
    root = Path(resources_root)
    for bucket in ("pdf", "png", "doc"):
        if (root / resource_type / category / bucket / filename).is_file():
            return True
    return False


def _active_job_pending_freeze(resources_root: str) -> List[Dict[str, Any]]:
    """Files frozen on the current ingest job so they stay pending until it finishes."""
    try:
        from ingest_jobs.ingest_job_store import find_active_job
    except Exception:
        return []
    try:
        job = find_active_job()
    except Exception:
        return []
    if not job:
        return []
    frozen = job.get("pending_files") or []
    out: List[Dict[str, Any]] = []
    for item in frozen:
        if not isinstance(item, dict):
            continue
        rt = str(item.get("resource_type") or "").strip()
        cat = str(item.get("category") or "").strip()
        name = str(item.get("filename") or "").strip()
        if not rt or not cat or not name:
            continue
        if not _pending_file_still_on_disk(resources_root, rt, cat, name):
            continue
        out.append(item)
    return out


def list_pending_ingest_files(resources_root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Active corpus files that are not fully ingested yet.

    A file stays pending until extract is current *and* an embedding tracker
    records it. While a global ingest job is queued/running, files frozen on
    that job stay pending even after extract artifacts appear mid-job.
    """
    root_s = resources_root or resolve_resources_root()
    if not root_s:
        return []
    tracker_keys = load_all_corpus_tracker_keys(root_s)
    pending: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, str]] = set()
    for inp in discover_resources(root_s, active_only=True):
        if not corpus_input_needs_ingest(inp) and _corpus_input_has_tracker_entry(
            inp, tracker_keys
        ):
            continue
        rec = _pending_ingest_record(inp)
        key = (str(rec["resource_type"]), str(rec["category"]), str(rec["filename"]))
        seen.add(key)
        pending.append(rec)
    for item in _active_job_pending_freeze(root_s):
        key = (
            str(item.get("resource_type") or ""),
            str(item.get("category") or ""),
            str(item.get("filename") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        pending.append(
            {
                "resource_type": key[0],
                "category": key[1],
                "filename": key[2],
                "media_format": item.get("media_format") or "",
                "document_id": item.get("document_id") or "",
            }
        )
    return pending


def list_superseded_on_disk_files(
    resources_root: Optional[str] = None,
) -> Set[Tuple[str, str, str, str]]:
    """
    Files still on disk but superseded by a newer version in the same series.

    Returns (resource_type, category_folder, media_bucket, filename) tuples.
    """
    root_s = resources_root or resolve_resources_root()
    if not root_s or not ingest_keep_latest_version_enabled():
        return set()
    all_inputs = discover_all_resources(root_s)
    if not all_inputs:
        return set()
    _active, older = partition_corpus_inputs_by_latest(all_inputs)
    out: Set[Tuple[str, str, str, str]] = set()
    for inp in older:
        path = inp.abs_path
        if not path.is_file():
            continue
        parts = path.parts
        if len(parts) < 3:
            continue
        bucket = parts[-2]
        if bucket not in ("pdf", "png", "doc"):
            bucket = media_tracker_bucket(inp.media_format)
        cat_folder = parts[-3]
        out.add((inp.resource_type, cat_folder, bucket, path.name))
    return out


def _corpus_input_layout_key(inp: CorpusInput) -> Tuple[str, str, str, str]:
    """(resource_type, category_folder, media_bucket, filename) for admin layout rows."""
    path = inp.abs_path
    parts = path.parts
    bucket = parts[-2] if len(parts) >= 2 else media_tracker_bucket(inp.media_format)
    if bucket not in ("pdf", "png", "doc"):
        bucket = media_tracker_bucket(inp.media_format)
    cat_folder = parts[-3] if len(parts) >= 3 else inp.category
    return (inp.resource_type, cat_folder, bucket, path.name)


def load_all_corpus_tracker_keys(resources_root: str) -> Set[str]:
    """All tracker keys currently recorded under resources/."""
    keys: Set[str] = set()
    for rt in list_all_resource_types(resources_root):
        for bucket in ("pdf", "png", "doc"):
            for tp in iter_tracker_paths_for_bucket(resources_root, rt, bucket):
                if not tp.is_file():
                    continue
                try:
                    data = json.loads(tp.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                for key in (data.get("files") or {}):
                    keys.add(str(key))
    return keys


def corpus_input_still_indexed(
    resources_root: str,
    inp: CorpusInput,
    *,
    tracker_keys: Optional[Set[str]] = None,
) -> bool:
    """True when extract/embed artifacts or tracker rows still reference this file."""
    key = corpus_tracker_key(inp.resource_type, inp.category, str(inp.abs_path.resolve()))
    keys = tracker_keys if tracker_keys is not None else load_all_corpus_tracker_keys(resources_root)
    if key in keys:
        return True
    return (inp.out_dir / CLASSIFIER_JSON_NAME).is_file()


def list_purged_on_disk_files(
    resources_root: Optional[str] = None,
) -> Set[Tuple[str, str, str, str]]:
    """
    Superseded files still on disk that were removed from the ingest index.

    A file is marked purged only after the newer version in its series has been
    ingested successfully and this file no longer has tracker/out artifacts.
    """
    root_s = resources_root or resolve_resources_root()
    if not root_s or not ingest_keep_latest_version_enabled():
        return set()
    all_inputs = discover_all_resources(root_s)
    if not all_inputs:
        return set()
    active, older = partition_corpus_inputs_by_latest(all_inputs)
    winners: Dict[Tuple[str, str, str], CorpusInput] = {}
    for inp in active:
        series_key = (inp.resource_type, inp.category, logical_document_series(inp.document_id))
        winners[series_key] = inp

    tracker_keys = load_all_corpus_tracker_keys(root_s)
    out: Set[Tuple[str, str, str, str]] = set()
    for inp in older:
        if not inp.abs_path.is_file():
            continue
        series_key = (inp.resource_type, inp.category, logical_document_series(inp.document_id))
        winner = winners.get(series_key)
        if winner is None or corpus_input_needs_ingest(winner):
            continue
        if corpus_input_still_indexed(root_s, inp, tracker_keys=tracker_keys):
            continue
        out.add(_corpus_input_layout_key(inp))
    return out


def _iter_media_in_category(
    category_dir: Path,
    media_subdir: str,
    exts: Tuple[str, ...],
) -> Iterator[Path]:
    """Files under {category}/pdf/, {category}/png/, or {category}/doc/."""
    media_dir = category_dir / media_subdir
    if not media_dir.is_dir():
        return
    for p in sorted(media_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def discover_resources(
    resources_root: Optional[str] = None,
    *,
    data_root: Optional[Path] = None,
    app_prefix: str = "/app",
    active_only: bool = True,
) -> List[CorpusInput]:
    root_s = resources_root or resolve_resources_root()
    if not root_s:
        return []
    root = Path(root_s).expanduser().resolve()
    dr = data_root or root.parent
    out: List[CorpusInput] = []

    for resource_type in list_all_resource_types(str(root)):
        type_dir = root / resource_type
        if not type_dir.is_dir():
            continue
        for category_dir in sorted(type_dir.iterdir()):
            if not category_dir.is_dir() or category_dir.name.startswith("."):
                continue
            if category_dir.name in _CATEGORY_SKIP_DIRS:
                continue
            category_label, conference, year = parse_category_folder(category_dir.name)
            for pdf_path in _iter_media_in_category(category_dir, "pdf", _MEDIA_EXTS_PDF):
                doc_id = _stem_document_id(pdf_path)
                out_dir = category_dir / "out" / "pdf" / doc_id
                mf = "pdf"
                ctype = content_type_for(resource_type, mf)
                app_path = _to_app_path(pdf_path, dr, app_prefix)
                out.append(
                    CorpusInput(
                        abs_path=pdf_path.resolve(),
                        resource_type=resource_type,
                        category=category_label,
                        conference=conference,
                        year=year,
                        media_format=mf,
                        content_type=ctype,
                        document_id=doc_id,
                        out_dir=out_dir.resolve(),
                        app_source_path=app_path,
                    )
                )
            for img_path in _iter_media_in_category(category_dir, "png", _MEDIA_EXTS_IMAGE):
                doc_id = _stem_document_id(img_path)
                mf = img_path.suffix.lower().lstrip(".") or "png"
                if mf == "jpeg":
                    mf = "jpg"
                out_dir = category_dir / "out" / "png" / doc_id
                ctype = content_type_for(resource_type, "png" if mf in ("png", "jpg", "webp") else mf)
                app_path = _to_app_path(img_path, dr, app_prefix)
                out.append(
                    CorpusInput(
                        abs_path=img_path.resolve(),
                        resource_type=resource_type,
                        category=category_label,
                        conference=conference,
                        year=year,
                        media_format=mf,
                        content_type=ctype,
                        document_id=doc_id,
                        out_dir=out_dir.resolve(),
                        app_source_path=app_path,
                    )
                )
            for doc_path in _iter_media_in_category(category_dir, "doc", _MEDIA_EXTS_DOC):
                doc_id = _stem_document_id(doc_path)
                mf = "docx"
                out_dir = category_dir / "out" / "doc" / doc_id
                ctype = content_type_for(resource_type, mf)
                app_path = _to_app_path(doc_path, dr, app_prefix)
                out.append(
                    CorpusInput(
                        abs_path=doc_path.resolve(),
                        resource_type=resource_type,
                        category=category_label,
                        conference=conference,
                        year=year,
                        media_format=mf,
                        content_type=ctype,
                        document_id=doc_id,
                        out_dir=out_dir.resolve(),
                        app_source_path=app_path,
                    )
                )
    if active_only and ingest_keep_latest_version_enabled() and out:
        active, _older = partition_corpus_inputs_by_latest(out)
        return active
    return out


def discover_all_resources(
    resources_root: Optional[str] = None,
    *,
    data_root: Optional[Path] = None,
    app_prefix: str = "/app",
) -> List[CorpusInput]:
    """Every corpus file on disk (all versions of a series)."""
    return discover_resources(
        resources_root,
        data_root=data_root,
        app_prefix=app_prefix,
        active_only=False,
    )


def ingest_classifier_use_llm() -> bool:
    """
    Fill classifier.json via Claude during ingest (default on when ANTHROPIC_API_KEY is set).

    Set INGEST_CLASSIFIER_USE_LLM=false to use path/filename/sidecar metadata only.
    """
    if not (os.getenv("ANTHROPIC_API_KEY") or "").strip():
        return False
    raw = os.getenv("INGEST_CLASSIFIER_USE_LLM", "true").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def build_classifier_catalog_item(
    inp: CorpusInput,
    *,
    use_llm: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    One catalog.json row for classifier.json.
    With use_llm (default on when ANTHROPIC_API_KEY is set), uses the same
    _enrich_catalog_fields path as corpus_catalog_scanner.py to fill nulls.
    """
    if use_llm is None:
        use_llm = ingest_classifier_use_llm()
    if use_llm:
        from catalog.corpus_catalog_scanner import build_catalog_record_for_corpus_input

        return build_catalog_record_for_corpus_input(inp, use_llm=True).to_json_dict()
    return catalog_item_from_corpus_input(inp)


def classifier_for_catalog(inp: CorpusInput) -> Dict[str, Any]:
    return build_classifier_catalog_item(inp)
