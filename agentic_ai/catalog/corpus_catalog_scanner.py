"""Build a corpus catalog (JSON) for Publications and Flyers PDFs/PNGs.

Deterministic fields (paths, document_id, content_type) come from the filesystem.
Per-document **classifier.json** (written by ingest next to extracted_text.md) is collected into
catalog.json when that file already exists; if catalog.json is missing, Claude fills metadata from
extracted_text.md (classifier used as prefill when present). Same policy in ingest.py.

Title, source, authors, year, organizations, and venue_type are filled from classifier.json, sidecar YAML,
and/or Claude on extracted_text.md when LLM mode is enabled (default).

Requires ANTHROPIC_API_KEY when LLM enrichment is on (set in the environment or in a .env file at
the repo root or in agentic_ai/.env, same as server.py). Model defaults to claude-sonnet-4-20250514;
override with CORPUS_CATALOG_ANTHROPIC_MODEL or --anthropic-model.

Sidecar <stem>.meta.yaml overrides LLM fields for any keys you set (title, source or conference,
authors, organizations, year, venue_type). Use organizations (list) or legacy organization (string) in YAML.

If anything is still null or wrong after a run, fix it manually: edit the exported JSON, or add or
change the sidecar next to the PDF and re-run this script so your edits take precedence over the LLM.

Command line (from agentic_ai/):

    python -m catalog.corpus_catalog_scanner -o catalog.json

From repo root:

    PYTHONPATH=agentic_ai python -m catalog.corpus_catalog_scanner --publications-root /path/to/Publications -o catalog.json

Use --no-llm to skip API calls (metadata fields stay null except sidecar / filename year).

While scanning, each input file prints a line like Processing: <path>. That goes to stdout when
-o points to a file; when JSON is written to stdout (-o -), progress goes to stderr instead so the
JSON stays parseable. Use --quiet to disable.

Paths in the JSON (source_path, sidecar_path, extracted_text_path) use the container prefix /app/...
when the file lies under the data root (sibling of Publications and Flyers). Set CORPUS_CATALOG_DATA_ROOT
or PREDSCIQUERY_DATA_ROOT to that directory, or rely on auto-detection from --publications-root /
--flyers-root. Override the prefix with CORPUS_CATALOG_APP_PREFIX (default /app).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, TextIO, Tuple

_AGENTIC_AI_DIR = Path(__file__).resolve().parent.parent

_MEETING_SOURCE_TOKENS = (
    "ASCO",
    "AACR",
    "ESMO",
    "SITC",
    "ASH",
    "AUA",
    "ESMO",
    "SGO",
    "SUO",
    "ASTRO",
    "ASCO-GU",
    "ASCO-GI",
    "ASCO-SITC",
    "WCLC",
    "SABCS",
)

_COMPANY_AND_JOURNAL_SOURCE_TOKENS = (
    "Natera",
    "Guardant",
    "Illumina",
    "Foundation",
    "GRAIL",
    "Tempus",
    "NeoGenomics",
    "Exact",
    "FMI",
    "EBioMedicine",
    "Invitae",
    "Caris",
)

_SOURCE_LABEL_ALT = {
    "ASCO-GU": "ASCO-GU",
    "ASCO_GU": "ASCO-GU",
    "ASCOGU": "ASCO-GU",
    "ASCO-GI": "ASCO-GI",
    "ASCO_GI": "ASCO-GI",
}

_YEAR_RE = re.compile(r"(20[0-2]\d)")


def _builtin_source_tokens() -> Tuple[str, ...]:
    return _MEETING_SOURCE_TOKENS + _COMPANY_AND_JOURNAL_SOURCE_TOKENS


def _source_tokens_for_parse() -> List[str]:
    raw: List[str] = list(_builtin_source_tokens())
    for env_name in ("CORPUS_EXTRA_SOURCE_TOKENS", "CORPUS_EXTRA_CONFERENCE_TOKENS"):
        extra = (os.getenv(env_name) or "").strip()
        for part in extra.split(","):
            p = part.strip()
            if not p:
                continue
            if any(p.upper() == x.upper() for x in raw):
                continue
            raw.append(p)
    return sorted(raw, key=len, reverse=True)


def _stem_document_id(path: str) -> str:
    from corpus.resources_layout import safe_document_id_from_name

    return safe_document_id_from_name(path)


def _norm_source_label(raw: str) -> str:
    u = raw.strip().upper().replace(" ", "")
    return _SOURCE_LABEL_ALT.get(u, raw.strip())


_MEETING_SOURCE_UPPER = {t.upper() for t in _MEETING_SOURCE_TOKENS}


def _normalize_competitor_flyer_source(
    *,
    source: Optional[str],
    category: Optional[str],
    resource_type: Optional[str],
    venue_type: Optional[str],
    organizations: List[str],
    title: Optional[str],
) -> Optional[str]:
    """
    Competitor flyers often cite ASCO/AACR in abstract text; keep company/journal as source.
    """
    if (category or "").strip().lower() != "competitor":
        return source
    if (resource_type or "").strip() != "Flyer" and (venue_type or "").strip().lower() != "flyer":
        return source
    if not source or source.strip().upper() not in _MEETING_SOURCE_UPPER:
        return source
    title_l = (title or "").lower()
    if "foundation medicine" in title_l:
        return "Foundation Medicine"
    for org in organizations:
        o = (org or "").strip()
        if not o:
            continue
        if "foundation medicine" in o.lower():
            return "Foundation Medicine"
        if "guardant" in o.lower():
            return "Guardant Health"
        if "natera" in o.lower():
            return "Natera"
    return source


def parse_filename_hints(filename: str) -> Dict[str, Any]:
    """Year and rough source token from the PDF basename (diagnostic only; LLM fills real metadata)."""
    base = Path(filename).stem
    out: Dict[str, Any] = {"year": None, "source": None}

    tokens = _source_tokens_for_parse()
    tok_pat = "|".join(re.escape(t).replace(r"\-", r"[-_]") for t in tokens)

    m = re.match(
        rf"^(?P<year>20[0-2]\d)[_\-\s]+(?P<src>{tok_pat})\b",
        base,
        flags=re.IGNORECASE,
    )
    if m:
        out["year"] = int(m.group("year"))
        out["source"] = _norm_source_label(m.group("src"))
        return out

    m = re.match(
        rf"^(?P<src>{tok_pat})[_\-\s]+(?P<year>20[0-2]\d)\b",
        base,
        flags=re.IGNORECASE,
    )
    if m:
        out["year"] = int(m.group("year"))
        out["source"] = _norm_source_label(m.group("src"))
        return out

    ym = _YEAR_RE.search(base)
    if ym:
        out["year"] = int(ym.group(1))
    for t in tokens:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", base, re.IGNORECASE):
            out["source"] = _norm_source_label(t)
            break

    return out


def _load_yaml(path: Path) -> Optional[Dict[str, Any]]:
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


def _coerce_authors(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [str(val).strip()] if str(val).strip() else []


def _strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1]
        t = t.rsplit("```", 1)[0].strip()
    return t


def _parse_llm_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = _strip_code_fences(text)
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                obj = json.loads(m.group())
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def _coerce_organizations(val: Any) -> List[str]:
    """Normalize sidecar/LLM values to a list of non-empty institution names."""
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _coerce_year(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        y = int(val)
        if 1990 <= y <= 2100:
            return y
    except (TypeError, ValueError):
        pass
    return None


def extract_metadata_via_anthropic(
    *,
    document_id: str,
    pdf_basename: str,
    content_type: str,
    filename_hints: Dict[str, Any],
    extracted_markdown: str,
    api_key: str,
    model: str,
) -> Dict[str, Any]:
    """
    Call Anthropic Messages API; return a dict with optional keys:
    source, title, authors, organizations, year, venue_type.
    """
    from anthropic import Anthropic

    from model_registry import resolve_anthropic_chat_model

    client = Anthropic(api_key=api_key)
    api_model = resolve_anthropic_chat_model(model)
    hints_json = json.dumps(filename_hints, ensure_ascii=False)
    system = (
        "You extract bibliographic metadata from noisy PDF-to-markdown text (OCR or text extraction). "
        "Return ONLY a single JSON object, no markdown fences, no commentary.\n\n"
        "Rules:\n"
        "- title: The real article title, poster title, or flyer headline. Never use publisher "
        "boilerplate (e.g. 'Contents lists available at ScienceDirect', 'Journal home page', "
        "copyright lines, or running headers alone).\n"
        "- source: For a peer-reviewed article, the journal name (e.g. Breast Cancer Research). "
        "For a meeting poster, the conference name or acronym (e.g. ASCO). For comparisons or "
        "vendor materials, a short label (e.g. competitor company or report series). Null if unknown.\n"
        "- authors: JSON array of author names as strings; use [] if not identifiable in the excerpt.\n"
        "- organizations: JSON array of distinct affiliations (universities, hospitals, companies) "
        "mentioned for the work; include all that apply when multiple institutions collaborated. "
        "Use [] if unknown. Do not duplicate the journal name here.\n"
        "- year: Integer publication or poster year if stated in the text; else null.\n"
        "- venue_type: One of poster, journal_article, flyer, preprint, other, or null.\n\n"
        "Schema exactly:\n"
        '{"source": string|null, "title": string|null, "authors": string[], '
        '"organizations": string[], "year": number|null, "venue_type": string|null}'
    )
    user = (
        f"document_id: {document_id}\n"
        f"pdf_filename: {pdf_basename}\n"
        f"content_type: {content_type}\n"
        f"filename_hints: {hints_json}\n\n"
        "--- extracted_text.md (excerpt) ---\n"
        f"{extracted_markdown}"
    )
    resp = client.messages.create(
        model=api_model,
        max_tokens=2048,
        temperature=0.0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    block = resp.content[0] if resp.content else None
    raw_text = getattr(block, "text", None) if block is not None else None
    if not raw_text:
        return {}
    parsed = _parse_llm_json_object(raw_text)
    if not parsed:
        print(f"Warning: could not parse LLM JSON for {document_id}", file=sys.stderr)
        return {}
    out: Dict[str, Any] = {}
    for k in ("source", "title", "venue_type"):
        v = parsed.get(k)
        if v is not None and str(v).strip():
            out[k] = str(v).strip()
    if parsed.get("title") is not None and not str(parsed.get("title")).strip():
        out.pop("title", None)
    y = _coerce_year(parsed.get("year"))
    if y is not None:
        out["year"] = y
    out["authors"] = _coerce_authors(parsed.get("authors"))
    orgs = _coerce_organizations(parsed.get("organizations"))
    if not orgs and parsed.get("organization") is not None:
        orgs = _coerce_organizations(parsed.get("organization"))
    out["organizations"] = orgs
    return out


def _read_extracted_excerpt(md_path: Path, max_chars: int) -> str:
    if not md_path.is_file():
        return ""
    try:
        text = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[... excerpt truncated ...]"


@dataclass
class _EnrichedCatalogFields:
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    organizations: List[str] = field(default_factory=list)
    year: Optional[int] = None
    source: Optional[str] = None
    venue_type: Optional[str] = None
    sidecar_path: Optional[str] = None
    extracted_text_path: Optional[str] = None


def _enrich_catalog_fields(
    *,
    path: Path,
    content_type: str,
    doc_id: str,
    md_path: Path,
    fn_hints: Dict[str, Any],
    dr: Optional[Path],
    app_prefix: str,
    org_default: Optional[str],
    use_llm: bool,
    api_key: str,
    model: str,
    llm_max_chars: int,
    year: Optional[int] = None,
    source: Optional[str] = None,
    venue_type: Optional[str] = None,
    classifier_data: Optional[Dict[str, Any]] = None,
) -> _EnrichedCatalogFields:
    """Fill metadata from sidecar YAML, classifier.json, filename hints, then Claude + extracted_text.md."""
    if year is None and isinstance(fn_hints.get("year"), int):
        year = fn_hints.get("year")
    if source is None and fn_hints.get("source"):
        source = fn_hints.get("source")
    title: Optional[str] = None
    authors: List[str] = []
    organizations: List[str] = [org_default] if org_default else []

    sidecar = path.with_name(path.stem + ".meta.yaml")
    sidecar_data = _load_yaml(sidecar)
    sidecar_str = (
        _to_app_style_path(sidecar.resolve(), dr, app_prefix) if sidecar.is_file() else None
    )

    if sidecar_data:
        if sidecar_data.get("title") is not None:
            title = str(sidecar_data["title"]).strip() or None
        authors = _coerce_authors(sidecar_data.get("authors"))
        if sidecar_data.get("organizations") is not None:
            organizations = _coerce_organizations(sidecar_data.get("organizations"))
        elif sidecar_data.get("organization") is not None:
            organizations = _coerce_organizations(sidecar_data.get("organization"))
        if sidecar_data.get("year") is not None:
            y = _coerce_year(sidecar_data["year"])
            if y is not None:
                year = y
        sc_src = sidecar_data.get("source")
        if sc_src is None and sidecar_data.get("conference") is not None:
            sc_src = sidecar_data.get("conference")
        if sc_src is not None:
            c = str(sc_src).strip()
            if c:
                source = _norm_source_label(c)
        if sidecar_data.get("venue_type") is not None:
            venue_type = str(sidecar_data["venue_type"]).strip() or None

    has_classifier_title = False
    has_classifier_authors = False
    has_classifier_source = False
    has_classifier_year = False
    has_classifier_org = False
    has_classifier_venue = False

    if classifier_data:
        if not (sidecar_data and sidecar_data.get("title") is not None) and classifier_data.get("title"):
            title = str(classifier_data["title"]).strip() or None
            has_classifier_title = bool(title)
        if not (sidecar_data and sidecar_data.get("authors") is not None) and classifier_data.get("authors") is not None:
            authors = _coerce_authors(classifier_data.get("authors"))
            has_classifier_authors = bool(authors)
        if not (
            sidecar_data
            and (
                sidecar_data.get("organizations") is not None
                or sidecar_data.get("organization") is not None
            )
        ):
            if classifier_data.get("organizations") is not None:
                organizations = _coerce_organizations(classifier_data.get("organizations"))
                has_classifier_org = bool(organizations)
        if not (sidecar_data and sidecar_data.get("year") is not None) and classifier_data.get("year") is not None:
            y = _coerce_year(classifier_data.get("year"))
            if y is not None:
                year = y
                has_classifier_year = True
        if not (
            sidecar_data
            and (sidecar_data.get("source") is not None or sidecar_data.get("conference") is not None)
        ):
            cls_src = classifier_data.get("source") or classifier_data.get("conference")
            if cls_src is not None:
                c = str(cls_src).strip()
                if c:
                    source = _norm_source_label(c)
                    has_classifier_source = True
        if not (sidecar_data and sidecar_data.get("venue_type") is not None) and classifier_data.get("venue_type"):
            venue_type = str(classifier_data["venue_type"]).strip() or venue_type
            has_classifier_venue = bool(venue_type)

    md_str = (
        _to_app_style_path(md_path.resolve(), dr, app_prefix) if md_path.is_file() else None
    )

    has_sidecar_title = bool(sidecar_data and sidecar_data.get("title") is not None)
    has_sidecar_authors = bool(sidecar_data and sidecar_data.get("authors") is not None)
    has_sidecar_source = bool(
        sidecar_data
        and (sidecar_data.get("source") is not None or sidecar_data.get("conference") is not None)
    )
    has_sidecar_year = bool(sidecar_data and sidecar_data.get("year") is not None)
    has_sidecar_org = bool(
        sidecar_data
        and (
            sidecar_data.get("organizations") is not None
            or sidecar_data.get("organization") is not None
        )
    )
    has_sidecar_venue = bool(sidecar_data and sidecar_data.get("venue_type") is not None)

    has_title = has_sidecar_title or has_classifier_title
    has_authors = has_sidecar_authors or has_classifier_authors
    has_source = has_sidecar_source or has_classifier_source
    has_year = has_sidecar_year or has_classifier_year
    has_org = has_sidecar_org or has_classifier_org
    has_venue = has_sidecar_venue or has_classifier_venue

    run_llm = (
        use_llm
        and bool(api_key)
        and md_path.is_file()
        and (
            not has_title
            or not has_authors
            or not has_source
            or not has_year
            or not has_org
            or not has_venue
        )
    )

    if run_llm:
        excerpt = _read_extracted_excerpt(md_path, llm_max_chars)
        if excerpt.strip():
            try:
                llm_meta = extract_metadata_via_anthropic(
                    document_id=doc_id,
                    pdf_basename=path.name,
                    content_type=content_type,
                    filename_hints=dict(fn_hints),
                    extracted_markdown=excerpt,
                    api_key=api_key,
                    model=model,
                )
            except Exception as e:
                print(f"Warning: LLM failed for {doc_id}: {e}", file=sys.stderr)
                llm_meta = {}
            else:
                if not has_title and llm_meta.get("title"):
                    title = str(llm_meta["title"]).strip() or None
                if not has_authors and llm_meta.get("authors") is not None:
                    authors = _coerce_authors(llm_meta.get("authors"))
                if not has_source and llm_meta.get("source"):
                    source = str(llm_meta["source"]).strip() or source
                if not has_year and llm_meta.get("year") is not None:
                    y = _coerce_year(llm_meta.get("year"))
                    if y is not None:
                        year = y
                if not has_org and (
                    llm_meta.get("organizations") is not None
                    or llm_meta.get("organization") is not None
                ):
                    orgs = _coerce_organizations(llm_meta.get("organizations"))
                    if not orgs:
                        orgs = _coerce_organizations(llm_meta.get("organization"))
                    organizations = orgs
                if not has_venue and llm_meta.get("venue_type"):
                    venue_type = str(llm_meta["venue_type"]).strip() or None

    return _EnrichedCatalogFields(
        title=title,
        authors=authors,
        organizations=organizations,
        year=year,
        source=source,
        venue_type=venue_type,
        sidecar_path=sidecar_str,
        extracted_text_path=md_str,
    )


@dataclass
class CatalogRecord:
    document_id: str
    source_path: str
    content_type: str
    year: Optional[int] = None
    source: Optional[str] = None
    title: Optional[str] = None
    authors: List[str] = field(default_factory=list)
    organizations: List[str] = field(default_factory=list)
    venue_type: Optional[str] = None
    sidecar_path: Optional[str] = None
    extracted_text_path: Optional[str] = None
    filename_hints: Dict[str, Any] = field(default_factory=dict)
    resource_type: Optional[str] = None
    category: Optional[str] = None
    conference: Optional[str] = None

    def to_json_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_catalog_record_for_corpus_input(
    inp: Any,
    *,
    data_root: Optional[Path] = None,
    app_path_prefix: Optional[str] = None,
    use_llm: bool = True,
    from_classifier_only: bool = False,
    anthropic_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_max_chars: int = 120_000,
    org_default: Optional[str] = None,
) -> CatalogRecord:
    """
    Build one catalog.json row for a resources-layout CorpusInput.
    Uses classifier.json when present; LLM fills remaining nulls unless from_classifier_only.
    """
    from corpus.resources_layout import (
        catalog_item_from_corpus_input,
        load_classifier_catalog_item,
        venue_type_for,
    )

    path = Path(inp.abs_path).resolve()
    out_dir = Path(inp.out_dir)
    md_path = out_dir / "extracted_text.md"
    app_prefix = (app_path_prefix or os.getenv("CORPUS_CATALOG_APP_PREFIX") or "/app").strip() or "/app"
    dr = data_root
    if dr is None:
        dr = _infer_data_root(None, None)
    classifier_data = load_classifier_catalog_item(out_dir)

    if from_classifier_only:
        if classifier_data:
            return _record_from_json_dict(classifier_data)
        print(
            f"Warning: no classifier.json for {inp.document_id} — using layout/sidecar only",
            file=sys.stderr,
        )
        return _record_from_json_dict(
            catalog_item_from_corpus_input(inp, data_root=dr, app_prefix=app_prefix)
        )

    org = (org_default or os.getenv("CORPUS_DEFAULT_ORGANIZATION") or "").strip() or None
    fn_hints = parse_filename_hints(path.name)
    fn_hints.update(
        {
            "year": getattr(inp, "year", None),
            "source": getattr(inp, "conference", None),
            "category": getattr(inp, "category", None),
            "resource_type": getattr(inp, "resource_type", None),
        }
    )
    venue_type = venue_type_for(inp.resource_type)
    enriched = _enrich_catalog_fields(
        path=path,
        content_type=inp.content_type,
        doc_id=inp.document_id,
        md_path=md_path,
        fn_hints=fn_hints,
        dr=dr,
        app_prefix=app_prefix,
        org_default=org,
        use_llm=use_llm,
        api_key=(anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or "").strip(),
        model=(llm_model or os.getenv("CORPUS_CATALOG_ANTHROPIC_MODEL") or "claude-haiku-4-5-20251001").strip(),
        llm_max_chars=llm_max_chars,
        year=getattr(inp, "year", None),
        source=getattr(inp, "conference", None),
        venue_type=venue_type,
        classifier_data=classifier_data,
    )
    source = _normalize_competitor_flyer_source(
        source=enriched.source,
        category=inp.category,
        resource_type=inp.resource_type,
        venue_type=enriched.venue_type,
        organizations=enriched.organizations,
        title=enriched.title,
    )
    return CatalogRecord(
        document_id=inp.document_id,
        source_path=inp.app_source_path,
        content_type=inp.content_type,
        year=enriched.year,
        source=source,
        title=enriched.title,
        authors=enriched.authors,
        organizations=enriched.organizations,
        venue_type=enriched.venue_type,
        sidecar_path=enriched.sidecar_path,
        extracted_text_path=enriched.extracted_text_path,
        filename_hints=fn_hints,
        resource_type=inp.resource_type,
        category=inp.category,
        conference=inp.conference,
    )


def build_catalog_record_for_media_path(
    path: Path,
    content_type: str,
    *,
    data_root: Optional[Path] = None,
    app_path_prefix: Optional[str] = None,
    use_llm: bool = True,
    from_classifier_only: bool = False,
    anthropic_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_max_chars: int = 120_000,
    org_default: Optional[str] = None,
    resource_type: Optional[str] = None,
    category: Optional[str] = None,
    conference: Optional[str] = None,
) -> CatalogRecord:
    """Build one catalog row for a legacy or flat media path (pdf/png under category/)."""
    from corpus.resources_layout import load_classifier_catalog_item, venue_type_for

    path = path.resolve()
    doc_id = _stem_document_id(str(path))
    out_sub = "png" if content_type.endswith("_png") else "pdf"
    out_dir = path.parent.parent / "out" / out_sub / doc_id
    md_path = out_dir / "extracted_text.md"
    app_prefix = (app_path_prefix or os.getenv("CORPUS_CATALOG_APP_PREFIX") or "/app").strip() or "/app"
    dr = data_root
    if dr is None:
        dr = _infer_data_root(None, None)
    sp = _to_app_style_path(path, dr, app_prefix)
    classifier_data = load_classifier_catalog_item(out_dir)

    if from_classifier_only:
        if classifier_data:
            return _record_from_json_dict(classifier_data)
        print(
            f"Warning: no classifier.json for {doc_id} — using sidecar/filename hints only",
            file=sys.stderr,
        )

    org = (org_default or os.getenv("CORPUS_DEFAULT_ORGANIZATION") or "").strip() or None
    fn_hints = parse_filename_hints(path.name)
    if resource_type is not None:
        fn_hints["resource_type"] = resource_type
    if category is not None:
        fn_hints["category"] = category
    if conference is not None:
        fn_hints["source"] = conference
    if conference is not None and fn_hints.get("year") is None:
        fn_hints["year"] = None
    venue_type = venue_type_for(resource_type) if resource_type else None
    enriched = _enrich_catalog_fields(
        path=path,
        content_type=content_type,
        doc_id=doc_id,
        md_path=md_path,
        fn_hints=fn_hints,
        dr=dr,
        app_prefix=app_prefix,
        org_default=org,
        use_llm=use_llm and not from_classifier_only,
        api_key=(anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or "").strip(),
        model=(llm_model or os.getenv("CORPUS_CATALOG_ANTHROPIC_MODEL") or "claude-haiku-4-5-20251001").strip(),
        llm_max_chars=llm_max_chars,
        year=fn_hints.get("year") if isinstance(fn_hints.get("year"), int) else None,
        source=conference,
        venue_type=venue_type,
        classifier_data=classifier_data,
    )
    source = _normalize_competitor_flyer_source(
        source=enriched.source,
        category=category,
        resource_type=resource_type,
        venue_type=enriched.venue_type,
        organizations=enriched.organizations,
        title=enriched.title,
    )
    return CatalogRecord(
        document_id=doc_id,
        source_path=sp,
        content_type=content_type,
        year=enriched.year,
        source=source,
        title=enriched.title,
        authors=enriched.authors,
        organizations=enriched.organizations,
        venue_type=enriched.venue_type,
        sidecar_path=enriched.sidecar_path,
        extracted_text_path=enriched.extracted_text_path,
        filename_hints=fn_hints,
        resource_type=resource_type,
        category=category,
        conference=conference,
    )


def _record_from_json_dict(raw: Dict[str, Any]) -> CatalogRecord:
    orgs = _coerce_organizations(raw.get("organizations"))
    source = _normalize_competitor_flyer_source(
        source=raw.get("source") if raw.get("source") is not None else None,
        category=raw.get("category"),
        resource_type=raw.get("resource_type"),
        venue_type=raw.get("venue_type"),
        organizations=orgs,
        title=raw.get("title"),
    )
    return CatalogRecord(
        document_id=str(raw.get("document_id", "")),
        source_path=str(raw.get("source_path", "")),
        content_type=str(raw.get("content_type", "")),
        year=_coerce_year(raw.get("year")),
        source=source,
        title=raw.get("title"),
        authors=_coerce_authors(raw.get("authors")),
        organizations=_coerce_organizations(raw.get("organizations")),
        venue_type=raw.get("venue_type"),
        sidecar_path=raw.get("sidecar_path"),
        extracted_text_path=raw.get("extracted_text_path"),
        filename_hints=raw.get("filename_hints") if isinstance(raw.get("filename_hints"), dict) else {},
        resource_type=raw.get("resource_type"),
        category=raw.get("category"),
        conference=raw.get("conference"),
    )


def _file_sig(path: Path) -> str:
    try:
        st = path.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return "missing"


def _scan_fingerprint(path: Path, md_path: Path, content_type: str) -> str:
    sidecar = path.with_name(path.stem + ".meta.yaml")
    clf_path = md_path.parent / "classifier.json"
    return "|".join(
        [
            content_type,
            _file_sig(path),
            _file_sig(md_path),
            _file_sig(sidecar),
            _file_sig(clf_path),
        ]
    )


def _load_tracker_entries(path: Path) -> Dict[str, str]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, str] = {}
    # New compact format: {"version": 1, "files": {"/app/...": "fingerprint"}}
    files = raw.get("files")
    if isinstance(files, dict):
        for k, v in files.items():
            if isinstance(k, str) and isinstance(v, str):
                out[k] = v
        return out
    # Backward-compat: old verbose format {"entries": {path: {"fingerprint": "...", "record": {...}}}}
    entries = raw.get("entries")
    if isinstance(entries, dict):
        for k, v in entries.items():
            if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("fingerprint"), str):
                out[k] = v["fingerprint"]
    return out


def _save_tracker_entries(path: Path, entries: Dict[str, str]) -> None:
    payload = {"version": 1, "files": entries}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_catalog_by_source(path: Path) -> Dict[str, CatalogRecord]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, list):
        return {}
    out: Dict[str, CatalogRecord] = {}
    for item in raw:
        if isinstance(item, dict):
            rec = _record_from_json_dict(item)
            if rec.source_path:
                out[rec.source_path] = rec
    return out


def _infer_data_root(
    publications_root: Optional[str],
    flyers_root: Optional[str],
) -> Optional[Path]:
    explicit = (os.getenv("CORPUS_CATALOG_DATA_ROOT") or os.getenv("PREDSCIQUERY_DATA_ROOT") or "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    parents: List[Path] = []
    for base in (publications_root, flyers_root):
        if not base:
            continue
        p = Path(base).expanduser().resolve()
        if p.name in ("Publications", "Flyers", "resources"):
            parents.append(p.parent)
    if not parents:
        return None
    first = parents[0]
    if all(p == first for p in parents):
        return first
    print(
        "Warning: Publications and Flyers roots have different parents; "
        "set CORPUS_CATALOG_DATA_ROOT for /app/... paths.",
        file=sys.stderr,
    )
    return None


def _to_app_style_path(local_abs: Path, data_root: Optional[Path], app_prefix: str) -> str:
    """
    Map a resolved host path under data_root to /app/Publications/... style paths for catalog JSON.
    If data_root is None or path is outside it, return the resolved path as a string.
    """
    ap = local_abs.resolve()
    if data_root is None:
        return str(ap)
    try:
        dr = data_root.resolve()
        rel = ap.relative_to(dr)
        root = (app_prefix or "/app").rstrip("/") or "/app"
        return f"{root}/{rel.as_posix()}"
    except ValueError:
        return str(ap)


def _iter_pdf_inputs(pdf_dir: Path) -> Iterator[Path]:
    if not pdf_dir.is_dir():
        return
    for p in sorted(pdf_dir.glob("*.pdf")):
        if p.is_file():
            yield p


def _iter_png_inputs(png_dir: Path) -> Iterator[Path]:
    if not png_dir.is_dir():
        return
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
        for p in sorted(png_dir.glob(ext)):
            if p.is_file():
                yield p


def scan_corpus_roots(
    *,
    flyers_root: Optional[str],
    publications_root: Optional[str],
    default_organization: Optional[str] = None,
    use_llm: bool = True,
    from_classifier_only: bool = False,
    anthropic_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_max_chars: int = 120_000,
    progress_to: Optional[TextIO] = None,
    data_root: Optional[Path] = None,
    app_path_prefix: Optional[str] = None,
    tracker_entries: Optional[Dict[str, str]] = None,
    tracker_updates: Optional[Dict[str, str]] = None,
    previous_records_by_source: Optional[Dict[str, CatalogRecord]] = None,
) -> List[CatalogRecord]:
    org_default = (default_organization or os.getenv("CORPUS_DEFAULT_ORGANIZATION") or "").strip() or None
    key = (anthropic_api_key or os.getenv("ANTHROPIC_API_KEY") or "").strip()
    model = (llm_model or os.getenv("CORPUS_CATALOG_ANTHROPIC_MODEL") or "claude-haiku-4-5-20251001").strip()
    app_prefix = (app_path_prefix or os.getenv("CORPUS_CATALOG_APP_PREFIX") or "/app").strip() or "/app"
    dr = data_root
    if dr is None:
        dr = _infer_data_root(publications_root, flyers_root)
    records: List[CatalogRecord] = []
    seen_doc_ids: set[str] = set()
    cache_in = tracker_entries or {}
    cache_out = tracker_updates if tracker_updates is not None else {}
    prior_by_source = previous_records_by_source or {}

    def add_input(path: Path, content_type: str) -> None:
        path_abs = path.resolve()
        doc_id = _stem_document_id(str(path_abs))
        if doc_id in seen_doc_ids:
            return
        sp = _to_app_style_path(path_abs, dr, app_prefix)
        out_sub = "png" if content_type.endswith("_png") else "pdf"
        md_path = path.parent.parent / "out" / out_sub / doc_id / "extracted_text.md"
        fp = _scan_fingerprint(path_abs, md_path, content_type)
        cached = cache_in.get(sp)
        if cached == fp and not from_classifier_only:
            rec = prior_by_source.get(sp)
            if rec is not None and rec.document_id and rec.document_id not in seen_doc_ids:
                if progress_to is not None:
                    print(f"Reusing: {sp}", file=progress_to, flush=True)
                seen_doc_ids.add(rec.document_id)
                records.append(rec)
                cache_out[sp] = fp
                return
        if progress_to is not None:
            label = "Classifier: " if from_classifier_only and cached == fp else "Processing: "
            print(f"{label}{sp}", file=progress_to, flush=True)
        rec = build_catalog_record_for_media_path(
            path_abs,
            content_type,
            data_root=dr,
            app_path_prefix=app_prefix,
            use_llm=use_llm,
            from_classifier_only=from_classifier_only,
            anthropic_api_key=key,
            llm_model=model,
            llm_max_chars=llm_max_chars,
            org_default=org_default,
        )
        seen_doc_ids.add(doc_id)
        records.append(rec)
        cache_out[sp] = fp

    resources_root: Optional[str] = None
    try:
        from corpus.resources_layout import discover_resources, resolve_resources_root

        resources_root = resolve_resources_root()
    except ImportError:
        discover_resources = None  # type: ignore[misc, assignment]

    if not resources_root:
        resources_root = str(_AGENTIC_AI_DIR / "resources")

    if discover_resources and os.path.isdir(resources_root):
        for inp in discover_resources(resources_root, data_root=dr, app_prefix=app_prefix):
            path = inp.abs_path
            sp = inp.app_source_path
            doc_id = inp.document_id
            md_path = inp.out_dir / "extracted_text.md"
            fp = _scan_fingerprint(path, md_path, inp.content_type)
            fn_hints = {
                "year": inp.year,
                "source": inp.conference,
                "category": inp.category,
                "resource_type": inp.resource_type,
            }
            if doc_id in seen_doc_ids:
                continue
            cached = cache_in.get(sp)
            if cached == fp and not from_classifier_only:
                rec = prior_by_source.get(sp)
                if rec is not None and rec.document_id and rec.document_id not in seen_doc_ids:
                    if progress_to is not None:
                        print(f"Reusing: {sp}", file=progress_to, flush=True)
                    seen_doc_ids.add(rec.document_id)
                    records.append(rec)
                    cache_out[sp] = fp
                    continue
            if progress_to is not None:
                label = "Classifier: " if from_classifier_only and cached == fp else "Processing: "
                print(f"{label}{sp}", file=progress_to, flush=True)
            rec = build_catalog_record_for_corpus_input(
                inp,
                data_root=dr,
                app_path_prefix=app_prefix,
                use_llm=use_llm,
                from_classifier_only=from_classifier_only,
                anthropic_api_key=key,
                llm_model=model,
                llm_max_chars=llm_max_chars,
                org_default=org_default,
            )
            if use_llm and not md_path.is_file() and not rec.title:
                print(
                    f"Warning: no extracted_text.md for {doc_id} — run ingest first or add a .meta.yaml title",
                    file=sys.stderr,
                )
            seen_doc_ids.add(doc_id)
            records.append(rec)
            cache_out[sp] = fp

    # Legacy flat Publications/Flyers/pdf|png trees (skip paths already under resources/).
    res_base = Path(resources_root).resolve() if resources_root else None

    def _legacy_only(path: Path) -> bool:
        if res_base is None:
            return True
        try:
            return not path.resolve().is_relative_to(res_base)
        except ValueError:
            return True

    for root, content_prefix in (
        (publications_root, "publication"),
        (flyers_root, "flyer"),
    ):
        if not root:
            continue
        base = Path(root).expanduser()
        for sub, ctype_suffix in (("pdf", "pdf"), ("png", "png")):
            media_dir = base / sub
            if not media_dir.is_dir():
                continue
            it = _iter_pdf_inputs(media_dir) if sub == "pdf" else _iter_png_inputs(media_dir)
            for p in it:
                if _legacy_only(p):
                    add_input(p, f"{content_prefix}_{ctype_suffix}")

    return records


def default_publications_root() -> str:
    return str(_AGENTIC_AI_DIR / "resources" / "Publication")


def default_flyers_root() -> str:
    return str(_AGENTIC_AI_DIR / "resources" / "Flyer")


def _load_dotenv_files() -> None:
    """Populate os.environ from .env (repo root, then agentic_ai/); noop if python-dotenv missing."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(_AGENTIC_AI_DIR.parent / ".env", override=True)
    load_dotenv(_AGENTIC_AI_DIR / ".env", override=True)


def resolve_catalog_scan_modes(
    output_path: Path,
    *,
    explicit_from_classifier: bool = False,
    explicit_no_llm: bool = False,
    explicit_force_llm: bool = False,
) -> Tuple[bool, bool]:
    """
    Default scan policy for a catalog.json file path:
    - missing → LLM on extracted_text.md (classifier.json used as prefill when present)
    - exists → collect from classifier.json only (no Anthropic)
    Explicit CLI flags override this.
    """
    if explicit_no_llm:
        return False, False
    if explicit_from_classifier:
        return False, True
    if explicit_force_llm:
        return True, False
    if not output_path.is_file():
        return True, False
    return False, True


def write_catalog_json_to_path(
    output_path: str | Path,
    *,
    use_llm: bool = True,
    from_classifier_only: bool = False,
    flyers_root: Optional[str] = None,
    publications_root: Optional[str] = None,
    default_organization: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_max_chars: int = 120_000,
    data_root: Optional[Path] = None,
    app_path_prefix: Optional[str] = None,
    quiet: bool = False,
    use_tracker: bool = True,
) -> Path:
    """Scan corpus and write catalog.json. Returns path written."""
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    progress_to: Optional[TextIO] = None if quiet else sys.stderr

    tracker_path: Optional[Path] = None
    tracker_in: Dict[str, str] = {}
    tracker_out: Dict[str, str] = {}
    prior_catalog_by_source: Dict[str, CatalogRecord] = {}
    if use_tracker:
        tracker_path = out.with_name(".catalog_scanned_file.json")
        tracker_in = _load_tracker_entries(tracker_path)
        if out.is_file() and not from_classifier_only:
            prior_catalog_by_source = _load_catalog_by_source(out)

    flyers = flyers_root or default_flyers_root()
    pubs = publications_root or default_publications_root()

    recs = scan_corpus_roots(
        flyers_root=flyers,
        publications_root=pubs,
        default_organization=default_organization,
        use_llm=use_llm,
        from_classifier_only=from_classifier_only,
        llm_model=llm_model,
        llm_max_chars=llm_max_chars,
        progress_to=progress_to,
        data_root=data_root,
        app_path_prefix=app_path_prefix,
        tracker_entries=tracker_in,
        tracker_updates=tracker_out,
        previous_records_by_source=prior_catalog_by_source,
    )
    payload = [r.to_json_dict() for r in recs]
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if tracker_path is not None:
        _save_tracker_entries(tracker_path, tracker_out)
    if not quiet:
        from .catalog_sqlite import summarize_catalog_json_by_resource_type
        from corpus.resources_layout import builtin_resource_types

        counts = summarize_catalog_json_by_resource_type(payload)
        print("Resources (by resource_type):", file=sys.stderr)
        for rt in builtin_resource_types():
            print(f"  {rt}: {counts.get(rt, 0)}", file=sys.stderr)
    return out


def ensure_catalog_json_from_corpus(
    catalog_json: Optional[str | Path] = None,
    *,
    quiet: bool = True,
) -> bool:
    """
    Ensure catalog.json exists and stays in sync with ingest outputs.
    - No catalog.json → LLM on extracted_text.md (requires ANTHROPIC_API_KEY).
    - catalog.json present → refresh from per-document classifier.json (no LLM).
    """
    from .catalog_sqlite import catalog_json_path

    out = Path(catalog_json or catalog_json_path()).expanduser()
    missing = not out.is_file()
    use_llm, from_classifier_only = resolve_catalog_scan_modes(out)

    if use_llm and not (os.getenv("ANTHROPIC_API_KEY") or "").strip():
        print(
            f"Warning: cannot build {out} with LLM — ANTHROPIC_API_KEY not set",
            file=sys.stderr,
        )
        return False

    if not quiet:
        if missing:
            print(f"{out}: missing — scanning with LLM on extracted_text.md", file=sys.stderr)
        else:
            print(f"{out}: updating from classifier.json", file=sys.stderr)

    write_catalog_json_to_path(
        out,
        use_llm=use_llm,
        from_classifier_only=from_classifier_only,
        quiet=quiet,
    )
    return True


def main(argv: Optional[List[str]] = None) -> int:
    _load_dotenv_files()
    p = argparse.ArgumentParser(
        description="Scan Flyers/Publications and emit catalog JSON (LLM metadata from extracted_text.md).",
        epilog="Manual fixes: edit catalog.json, or use per-PDF <stem>.meta.yaml and re-run.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--flyers-root",
        default=None,
        help=f"Flyers root (default: FLYERS_ROOT env or {default_flyers_root()})",
    )
    p.add_argument(
        "--publications-root",
        default=None,
        help=f"Publications root (default: {_AGENTIC_AI_DIR / 'Publications'})",
    )
    p.add_argument(
        "--organization-default",
        default=None,
        help="Optional: one default affiliation added to every row when unset (env CORPUS_DEFAULT_ORGANIZATION); use sidecar organizations: [...] for full control",
    )
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="Do not call Anthropic; use classifier.json, sidecars, and filename hints only.",
    )
    p.add_argument(
        "--from-classifier",
        action="store_true",
        help="Always collect from classifier.json (no LLM). Default when -o FILE already exists.",
    )
    p.add_argument(
        "--force-llm",
        action="store_true",
        help="Always use LLM on extracted_text.md even if -o FILE exists (ignores auto collect mode).",
    )
    p.add_argument(
        "--anthropic-model",
        default=None,
        help="Model id (default: CORPUS_CATALOG_ANTHROPIC_MODEL or claude-haiku-4-5-20251001)",
    )
    p.add_argument(
        "--llm-max-chars",
        type=int,
        default=int(os.getenv("CORPUS_CATALOG_LLM_MAX_CHARS", "120000")),
        help="Max characters of extracted_text.md sent to the model per document.",
    )
    p.add_argument("-o", "--output", default="-", help="Write JSON here, or '-' for stdout")
    p.add_argument(
        "--tracker-file",
        default=None,
        help="Optional path to incremental tracker JSON (default: .catalog_scanned_file.json beside -o FILE).",
    )
    p.add_argument(
        "--no-tracker",
        action="store_true",
        help="Disable incremental tracker; always rescan and rerun metadata extraction.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print per-file progress lines (see also progress stream when using -o -).",
    )
    p.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="Directory that maps to /app in Docker (parent of Publications and Flyers). "
        "Default: CORPUS_CATALOG_DATA_ROOT or PREDSCIQUERY_DATA_ROOT, else inferred from --publications-root / --flyers-root.",
    )
    p.add_argument(
        "--app-prefix",
        default=None,
        metavar="PREFIX",
        help="Prefix for paths in JSON (default: CORPUS_CATALOG_APP_PREFIX or /app).",
    )
    args = p.parse_args(argv)

    if args.output == "-":
        use_llm = not args.no_llm and not args.from_classifier
        from_classifier_only = bool(args.from_classifier)
    else:
        out_path = Path(args.output).expanduser()
        use_llm, from_classifier_only = resolve_catalog_scan_modes(
            out_path,
            explicit_from_classifier=bool(args.from_classifier),
            explicit_no_llm=bool(args.no_llm),
            explicit_force_llm=bool(args.force_llm),
        )
        if not args.quiet:
            if use_llm and not out_path.is_file():
                print(
                    f"{out_path}: not found — scanning with LLM on extracted_text.md",
                    file=sys.stderr,
                )
            elif from_classifier_only and out_path.is_file():
                print(
                    f"{out_path}: exists — collecting from classifier.json",
                    file=sys.stderr,
                )

    if use_llm and not (os.getenv("ANTHROPIC_API_KEY") or "").strip():
        print(
            "Error: ANTHROPIC_API_KEY is not set. Add it to .env (repo or agentic_ai/), export it, "
            "or use --no-llm / --from-classifier.",
            file=sys.stderr,
        )
        return 2

    data_root_arg: Optional[Path] = None
    if args.data_root:
        data_root_arg = Path(args.data_root).expanduser().resolve()

    if args.output == "-":
        flyers = args.flyers_root or default_flyers_root()
        pubs = args.publications_root or default_publications_root()
        progress_to: Optional[TextIO] = None if args.quiet else sys.stderr
        recs = scan_corpus_roots(
            flyers_root=flyers,
            publications_root=pubs,
            default_organization=args.organization_default,
            use_llm=use_llm,
            from_classifier_only=from_classifier_only,
            llm_model=args.anthropic_model,
            llm_max_chars=max(2000, args.llm_max_chars),
            progress_to=progress_to,
            data_root=data_root_arg,
            app_path_prefix=args.app_prefix,
            tracker_entries={},
            tracker_updates={},
            previous_records_by_source={},
        )
        sys.stdout.write(
            json.dumps([r.to_json_dict() for r in recs], ensure_ascii=False, indent=2) + "\n"
        )
        return 0

    write_catalog_json_to_path(
        args.output,
        use_llm=use_llm,
        from_classifier_only=from_classifier_only,
        flyers_root=args.flyers_root,
        publications_root=args.publications_root,
        default_organization=args.organization_default,
        llm_model=args.anthropic_model,
        llm_max_chars=max(2000, args.llm_max_chars),
        data_root=data_root_arg,
        app_path_prefix=args.app_prefix,
        quiet=args.quiet,
        use_tracker=not args.no_tracker,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
