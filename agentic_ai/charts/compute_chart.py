"""
Deterministic chart computation for catalog SQL and user attachments.

Phase 1: catalog aggregates (ACL-aware)
Phase 2: CSV/TSV/JSON parse + light prose extraction from uploads
"""

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .chart_spec import (
    build_chart_result,
    infer_chart_type_hint,
    is_chart_intent,
)

# Re-export for callers
__all__ = [
    "is_chart_intent",
    "compute_catalog_chart",
    "compute_attachment_chart",
    "compute_attachment_charts",
    "compute_message_chart",
    "compute_chart",
    "looks_like_inline_chart_data",
    "looks_like_catalog_chart_request",
    "looks_like_pasted_table",
]

_GROUP_BY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "year": ("year", "years", "by year", "per year", "over time", "annually", "annual"),
    "resource_type": (
        "resource_type",
        "resource type",
        "resource types",
        "document type",
        "document types",
        "content kind",
        "poster vs publication",
        "posters vs publications",
    ),
    "category": ("category", "categories", "by category", "admin category"),
    "source": ("source", "sources", "by source", "venue source"),
    "venue_type": ("venue_type", "venue type", "venue types", "venue"),
    "content_type": ("content_type", "content type", "content types", "file type"),
    "conference": ("conference", "conferences", "meeting", "meetings", "by meeting"),
}

_ALLOWED_GROUP_COLS = frozenset(_GROUP_BY_ALIASES.keys())

_SECTION_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)


def _years_in_question(question: str) -> List[int]:
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", question or "")]
    return sorted(set(years))


def _year_range_in_question(question: str) -> Optional[Tuple[int, int]]:
    m = re.search(
        r"\b(19\d{2}|20\d{2})\s*(?:-|–|—|to)\s*(19\d{2}|20\d{2})\b",
        question or "",
        re.IGNORECASE,
    )
    if not m:
        return None
    lo, hi = int(m.group(1)), int(m.group(2))
    return (lo, hi) if lo <= hi else (hi, lo)


def _resource_type_filter(question: str) -> Optional[str]:
    q = (question or "").lower()
    # Prefer singular catalog values used in schema.
    if re.search(r"\bposters?\b", q) and not re.search(r"\bpublications?\b", q):
        return "Poster"
    if re.search(r"\bflyers?\b", q) and not re.search(r"\bpublications?\b", q):
        return "Flyer"
    if re.search(r"\bpublications?\b", q) and not re.search(r"\bposters?\b", q):
        return "Publication"
    return None


def infer_group_by(question: str) -> str:
    q = (question or "").lower()
    # Longer aliases first within each group.
    scored: List[Tuple[int, str]] = []
    for col, aliases in _GROUP_BY_ALIASES.items():
        for alias in aliases:
            if alias in q:
                scored.append((len(alias), col))
                break
    if scored:
        scored.sort(reverse=True)
        return scored[0][1]
    if re.search(r"\b(trend|over time|timeline|by year)\b", q):
        return "year"
    return "resource_type"


def _resolve_chart_type(hint: str, group_by: str, n_points: int) -> str:
    if hint in ("bar", "pie", "line"):
        return hint
    if group_by == "year":
        return "line"
    if hint == "auto" and group_by != "year" and 2 <= n_points <= 8:
        return "pie"
    return "bar"


def _blank_label(value: Any) -> str:
    if value is None:
        return "(blank)"
    s = str(value).strip()
    return s if s else "(blank)"


def compute_catalog_chart(
    question: str,
    *,
    fetch_rows,
    chart_hint: Optional[str] = None,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Aggregate catalog_documents and return a chart result dict.

    fetch_rows(sql) -> List[Tuple] must apply ACL the same way as catalog list.
    """
    q = (question or "").strip()
    col = (group_by or infer_group_by(q)).strip()
    if col not in _ALLOWED_GROUP_COLS:
        return build_chart_result(
            ok=False,
            mode="catalog",
            error=f"Unsupported group_by '{col}'. Allowed: {', '.join(sorted(_ALLOWED_GROUP_COLS))}.",
        )

    where: List[str] = []
    # Non-null grouping values preferred, but keep blanks as a bucket.
    yr_range = _year_range_in_question(q)
    years = _years_in_question(q)
    if yr_range:
        lo, hi = yr_range
        where.append(f"year BETWEEN {lo} AND {hi}")
    elif len(years) == 1 and col != "year":
        where.append(f"year = {years[0]}")
    elif len(years) >= 2 and col != "year" and not yr_range:
        # Multiple discrete years mentioned as filters (not the group axis).
        if re.search(r"\b(in|for|from)\b", q.lower()):
            where.append(f"year IN ({', '.join(str(y) for y in years)})")

    rt = _resource_type_filter(q)
    if rt and col != "resource_type":
        where.append(f"resource_type = '{rt}'")

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    # COALESCE so NULLs group together.
    sql = (
        f"SELECT COALESCE(CAST({col} AS TEXT), '') AS bucket, COUNT(*) AS n "
        f"FROM catalog_documents{where_sql} "
        f"GROUP BY 1 ORDER BY n DESC, bucket ASC"
    )
    try:
        rows = fetch_rows(sql) or []
    except Exception as exc:
        return build_chart_result(ok=False, mode="catalog", error=f"Catalog query failed: {exc}")

    data: List[Dict[str, Any]] = []
    total = 0
    for row in rows:
        if not row:
            continue
        label = _blank_label(row[0])
        try:
            n = int(row[1])
        except (TypeError, ValueError, IndexError):
            continue
        if n <= 0:
            continue
        data.append({"label": label if label != "(blank)" or col != "year" else "(no year)", "value": n})
        total += n

    if not data:
        return build_chart_result(
            ok=False,
            mode="catalog",
            error="No catalog rows matched for a chart under your permissions.",
        )

    hint = (chart_hint or infer_chart_type_hint(q) or "auto").lower()
    ctype = _resolve_chart_type(hint, col, len(data))
    if col == "year":
        def _year_key(p: Dict[str, Any]) -> Tuple[int, str]:
            lab = str(p["label"])
            try:
                return (int(float(lab)), lab)
            except ValueError:
                return (10**9, lab)

        data = sorted(data, key=_year_key)
        if hint == "auto":
            ctype = "line"

    title_bits = [f"Documents by {col}"]
    if rt:
        title_bits.append(f"({rt})")
    if yr_range:
        title_bits.append(f"{yr_range[0]}–{yr_range[1]}")
    elif len(years) == 1 and col != "year":
        title_bits.append(str(years[0]))

    chart = {
        "type": ctype,
        "title": " ".join(title_bits),
        "data": data,
        "x_key": col,
        "y_key": "count",
        "confidence": "parsed",
        "notes": [f"ROW_COUNT_VERIFIED: {total}", f"group_by={col}", "ACL applied via catalog query"],
        "mode": "catalog",
    }
    return build_chart_result(ok=True, chart=chart, mode="catalog")


def _split_attachment_sections(attachment_block: str) -> List[Tuple[str, str]]:
    """Return [(filename, body), ...] from ### heading sections."""
    text = attachment_block or ""
    # Drop the shared prompt intro before the first ### section.
    first = _SECTION_RE.search(text)
    if first:
        text = text[first.start() :]
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        body = re.sub(
            r"^The user attached the following document\(s\)\.[\s\S]*?---\s*",
            "",
            attachment_block or "",
            count=1,
        ).strip()
        return [("attachment", body or (attachment_block or ""))]
    out: List[Tuple[str, str]] = []
    for i, m in enumerate(matches):
        name = (m.group(1) or "attachment").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            out.append((name, body))
    return out or [("attachment", text)]


def _looks_tabular(filename: str, body: str) -> bool:
    ext = ""
    if "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()
    if ext in {".csv", ".tsv", ".txt", ".json"}:
        return True
    # Heuristic: several comma/tab separated lines
    lines = [ln for ln in body.splitlines() if ln.strip()][:8]
    if len(lines) >= 2 and sum(1 for ln in lines if "," in ln or "\t" in ln) >= 2:
        return True
    return body.strip().startswith("{") or body.strip().startswith("[")


def _parse_json_series(body: str, filename: str) -> Optional[List[Dict[str, Any]]]:
    raw = body.strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    rows: List[Dict[str, Any]] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                label = item.get("label") or item.get("name") or item.get("key") or item.get("category")
                value = item.get("value") or item.get("count") or item.get("n") or item.get("y")
                if label is None or value is None:
                    # two-key object fallback
                    keys = list(item.keys())
                    if len(keys) >= 2:
                        label = item[keys[0]]
                        value = item[keys[1]]
                try:
                    rows.append(
                        {
                            "label": _blank_label(label),
                            "value": float(value),
                            "sources": [{"file": filename, "quote": json.dumps(item, ensure_ascii=False)[:160]}],
                        }
                    )
                except (TypeError, ValueError):
                    continue
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    rows.append(
                        {
                            "label": _blank_label(item[0]),
                            "value": float(item[1]),
                            "sources": [{"file": filename, "quote": str(item)[:160]}],
                        }
                    )
                except (TypeError, ValueError):
                    continue
    elif isinstance(parsed, dict):
        # {label: value, ...} flat map
        for k, v in parsed.items():
            try:
                rows.append(
                    {
                        "label": _blank_label(k),
                        "value": float(v),
                        "sources": [{"file": filename, "quote": f"{k}: {v}"}],
                    }
                )
            except (TypeError, ValueError):
                continue
    return rows or None


def _pick_label_value_columns(
    headers: Sequence[str],
    question: str,
) -> Tuple[int, int]:
    """Return (label_idx, value_idx)."""
    q = (question or "").lower()
    headers_l = [h.strip().lower() for h in headers]
    value_prefs = ("count", "n", "value", "total", "amount", "qty", "quantity", "num", "number")
    label_prefs = ("label", "name", "category", "type", "group", "key", "arm", "cohort")

    value_idx = None
    for pref in value_prefs:
        if pref in headers_l:
            value_idx = headers_l.index(pref)
            break
    label_idx = None
    for pref in label_prefs:
        if pref in headers_l:
            label_idx = headers_l.index(pref)
            break

    # Column named in the question
    for i, h in enumerate(headers_l):
        if h and len(h) > 1 and h in q:
            if label_idx is None and i != value_idx:
                label_idx = i

    if label_idx is None:
        label_idx = 0
    if value_idx is None:
        # last numeric-looking column preference: try rightmost non-label
        value_idx = 1 if len(headers) > 1 else 0
        if value_idx == label_idx and len(headers) > 1:
            value_idx = 0 if label_idx != 0 else 1
    return label_idx, value_idx


def _parse_delimited_series(body: str, filename: str, question: str) -> Optional[List[Dict[str, Any]]]:
    sample = body.strip()
    if not sample:
        return None
    # Prefer tab if present in first line
    first = sample.splitlines()[0]
    dialect = "excel-tab" if first.count("\t") >= first.count(",") else "excel"
    try:
        reader = csv.reader(io.StringIO(sample), dialect=dialect)
        rows = [r for r in reader if any(c.strip() for c in r)]
    except csv.Error:
        return None
    if len(rows) < 2:
        return None

    headers = [c.strip() for c in rows[0]]
    # Detect header vs data: if all values in first data row parse as numbers for col1+, treat row0 as header
    label_idx, value_idx = _pick_label_value_columns(headers, question)

    def _as_float(s: str) -> Optional[float]:
        t = (s or "").strip().replace(",", "").replace("%", "")
        if not t:
            return None
        try:
            return float(t)
        except ValueError:
            return None

    # If header value cell is numeric, maybe no header — use col0/col1
    header_val_num = _as_float(headers[value_idx]) if value_idx < len(headers) else None
    data_rows = rows[1:]
    if header_val_num is not None and all(_as_float(c) is not None for c in rows[0][1:]):
        # First row is data
        data_rows = rows
        label_idx, value_idx = 0, 1 if len(rows[0]) > 1 else 0

    series: List[Dict[str, Any]] = []
    for r in data_rows:
        if label_idx >= len(r) or value_idx >= len(r):
            continue
        val = _as_float(r[value_idx])
        if val is None:
            continue
        label = _blank_label(r[label_idx])
        quote = ",".join(r)[:160]
        series.append(
            {
                "label": label,
                "value": val,
                "sources": [{"file": filename, "quote": quote}],
            }
        )
    return series or None


_PROSE_PAIR_RE = re.compile(
    r"(?P<label>[A-Za-z0-9][A-Za-z0-9 _\-/%()]{0,60}?)\s*(?::|-|–|,|\t)\s*"
    r"(?P<value>-?\d+(?:[.,]\d+)?)\s*(?P<unit>%|percent)?",
    re.MULTILINE,
)

# "literature synthesis ... with 6,800 requests" / "... at 4,100 queries"
_LABEL_WITH_AT_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9][A-Za-z0-9 /&'()-]{1,55}?)"
    r"(?:\s+(?:made up[^.]*?|tasks?|lookups?|status)?)?"
    r"\s+(?:with|at|of)\s+"
    r"(?P<value>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?:\s*(?:requests?|queries?|tasks?|users?|percent|%))?",
    re.IGNORECASE,
)

# week 1 recorded 120 / 280 users in week 2 / by week 4
_WEEK_BEFORE_RE = re.compile(
    r"\bweek\s*(?P<week>\d+)\s+(?:recorded|had|saw|reached)?\s*(?P<value>\d{1,3}(?:,\d{3})*|\d+)",
    re.IGNORECASE,
)
_WEEK_AFTER_RE = re.compile(
    r"(?P<value>\d{1,3}(?:,\d{3})*|\d+)\s+(?:active\s+)?(?:users?|reps?)\s+(?:in|by|during)\s+week\s*(?P<week>\d+)",
    re.IGNORECASE,
)
_WEEK_GROWING_RE = re.compile(
    r"(?:growing to|to|peak of)\s+(?P<value>\d{1,3}(?:,\d{3})*|\d+)\s+(?:active\s+)?(?:users?|reps?)\s+(?:in|by)\s+week\s*(?P<week>\d+)",
    re.IGNORECASE,
)
_WEEK_COLON_RE = re.compile(
    r"\bWeek\s*(?P<week>\d+)\s*:\s*(?P<value>\d{1,3}(?:,\d{3})*|\d+)\s*(?:active\s+)?(?:users?|reps?)?",
    re.IGNORECASE,
)

_BULLET_METRIC_RE = re.compile(
    r"^\s*[-*•]\s+(?P<label>[^:\n|]+?)\s*:\s*(?P<value>\d{1,3}(?:,\d{3})*|\d+(?:\.\d+)?)\s*(?:queries|users?|reps?)?",
    re.MULTILINE | re.IGNORECASE,
)


def _parse_num_token(raw: str) -> Optional[float]:
    t = (raw or "").strip().replace(",", "").replace("%", "")
    if not t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _parse_week_series(body: str, source: str) -> Optional[List[Dict[str, Any]]]:
    found: Dict[int, Dict[str, Any]] = {}
    scan = re.sub(r"\s+", " ", body or "")
    for rx in (_WEEK_BEFORE_RE, _WEEK_AFTER_RE, _WEEK_GROWING_RE, _WEEK_COLON_RE):
        for m in rx.finditer(body or "" if rx is _WEEK_COLON_RE else scan):
            try:
                week = int(m.group("week"))
            except (TypeError, ValueError):
                continue
            val = _parse_num_token(m.group("value"))
            if val is None:
                continue
            found[week] = {
                "label": f"Week {week}",
                "value": val,
                "sources": [{"file": source, "quote": m.group(0).strip()[:160]}],
            }
    if len(found) < 2:
        return None
    return [found[k] for k in sorted(found)]


def _parse_bullet_metric_series(body: str, source: str) -> Optional[List[Dict[str, Any]]]:
    series: List[Dict[str, Any]] = []
    seen = set()
    for m in _BULLET_METRIC_RE.finditer(body or ""):
        label = _clean_prose_label(m.group("label"))
        # Drop parenthetical codes for display: "Literature Synthesis (rag_lit_search)" -> "Literature Synthesis"
        label = re.sub(r"\s*\([^)]*\)\s*$", "", label).strip()
        low = label.lower()
        if len(label) < 2:
            continue
        val = _parse_num_token(m.group("value"))
        if val is None or val <= 0:
            continue
        key = low
        if key in seen:
            continue
        seen.add(key)
        series.append(
            {
                "label": label[:60],
                "value": val,
                "sources": [{"file": source, "quote": m.group(0).strip()[:160]}],
            }
        )
    return series if len(series) >= 2 else None


def _clean_prose_label(label: str) -> str:
    s = re.sub(r"\s+", " ", (label or "").strip(" ,.;:-"))
    s = re.sub(
        r"^(?:followed by|and|with|including|plus|then|while|regarding)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # Drop trailing clause filler that isn't part of the category name.
    s = re.sub(
        r"\s+(?:made up|lookups?|tasks?|rounding out|status lookups?)\b.*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    tokens = s.split()
    # Drop leading title-ish tokens (Report, Pipeline, Q3, …)
    while tokens and re.fullmatch(
        r"(?:Q\d+|pipeline|performance|terms|query|categories?)",
        tokens[0],
        flags=re.IGNORECASE,
    ):
        tokens = tokens[1:]
    # Drop a leading "Report" only when more content follows (title residue).
    if len(tokens) > 2 and re.fullmatch(r"report", tokens[0], flags=re.IGNORECASE):
        tokens = tokens[1:]
    if len(tokens) > 4:
        tokens = tokens[-4:]
    s = " ".join(tokens).strip(" ,.;:-")
    return s or label


def _parse_label_with_at_series(body: str, source: str) -> Optional[List[Dict[str, Any]]]:
    series: List[Dict[str, Any]] = []
    seen = set()
    # Collapse newlines so labels like "CRM\\ndata syncs" stay intact.
    scan = re.sub(r"\s+", " ", body or "")
    for m in _LABEL_WITH_AT_RE.finditer(scan):
        label = _clean_prose_label(m.group("label"))
        low = label.lower()
        if len(label) < 3 or low in {"page", "figure", "table", "section", "total", "overall"}:
            continue
        if re.search(
            r"\b(second|seconds|averaged|accuracy|cost|token|total|peak|processed)\b",
            low,
        ):
            continue
        val = _parse_num_token(m.group("value"))
        if val is None:
            continue
        if 0 < abs(val) < 1:
            continue
        key = low
        if key in seen:
            continue
        seen.add(key)
        series.append(
            {
                "label": label[:60],
                "value": val,
                "sources": [{"file": source, "quote": m.group(0).strip()[:160]}],
            }
        )
        if len(series) >= 20:
            break
    return series if len(series) >= 2 else None


def _parse_colon_series(body: str, filename: str) -> Optional[List[Dict[str, Any]]]:
    series: List[Dict[str, Any]] = []
    seen = set()
    for m in _PROSE_PAIR_RE.finditer(body or ""):
        label = _blank_label(m.group("label"))
        if label.lower() in {"page", "figure", "table", "section", "chapter"}:
            continue
        val = _parse_num_token(m.group("value") or "")
        if val is None:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        series.append(
            {
                "label": label,
                "value": val,
                "sources": [{"file": filename, "quote": m.group(0).strip()[:160]}],
            }
        )
        if len(series) >= 40:
            break
    return series if len(series) >= 2 else None


def _parse_prose_series(body: str, filename: str) -> Optional[List[Dict[str, Any]]]:
    candidates = [
        c
        for c in (
            _parse_week_series(body, filename),
            _parse_bullet_metric_series(body, filename),
            _parse_label_with_at_series(body, filename),
            _parse_colon_series(body, filename),
        )
        if c
    ]
    if not candidates:
        return None
    return max(candidates, key=len)


def looks_like_pasted_table(text: str) -> bool:
    """True when the text contains a parseable CSV/TSV-like table."""
    body = _extract_tabular_block(text) or (text or "")
    if not body.strip():
        return False
    # Header + at least two data-ish lines with commas/tabs
    lines = [ln for ln in body.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    delim_hits = sum(1 for ln in lines[:8] if "," in ln or "\t" in ln)
    if delim_hits < 2:
        return False
    return _parse_delimited_series(body, "message", "") is not None


def _extract_tabular_block(text: str) -> Optional[str]:
    """Pull the largest CSV/TSV-looking block out of a mixed prompt + data message."""
    lines = (text or "").splitlines()
    best: List[str] = []
    cur: List[str] = []
    for ln in lines:
        if "," in ln or "\t" in ln:
            cur.append(ln)
            continue
        if cur:
            if len(cur) > len(best):
                best = cur
            cur = []
    if cur and len(cur) > len(best):
        best = cur
    if len(best) >= 3:
        return "\n".join(best)
    return None


def looks_like_inline_chart_data(text: str) -> bool:
    """True when the user message itself likely contains chartable numbers."""
    t = text or ""
    if looks_like_pasted_table(t):
        return True
    if _parse_week_series(t, "message"):
        return True
    if _parse_bullet_metric_series(t, "message"):
        return True
    if _parse_label_with_at_series(t, "message"):
        return True
    thousands = re.findall(r"\b\d{1,3}(?:,\d{3})+\b", t)
    if len(thousands) >= 2:
        return True
    if len(re.findall(r"\bweek\s*\d+\b", t, re.I)) >= 2 and len(re.findall(r"\b\d{2,}\b", t)) >= 2:
        return True
    # Plain integers on CSV-like rows without thousand separators (e.g. 2100)
    if _parse_delimited_series(_extract_tabular_block(t) or t, "message", "") is not None:
        return True
    return False


def looks_like_catalog_chart_request(question: str) -> bool:
    q = (question or "").lower()
    # Pasted tables / reports are never catalog inventory charts.
    if looks_like_inline_chart_data(question):
        return False
    if re.search(
        r"\b(catalog|corpus|resource_type|publications?|posters?|flyers?|documents? in (?:the )?catalog)\b",
        q,
    ):
        return True
    if re.search(r"\b(by (?:year|resource type|category|conference|source))\b", q):
        return True
    return False


def _chart_instruction_slice(question: str) -> str:
    """Prefer lines that state the chart request over the pasted report body."""
    q = question or ""
    lines = [ln.strip() for ln in q.splitlines() if ln.strip()]
    cue = [
        ln
        for ln in lines
        if re.search(r"\b(chart|graph|plot|pie|donut|visuali[sz]e|bar chart|line chart)\b", ln, re.I)
    ]
    if cue:
        return "\n".join(cue[-4:])
    # Fall back to the tail of the message (user often appends the ask).
    return q[-500:] if len(q) > 500 else q


def _select_message_series(
    question: str,
    body: str,
    source: str,
) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    """Pick the best series for the user's chart request; return (series, title_hint)."""
    instr = _chart_instruction_slice(question).lower()
    table_body = _extract_tabular_block(body) or body
    delimited = _parse_delimited_series(table_body, source, question)
    # Prefer structured CSV/TSV when present — do not mix with prose scrapes.
    if delimited and len(delimited) >= 2:
        title = "Pasted table"
        headers = (table_body.splitlines()[0] if table_body.strip() else "").lower()
        if "categor" in headers or re.search(r"\b(pie|categor|breakdown|share)\b", instr):
            title = "Query categories"
        elif "week" in headers or re.search(r"\b(line|week|trend|users)\b", instr):
            title = "Active users by week"
        return delimited, title

    week = _parse_week_series(body, source)
    cats = _parse_bullet_metric_series(body, source) or _parse_label_with_at_series(body, source)
    colon = _parse_colon_series(body, source)

    want_week = bool(
        re.search(r"\b(week|adoption|active users|growth|trend|line)\b", instr)
    )
    want_cat = bool(
        re.search(
            r"\b(categor|breakdown|distribution|share|pie|donut|query type|literature|crm)\b",
            instr,
        )
    )

    if want_cat and cats and not (want_week and not re.search(r"\b(pie|donut|categor|share|breakdown)\b", instr)):
        # Explicit pie/category wins over incidental week mentions in the instruction.
        if re.search(r"\b(pie|donut|categor|share|breakdown|distribution)\b", instr):
            return cats, "Query categories"
    if want_week and week and not re.search(r"\b(pie|donut)\b", instr):
        return week, "Active users by week"
    if want_cat and cats:
        return cats, "Query categories"
    if re.search(r"\bpie\b", instr) and cats:
        return cats, "Query categories"
    if re.search(r"\bline\b", instr) and week:
        return week, "Active users by week"
    if week and not cats:
        return week, "Active users by week"
    if cats and not week:
        return cats, "Query categories"
    if week and cats:
        if re.search(r"\b(pie|share|breakdown|categor)\b", instr):
            return cats, "Query categories"
        if re.search(r"\b(line|week|adoption|users)\b", instr):
            return week, "Active users by week"
        return week, "Active users by week"
    if week:
        return week, "Active users by week"
    if cats:
        return cats, "Query categories"
    if colon:
        return colon, "Extracted metrics"
    return None, "Chart"


def compute_message_chart(
    question: str,
    *,
    chart_hint: Optional[str] = None,
    message_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a chart from numbers pasted in the user message (not catalog / not file upload)."""
    body = (message_text or question or "").strip()
    if not body:
        return build_chart_result(
            ok=False,
            mode="user_message",
            error="No message text available for charting.",
        )
    data, title_hint = _select_message_series(question, body, "user_message")
    if not data:
        return build_chart_result(
            ok=False,
            mode="user_message",
            error=(
                "Could not extract chartable numeric series from the message. "
                "Include clear figures (e.g. 'Week 1: 120' or 'Category with 6,800 requests')."
            ),
        )

    from_csv = looks_like_pasted_table(body)
    hint = (chart_hint or infer_chart_type_hint(question) or "auto").lower()
    q = (question or "").lower()
    if hint in ("bar", "pie", "line"):
        ctype = hint
    elif any(str(p["label"]).lower().startswith("week") for p in data):
        ctype = "line"
    elif 2 <= len(data) <= 8 and (
        hint == "pie" or re.search(r"\b(share|proportion|distribution|breakdown|pie)\b", q)
    ):
        ctype = "pie"
    else:
        ctype = "pie" if 2 <= len(data) <= 8 else "bar"

    chart = {
        "type": ctype,
        "title": title_hint,
        "data": data,
        "x_key": "label",
        "y_key": "value",
        "confidence": "parsed" if from_csv else "extracted",
        "notes": ["Extracted from pasted CSV/TSV" if from_csv else "Extracted from user message text"],
        "caveats": (
            []
            if from_csv
            else ["Values extracted from pasted prose; verify against the source report."]
        ),
        "mode": "user_message",
    }
    return build_chart_result(ok=True, chart=chart, mode="user_message")


def compute_attachment_chart(
    question: str,
    attachment_block: str,
    *,
    chart_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a chart from uploaded attachment text (CSV/JSON preferred; prose fallback)."""
    q = (question or "").strip()
    sections = _split_attachment_sections(attachment_block)
    all_series: List[Dict[str, Any]] = []
    used_files: List[str] = []
    confidence = "parsed"
    combined_body_parts: List[str] = []

    for filename, body in sections:
        # Drop the shared intro paragraph if it leaked into a fake section
        if filename.lower().startswith("the user attached"):
            continue
        combined_body_parts.append(body)
        rows = None
        if _looks_tabular(filename, body) or body.strip()[:1] in "[{":
            rows = _parse_json_series(body, filename)
            if rows is None:
                rows = _parse_delimited_series(body, filename, q)
        if rows is None:
            rows = _parse_prose_series(body, filename)
            if rows:
                confidence = "extracted"
        if rows:
            all_series.extend(rows)
            used_files.append(filename)

    combined_body = "\n".join(combined_body_parts)

    # Plural "create charts" → emit category pie + week line when both exist.
    from .chart_spec import wants_multiple_charts

    if wants_multiple_charts(q) and combined_body.strip():
        multi = _build_multi_charts_from_text(
            q,
            combined_body,
            source=(used_files[0] if used_files else "attachment"),
            mode="user_attachment",
        )
        if multi:
            # Return first for single-result callers; agent uses compute_attachment_charts.
            return multi[0] if len(multi) == 1 else {
                "ok": True,
                "mode": "user_attachment",
                "charts": multi,
                "chart": (multi[0].get("chart") if multi else None),
                "table_markdown": (multi[0].get("table_markdown") if multi else ""),
            }

    if not all_series:
        # Fall back to message-style extraction on the full attachment text.
        msg = compute_message_chart(q, chart_hint=chart_hint, message_text=combined_body or attachment_block)
        if msg.get("ok"):
            msg["mode"] = "user_attachment"
            if msg.get("chart"):
                msg["chart"]["mode"] = "user_attachment"
            return msg
        return build_chart_result(
            ok=False,
            mode="user_attachment",
            error=(
                "Could not extract chartable numeric series from the attachment. "
                "Upload a CSV/TSV/JSON with label and value columns, or include clear "
                "'Label: 123' pairs in the text."
            ),
        )

    # If multiple files contributed duplicate labels, sum values.
    merged: Dict[str, Dict[str, Any]] = {}
    for row in all_series:
        lab = str(row["label"])
        if lab not in merged:
            merged[lab] = {
                "label": lab,
                "value": float(row["value"]),
                "sources": list(row.get("sources") or []),
            }
        else:
            merged[lab]["value"] = float(merged[lab]["value"]) + float(row["value"])
            merged[lab]["sources"].extend(row.get("sources") or [])

    data = list(merged.values())
    hint = (chart_hint or infer_chart_type_hint(q) or "auto").lower()
    ctype = hint if hint in ("bar", "pie", "line") else ("pie" if 2 <= len(data) <= 8 else "bar")
    title = "Attachment data"
    if used_files:
        title = f"Chart from {used_files[0]}" + (f" (+{len(used_files) - 1} more)" if len(used_files) > 1 else "")

    chart = {
        "type": ctype,
        "title": title,
        "data": data,
        "x_key": "label",
        "y_key": "value",
        "confidence": confidence,
        "notes": [f"files: {', '.join(used_files)}"],
        "caveats": (
            ["Values extracted from prose; verify against the source file."]
            if confidence == "extracted"
            else []
        ),
        "mode": "user_attachment",
    }
    return build_chart_result(ok=True, chart=chart, mode="user_attachment")


def _build_multi_charts_from_text(
    question: str,
    body: str,
    *,
    source: str,
    mode: str,
) -> List[Dict[str, Any]]:
    """Build separate charts for week trends and category breakdowns when both exist."""
    results: List[Dict[str, Any]] = []
    week = _parse_week_series(body, source)
    cats = _parse_bullet_metric_series(body, source) or _parse_label_with_at_series(body, source)
    if cats and len(cats) >= 2:
        results.append(
            build_chart_result(
                ok=True,
                mode=mode,
                chart={
                    "type": "pie",
                    "title": "Query categories",
                    "data": cats,
                    "x_key": "label",
                    "y_key": "value",
                    "confidence": "extracted",
                    "notes": [f"source: {source}"],
                    "mode": mode,
                },
            )
        )
    if week and len(week) >= 2:
        results.append(
            build_chart_result(
                ok=True,
                mode=mode,
                chart={
                    "type": "line",
                    "title": "Active users by week",
                    "data": week,
                    "x_key": "label",
                    "y_key": "value",
                    "confidence": "extracted",
                    "notes": [f"source: {source}"],
                    "mode": mode,
                },
            )
        )
    if results:
        return results
    # Single best series fallback
    single = compute_message_chart(question, message_text=body)
    return [single] if single.get("ok") else []


def compute_attachment_charts(
    question: str,
    attachment_block: str,
    *,
    chart_hint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return one or more chart results for an attachment (multi when asked for charts)."""
    from .chart_spec import wants_multiple_charts

    q = (question or "").strip()
    sections = _split_attachment_sections(attachment_block)
    bodies = [
        body
        for name, body in sections
        if body and not name.lower().startswith("the user attached")
    ]
    combined = "\n".join(bodies) if bodies else (attachment_block or "")
    source = sections[0][0] if sections else "attachment"

    if wants_multiple_charts(q) or (not chart_hint and is_chart_intent(q)):
        multi = _build_multi_charts_from_text(q, combined, source=source, mode="user_attachment")
        if len(multi) >= 1:
            # For singular "chart", prefer one series via compute_attachment_chart selection
            if not wants_multiple_charts(q) and len(multi) > 1:
                one = compute_message_chart(q, chart_hint=chart_hint, message_text=combined)
                return [one] if one.get("ok") else multi[:1]
            return multi

    one = compute_attachment_chart(question, attachment_block, chart_hint=chart_hint)
    if one.get("ok") and one.get("charts"):
        return list(one["charts"])
    return [one] if one.get("ok") else [one]


def compute_chart(
    question: str,
    *,
    mode: str = "auto",
    chart_hint: Optional[str] = None,
    group_by: Optional[str] = None,
    fetch_rows=None,
    attachment_block: Optional[str] = None,
    message_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified entry. mode: catalog | user_attachment | user_message | auto.

    auto prefers: attachment → inline message numbers → catalog (only if clearly catalog).
    """
    m = (mode or "auto").strip().lower()
    msg = (message_text or question or "").strip()
    q = (question or "").strip()

    if m == "auto":
        if attachment_block and str(attachment_block).strip():
            m = "user_attachment"
        elif looks_like_inline_chart_data(msg) or looks_like_inline_chart_data(q):
            m = "user_message"
        elif looks_like_catalog_chart_request(q) and fetch_rows is not None:
            m = "catalog"
        elif fetch_rows is not None and looks_like_catalog_chart_request(msg):
            m = "catalog"
        else:
            # Prefer parsing the message over inventing a catalog chart.
            m = "user_message"

    if m in ("user_message", "message", "inline"):
        return compute_message_chart(q, chart_hint=chart_hint, message_text=msg)

    if m == "user_attachment":
        if not (attachment_block or "").strip():
            return build_chart_result(
                ok=False,
                mode="user_attachment",
                error="No attachment text available for charting.",
            )
        return compute_attachment_chart(question, attachment_block or "", chart_hint=chart_hint)

    if fetch_rows is None:
        # Fall back to message extraction rather than hard-failing.
        inline = compute_message_chart(q, chart_hint=chart_hint, message_text=msg)
        if inline.get("ok"):
            return inline
        return build_chart_result(ok=False, mode="catalog", error="Catalog database is not available.")
    return compute_catalog_chart(
        question,
        fetch_rows=fetch_rows,
        chart_hint=chart_hint,
        group_by=group_by,
    )
