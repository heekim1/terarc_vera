"""
Shared chart payload contract for chat answers.

The agent/tool emits a fenced ```chart JSON block; the UI renders it.
Always include a markdown table fallback for export / non-UI clients.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

CHART_TYPES = frozenset({"bar", "pie", "line"})
DEFAULT_TOP_N = 12
# Closing fence optional (models sometimes omit the final ```).
CHART_FENCE_RE = re.compile(
    r"```chart\s*\n(.*?)(?:\n```|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def _coerce_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        t = value.strip().replace(",", "").replace("%", "")
        if not t:
            return None
        try:
            return float(t)
        except ValueError:
            return None
    return None


def flatten_chart_data(data_in: Any) -> List[Dict[str, Any]]:
    """
    Normalize common LLM shapes to [{label, value}, ...]:
      - [{label, value}]
      - [{x, y}] / [{name, count}]
      - [{label, value: [{x,y}, ...]}]  (nested series)
    """
    if not isinstance(data_in, list):
        return []
    flat: List[Dict[str, Any]] = []

    for row in data_in:
        if not isinstance(row, dict):
            continue
        nested = row.get("value")
        if isinstance(nested, list):
            for pt in nested:
                if not isinstance(pt, dict):
                    continue
                label = pt.get("x") or pt.get("label") or pt.get("name") or pt.get("key")
                num = _coerce_number(pt.get("y") if "y" in pt else pt.get("value"))
                if label is None or num is None:
                    continue
                item = {"label": str(label).strip() or "(blank)", "value": num}
                if isinstance(pt.get("sources"), list):
                    item["sources"] = pt["sources"]
                flat.append(item)
            continue

        label = row.get("label") or row.get("x") or row.get("name") or row.get("key") or row.get("category")
        num = _coerce_number(
            row.get("value") if row.get("value") is not None else row.get("y") if row.get("y") is not None else row.get("count") or row.get("n")
        )
        if label is None or num is None:
            continue
        item = {"label": str(label).strip() or "(blank)", "value": num}
        if isinstance(row.get("sources"), list):
            item["sources"] = row["sources"]
        flat.append(item)
    return flat


def apply_top_n(
    points: Sequence[Dict[str, Any]],
    *,
    n: int = DEFAULT_TOP_N,
    other_label: str = "Other",
) -> List[Dict[str, Any]]:
    """Keep top-N by absolute value; fold the rest into Other."""
    cleaned: List[Dict[str, Any]] = []
    for p in points:
        if not isinstance(p, dict):
            continue
        label = str(p.get("label") or "").strip() or "(blank)"
        value = _coerce_number(p.get("value"))
        if value is None:
            continue
        row = dict(p)
        row["label"] = label
        row["value"] = value
        cleaned.append(row)
    if n <= 0 or len(cleaned) <= n:
        return cleaned
    ranked = sorted(cleaned, key=lambda r: abs(float(r["value"])), reverse=True)
    head = ranked[:n]
    rest = ranked[n:]
    other_val = sum(float(r["value"]) for r in rest)
    sources: List[Any] = []
    for r in rest:
        src = r.get("sources")
        if isinstance(src, list):
            sources.extend(src)
    other: Dict[str, Any] = {"label": other_label, "value": other_val}
    if sources:
        other["sources"] = sources[:8]
    return head + [other]



def chart_to_markdown_table(chart: Dict[str, Any]) -> str:
    """Markdown table for the chart series (export / LLM fallback)."""
    data = chart.get("data")
    if not isinstance(data, list) or not data:
        return ""
    x_key = str(chart.get("x_key") or "label")
    y_key = str(chart.get("y_key") or "value")
    unit = str(chart.get("unit") or "").strip()
    value_header = f"{y_key} ({unit})" if unit else y_key
    lines = [
        f"| {x_key} | {value_header} |",
        "|---|---|",
    ]
    for row in data:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or "").replace("|", "\\|")
        val = row.get("value")
        try:
            num = float(val)
            val_s = str(int(num)) if num == int(num) else f"{num:.4g}"
        except (TypeError, ValueError):
            val_s = str(val)
        lines.append(f"| {label} | {val_s} |")
    return "\n".join(lines)


def normalize_chart_spec(raw: Any) -> Optional[Dict[str, Any]]:
    """Validate/normalize a chart object; return None if unusable."""
    if not isinstance(raw, dict):
        return None
    # Allow {"ok": true, "chart": {...}} wrappers
    if "data" not in raw and isinstance(raw.get("chart"), dict):
        raw = raw["chart"]
    ctype = str(raw.get("type") or "bar").strip().lower()
    if ctype in ("donut", "doughnut"):
        ctype = "pie"
    if ctype not in CHART_TYPES:
        ctype = "bar"
    data_in = raw.get("data")
    flat = flatten_chart_data(data_in)
    if not flat:
        return None
    data = apply_top_n(flat, n=int(raw.get("top_n") or DEFAULT_TOP_N))
    if not data:
        return None
    title = str(raw.get("title") or "").strip() or "Chart"
    out: Dict[str, Any] = {
        "type": ctype,
        "title": title,
        "data": data,
        "x_key": str(raw.get("x_key") or "label"),
        "y_key": str(raw.get("y_key") or "value"),
    }
    for key in ("unit", "notes", "confidence", "caveats", "mode"):
        if raw.get(key) is not None:
            out[key] = raw[key]
    table = chart_to_markdown_table(out)
    if table:
        out["table_markdown"] = table
    return out


def build_chart_result(
    *,
    ok: bool,
    chart: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
    mode: str = "catalog",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": bool(ok), "mode": mode}
    if ok and chart:
        norm = normalize_chart_spec(chart)
        if not norm:
            return {"ok": False, "mode": mode, "error": error or "Chart data was empty after normalization."}
        norm["mode"] = mode
        payload["chart"] = norm
        payload["table_markdown"] = norm.get("table_markdown") or ""
        return payload
    payload["error"] = error or "Could not build chart."
    return payload


def format_tool_observation(result: Dict[str, Any]) -> str:
    """String the agent sees from the compute_chart tool."""
    if not result.get("ok"):
        return (
            "compute_chart failed: "
            + str(result.get("error") or "unknown error")
            + "\nDo not invent chart values. Ask the user to clarify or use a different tool."
        )
    chart = result.get("chart") or {}
    table = result.get("table_markdown") or chart.get("table_markdown") or chart_to_markdown_table(chart)
    body = {
        "ok": True,
        "mode": result.get("mode") or chart.get("mode"),
        "chart": {k: v for k, v in chart.items() if k != "table_markdown"},
    }
    parts = [
        "CHART_SPEC_JSON:",
        json.dumps(body, ensure_ascii=False, indent=2),
    ]
    if table:
        parts.append("TABLE_MARKDOWN:")
        parts.append(table)
    parts.append(
        "In your final answer, include a short intro, then a ```chart fence containing ONLY the "
        "inner chart object with data as [{label, value}, ...] (flat numbers — never nested "
        "value:[{x,y}]). Close the fence with ``` then paste the markdown table. Do not change the numbers."
    )
    return "\n".join(parts)


def format_answer_from_chart(
    result: Dict[str, Any],
    *,
    intro: Optional[str] = None,
) -> str:
    """Deterministic assistant message: prose + chart fence + table."""
    if not result.get("ok"):
        return str(result.get("error") or "Could not build a chart from the available data.")
    chart = result.get("chart") or {}
    table = result.get("table_markdown") or chart.get("table_markdown") or chart_to_markdown_table(chart)
    title = str(chart.get("title") or "Chart")
    n = len(chart.get("data") or [])
    conf = str(chart.get("confidence") or "").strip()
    head = (intro or "").strip() or f"Here is a {chart.get('type', 'bar')} chart: **{title}** ({n} series)."
    if conf and conf != "parsed":
        head += f"\n\n_Data confidence: {conf}_"
    notes = chart.get("notes")
    if isinstance(notes, list) and notes:
        head += "\n\n" + "\n".join(f"- {n}" for n in notes if str(n).strip())
    elif isinstance(notes, str) and notes.strip():
        head += f"\n\n{notes.strip()}"
    fence_obj = {k: v for k, v in chart.items() if k != "table_markdown"}
    parts = [
        head,
        "",
        "```chart",
        json.dumps(fence_obj, ensure_ascii=False, indent=2),
        "```",
    ]
    if table:
        parts.extend(["", table])
    return "\n".join(parts)


def format_answer_from_charts(
    results: List[Dict[str, Any]],
    *,
    intro: Optional[str] = None,
) -> str:
    """Join several successful chart results into one assistant message."""
    ok_results = [r for r in results if r.get("ok") and r.get("chart")]
    if not ok_results:
        if results:
            return str(results[0].get("error") or "Could not build charts from the available data.")
        return "Could not build charts from the available data."
    if len(ok_results) == 1:
        return format_answer_from_chart(ok_results[0], intro=intro)

    head = (intro or "").strip() or f"Here are {len(ok_results)} charts from the provided data."
    parts: List[str] = [head]
    for i, result in enumerate(ok_results, start=1):
        chart = result.get("chart") or {}
        table = result.get("table_markdown") or chart.get("table_markdown") or chart_to_markdown_table(chart)
        title = str(chart.get("title") or f"Chart {i}")
        fence_obj = {k: v for k, v in chart.items() if k != "table_markdown"}
        parts.extend(
            [
                "",
                f"### {i}. {title}",
                "",
                "```chart",
                json.dumps(fence_obj, ensure_ascii=False, indent=2),
                "```",
            ]
        )
        if table:
            parts.extend(["", table])
    return "\n".join(parts)


def extract_chart_specs_from_markdown(content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Pull ```chart fences out of markdown.
    Returns (content_with_fences_replaced_by_placeholder_or_kept, charts).
    For export we strip fences and keep tables already in prose.
    """
    charts: List[Dict[str, Any]] = []

    def _repl(m: re.Match[str]) -> str:
        raw = m.group(1).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return m.group(0)
        norm = normalize_chart_spec(parsed if "data" in parsed else (parsed.get("chart") or parsed))
        if not norm:
            return m.group(0)
        charts.append(norm)
        # Keep a short marker so export still has a title cue; table usually follows.
        return f"**[Chart: {norm.get('title', 'Chart')}]**"

    cleaned = CHART_FENCE_RE.sub(_repl, content or "")
    return cleaned, charts


def infer_chart_type_hint(question: str) -> str:
    q = (question or "").lower()
    if re.search(r"\b(pie|donut|doughnut)\b", q):
        return "pie"
    if re.search(r"\b(line|trend|over time|time series|timeline)\b", q):
        return "line"
    if re.search(r"\b(bar|column|histogram)\b", q):
        return "bar"
    if re.search(r"\b(share|proportion|distribution|breakdown|percentage|percent)\b", q):
        return "pie"
    return "auto"


def is_chart_intent(question: str) -> bool:
    """True when the user is asking for a chart/visualization."""
    q = (question or "").strip().lower()
    if not q:
        return False
    if re.search(
        r"\b(charts?|graphs?|plots?|visualize|visuali[sz]e|pie|donuts?|doughnuts?|"
        r"heatmap|bar charts?|line charts?)\b",
        q,
    ):
        return True
    return bool(
        re.search(
            r"\b(show|draw|render|make|create|generate|build)\b.{0,48}\b(charts?|graphs?|plots?|pie|bars?)\b",
            q,
        )
    )


def wants_multiple_charts(question: str) -> bool:
    """True when the user asked for more than one chart."""
    q = (question or "").strip().lower()
    if re.search(r"\bcharts\b", q) or re.search(r"\b(graphs|plots)\b", q):
        return True
    if re.search(r"\bmultiple\b", q) and re.search(r"\b(chart|graph|plot|visuali[sz])\w*\b", q):
        return True
    return bool(re.search(r"\b(both|multiple|several)\b.{0,24}\bcharts?\b", q))
