"""Tests for chart_spec + compute_chart (catalog + attachments)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from charts.compute_chart import (
    compute_attachment_chart,
    compute_attachment_charts,
    compute_catalog_chart,
    compute_chart,
    compute_message_chart,
    infer_group_by,
    looks_like_catalog_chart_request,
    looks_like_inline_chart_data,
)
from charts.chart_spec import (
    apply_top_n,
    extract_chart_specs_from_markdown,
    format_answer_from_chart,
    format_answer_from_charts,
    is_chart_intent,
    normalize_chart_spec,
)
from chat.chat_export_render import message_content_to_html, message_content_to_plain


def test_pasted_csv_does_not_hit_catalog():
    csv = (
        "category,count\n"
        "Literature Synthesis,2100\n"
        "Clinical Trial Match,1200\n"
        "PDF Report Generation,600\n"
        "CRM Account Sync,300\n"
    )
    q = "create a pie chart from this data\n\n" + csv
    assert looks_like_inline_chart_data(q) is True
    assert looks_like_catalog_chart_request(q) is False

    def fake_catalog(_sql: str):
        return [("Autostarter", 2)]

    result = compute_chart(
        q,
        mode="auto",
        chart_hint="pie",
        fetch_rows=fake_catalog,
        message_text=q,
    )
    assert result["ok"] is True
    assert result["mode"] == "user_message"
    labels = {p["label"]: p["value"] for p in result["chart"]["data"]}
    assert labels["Literature Synthesis"] == 2100.0
    assert labels["CRM Account Sync"] == 300.0
    assert "Autostarter" not in labels


def test_apply_top_n_folds_other():
    pts = [{"label": f"c{i}", "value": 100 - i} for i in range(15)]
    out = apply_top_n(pts, n=5)
    assert len(out) == 6
    assert out[-1]["label"] == "Other"
    assert out[-1]["value"] == sum(100 - i for i in range(5, 15))


def test_infer_group_by():
    assert infer_group_by("pie chart by year") == "year"
    assert infer_group_by("documents by resource type") == "resource_type"
    assert infer_group_by("breakdown by category") == "category"


def test_compute_catalog_chart_counts(tmp_path: Path):
    db = tmp_path / "cat.sqlite"
    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE catalog_documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            content_type TEXT NOT NULL,
            year INTEGER,
            source TEXT,
            title TEXT,
            venue_type TEXT,
            resource_type TEXT,
            category TEXT,
            conference TEXT
        )
        """
    )
    rows = [
        ("a", "a.pdf", "poster_pdf", 2023, "ASCO", "A", "meeting", "Poster", "c1", "ASCO"),
        ("b", "b.pdf", "poster_pdf", 2024, "ASCO", "B", "meeting", "Poster", "c1", "ASCO"),
        ("c", "c.pdf", "publication_pdf", 2024, "Journal", "C", "journal", "Publication", "c2", None),
        ("d", "d.pdf", "publication_pdf", 2024, "Journal", "D", "journal", "Publication", "c2", None),
        ("e", "e.pdf", "flyer_pdf", 2024, "Internal", "E", "other", "Flyer", "c3", None),
    ]
    conn.executemany(
        "INSERT INTO catalog_documents VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()

    def fetch_rows(sql: str):
        c = sqlite3.connect(db)
        try:
            return list(c.execute(sql).fetchall())
        finally:
            c.close()

    result = compute_catalog_chart(
        "pie chart of documents by resource_type",
        fetch_rows=fetch_rows,
        chart_hint="pie",
    )
    assert result["ok"] is True
    chart = result["chart"]
    assert chart["type"] == "pie"
    by_label = {p["label"]: p["value"] for p in chart["data"]}
    assert by_label["Poster"] == 2
    assert by_label["Publication"] == 2
    assert by_label["Flyer"] == 1
    assert "ROW_COUNT_VERIFIED: 5" in " ".join(chart["notes"])

    answer = format_answer_from_chart(result)
    assert "```chart" in answer
    assert "| resource_type |" in answer or "| label |" in answer or "count" in answer.lower()

    year_result = compute_catalog_chart(
        "line chart of documents by year",
        fetch_rows=fetch_rows,
    )
    assert year_result["ok"]
    assert year_result["chart"]["type"] == "line"
    years = [p["label"] for p in year_result["chart"]["data"]]
    assert years == ["2023", "2024"]


def test_compute_attachment_chart_csv():
    block = (
        "The user attached the following document(s).\n\n---\n"
        "### arms.csv\n"
        "arm,count\n"
        "Arm A,120\n"
        "Arm B,80\n"
        "Arm C,40\n"
    )
    result = compute_attachment_chart("pie chart of patients by arm", block)
    assert result["ok"] is True
    assert result["mode"] == "user_attachment"
    data = {p["label"]: p["value"] for p in result["chart"]["data"]}
    assert data["Arm A"] == 120
    assert data["Arm B"] == 80
    assert data["Arm C"] == 40
    assert result["chart"]["confidence"] == "parsed"


def test_compute_attachment_chart_prose():
    block = "### notes.txt\nORR Arm A: 42%\nORR Arm B: 31%\nPFS months: 14.5\n"
    result = compute_attachment_chart("bar chart of the metrics", block)
    assert result["ok"] is True
    assert result["chart"]["confidence"] == "extracted"
    assert len(result["chart"]["data"]) >= 2


def test_compute_message_chart_from_report_prose():
    report = """
Q3 Pipeline Performance Report
literature synthesis made up the bulk of activity with 6,800 requests,
followed by clinical trial status lookups at 4,100 queries, report generation tasks at 2,100,
and CRM data syncs rounding out the rest with 1,200 requests.
Regarding BD team adoption: week 1 recorded 120 active users, growing to 280 users in week 2,
450 users in week 3, and reaching a peak of 620 active users by week 4.
"""
    line = compute_message_chart(
        report + "\nPlease make a line chart of BD team active users by week.",
        message_text=report,
    )
    assert line["ok"]
    assert line["chart"]["type"] == "line"
    assert [p["label"] for p in line["chart"]["data"]] == [
        "Week 1",
        "Week 2",
        "Week 3",
        "Week 4",
    ]
    assert [p["value"] for p in line["chart"]["data"]] == [120.0, 280.0, 450.0, 620.0]

    pie = compute_message_chart(
        report + "\nPlease make a pie chart of query categories.",
        message_text=report,
    )
    assert pie["ok"]
    assert pie["chart"]["type"] == "pie"
    labels = {p["label"]: p["value"] for p in pie["chart"]["data"]}
    assert labels["literature synthesis"] == 6800.0
    assert labels["clinical trial status"] == 4100.0
    assert any("CRM" in k or "sync" in k.lower() for k in labels)


def test_attachment_log_format_multiple_charts():
    block = (
        "### metrics.log\n"
        "- Literature Synthesis (rag_lit_search): 2,100 queries | Avg Latency: 1.42s\n"
        "- Clinical Trial Match (trial_match_v2): 1,200 queries | Avg Latency: 2.85s\n"
        "- Automated PDF Report Gen (pdf_gen_agent): 600 queries\n"
        "- CRM Account Sync (salesforce_mcp): 300 queries\n"
        "Week 1: 140 active reps\n"
        "Week 2: 290 active reps\n"
        "Week 3: 480 active reps\n"
        "Week 4: 650 active reps\n"
    )
    results = compute_attachment_charts("create multiple charts", block)
    ok = [r for r in results if r.get("ok")]
    assert len(ok) >= 2
    types = {r["chart"]["type"] for r in ok}
    assert "pie" in types
    assert "line" in types

    block = (
        "### test_chart1.txt\n"
        "literature synthesis made up the bulk of activity with 6,800 requests,\n"
        "followed by clinical trial status lookups at 4,100 queries, report generation tasks at 2,100,\n"
        "and CRM data syncs rounding out the rest with 1,200 requests.\n"
        "week 1 recorded 120 active users, growing to 280 users in week 2,\n"
        "450 users in week 3, and reaching a peak of 620 active users by week 4.\n"
    )
    results = compute_attachment_charts("create charts", block)
    ok = [r for r in results if r.get("ok")]
    assert len(ok) >= 2
    types = {r["chart"]["type"] for r in ok}
    assert "pie" in types
    assert "line" in types
    answer = format_answer_from_charts(ok)
    assert answer.count("```chart") >= 2


def test_normalize_nested_xy_series():
    nested = {
        "type": "line",
        "title": "BD",
        "data": [
            {
                "label": "Active Users",
                "value": [
                    {"x": "Week 1", "y": 120},
                    {"x": "Week 2", "y": 280},
                ],
            }
        ],
    }
    norm = normalize_chart_spec(nested)
    assert norm is not None
    assert norm["data"] == [
        {"label": "Week 1", "value": 120.0},
        {"label": "Week 2", "value": 280.0},
    ]


def test_normalize_and_extract_fence():
    spec = normalize_chart_spec(
        {
            "type": "bar",
            "title": "T",
            "data": [{"label": "x", "value": 1}, {"label": "y", "value": 2}],
        }
    )
    assert spec is not None
    md = format_answer_from_chart({"ok": True, "chart": spec, "table_markdown": spec["table_markdown"]})
    cleaned, charts = extract_chart_specs_from_markdown(md)
    assert len(charts) == 1
    assert charts[0]["title"] == "T"
    assert "```chart" not in cleaned
    html_out = message_content_to_html(md)
    assert "Chart: T" in html_out or "T" in html_out
    plain = message_content_to_plain(md)
    assert "x" in plain and "1" in plain
