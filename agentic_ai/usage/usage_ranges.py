"""Date-range presets for billing usage dashboards."""

from __future__ import annotations

from calendar import monthrange
from datetime import datetime, timedelta, timezone
from typing import Dict, Literal, Tuple

UsageRangePreset = Literal["1d", "7d", "30d", "mtd", "last_month"]

VALID_PRESETS: Tuple[UsageRangePreset, ...] = ("1d", "7d", "30d", "mtd", "last_month")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _day_start(dt: datetime) -> datetime:
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def _day_end(dt: datetime) -> datetime:
    return dt.replace(hour=23, minute=59, second=59, microsecond=0)


def _to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_label(start: datetime, end: datetime) -> str:
    s = start.strftime("%b %d")
    e = end.strftime("%b %d")
    if s == e:
        return s
    if start.year == end.year:
        return f"{start.strftime('%b %d')} - {end.strftime('%b %d')}"
    return f"{start.strftime('%b %d, %Y')} - {end.strftime('%b %d, %Y')}"


def resolve_usage_range(preset: str) -> Dict[str, str]:
    """Return start/end ISO bounds and a human label for the preset."""
    key = (preset or "7d").strip().lower()
    if key not in VALID_PRESETS:
        key = "7d"

    now = _utc_now()
    today = _day_start(now)

    if key == "1d":
        start = today
        end = _day_end(now)
    elif key == "7d":
        start = today - timedelta(days=6)
        end = _day_end(now)
    elif key == "30d":
        start = today - timedelta(days=29)
        end = _day_end(now)
    elif key == "mtd":
        start = today.replace(day=1)
        end = _day_end(now)
    else:  # last_month
        first_this_month = today.replace(day=1)
        last_month_end_day = first_this_month - timedelta(days=1)
        start = last_month_end_day.replace(day=1)
        end = last_month_end_day.replace(hour=23, minute=59, second=59, microsecond=0)

    return {
        "preset": key,
        "start": _to_iso(start),
        "end": _to_iso(end),
        "label": _format_label(start, end),
    }
