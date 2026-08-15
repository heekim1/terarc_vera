"""Tests for usage range presets."""

from datetime import datetime, timezone

from usage.usage_ranges import resolve_usage_range


def test_resolve_1d_label(monkeypatch):
    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 6, 8, 15, 30, tzinfo=timezone.utc)

    import usage.usage_ranges as mod

    monkeypatch.setattr(mod, "_utc_now", lambda: FakeDT.now(timezone.utc))
    out = resolve_usage_range("1d")
    assert out["preset"] == "1d"
    assert out["label"] == "Jun 08"
    assert out["start"].startswith("2026-06-08T00:00:00")


def test_invalid_preset_falls_back_to_7d():
    out = resolve_usage_range("invalid")
    assert out["preset"] == "7d"
