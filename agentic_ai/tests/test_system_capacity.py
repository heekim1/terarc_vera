"""Capacity alerts for hosted single-tenant monitoring."""

from __future__ import annotations

from system_capacity import build_capacity_alerts


def test_chroma_vs_ram_warning(monkeypatch):
    monkeypatch.setenv("CHROMA_TO_RAM_WARN_RATIO", "0.5")
    monkeypatch.setenv("CHROMA_TO_RAM_CRITICAL_RATIO", "0.8")
    monkeypatch.setenv("SYSTEM_MEMORY_WARN_PERCENT", "99")
    monkeypatch.setenv("SYSTEM_DISK_WARN_PERCENT", "99")

    memory = {
        "total_bytes": 10_000_000_000,
        "available_bytes": 6_000_000_000,
        "used_bytes": 4_000_000_000,
        "used_percent": 40.0,
    }
    disk_block = {
        "disk": {"used_percent": 20.0, "free_bytes": 50_000_000_000},
        "chroma": {"total_bytes": 6_000_000_000},  # 60% of RAM
    }
    alerts = build_capacity_alerts(memory, disk_block)
    codes = {a["code"] for a in alerts}
    assert "chroma_vs_ram_warning" in codes
    assert "chroma_vs_ram_critical" not in codes


def test_memory_critical(monkeypatch):
    monkeypatch.setenv("SYSTEM_MEMORY_CRITICAL_PERCENT", "90")
    monkeypatch.setenv("CHROMA_TO_RAM_WARN_RATIO", "0.99")
    monkeypatch.setenv("SYSTEM_DISK_WARN_PERCENT", "99")

    memory = {
        "total_bytes": 8_000_000_000,
        "available_bytes": 400_000_000,
        "used_bytes": 7_600_000_000,
        "used_percent": 95.0,
    }
    disk_block = {
        "disk": {"used_percent": 10.0, "free_bytes": 100_000_000_000},
        "chroma": {"total_bytes": 100_000_000},
    }
    alerts = build_capacity_alerts(memory, disk_block)
    assert any(a["code"] == "memory_critical" and a["level"] == "critical" for a in alerts)
