"""Hosted single-tenant capacity: RAM, disk, Chroma index size, and alerts."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _app_dir() -> Path:
    return Path(__file__).resolve().parent


def _data_roots() -> Dict[str, Path]:
    """Logical data mounts (may share one parent host volume)."""
    app = _app_dir()
    from model_registry import chroma_base_dir
    from corpus.resources_layout import resolve_resources_root

    resources = resolve_resources_root()
    chroma = chroma_base_dir(str(app))
    catalog = Path(os.getenv("CATALOG_DIR") or str(app / "Catalog"))
    auth = Path(os.getenv("AUTH_DB_PATH") or str(app / "Auth" / "auth.sqlite")).parent
    chat = Path(os.getenv("CHAT_ROOMS_ROOT") or str(app / "chat_rooms"))
    return {
        "resources": Path(resources) if resources else app / "resources",
        "chroma_db": Path(chroma),
        "catalog": catalog,
        "auth": auth,
        "chat_rooms": chat,
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return int(path.stat().st_size)
        except OSError:
            return 0
    total = 0
    try:
        for root, _dirs, files in os.walk(path, followlinks=False):
            for name in files:
                fp = Path(root) / name
                try:
                    total += int(fp.stat().st_size)
                except OSError:
                    continue
    except OSError:
        return total
    return total


def _linux_meminfo() -> Optional[Tuple[int, int, int]]:
    """Return (total, available, used) bytes from /proc/meminfo."""
    path = Path("/proc/meminfo")
    if not path.is_file():
        return None
    vals: Dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
            if m:
                vals[m.group(1)] = int(m.group(2)) * 1024
    except OSError:
        return None
    total = vals.get("MemTotal")
    if not total:
        return None
    available = vals.get("MemAvailable")
    if available is None:
        free = vals.get("MemFree", 0)
        buffers = vals.get("Buffers", 0)
        cached = vals.get("Cached", 0)
        available = free + buffers + cached
    used = max(0, total - available)
    return total, available, used


def _darwin_memory() -> Optional[Tuple[int, int, int]]:
    """Approx (total, available, used) on macOS via sysctl + vm_stat."""
    try:
        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    page_size = 4096
    try:
        page_size = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    free_pages = 0
    inactive_pages = 0
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for line in out.splitlines():
            if "Pages free" in line:
                free_pages = int(line.split(":")[-1].strip().rstrip("."))
            elif "Pages inactive" in line:
                inactive_pages = int(line.split(":")[-1].strip().rstrip("."))
    except (OSError, subprocess.CalledProcessError, ValueError):
        available = max(0, total // 4)
        return total, available, max(0, total - available)
    available = (free_pages + inactive_pages) * page_size
    used = max(0, total - available)
    return total, available, used


def _process_rss_bytes() -> Optional[int]:
    status = Path("/proc/self/status")
    if status.is_file():
        try:
            for line in status.read_text().splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    return int(parts[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            return rss
        return rss * 1024
    except Exception:
        return None


def memory_snapshot() -> Dict[str, Any]:
    triple: Optional[Tuple[int, int, int]] = None
    if platform.system() == "Linux":
        triple = _linux_meminfo()
    elif platform.system() == "Darwin":
        triple = _darwin_memory()
    else:
        triple = _linux_meminfo() or _darwin_memory()

    process_rss = _process_rss_bytes()
    if not triple:
        return {
            "total_bytes": None,
            "available_bytes": None,
            "used_bytes": None,
            "used_percent": None,
            "process_rss_bytes": process_rss,
        }
    total, available, used = triple
    used_percent = round(100.0 * used / total, 1) if total else None
    return {
        "total_bytes": total,
        "available_bytes": available,
        "used_bytes": used,
        "used_percent": used_percent,
        "process_rss_bytes": process_rss,
    }


def _chroma_profile_sizes(chroma_root: Path) -> List[Dict[str, Any]]:
    profiles: List[Dict[str, Any]] = []
    if not chroma_root.is_dir():
        return profiles
    for child in sorted(chroma_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name == "openai":
            nested = [p for p in child.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if nested:
                for p in sorted(nested):
                    profiles.append(
                        {
                            "id": f"openai/{p.name}",
                            "path": str(p),
                            "bytes": _dir_size_bytes(p),
                        }
                    )
                continue
        profiles.append(
            {
                "id": child.name,
                "path": str(child),
                "bytes": _dir_size_bytes(child),
            }
        )
    return profiles


def disk_and_corpus_snapshot() -> Dict[str, Any]:
    roots = _data_roots()
    path_sizes = {name: _dir_size_bytes(path) for name, path in roots.items()}
    chroma_profiles = _chroma_profile_sizes(roots["chroma_db"])
    chroma_total = path_sizes.get("chroma_db", 0) or sum(p["bytes"] for p in chroma_profiles)

    probe = roots["chroma_db"] if roots["chroma_db"].exists() else _app_dir()
    try:
        usage = shutil.disk_usage(str(probe))
        disk = {
            "path": str(probe.resolve() if probe.exists() else probe),
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
            "used_percent": round(100.0 * usage.used / usage.total, 1) if usage.total else None,
        }
    except OSError:
        disk = {
            "path": str(probe),
            "total_bytes": None,
            "used_bytes": None,
            "free_bytes": None,
            "used_percent": None,
        }

    return {
        "disk": disk,
        "paths": {
            name: {"path": str(path), "bytes": path_sizes[name]}
            for name, path in roots.items()
        },
        "chroma": {
            "total_bytes": chroma_total,
            "profiles": chroma_profiles,
        },
    }


def build_capacity_alerts(
    memory: Dict[str, Any],
    disk_block: Dict[str, Any],
) -> List[Dict[str, str]]:
    """
    Alert when host RAM / disk pressure is high, or Chroma index grows toward RAM.

    Env (defaults):
      SYSTEM_MEMORY_WARN_PERCENT=80
      SYSTEM_MEMORY_CRITICAL_PERCENT=90
      SYSTEM_DISK_WARN_PERCENT=80
      SYSTEM_DISK_CRITICAL_PERCENT=90
      CHROMA_TO_RAM_WARN_RATIO=0.5
      CHROMA_TO_RAM_CRITICAL_RATIO=0.8
    """
    mem_warn = _env_float("SYSTEM_MEMORY_WARN_PERCENT", 80.0)
    mem_crit = _env_float("SYSTEM_MEMORY_CRITICAL_PERCENT", 90.0)
    disk_warn = _env_float("SYSTEM_DISK_WARN_PERCENT", 80.0)
    disk_crit = _env_float("SYSTEM_DISK_CRITICAL_PERCENT", 90.0)
    chroma_warn = _env_float("CHROMA_TO_RAM_WARN_RATIO", 0.5)
    chroma_crit = _env_float("CHROMA_TO_RAM_CRITICAL_RATIO", 0.8)

    alerts: List[Dict[str, str]] = []
    used_pct = memory.get("used_percent")
    if isinstance(used_pct, (int, float)):
        if used_pct >= mem_crit:
            alerts.append(
                {
                    "level": "critical",
                    "code": "memory_critical",
                    "message": f"System memory is {used_pct}% used (critical ≥ {mem_crit}%).",
                }
            )
        elif used_pct >= mem_warn:
            alerts.append(
                {
                    "level": "warning",
                    "code": "memory_warning",
                    "message": f"System memory is {used_pct}% used (warning ≥ {mem_warn}%).",
                }
            )

    disk = disk_block.get("disk") or {}
    disk_pct = disk.get("used_percent")
    if isinstance(disk_pct, (int, float)):
        if disk_pct >= disk_crit:
            alerts.append(
                {
                    "level": "critical",
                    "code": "disk_critical",
                    "message": f"Data volume disk is {disk_pct}% used (critical ≥ {disk_crit}%).",
                }
            )
        elif disk_pct >= disk_warn:
            alerts.append(
                {
                    "level": "warning",
                    "code": "disk_warning",
                    "message": f"Data volume disk is {disk_pct}% used (warning ≥ {disk_warn}%).",
                }
            )

    chroma_bytes = int((disk_block.get("chroma") or {}).get("total_bytes") or 0)
    total_ram = memory.get("total_bytes")
    available_ram = memory.get("available_bytes")
    if chroma_bytes and isinstance(total_ram, int) and total_ram > 0:
        ratio = chroma_bytes / total_ram
        if ratio >= chroma_crit:
            alerts.append(
                {
                    "level": "critical",
                    "code": "chroma_vs_ram_critical",
                    "message": (
                        f"Chroma index is {ratio:.0%} of system RAM "
                        f"(critical ≥ {chroma_crit:.0%}). Search may thrash; scale memory or prune corpus."
                    ),
                }
            )
        elif ratio >= chroma_warn:
            alerts.append(
                {
                    "level": "warning",
                    "code": "chroma_vs_ram_warning",
                    "message": (
                        f"Chroma index is {ratio:.0%} of system RAM "
                        f"(warning ≥ {chroma_warn:.0%}). Plan more RAM before further ingest."
                    ),
                }
            )
        if isinstance(available_ram, int) and chroma_bytes > available_ram:
            alerts.append(
                {
                    "level": "critical",
                    "code": "chroma_exceeds_available_ram",
                    "message": (
                        "Chroma index is larger than currently available RAM; "
                        "queries may stall under memory pressure."
                    ),
                }
            )

    free_disk = disk.get("free_bytes")
    if isinstance(free_disk, int) and chroma_bytes and free_disk < chroma_bytes * 0.1:
        alerts.append(
            {
                "level": "warning",
                "code": "disk_headroom_low",
                "message": "Free disk is under 10% of Chroma index size; leave headroom for ingest compaction.",
            }
        )

    order = {"critical": 0, "warning": 1}
    alerts.sort(key=lambda a: order.get(a.get("level", ""), 9))
    return alerts


def system_capacity_report() -> Dict[str, Any]:
    memory = memory_snapshot()
    disk_block = disk_and_corpus_snapshot()
    alerts = build_capacity_alerts(memory, disk_block)
    return {
        "memory": memory,
        **disk_block,
        "alerts": alerts,
        "thresholds": {
            "memory_warn_percent": _env_float("SYSTEM_MEMORY_WARN_PERCENT", 80.0),
            "memory_critical_percent": _env_float("SYSTEM_MEMORY_CRITICAL_PERCENT", 90.0),
            "disk_warn_percent": _env_float("SYSTEM_DISK_WARN_PERCENT", 80.0),
            "disk_critical_percent": _env_float("SYSTEM_DISK_CRITICAL_PERCENT", 90.0),
            "chroma_to_ram_warn_ratio": _env_float("CHROMA_TO_RAM_WARN_RATIO", 0.5),
            "chroma_to_ram_critical_ratio": _env_float("CHROMA_TO_RAM_CRITICAL_RATIO", 0.8),
        },
    }
