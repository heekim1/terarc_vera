"""Estimate USD cost from token usage by chat model.

Rates are USD per 1M tokens (input / output), loaded from a JSON file (not ``.env``).

Load order (first existing file wins):
  1. ``LLM_PRICING_PATH`` if set and the file exists
  2. ``agentic_ai/usage/llm_pricing.json`` (site override; gitignored)
  3. ``agentic_ai/llm_pricing.json`` (legacy site override; gitignored)
  4. ``agentic_ai/usage/llm_pricing.default.json`` (shipped defaults)

Stack ids like ``anthropic:sonnet`` resolve to the stack's ``chat_model`` via model_registry.
"""

from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent
_APP_DIR = _PACKAGE_DIR.parent
_DEFAULT_PRICING_FILE = _PACKAGE_DIR / "llm_pricing.default.json"
_SITE_PRICING_FILE = _PACKAGE_DIR / "llm_pricing.json"
_LEGACY_SITE_PRICING_FILE = _APP_DIR / "llm_pricing.json"

# Last-resort rates if no JSON file can be loaded.
_FALLBACK_RATES_USD_PER_M: Dict[str, Tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "gpt-4o-mini": (0.15, 0.6),
}


def _normalize_model_key(model: Optional[str]) -> str:
    return (model or "").strip().lower()


def _parse_rates_object(data: Any) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    if not isinstance(data, dict):
        return out
    for key, val in data.items():
        if str(key).startswith("_"):
            continue
        if not isinstance(val, dict):
            continue
        try:
            if "input" in val:
                inp = float(val["input"])
            elif "input_per_mton" in val:
                inp = float(val["input_per_mton"])
            else:
                continue
            if "output" in val:
                outp = float(val["output"])
            elif "output_per_mton" in val:
                outp = float(val["output_per_mton"])
            else:
                continue
        except (TypeError, ValueError):
            continue
        out[_normalize_model_key(str(key))] = (inp, outp)
    return out


def _load_rates_from_file(path: Path) -> Dict[str, Tuple[float, float]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load LLM pricing file %s: %s", path, exc)
        return {}
    rates = _parse_rates_object(data)
    if rates:
        logger.info("Loaded %d LLM pricing rows from %s", len(rates), path)
    return rates


def resolve_pricing_file() -> Optional[Path]:
    """Return the pricing JSON path that should be used, if any exists."""
    explicit = (os.getenv("LLM_PRICING_PATH") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p
        logger.warning("LLM_PRICING_PATH set but file missing: %s", p)
    if _SITE_PRICING_FILE.is_file():
        return _SITE_PRICING_FILE
    if _LEGACY_SITE_PRICING_FILE.is_file():
        return _LEGACY_SITE_PRICING_FILE
    if _DEFAULT_PRICING_FILE.is_file():
        return _DEFAULT_PRICING_FILE
    return None


@lru_cache(maxsize=1)
def _cached_rate_table() -> Tuple[Tuple[str, Tuple[float, float]], ...]:
    """Immutable snapshot for process lifetime; call ``clear_pricing_cache`` after file edits."""
    rates: Dict[str, Tuple[float, float]] = dict(_FALLBACK_RATES_USD_PER_M)
    path = resolve_pricing_file()
    if path is not None:
        loaded = _load_rates_from_file(path)
        if loaded:
            rates = loaded  # file replaces fallback table
    return tuple(sorted(rates.items()))


def clear_pricing_cache() -> None:
    _cached_rate_table.cache_clear()


def rate_table() -> Dict[str, Tuple[float, float]]:
    return dict(_cached_rate_table())


def _resolve_chat_model(model: Optional[str], stack_id: Optional[str] = None) -> str:
    """Prefer explicit chat model; else map stack_id → chat_model."""
    m = (model or "").strip()
    if m and not m.startswith(("anthropic:", "openai:", "google:")):
        return m
    sid = (stack_id or m or "").strip()
    if not sid:
        return m
    try:
        from model_registry import STACK_BY_ID

        stack = STACK_BY_ID.get(sid)
        if stack:
            return stack.chat_model
    except Exception:
        pass
    return m or sid


def lookup_rates(
    model: Optional[str],
    *,
    stack_id: Optional[str] = None,
) -> Optional[Tuple[float, float]]:
    """Return (input_usd_per_1m, output_usd_per_1m) or None if unknown."""
    rates = rate_table()
    chat = _resolve_chat_model(model, stack_id)
    keys = [
        _normalize_model_key(chat),
        _normalize_model_key(model),
        _normalize_model_key(stack_id),
    ]
    for key in keys:
        if not key or key == "unknown":
            continue
        if key in rates:
            return rates[key]
    for key in keys:
        if not key:
            continue
        for known, pair in rates.items():
            if key.startswith(known) or known.startswith(key):
                return pair
        short = re.sub(r"-\d{8}$", "", key)
        if short in rates:
            return rates[short]
    return None


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    *,
    model: Optional[str] = None,
    stack_id: Optional[str] = None,
) -> Optional[float]:
    rates = lookup_rates(model, stack_id=stack_id)
    if rates is None:
        return None
    inp_rate, out_rate = rates
    cost = (max(0, int(input_tokens)) / 1_000_000.0) * inp_rate + (
        max(0, int(output_tokens)) / 1_000_000.0
    ) * out_rate
    return round(cost, 6)


def attach_cost_estimate(row: Dict[str, Any]) -> Dict[str, Any]:
    """Add estimated_cost_usd (+ rate metadata) onto a usage aggregation row."""
    cost = estimate_cost_usd(
        int(row.get("input_tokens") or 0),
        int(row.get("output_tokens") or 0),
        model=str(row.get("model") or "") or None,
        stack_id=str(row.get("stack_id") or "") or None,
    )
    out = dict(row)
    out["estimated_cost_usd"] = cost
    rates = lookup_rates(out.get("model"), stack_id=out.get("stack_id"))
    if rates:
        out["pricing_input_per_mtok"] = rates[0]
        out["pricing_output_per_mtok"] = rates[1]
        out["pricing_currency"] = "USD"
    else:
        out["pricing_input_per_mtok"] = None
        out["pricing_output_per_mtok"] = None
        out["pricing_currency"] = "USD"
    return out


def sum_estimated_costs(rows: list) -> Optional[float]:
    total = 0.0
    any_priced = False
    for row in rows:
        c = row.get("estimated_cost_usd")
        if c is None:
            continue
        any_priced = True
        total += float(c)
    return round(total, 6) if any_priced else None
