from pathlib import Path

from usage.llm_pricing import (
    attach_cost_estimate,
    clear_pricing_cache,
    estimate_cost_usd,
    lookup_rates,
    resolve_pricing_file,
)


def setup_function() -> None:
    clear_pricing_cache()


def teardown_function() -> None:
    clear_pricing_cache()


def test_default_file_exists_and_resolves():
    path = resolve_pricing_file()
    assert path is not None
    assert path.name in ("llm_pricing.default.json", "llm_pricing.json")
    assert path.is_file()


def test_haiku_cost():
    # 1M in @ $1 + 1M out @ $5 = $6 (from llm_pricing.default.json)
    assert estimate_cost_usd(1_000_000, 1_000_000, model="claude-haiku-4-5-20251001") == 6.0


def test_stack_id_resolves():
    rates = lookup_rates("anthropic:haiku", stack_id="anthropic:haiku")
    assert rates is not None


def test_unknown_model_none():
    assert estimate_cost_usd(100, 100, model="totally-unknown-llm-xyz") is None


def test_pricing_path_file(tmp_path: Path, monkeypatch):
    pricing = tmp_path / "custom_pricing.json"
    pricing.write_text(
        '{"my-local-model":{"input":10,"output":20}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_PRICING_PATH", str(pricing))
    clear_pricing_cache()
    assert estimate_cost_usd(1_000_000, 1_000_000, model="my-local-model") == 30.0
    # File replaces default table — haiku from default.json not present in custom file
    assert estimate_cost_usd(1_000_000, 0, model="claude-haiku-4-5-20251001") is None


def test_attach_cost_estimate():
    row = attach_cost_estimate(
        {
            "model": "gpt-4o-mini",
            "input_tokens": 1_000_000,
            "output_tokens": 0,
            "total_tokens": 1_000_000,
            "requests": 1,
            "llm_calls": 1,
        }
    )
    assert row["estimated_cost_usd"] == 0.15
    assert row["pricing_currency"] == "USD"
