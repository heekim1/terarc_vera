"""Track LLM token usage for query/answer turns (Anthropic billing-aligned)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


def _estimate_text_tokens(text: str) -> int:
    """Approximate token count for plain text (no network required)."""
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _anthropic_billed_input_tokens(usage: Dict[str, Any]) -> int:
    """Match Anthropic/LangChain billing: base input + cache read + cache creation."""
    base = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_creation = int(usage.get("cache_creation_input_tokens") or 0)
    nested = usage.get("cache_creation")
    specific_creation = 0
    if isinstance(nested, dict):
        specific_creation = int(nested.get("ephemeral_5m_input_tokens") or 0) + int(
            nested.get("ephemeral_1h_input_tokens") or 0
        )
    if specific_creation > 0:
        cache_creation = 0
    return base + cache_read + cache_creation + specific_creation


def _parse_llm_output_usage(llm_output: Optional[Dict[str, Any]]) -> tuple[int, int, int]:
    if not llm_output:
        return 0, 0, 0

    usage = llm_output.get("usage")
    if isinstance(usage, dict) and (
        "cache_read_input_tokens" in usage
        or "cache_creation_input_tokens" in usage
        or isinstance(usage.get("cache_creation"), dict)
    ):
        inp = _anthropic_billed_input_tokens(usage)
        out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        return inp, out, inp + out

    token_usage = llm_output.get("token_usage") or usage
    if not isinstance(token_usage, dict):
        token_usage = llm_output if isinstance(llm_output, dict) else {}
    inp = int(
        token_usage.get("prompt_tokens")
        or token_usage.get("input_tokens")
        or token_usage.get("prompt_token_count")
        or 0
    )
    out = int(
        token_usage.get("completion_tokens")
        or token_usage.get("output_tokens")
        or token_usage.get("completion_token_count")
        or 0
    )
    total = int(token_usage.get("total_tokens") or token_usage.get("total_token_count") or 0)
    if not total:
        total = inp + out
    return inp, out, total


def _parse_message_usage(message: Any) -> tuple[int, int, int]:
    meta = getattr(message, "usage_metadata", None)
    if not isinstance(meta, dict):
        response_meta = getattr(message, "response_metadata", None) or {}
        if isinstance(response_meta, dict):
            meta = response_meta.get("usage") or response_meta.get("token_usage")
    if not isinstance(meta, dict):
        return 0, 0, 0
    inp = int(meta.get("input_tokens") or meta.get("prompt_tokens") or 0)
    out = int(meta.get("output_tokens") or meta.get("completion_tokens") or 0)
    total = int(meta.get("total_tokens") or 0)
    if not total:
        total = inp + out
    return inp, out, total


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    query_tokens: int = 0
    answer_tokens: int = 0
    llm_calls: int = 0

    def add(self, input_tokens: int, output_tokens: int, total_tokens: int = 0) -> None:
        inp = max(0, int(input_tokens or 0))
        out = max(0, int(output_tokens or 0))
        total = max(0, int(total_tokens or 0)) or (inp + out)
        if inp == 0 and out == 0 and total == 0:
            return
        self.input_tokens += inp
        self.output_tokens += out
        self.total_tokens += total
        self.llm_calls += 1

    def set_query_answer(self, query: str, answer: str) -> None:
        self.query_tokens = _estimate_text_tokens(query or "")
        self.answer_tokens = _estimate_text_tokens(answer or "")

    def to_dict(self) -> Dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "query_tokens": self.query_tokens,
            "answer_tokens": self.answer_tokens,
            "llm_calls": self.llm_calls,
        }


class _TokenUsageCallback(BaseCallbackHandler):
    def __init__(self, usage: TokenUsage) -> None:
        super().__init__()
        self._usage = usage

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        # Prefer LangChain-normalized AIMessage.usage_metadata (includes Anthropic cache tokens).
        counted = False
        for gen_list in response.generations or []:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if msg is None:
                    continue
                mi, mo, mt = _parse_message_usage(msg)
                if mi or mo or mt:
                    self._usage.add(mi, mo, mt)
                    counted = True
        if counted:
            return

        inp, out, total = _parse_llm_output_usage(response.llm_output)
        if inp or out or total:
            self._usage.add(inp, out, total)


class TokenUsageTracker:
    """Accumulates provider-reported LLM usage (one count per API call)."""

    def __init__(self) -> None:
        self.usage = TokenUsage()
        self._callback = _TokenUsageCallback(self.usage)

    @property
    def callback(self) -> BaseCallbackHandler:
        return self._callback

    def callbacks(self, *extra: BaseCallbackHandler) -> List[BaseCallbackHandler]:
        return [self._callback, *extra]

    def record_query_answer(self, query: str, answer: str) -> None:
        self.usage.set_query_answer(query, answer)

    def to_dict(self) -> Dict[str, int]:
        return self.usage.to_dict()
