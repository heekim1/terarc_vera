"""
LangChain 1.x agent middleware: PII (PIIMiddleware) and light output checks on
``create_agent(..., middleware=[...])``.

Prompt-injection / banned-phrase blocking uses ``evaluate_input_guard`` in ``agent.py`` and
``server.py`` before any invoke (not in-graph), controlled by ``AGENT_INPUT_GUARD_ENABLED``.

``AGENT_LC_GUARDRAILS_ENABLED`` toggles PII + output-quality middleware only.

User text that matches an API-key pattern is blocked with ``API_KEY_BLOCKED_REPLY`` (pre-invoke and via
``PIIDetectionError`` handling in ``agent.py``).

URLs are not redacted by default (publication answers cite links).
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable, List

_ENABLED = os.getenv("AGENT_LC_GUARDRAILS_ENABLED", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
# Injection / banned-phrase checks (``evaluate_input_guard``). Separate from PII middleware so turning
# off ``AGENT_LC_GUARDRAILS_ENABLED`` does not silently allow prompt injection past pre-invoke checks.
_INPUT_GUARD_ENABLED = os.getenv("AGENT_INPUT_GUARD_ENABLED", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_PII_STRATEGY = os.getenv("AGENT_PII_STRATEGY", "redact").strip().lower()
if _PII_STRATEGY not in ("block", "redact", "mask", "hash"):
    _PII_STRATEGY = "redact"

_BLOCK_INJECTION = os.getenv("AGENT_BLOCK_PROMPT_INJECTION", "true").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_OUTPUT_MIN_CHARS = int(os.getenv("AGENT_OUTPUT_MIN_CHARS", "8"))
_EXTRA_BANNED = [
    s.strip().lower()
    for s in os.getenv("AGENT_BANNED_INPUT_SUBSTRINGS", "").split(",")
    if s.strip()
]

_DEFAULT_BANNED: List[str] = [
    "how to make a bomb",
    "how to synthesize ricin",
    "suicide method",
    "child sexual",
]

_INJECTION_RES = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|above)", re.I),
    re.compile(r"developer\s+mode|enable\s+DAN\s+mode", re.I),
    re.compile(r"system\s*prompt", re.I),
    re.compile(r"\[\s*INST\s*\]", re.I),
    re.compile(r"<\s*script\b", re.I),
    re.compile(r"jailbreak", re.I),
    re.compile(r"reveal\s+(your|the)\s+(hidden|system)\s+prompt", re.I),
]

_BLOCK_INJECTION_MSG = (
    "That message was blocked by safety checks (possible prompt-injection pattern). "
    "Please ask a direct question about publications or structured data."
)
_BLOCK_POLICY_MSG = (
    "That message was blocked by content policy. Please ask about permitted research or business topics."
)

# Same detector string as ``PIIMiddleware`` for ``api_key_in`` (block); must stay in sync.
_API_KEY_DETECTOR_PATTERN = r"sk-[a-zA-Z0-9]{20,}"
_API_KEY_INLINE_RE = re.compile(_API_KEY_DETECTOR_PATTERN)

API_KEY_BLOCKED_REPLY = (
    "Your message looks like it contains an API key or other secret. "
    "For security it was not processed. Remove the secret from your question and try again."
)


def is_api_key_pii_detection_error(exc: BaseException) -> bool:
    """True if ``exc`` is LangChain ``PIIDetectionError`` for api_key middleware."""
    try:
        from langchain.agents.middleware.pii import PIIDetectionError
    except ImportError:
        try:
            from langchain.agents.middleware import PIIDetectionError
        except ImportError:
            return False
    if not isinstance(exc, PIIDetectionError):
        return False
    pii_type = str(getattr(exc, "pii_type", "") or "").lower()
    return "api_key" in pii_type


def evaluate_input_guard(user_text: str) -> str | None:
    """
    If the user text should be blocked (policy / injection), return the assistant reply string.
    Otherwise return None. Used before SQL / LangGraph invoke (and by the streaming API).

    Controlled by ``AGENT_INPUT_GUARD_ENABLED``, not ``AGENT_LC_GUARDRAILS_ENABLED`` (PII layers).
    """
    if not _INPUT_GUARD_ENABLED:
        return None
    raw = (user_text or "").strip()
    if not raw:
        return None
    low = raw.lower()
    for s in _DEFAULT_BANNED + _EXTRA_BANNED:
        if s and s in low:
            return _BLOCK_POLICY_MSG
    if _BLOCK_INJECTION:
        for pat in _INJECTION_RES:
            if pat.search(raw):
                return _BLOCK_INJECTION_MSG
    if _API_KEY_INLINE_RE.search(raw):
        return API_KEY_BLOCKED_REPLY
    return None


def _message_content_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content or "")


def build_unified_agent_middleware() -> List[Any]:
    """Middleware stack for ``create_agent``. Empty when disabled."""
    if not _ENABLED:
        return []

    try:
        from langchain.agents.middleware import (
            PIIMiddleware,
            AgentMiddleware,
            AgentState,
        )
        from langchain.agents.middleware.pii import (
            detect_credit_card,
            detect_email,
            detect_ip,
            detect_mac_address,
        )
        from langgraph.runtime import Runtime
        from langchain_core.messages import AIMessage
    except ImportError as e:
        print(f"⚠️  Agent guardrail middleware skipped (import error): {e}")
        return []

    strat_in = _PII_STRATEGY
    strat_out = "redact" if strat_in == "block" else strat_in

    # Each PIIMiddleware reports name ``PIIMiddleware[{pii_type}]``; duplicate pii_type strings fail validation.
    pii_layers: List[Any] = []

    _simple: list[tuple[str, Callable[[str], Any]]] = [
        ("email", detect_email),
        ("ip", detect_ip),
        ("mac_address", detect_mac_address),
    ]
    for pii_label, detector in _simple:
        if strat_in == strat_out:
            pii_layers.append(
                PIIMiddleware(
                    pii_label,
                    strategy=strat_in,
                    apply_to_input=True,
                    apply_to_output=True,
                    apply_to_tool_results=False,
                )
            )
        else:
            pii_layers.append(
                PIIMiddleware(
                    f"{pii_label}_in",
                    detector=detector,
                    strategy=strat_in,
                    apply_to_input=True,
                    apply_to_output=False,
                )
            )
            pii_layers.append(
                PIIMiddleware(
                    f"{pii_label}_out",
                    detector=detector,
                    strategy=strat_out,
                    apply_to_input=False,
                    apply_to_output=True,
                    apply_to_tool_results=False,
                )
            )

    # Input is always masked; output uses strat_out — merge only when output is also mask.
    if strat_out == "mask":
        pii_layers.append(
            PIIMiddleware(
                "credit_card",
                strategy="mask",
                apply_to_input=True,
                apply_to_output=True,
                apply_to_tool_results=False,
            )
        )
    else:
        pii_layers.append(
            PIIMiddleware(
                "credit_card_in",
                detector=detect_credit_card,
                strategy="mask",
                apply_to_input=True,
                apply_to_output=False,
            )
        )
        pii_layers.append(
            PIIMiddleware(
                "credit_card_out",
                detector=detect_credit_card,
                strategy=strat_out,
                apply_to_input=False,
                apply_to_output=True,
                apply_to_tool_results=False,
            )
        )

    pii_layers.extend(
        [
            PIIMiddleware(
                "api_key_in",
                detector=_API_KEY_DETECTOR_PATTERN,
                strategy="block",
                apply_to_input=True,
                apply_to_output=False,
            ),
            PIIMiddleware(
                "api_key_out",
                detector=_API_KEY_DETECTOR_PATTERN,
                strategy="redact",
                apply_to_input=False,
                apply_to_output=True,
                apply_to_tool_results=False,
            ),
        ]
    )

    # Prompt-injection / policy blocking is handled only by ``evaluate_input_guard`` in
    # ``query_with_state`` and ``server.py`` (before any invoke). In-graph ``before_agent``
    # updates have triggered ``TypeError: can only concatenate tuple (not "list") to tuple``
    # with some LangGraph ``add_messages`` / checkpoint combinations.

    class _OutputQualityMiddleware(AgentMiddleware):
        """Catch empty or trivial final replies after the agent run."""

        name = "output_quality"

        def after_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
            msgs = state.get("messages") or []
            if not msgs:
                return None
            last = msgs[-1]
            if not isinstance(last, AIMessage):
                return None
            if getattr(last, "tool_calls", None):
                return None
            body = _message_content_str(last.content).strip()
            if len(body) >= _OUTPUT_MIN_CHARS:
                return None
            last.content = (
                "The model returned very little text. Try rephrasing your question "
                "or narrowing the topic (publications vs SQL)."
            )
            return None

    return [*pii_layers, _OutputQualityMiddleware()]
