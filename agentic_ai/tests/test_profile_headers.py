"""Profile header UTF-8 encoding for non-Latin-1 display names."""

from __future__ import annotations

from server import _decode_profile_header_value


def test_decode_profile_header_ascii_passthrough() -> None:
    assert _decode_profile_header_value("Hee-Shin") == "Hee-Shin"


def test_decode_profile_header_utf8_encoded() -> None:
    assert _decode_profile_header_value("UTF-8''%E5%BC%A0%E4%B8%89") == "张三"


def test_decode_profile_header_utf8_case_insensitive_prefix() -> None:
    assert _decode_profile_header_value("utf-8''%E6%9D%8E%E5%9B%9B") == "李四"
