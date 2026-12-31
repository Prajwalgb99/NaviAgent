"""Tests for multi-provider (Gemini / Groq) selection and tool schema generation."""

import pytest

from naviagent.agent import build_openai_tools, resolve_provider
from naviagent.config import Settings


def test_resolve_provider_auto_prefers_groq_when_set():
    s = Settings(gemini_api_key="gem", groq_api_key="gsk_123", provider="auto")
    assert resolve_provider(s) == "groq"


def test_resolve_provider_explicit_gemini_and_missing_key():
    s = Settings(gemini_api_key="gem", groq_api_key="gsk_123", provider="gemini")
    assert resolve_provider(s) == "gemini"

    with pytest.raises(ValueError):
        resolve_provider(Settings(gemini_api_key="", groq_api_key="", provider="auto"))


def test_build_openai_tools_schema():
    tools = build_openai_tools()
    names = [t["function"]["name"] for t in tools]
    assert "open_page" in names
    assert "read_page" in names
    assert "click" in names
    assert "type_text" in names
