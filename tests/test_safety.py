"""Tests for the human-in-the-loop SafetyGate."""

from naviagent.safety import SafetyGate


def test_safe_click_does_not_trigger_approval():
    gate = SafetyGate(approval_callback=lambda r, a: False)
    decision = gate.check("click", {"selector": "#search-flights-btn"}, element_text="Search Flights")
    assert decision.requires_approval is False
    assert decision.approved is True
    assert gate.prompts_triggered == 0


def test_high_impact_clicks_trigger_approval():
    for label in ("Submit Ticket", "Book & Pay", "Send Message", "Delete"):
        gate = SafetyGate(approval_callback=lambda r, a: False)
        decision = gate.check("click", {"selector": "#action-btn"}, element_text=label)
        assert decision.requires_approval is True
        assert decision.approved is False
        assert gate.prompts_triggered == 1
        assert gate.prompts_denied == 1


def test_sensitive_input_triggers_approval():
    gate = SafetyGate(approval_callback=lambda r, a: True)
    decision = gate.check("type_text", {"selector": "#password", "text": "secret"})
    assert decision.requires_approval is True
    assert decision.approved is True
    assert gate.prompts_approved == 1


def test_domain_allowlist_blocks_unlisted_navigation():
    gate = SafetyGate(approval_callback=lambda r, a: False, allowed_domains=("127.0.0.1", "localhost"))
    ok = gate.check("open_page", {"url": "http://127.0.0.1:8765/index.html"})
    assert ok.requires_approval is False
    assert ok.approved is True

    blocked = gate.check("open_page", {"url": "https://example.com"})
    assert blocked.requires_approval is True
    assert blocked.approved is False
