"""Tests for NaviAgent Studio web state and approval flow."""

import threading

from naviagent.web import _RunState


def test_run_state_approval_flow():
    state = _RunState(run_id="r1", task="Submit ticket")
    result = {}

    def ask():
        result["approved"] = state.request_approval("Submit clicked", {"tool": "click"})

    t = threading.Thread(target=ask)
    t.start()

    # Wait briefly for awaiting_approval
    while state.status != "awaiting_approval":
        pass

    assert state.pending_approval is not None
    state.resolve_approval(True)
    t.join(timeout=2)
    assert result["approved"] is True
    assert state.status == "running"
