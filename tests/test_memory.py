"""Tests for the FailureMemory store."""

from pathlib import Path

from naviagent.memory import FailureMemory


def test_record_and_retrieve_hints(tmp_path: Path):
    mem_file = tmp_path / "failures.json"
    memory = FailureMemory(mem_file)
    memory.record_failure(
        task="Find flights from Mumbai to Delhi next Friday",
        error="Timeout waiting for #results",
        last_tool="click",
    )

    # Reload from disk to verify persistence
    reloaded = FailureMemory(mem_file)
    hints = reloaded.retrieve_hints("Search flights to Delhi")
    assert len(hints) == 1
    assert "Mumbai to Delhi" in hints[0]
    assert "read_page()" in hints[0]
