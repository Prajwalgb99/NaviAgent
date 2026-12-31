"""Structured JSONL step logger and run summary for NaviAgent (Week 3)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class StepRecord:
    step: int
    timestamp: str
    tool: str
    args: dict[str, Any]
    requires_approval: bool
    approved: bool
    result_summary: str
    duration_ms: float
    error: str | None = None


@dataclass
class RunLog:
    run_id: str
    task: str
    success: bool
    answer: str
    steps_taken: int
    duration_sec: float
    approvals_triggered: int
    approvals_approved: int
    approvals_denied: int
    steps: list[StepRecord] = field(default_factory=list)
    error: str | None = None


class StepLogger:
    """Writes per-step JSONL logs and run summaries to disk."""

    def __init__(self, logs_dir: Path | str = "logs", run_id: str | None = None) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.log_file = self.logs_dir / f"{self.run_id}.jsonl"
        self.steps: list[StepRecord] = []
        self._start_time = time.perf_counter()

    def log_step(
        self,
        step: int,
        tool: str,
        args: dict[str, Any],
        requires_approval: bool,
        approved: bool,
        result_summary: str,
        duration_ms: float,
        error: str | None = None,
    ) -> StepRecord:
        record = StepRecord(
            step=step,
            timestamp=datetime.now(timezone.utc).isoformat(),
            tool=tool,
            args=args,
            requires_approval=requires_approval,
            approved=approved,
            result_summary=result_summary[:500],
            duration_ms=round(duration_ms, 2),
            error=error,
        )
        self.steps.append(record)
        with self.log_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")
        return record

    def finalize(
        self,
        task: str,
        success: bool,
        answer: str,
        approvals_triggered: int,
        approvals_approved: int,
        approvals_denied: int,
        error: str | None = None,
    ) -> RunLog:
        duration_sec = round(time.perf_counter() - self._start_time, 3)
        summary = RunLog(
            run_id=self.run_id,
            task=task,
            success=success,
            answer=answer,
            steps_taken=len(self.steps),
            duration_sec=duration_sec,
            approvals_triggered=approvals_triggered,
            approvals_approved=approvals_approved,
            approvals_denied=approvals_denied,
            steps=self.steps,
            error=error,
        )
        summary_file = self.logs_dir / f"{self.run_id}.summary.json"
        summary_file.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        return summary
