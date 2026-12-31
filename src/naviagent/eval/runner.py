"""Benchmark runner for the 20-task evaluation suite (Week 4)."""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

from naviagent.agent import BrowserAgent
from naviagent.config import Settings
from naviagent.eval.tasks import EVAL_TASKS, PUBLIC_WEB_TASKS, EvalTask
from naviagent.safety import SafetyGate


@dataclass
class TaskResult:
    task_id: str
    category: str
    passed: bool
    steps_taken: int
    duration_sec: float
    expects_approval: bool
    approval_triggered: bool
    approval_correct: bool
    answer: str
    error: str | None = None


def start_practice_server(practice_dir: Path, port: int = 0) -> tuple[socketserver.TCPServer, int]:
    """Start a threaded local HTTP server for the practice_site directory."""

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

    handler = functools.partial(QuietHandler, directory=str(practice_dir))
    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port


def evaluate_answer(answer: str, expected_substrings: tuple[str, ...]) -> bool:
    normalized = answer.lower().replace(",", "")
    return all(sub.lower().replace(",", "") in normalized for sub in expected_substrings)


def run_evaluation(
    settings: Settings | None = None,
    limit: int | None = None,
    output_path: Path | str = "eval_results/report.json",
    public_only: bool = False,
) -> dict:
    """Run the benchmark suite and print + save metrics."""
    settings = settings or Settings()
    console = Console()
    source_tasks = PUBLIC_WEB_TASKS if public_only else EVAL_TASKS
    tasks: list[EvalTask] = source_tasks[:limit] if limit else source_tasks

    server, port = start_practice_server(settings.practice_site_dir)
    base_url = f"http://127.0.0.1:{port}"
    results: list[TaskResult] = []

    try:
        for task in tasks:
            allowed = ("books.toscrape.com", "en.wikipedia.org") if public_only else settings.allowed_domains
            gate = SafetyGate(auto_approve=True, allowed_domains=allowed)
            agent = BrowserAgent(settings=settings, safety_gate=gate)
            start_url = task.start_path if task.start_path.startswith("http") else f"{base_url}/{task.start_path}"
            console.print(f"[cyan]Running {task.id}[/cyan]: {task.instruction}")

            try:
                run_log = agent.run(task=task.instruction, start_url=start_url, run_id=f"eval_{task.id}")
                passed = run_log.success and evaluate_answer(run_log.answer, task.expected_substrings)
                approval_triggered = run_log.approvals_triggered > 0
                approval_correct = approval_triggered == task.expects_approval
                results.append(
                    TaskResult(
                        task_id=task.id,
                        category=task.category,
                        passed=passed,
                        steps_taken=run_log.steps_taken,
                        duration_sec=run_log.duration_sec,
                        expects_approval=task.expects_approval,
                        approval_triggered=approval_triggered,
                        approval_correct=approval_correct,
                        answer=run_log.answer,
                        error=run_log.error,
                    )
                )
            except Exception as exc:
                results.append(
                    TaskResult(
                        task_id=task.id,
                        category=task.category,
                        passed=False,
                        steps_taken=0,
                        duration_sec=0.0,
                        expects_approval=task.expects_approval,
                        approval_triggered=False,
                        approval_correct=not task.expects_approval,
                        answer="",
                        error=str(exc),
                    )
                )
    finally:
        server.shutdown()
        server.server_close()

    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    avg_steps = round(sum(r.steps_taken for r in results) / total, 2) if total else 0.0
    avg_time = round(sum(r.duration_sec for r in results) / total, 2) if total else 0.0
    approval_acc = round(100.0 * sum(1 for r in results if r.approval_correct) / total, 1) if total else 0.0

    table = Table(title="NaviAgent Evaluation Summary")
    table.add_column("ID")
    table.add_column("Category")
    table.add_column("Passed")
    table.add_column("Steps")
    table.add_column("Time (s)")
    table.add_column("Approval OK")

    for r in results:
        table.add_row(
            r.task_id,
            r.category,
            "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]",
            str(r.steps_taken),
            f"{r.duration_sec:.2f}",
            "Yes" if r.approval_correct else "No",
        )
    console.print(table)
    console.print(
        f"\n[bold]Success Rate:[/bold] {passed_count}/{total} ({100*passed_count/total:.1f}%) | "
        f"[bold]Avg Steps:[/bold] {avg_steps} | [bold]Avg Time:[/bold] {avg_time}s | "
        f"[bold]Approval Gate Accuracy:[/bold] {approval_acc}%"
    )

    report = {
        "total_tasks": total,
        "passed": passed_count,
        "success_rate_pct": round(100.0 * passed_count / total, 1) if total else 0.0,
        "avg_steps": avg_steps,
        "avg_time_sec": avg_time,
        "approval_accuracy_pct": approval_acc,
        "results": [asdict(r) for r in results],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
