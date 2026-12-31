"""Optional comparison benchmark against the open-source `browser-use` library (Stretch goal)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from naviagent.config import Settings
from naviagent.eval.runner import evaluate_answer, run_evaluation, start_practice_server
from naviagent.eval.tasks import EVAL_TASKS


async def _run_browser_use_task(instruction: str, start_url: str, model_name: str, api_key: str) -> tuple[str, float]:
    from browser_use import Agent as BrowserUseAgent, Browser
    from browser_use.llm import ChatGoogle

    llm = ChatGoogle(model=model_name, api_key=api_key)
    browser = Browser("chromium")
    agent = BrowserUseAgent(
        task=f"Start at {start_url}. {instruction}",
        llm=llm,
        browser=browser,
    )
    t0 = time.perf_counter()
    history = await agent.run()
    elapsed = round(time.perf_counter() - t0, 2)
    final_result = str(history.final_result() or "")
    return final_result, elapsed


def run_comparison(
    settings: Settings | None = None,
    limit: int | None = None,
    output_path: Path | str = "eval_results/comparison.json",
) -> dict:
    """Run both NaviAgent and Browser Use on the same tasks and compare metrics."""
    settings = settings or Settings()
    console = Console()

    try:
        import browser_use  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "browser-use is not installed. Install optional dependencies with: pip install -e '.[compare]'"
        ) from exc

    navi_report = run_evaluation(settings=settings, limit=limit, output_path="eval_results/naviagent_report.json")

    tasks = EVAL_TASKS[:limit] if limit else EVAL_TASKS
    server, port = start_practice_server(settings.practice_site_dir)
    base_url = f"http://127.0.0.1:{port}"

    bu_results = []
    try:
        for task in tasks:
            start_url = f"{base_url}/{task.start_path}"
            console.print(f"[magenta]Browser Use {task.id}[/magenta]: {task.instruction}")
            try:
                answer, elapsed = asyncio.run(
                    _run_browser_use_task(task.instruction, start_url, settings.model, settings.gemini_api_key)
                )
                passed = evaluate_answer(answer, task.expected_substrings)
                bu_results.append({"task_id": task.id, "passed": passed, "duration_sec": elapsed, "answer": answer})
            except Exception as exc:
                bu_results.append({"task_id": task.id, "passed": False, "duration_sec": 0.0, "error": str(exc)})
    finally:
        server.shutdown()
        server.server_close()

    bu_passed = sum(1 for r in bu_results if r["passed"])
    bu_total = len(bu_results)
    bu_avg_time = round(sum(r["duration_sec"] for r in bu_results) / bu_total, 2) if bu_total else 0.0

    table = Table(title="NaviAgent vs Browser Use")
    table.add_column("Agent")
    table.add_column("Success Rate")
    table.add_column("Avg Time (s)")
    table.add_row("NaviAgent", f"{navi_report['passed']}/{navi_report['total_tasks']} ({navi_report['success_rate_pct']}%)", str(navi_report["avg_time_sec"]))
    table.add_row("Browser Use", f"{bu_passed}/{bu_total} ({100*bu_passed/bu_total:.1f}%)", str(bu_avg_time))
    console.print(table)

    comparison = {
        "naviagent": navi_report,
        "browser_use": {
            "total_tasks": bu_total,
            "passed": bu_passed,
            "success_rate_pct": round(100.0 * bu_passed / bu_total, 1) if bu_total else 0.0,
            "avg_time_sec": bu_avg_time,
            "results": bu_results,
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison
